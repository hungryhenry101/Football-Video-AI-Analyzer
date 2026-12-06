"""Sliding-window 3D ball trajectory reconstruction from monocular video.

When a football is kicked high (goal kick, clearance, cross), projecting its
pixel onto the z=0 ground plane causes the apparent BEV position to bend
violently toward the far side of the camera ray and often leave the pitch
entirely.  Estimating depth from single-frame YOLO bbox width (``pixel_to_3d``)
is also too noisy at broadcast scale (~5-7 px ball width where 1 px bias is
>10 m of depth error).

Instead, this module buffers a short lookahead window (~1.2 s by default) and
segments the tracked pixel path at discontinuities (kicks, headers, bounces).
Each candidate airborne segment is evaluated against two physical models:

1. **Ground motion (z = 0)**: physically bounded ground-plane acceleration
   (||a_xy|| <= max_ground_accel_mps2).  Rolling balls and flat ground passes
   fit this model with low pixel reprojection error and stay at z = 0.
2. **3D ballistic flight**: gravity (z_dd = +9.81 m/s^2 in this project's
   z-down frame) plus optional fixed-coefficient quadratic air drag, fitted by
   minimizing 2D pixel reprojection error across each frame's calibrated camera
   ``(K, R, t)`` using a closed-form ray-orthogonal linear initializer followed
   by bounded robust nonlinear least squares (``soft_l1``).

World coordinate convention matches ``core/projection_utils.py``:
metres, origin at pitch centre, x along length, y along width, **z down**
(ground plane z = 0; airborne height h = -z > 0).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from core.anchor_bootstrap import _constraints, _ray_valid_camera
from core.log import get_logger
from core.projection_utils import (
    homography_pixel_to_ground,
    pixel_to_ground,
    pixel_to_ray,
    project_3d_to_pixel,
)

logger = get_logger(__name__)

GRAVITY_MPS2 = 9.81
DEFAULT_DRAG_COEFF = 0.012  # ~ rho * Cd * A / (2 * m) for a size-5 football


def ball_near_player(pixel_uv, player_boxes) -> bool:
    """Whether a ball pixel sits in or just around a player box.

    ``Ball3DReconstructor.push_frame`` uses this to treat detections near feet
    and bodies more cautiously (they are often badges, socks or shadow marks).
    """
    if pixel_uv is None or not player_boxes:
        return False
    u, v = pixel_uv
    for box in player_boxes:
        x1, y1, x2, y2 = (float(val) for val in box)
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        if (x1 - 0.3 * bw) <= u <= (x2 + 0.3 * bw) and (y1 - 0.25 * bh) <= v <= (y2 + 0.15 * bh):
            return True
    return False


@dataclass(frozen=True)
class Ball3DConfig:
    """Configuration for sliding-window 3D ball trajectory reconstruction."""

    buffer_s: float = 1.8               # lookahead delay before emitting frames
    history_s: float = 4.5              # past context kept for long arcs
    gravity_mps2: float = GRAVITY_MPS2
    drag_coeff: float = DEFAULT_DRAG_COEFF

    pitch_length: float = 105.0
    pitch_width: float = 68.0
    pitch_margin_m: float = 2.0

    # Segmentation thresholds
    max_gap_frames: int = 8             # max occluded frames bridged inside one arc
    kink_angle_deg: float = 35.0        # ray velocity direction jump -> new segment
    kink_speed_ratio: float = 2.8       # ray angular speed jump -> new segment
    kink_min_rate_rad_s: float = 0.06   # ignore tiny angular jitter on slow balls

    # Ground vs Airborne model selection
    min_flight_frames: int = 8          # minimum observed detections for a 3D arc
    min_flight_duration_s: float = 0.32
    max_ground_accel_mps2: float = 2.5  # turf rolling friction (collinear)
    max_ground_lateral_mps2: float = 0.6  # max sideways curve on flat turf
    ground_reproj_ok_px: float = 3.0    # straight ground pass fits <= 3.0 px
    max_air_reproj_px: float = 6.5      # max acceptable 3D reprojection RMSE
    air_improvement_ratio: float = 0.72 # airborne RMSE must beat ground RMSE by ratio
    min_air_improvement_px: float = 1.2 # minimum absolute pixel improvement over ground
    min_apex_height_m: float = 0.45     # ignore tiny sub-45cm hops

    # Physical bounds
    max_ball_speed_mps: float = 45.0
    max_ball_height_m: float = 25.0
    max_underground_m: float = 0.35
    solve_max_nfev: int = 30
    reprojection_f_scale_px: float = 2.5


@dataclass(frozen=True)
class Ball3DPoint:
    """Resolved 3D ball state for one frame."""

    frame_idx: int
    x: Optional[float]
    y: Optional[float]
    z: Optional[float]
    vx: Optional[float]
    vy: Optional[float]
    vz: Optional[float]
    is_airborne: bool
    occluded: bool
    pixel_uv: Optional[tuple[float, float]]
    reproj_err_px: Optional[float]
    source: str  # "ground" | "ballistic" | "occluded_ground" | "occluded_ballistic" | "none"

    @property
    def height_m(self) -> float:
        """Height above ground in metres (positive upward; 0 if unknown/ground)."""
        if self.z is None:
            return 0.0
        return max(0.0, -float(self.z))


@dataclass
class _FrameSlot:
    frame_idx: int
    obs_u: Optional[float]
    obs_v: Optional[float]
    obs_conf: float
    x_gnd: Optional[float]
    y_gnd: Optional[float]
    K: Optional[np.ndarray]
    R: Optional[np.ndarray]
    t: Optional[np.ndarray]
    H: Optional[np.ndarray]
    k1: float
    calib_valid: bool
    tracker_state: str
    fallback_xy: Optional[tuple[float, float]]
    fallback_vxy: Optional[tuple[float, float]]
    near_player: bool

    # Ray cache for fast segmentation
    ray_dir: Optional[np.ndarray] = None
    ray_origin: Optional[np.ndarray] = None

    # Resolved output (updated as window slides)
    resolved_xyz: Optional[tuple[float, float, float]] = None
    resolved_vxyz: Optional[tuple[float, float, float]] = None
    is_airborne: bool = False
    reproj_err_px: Optional[float] = None
    source: str = "none"
    segment_id: int = -1


def _has_valid_camera(K, R, t) -> bool:
    if K is None or R is None or t is None:
        return False
    K_arr = np.asarray(K, dtype=np.float64)
    R_arr = np.asarray(R, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    if K_arr.shape != (3, 3) or R_arr.shape != (3, 3) or t_arr.shape != (3,):
        return False
    if not (np.isfinite(K_arr).all() and np.isfinite(R_arr).all() and np.isfinite(t_arr).all()):
        return False
    if K_arr[0, 0] <= 0.0 or K_arr[1, 1] <= 0.0:
        return False
    if t_arr[2] >= 0.0:
        return False
    return True


def simulate_ballistic(
    params: np.ndarray,
    tau: np.ndarray,
    gravity: float = GRAVITY_MPS2,
    drag_coeff: float = DEFAULT_DRAG_COEFF,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-simulate 3D ballistic motion at sample times ``tau >= 0``.

    Args:
        params: length-6 array ``[x0, y0, z0, vx0, vy0, vz0]`` at ``tau = 0``.
        tau: sorted 1-D array of non-negative times in seconds.
        gravity: downward acceleration (+z) in m/s^2.
        drag_coeff: quadratic air drag coefficient ``rho*Cd*A/(2*m)`` in m^-1.

    Returns:
        positions: ``(N, 3)`` array in world metres.
        velocities: ``(N, 3)`` array in m/s.
    """
    x, y, z, vx, vy, vz = (float(v) for v in params)
    tau = np.asarray(tau, dtype=np.float64)
    n = len(tau)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    if drag_coeff <= 0.0:
        t2 = 0.5 * gravity * (tau * tau)
        pos = np.column_stack([x + vx * tau, y + vy * tau, z + vz * tau + t2])
        vel = np.column_stack([
            np.full(n, vx),
            np.full(n, vy),
            vz + gravity * tau,
        ])
        return pos, vel

    pos = np.empty((n, 3), dtype=np.float64)
    vel = np.empty((n, 3), dtype=np.float64)
    t_curr = 0.0
    max_substep = 0.045

    for idx in range(n):
        t_target = float(tau[idx])
        dt_total = t_target - t_curr
        if dt_total > 1e-9:
            n_sub = max(1, int(math.ceil(dt_total / max_substep)))
            h = dt_total / n_sub
            for _ in range(n_sub):
                speed = math.sqrt(vx * vx + vy * vy + vz * vz)
                ax1 = -drag_coeff * speed * vx
                ay1 = -drag_coeff * speed * vy
                az1 = gravity - drag_coeff * speed * vz
                vx_m = vx + 0.5 * h * ax1
                vy_m = vy + 0.5 * h * ay1
                vz_m = vz + 0.5 * h * az1
                speed_m = math.sqrt(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m)
                ax2 = -drag_coeff * speed_m * vx_m
                ay2 = -drag_coeff * speed_m * vy_m
                az2 = gravity - drag_coeff * speed_m * vz_m
                x += h * vx_m
                y += h * vy_m
                z += h * vz_m
                vx += h * ax2
                vy += h * ay2
                vz += h * az2
            t_curr = t_target
        pos[idx, 0] = x
        pos[idx, 1] = y
        pos[idx, 2] = z
        vel[idx, 0] = vx
        vel[idx, 1] = vy
        vel[idx, 2] = vz

    return pos, vel


def _project_points_per_frame(
    points: np.ndarray,
    R_arr: np.ndarray,
    t_arr: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    k1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points using per-frame camera arrays.

    Returns ``(u_proj, v_proj, z_cam)``.  Points behind the camera get clamped
    depth for safe division so callers can apply a smooth hinge penalty on
    ``z_cam <= 0.1``.
    """
    p_cam = np.einsum("nij,nj->ni", R_arr, points - t_arr)
    z_cam = p_cam[:, 2]
    z_safe = np.where(z_cam > 0.1, z_cam, 0.1)
    x_u = p_cam[:, 0] / z_safe
    y_u = p_cam[:, 1] / z_safe
    if np.any(k1 != 0.0):
        r2 = x_u * x_u + y_u * y_u
        factor = 1.0 + k1 * r2
        x_u = x_u * factor
        y_u = y_u * factor
    u_proj = fx * x_u + cx
    v_proj = fy * y_u + cy
    return u_proj, v_proj, z_cam


class Ball3DReconstructor:
    """Sliding-window 3D ball trajectory reconstructor.

    Call ``push_frame(...)`` once per video frame in order, then ``flush()`` at
    end-of-stream.  While the lookahead buffer fills, ``push_frame`` returns an
    empty list; once full, each call returns one finalized ``Ball3DPoint``.
    """

    def __init__(self, fps: float, config: Optional[Ball3DConfig] = None):
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.dt = 1.0 / self.fps
        self.config = config or Ball3DConfig()
        self.delay_frames = max(0, int(round(self.fps * self.config.buffer_s)))
        self.history_frames = max(self.delay_frames + 10, int(round(self.fps * self.config.history_s)))

        self._slots: deque[_FrameSlot] = deque()
        self._emit_cursor: int = 0  # index inside _slots of next frame to emit
        self._segment_counter: int = 0
        # Cache per-segment fits keyed by seg_start frame_idx:
        # seg_start_f -> (seg_end_f, n_obs, params, rmse, anchor_key)
        self._segment_cache: dict[int, tuple[int, int, np.ndarray, float, Optional[tuple[float, ...]]]] = {}
        # Cache interior split decisions keyed by (seg_start_f, seg_end_f, n_obs, anchor_key)
        self._split_cache: dict[tuple, int] = {}
        self._last_exact_intrinsics: Optional[tuple[float, float, float]] = None

    # ----------------------------------------------------------------- public

    def push_frame(
        self,
        frame_idx: int,
        pixel_uv: Optional[tuple[float, float]],
        conf: float = 0.0,
        *,
        K: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
        t: Optional[np.ndarray] = None,
        H: Optional[np.ndarray] = None,
        k1: float = 0.0,
        calib_valid: bool = True,
        tracker_state: str = "TENTATIVE",
        fallback_xy: Optional[tuple[float, float]] = None,
        fallback_vxy: Optional[tuple[float, float]] = None,
        near_player: bool = False,
    ) -> list[Ball3DPoint]:
        """Push one frame into the buffer and return newly finalized points."""
        slot = self._make_slot(
            frame_idx=int(frame_idx),
            pixel_uv=pixel_uv,
            conf=float(conf),
            K=K, R=R, t=t, H=H, k1=float(k1),
            calib_valid=bool(calib_valid),
            tracker_state=str(tracker_state),
            fallback_xy=fallback_xy,
            fallback_vxy=fallback_vxy,
            near_player=bool(near_player),
        )
        self._slots.append(slot)
        self._despike_last_slot()

        emitted: list[Ball3DPoint] = []
        if len(self._slots) - self._emit_cursor > self.delay_frames:
            self._solve_window()
            emitted.append(self._emit_next())
            self._trim_history()
        return emitted

    def flush(self) -> list[Ball3DPoint]:
        """Finalize and emit all remaining buffered frames at end-of-video."""
        emitted: list[Ball3DPoint] = []
        if self._emit_cursor < len(self._slots):
            self._solve_window()
            while self._emit_cursor < len(self._slots):
                emitted.append(self._emit_next())
        self._slots.clear()
        self._emit_cursor = 0
        self._segment_cache.clear()
        self._split_cache.clear()
        self._last_exact_intrinsics = None
        return emitted

    # ------------------------------------------------------------ slot setup

    def _sync_camera_to_homography(
        self,
        H: np.ndarray,
        K: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        obs_u: Optional[float],
        obs_v: Optional[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decompose ``H`` with an off-centre principal point when ``(K, R, t)`` drifts.

        In ``pitchcal``, LK tracking lets ``H`` drift slightly off-centre from
        the fixed initial principal point, producing up to 15-30 px ground
        disagreement between ``H`` and the centred-principal ``(K, R, t)``
        approximation.  Aligning ``(K, R, t)`` to reproduce ``H`` keeps ground
        and 3D ballistic projections in the exact same geometric frame.
        """
        if abs(float(H[2, 2])) < 1e-12:
            return K, R, t
        cx0 = float(K[0, 2])
        cy0 = float(K[1, 2])
        f0 = float(K[0, 0])
        pu, pv = (obs_u, obs_v) if (obs_u is not None and obs_v is not None) else (cx0 * 1.75, cy0 * 1.1)

        max_err = 0.0
        g = homography_pixel_to_ground(pu, pv, H)
        if g is not None and np.isfinite(g).all():
            p_cam = R @ (np.array([float(g[0]), float(g[1]), 0.0], dtype=np.float64) - t)
            if p_cam[2] <= 1e-6:
                max_err = 10.0
            else:
                u_krt = float(K[0, 0] * (p_cam[0] / p_cam[2]) + cx0)
                v_krt = float(K[1, 1] * (p_cam[1] / p_cam[2]) + cy0)
                max_err = float(math.hypot(u_krt - pu, v_krt - pv))

        if max_err <= 0.8:
            return K, R, t

        Hn = H / float(H[2, 2])
        span = max(cx0 * 2.0, cy0 * 2.0, 400.0)
        start = self._last_exact_intrinsics or (f0, cx0, cy0)
        lb = np.array([0.2 * span, -span, -span], dtype=np.float64)
        ub = np.array([6.0 * span, 2.0 * span, 2.0 * span], dtype=np.float64)
        p0 = np.clip(np.asarray(start, dtype=np.float64), lb + 1e-3, ub - 1e-3)
        res = least_squares(
            lambda p: _constraints(Hn, float(p[0]), float(p[1]), float(p[2])),
            p0, bounds=(lb, ub), max_nfev=25,
        )
        if not np.isfinite(res.fun).all() or float(np.linalg.norm(res.fun)) > 1e-4:
            return K, R, t

        f_new, cx_new, cy_new = float(res.x[0]), float(res.x[1]), float(res.x[2])
        K_new = np.array([[f_new, 0.0, cx_new], [0.0, f_new, cy_new], [0.0, 0.0, 1.0]], dtype=np.float64)
        chosen = _ray_valid_camera(Hn, K_new)
        if chosen is None:
            return K, R, t
        R_new, t_new = chosen
        if not (np.isfinite(R_new).all() and np.isfinite(t_new).all()) or t_new[2] >= 0.0:
            return K, R, t

        self._last_exact_intrinsics = (f_new, cx_new, cy_new)
        return K_new, R_new, t_new

    def _make_slot(
        self,
        frame_idx: int,
        pixel_uv: Optional[tuple[float, float]],
        conf: float,
        K, R, t, H, k1: float,
        calib_valid: bool,
        tracker_state: str,
        fallback_xy: Optional[tuple[float, float]],
        fallback_vxy: Optional[tuple[float, float]],
        near_player: bool,
    ) -> _FrameSlot:
        cam_ok = _has_valid_camera(K, R, t)
        K_cp = np.array(K, dtype=np.float64, copy=True) if cam_ok else None
        R_cp = np.array(R, dtype=np.float64, copy=True) if cam_ok else None
        t_cp = np.array(t, dtype=np.float64, copy=True) if cam_ok else None
        H_cp = (np.array(H, dtype=np.float64, copy=True)
                if H is not None and np.isfinite(H).all() else None)

        obs_u = obs_v = None
        if pixel_uv is not None and np.isfinite(pixel_uv[0]) and np.isfinite(pixel_uv[1]):
            obs_u = float(pixel_uv[0])
            obs_v = float(pixel_uv[1])

        if H_cp is not None and cam_ok and abs(k1) < 1e-9 and calib_valid:
            K_cp, R_cp, t_cp = self._sync_camera_to_homography(
                H_cp, K_cp, R_cp, t_cp, obs_u, obs_v,
            )

        x_gnd = y_gnd = None
        ray_origin = ray_dir = None
        if obs_u is not None and calib_valid:
            gnd = None
            if H_cp is not None:
                gnd = homography_pixel_to_ground(obs_u, obs_v, H_cp)
            elif cam_ok:
                gnd = pixel_to_ground(obs_u, obs_v, K_cp, R_cp, t_cp, k1=k1)
            if gnd is not None and np.isfinite(gnd).all():
                x_gnd, y_gnd = float(gnd[0]), float(gnd[1])
            if cam_ok:
                ray_origin, ray_dir = pixel_to_ray(obs_u, obs_v, K_cp, R_cp, t_cp, k1=k1)

        slot = _FrameSlot(
            frame_idx=frame_idx,
            obs_u=obs_u,
            obs_v=obs_v,
            obs_conf=conf,
            x_gnd=x_gnd,
            y_gnd=y_gnd,
            K=K_cp, R=R_cp, t=t_cp, H=H_cp, k1=k1,
            calib_valid=calib_valid,
            tracker_state=tracker_state,
            fallback_xy=fallback_xy,
            fallback_vxy=fallback_vxy,
            near_player=near_player,
            ray_dir=ray_dir,
            ray_origin=ray_origin,
        )

        # Initialize default ground / fallback state immediately so short tails
        # or non-airborne frames always have a sensible output.
        self._init_default_resolution(slot)
        return slot

    def _despike_last_slot(self) -> None:
        """Replace isolated 1-frame homography/camera impulse glitches with midpoint interpolation.

        In PitchCal tracking, periodic line corrections can momentarily perturb
        ``H`` by 10-20 px for a single frame before the next SIFT update snaps
        back.  Cleaning that 1-frame spike avoids spurious ray-kink splits and
        single-frame BEV jumps while leaving gradual camera motion intact.
        """
        if len(self._slots) < 3:
            return
        s_prev = self._slots[-3]
        s_curr = self._slots[-2]
        s_next = self._slots[-1]
        if (s_prev.H is None or s_curr.H is None or s_next.H is None
                or not (s_prev.calib_valid and s_curr.calib_valid and s_next.calib_valid)):
            return
        if (s_prev.K is None or s_curr.K is None or s_next.K is None
                or s_prev.R is None or s_curr.R is None or s_next.R is None
                or s_prev.t is None or s_curr.t is None or s_next.t is None):
            return
        if len(self._slots) - 2 < self._emit_cursor:
            # Never mutate an already-emitted slot.
            return

        cx = float(s_prev.K[0, 2])
        cy = float(s_prev.K[1, 2])
        probes = (
            (0.5 * cx, 0.5 * cy),
            (1.5 * cx, 0.5 * cy),
            (0.5 * cx, 1.5 * cy),
            (1.5 * cx, 1.5 * cy),
        )
        max_dev = 0.0
        span_at_max = 0.0
        for u, v in probes:
            g = homography_pixel_to_ground(u, v, s_prev.H)
            if g is None or not np.isfinite(g).all():
                continue
            pt_w = np.array([float(g[0]), float(g[1]), 1.0], dtype=np.float64)
            qc = s_curr.H @ pt_w
            qn = s_next.H @ pt_w
            if abs(float(qc[2])) < 1e-6 or abs(float(qn[2])) < 1e-6:
                continue
            pc = qc[:2] / float(qc[2])
            pn = qn[:2] / float(qn[2])
            pp = np.array([u, v], dtype=np.float64)
            dev = float(np.linalg.norm(pc - 0.5 * (pp + pn)))
            if dev > max_dev:
                max_dev = dev
                span_at_max = float(np.linalg.norm(pn - pp))

        if max_dev <= 3.5 or max_dev <= 1.8 * max(span_at_max, 1.0):
            return

        Hp = s_prev.H / float(s_prev.H[2, 2]) if abs(float(s_prev.H[2, 2])) > 1e-12 else s_prev.H
        Hn = s_next.H / float(s_next.H[2, 2]) if abs(float(s_next.H[2, 2])) > 1e-12 else s_next.H
        H_mid = 0.5 * (Hp + Hn)
        K_mid = 0.5 * (s_prev.K + s_next.K)
        t_mid = 0.5 * (s_prev.t + s_next.t)
        U, _, Vt = np.linalg.svd(0.5 * (s_prev.R + s_next.R))
        R_mid = U @ Vt
        if float(np.linalg.det(R_mid)) < 0.0:
            U[:, -1] *= -1.0
            R_mid = U @ Vt

        s_curr.H = H_mid
        s_curr.K = K_mid
        s_curr.R = R_mid
        s_curr.t = t_mid
        if s_curr.obs_u is not None and s_curr.obs_v is not None:
            gnd = homography_pixel_to_ground(s_curr.obs_u, s_curr.obs_v, H_mid)
            if gnd is not None and np.isfinite(gnd).all():
                s_curr.x_gnd = float(gnd[0])
                s_curr.y_gnd = float(gnd[1])
                if s_curr.fallback_xy is not None:
                    s_curr.fallback_xy = (float(gnd[0]), float(gnd[1]))
            else:
                s_curr.x_gnd = None
                s_curr.y_gnd = None
            s_curr.ray_origin, s_curr.ray_dir = pixel_to_ray(
                s_curr.obs_u, s_curr.obs_v, K_mid, R_mid, t_mid, k1=s_curr.k1,
            )
            self._init_default_resolution(s_curr)

    def _init_default_resolution(self, slot: _FrameSlot) -> None:
        if slot.tracker_state in ("TENTATIVE", "LOST") or (
            slot.obs_u is None and slot.fallback_xy is None
        ):
            slot.resolved_xyz = None
            slot.resolved_vxyz = None
            slot.is_airborne = False
            slot.source = "none"
            return

        if slot.obs_u is not None and slot.x_gnd is not None and self._inside_pitch(slot.x_gnd, slot.y_gnd):
            slot.resolved_xyz = (slot.x_gnd, slot.y_gnd, 0.0)
            vx, vy = slot.fallback_vxy if slot.fallback_vxy is not None else (0.0, 0.0)
            slot.resolved_vxyz = (float(vx), float(vy), 0.0)
            slot.is_airborne = False
            slot.source = "ground"
        elif slot.fallback_xy is not None:
            fx, fy = slot.fallback_xy
            vx, vy = slot.fallback_vxy if slot.fallback_vxy is not None else (0.0, 0.0)
            slot.resolved_xyz = (float(fx), float(fy), 0.0)
            slot.resolved_vxyz = (float(vx), float(vy), 0.0)
            slot.is_airborne = False
            slot.source = "ground" if slot.obs_u is not None else "occluded_ground"
        else:
            slot.resolved_xyz = None
            slot.resolved_vxyz = None
            slot.is_airborne = False
            slot.source = "none"

    def _emit_next(self) -> Ball3DPoint:
        slot = self._slots[self._emit_cursor]
        self._emit_cursor += 1
        occluded = slot.obs_u is None
        uv = (slot.obs_u, slot.obs_v) if slot.obs_u is not None else None
        if slot.resolved_xyz is None:
            return Ball3DPoint(
                frame_idx=slot.frame_idx,
                x=None, y=None, z=None,
                vx=None, vy=None, vz=None,
                is_airborne=False,
                occluded=occluded,
                pixel_uv=uv,
                reproj_err_px=slot.reproj_err_px,
                source="none",
            )
        x, y, z = slot.resolved_xyz
        vx, vy, vz = slot.resolved_vxyz or (0.0, 0.0, 0.0)
        if uv is None and slot.K is not None and slot.R is not None and slot.t is not None:
            # Reproject smoothed 3D position for cam overlay during occlusion
            p_cam = slot.R @ (np.array([x, y, z]) - slot.t)
            if p_cam[2] > 0.1:
                x_u = p_cam[0] / p_cam[2]
                y_u = p_cam[1] / p_cam[2]
                if slot.k1 != 0.0:
                    f = 1.0 + slot.k1 * (x_u * x_u + y_u * y_u)
                    x_u, y_u = x_u * f, y_u * f
                uv = (float(slot.K[0, 0] * x_u + slot.K[0, 2]),
                      float(slot.K[1, 1] * y_u + slot.K[1, 2]))
        return Ball3DPoint(
            frame_idx=slot.frame_idx,
            x=float(x), y=float(y), z=float(z),
            vx=float(vx), vy=float(vy), vz=float(vz),
            is_airborne=bool(slot.is_airborne),
            occluded=occluded,
            pixel_uv=uv,
            reproj_err_px=slot.reproj_err_px,
            source=slot.source,
        )

    def _trim_history(self) -> None:
        while self._emit_cursor > self.history_frames:
            self._slots.popleft()
            self._emit_cursor -= 1

    def _inside_pitch(self, x: float, y: float, extra: float = 0.0) -> bool:
        hx = self.config.pitch_length * 0.5 + self.config.pitch_margin_m + extra
        hy = self.config.pitch_width * 0.5 + self.config.pitch_margin_m + extra
        return abs(x) <= hx and abs(y) <= hy

    # ------------------------------------------------------- window solver

    def _solve_window(self) -> None:
        """Analyze tracked spans touching un-emitted frames and solve 3D arcs."""
        slots = list(self._slots)
        n = len(slots)
        if n == 0:
            return

        # Find contiguous active tracking spans that intersect [_emit_cursor, n)
        spans = self._find_active_spans(slots)
        for s_idx, e_idx in spans:
            if e_idx < self._emit_cursor:
                continue
            sub_segments = self._split_into_smooth_segments(slots, s_idx, e_idx)
            for seg_start, seg_end in sub_segments:
                if seg_end < self._emit_cursor:
                    continue
                self._resolve_segment(slots, seg_start, seg_end)
        self._smooth_orphans_and_spikes(slots)

    def _smooth_orphans_and_spikes(self, slots: list[_FrameSlot]) -> None:
        """Interpolate short occluded/unfitted gaps and reject 1-frame spikes."""
        n = len(slots)
        lo = max(1, self._emit_cursor)
        hi = min(n - 1, self._emit_cursor + 6)
        for idx in range(lo, hi):
            slot = slots[idx]
            if slot.tracker_state not in ("TRACKING", "OCCLUDED"):
                continue

            # Find nearest resolved neighbours within 4 frames on either side
            prev_idx = next(
                (j for j in range(idx - 1, max(-1, idx - 5), -1)
                 if slots[j].resolved_xyz is not None and slots[j].segment_id != -1),
                None,
            )
            next_idx = next(
                (j for j in range(idx + 1, min(n, idx + 5))
                 if slots[j].resolved_xyz is not None and slots[j].segment_id != -1),
                None,
            )
            if prev_idx is None or next_idx is None:
                continue
            p_xyz = np.asarray(slots[prev_idx].resolved_xyz, dtype=np.float64)
            n_xyz = np.asarray(slots[next_idx].resolved_xyz, dtype=np.float64)
            span_frames = slots[next_idx].frame_idx - slots[prev_idx].frame_idx
            if span_frames <= 0:
                continue
            alpha = (slot.frame_idx - slots[prev_idx].frame_idx) / float(span_frames)
            interp_xyz = (1.0 - alpha) * p_xyz + alpha * n_xyz

            replace = False
            if slot.segment_id == -1:
                replace = True
            elif slot.resolved_xyz is not None and not slot.is_airborne:
                cur_xyz = np.asarray(slot.resolved_xyz, dtype=np.float64)
                chord_dist = float(np.linalg.norm(n_xyz[:2] - p_xyz[:2]))
                spike_dist = float(np.linalg.norm(cur_xyz[:2] - interp_xyz[:2]))
                if spike_dist > max(1.2, 0.9 * chord_dist):
                    replace = True

            if replace:
                dt_span = span_frames * self.dt
                vel = (n_xyz - p_xyz) / max(dt_span, 1e-6)
                slot.resolved_xyz = (float(interp_xyz[0]), float(interp_xyz[1]), float(interp_xyz[2]))
                slot.resolved_vxyz = (float(vel[0]), float(vel[1]), float(vel[2]))
                slot.is_airborne = bool(interp_xyz[2] < -0.3)
                if slot.is_airborne:
                    slot.source = "ballistic" if slot.obs_u is not None else "occluded_ballistic"
                else:
                    slot.source = "ground" if slot.obs_u is not None else "occluded_ground"

    def _find_active_spans(self, slots: list[_FrameSlot]) -> list[tuple[int, int]]:
        """Group consecutive TRACKING/OCCLUDED frames into spans."""
        spans: list[tuple[int, int]] = []
        start: Optional[int] = None
        last_obs_idx: Optional[int] = None
        for idx, slot in enumerate(slots):
            active = slot.tracker_state in ("TRACKING", "OCCLUDED")
            if not active:
                if start is not None and last_obs_idx is not None:
                    spans.append((start, last_obs_idx))
                start = None
                last_obs_idx = None
                continue
            if start is None:
                if slot.obs_u is not None:
                    start = idx
                    last_obs_idx = idx
            else:
                if slot.obs_u is not None:
                    if idx - last_obs_idx > self.config.max_gap_frames:
                        spans.append((start, last_obs_idx))
                        start = idx
                    last_obs_idx = idx
                elif idx - last_obs_idx > self.config.max_gap_frames:
                    spans.append((start, last_obs_idx))
                    start = None
                    last_obs_idx = None
        if start is not None and last_obs_idx is not None:
            # Extend tail slightly up to min(len-1, last_obs_idx + 2) if OCCLUDED
            end = min(len(slots) - 1, last_obs_idx)
            spans.append((start, end))
        return spans

    def _split_into_smooth_segments(
        self,
        slots: list[_FrameSlot],
        s_idx: int,
        e_idx: int,
    ) -> list[tuple[int, int]]:
        """Split a span at sharp angular/speed kinks in world ray space.

        Using world-space unit rays removes camera pan/tilt/zoom so true
        kicks, headers, and ground bounces stand out cleanly while smooth
        parabolic flight arcs stay intact.
        """
        obs = [
            i for i in range(s_idx, e_idx + 1)
            if slots[i].obs_u is not None and slots[i].ray_dir is not None and slots[i].calib_valid
        ]
        if len(obs) < 4:
            return [(s_idx, e_idx)]

        kink_cos = math.cos(math.radians(self.config.kink_angle_deg))
        min_rate = self.config.kink_min_rate_rad_s
        max_ratio = self.config.kink_speed_ratio

        breaks: list[int] = []
        for k in range(1, len(obs) - 1):
            # Use a ~2-frame baseline when available so single-frame detector
            # jitter does not split an ongoing flight arc in half.
            k_prev = max(0, k - 2) if k >= 2 else k - 1
            k_next = min(len(obs) - 1, k + 2) if k + 2 < len(obs) else k + 1
            i_prev, i_curr, i_next = obs[k_prev], obs[k], obs[k_next]
            dt1 = max(1, slots[i_curr].frame_idx - slots[i_prev].frame_idx) * self.dt
            dt2 = max(1, slots[i_next].frame_idx - slots[i_curr].frame_idx) * self.dt
            d_prev = slots[i_prev].ray_dir
            d_curr = slots[i_curr].ray_dir
            d_next = slots[i_next].ray_dir
            w1 = (d_curr - d_prev) / dt1
            w2 = (d_next - d_curr) / dt2
            n1 = float(np.linalg.norm(w1))
            n2 = float(np.linalg.norm(w2))

            if max(n1, n2) < min_rate:
                continue

            is_kink = False
            if n1 > min_rate and n2 > min_rate:
                cos_ang = float(np.dot(w1, w2)) / (n1 * n2)
                if cos_ang < kink_cos:
                    is_kink = True
                ratio = max(n1, n2) / max(min(n1, n2), 1e-6)
                # Ignore modest speed-ups along the same descending parabolic
                # direction across occlusion gaps (e.g. gravity near landing).
                if ratio > 3.5 or (ratio > max_ratio and (max(n1, n2) > 0.35 or cos_ang < 0.90)):
                    is_kink = True
            elif abs(n2 - n1) > 3.5 * min_rate:
                # Transition from near-stationary to fast kick or vice versa
                is_kink = True

            # Bounce signature: ray actually reverses from downward (+z) to
            # upward (-z) with a clear upward impulse (opposite of gravity).
            if (not is_kink and w1[2] > 0.02 and w2[2] <= -0.005
                    and (w2[2] - w1[2]) < -0.07):
                if slots[i_curr].x_gnd is not None and self._inside_pitch(
                    slots[i_curr].x_gnd, slots[i_curr].y_gnd
                ):
                    is_kink = True

            if is_kink:
                if not breaks or i_curr - breaks[-1] >= 4:
                    breaks.append(i_curr)

        if not breaks:
            return [(s_idx, e_idx)]

        segments: list[tuple[int, int]] = []
        cur = s_idx
        for brk in breaks:
            if brk > cur:
                segments.append((cur, brk))
            cur = brk
        if cur <= e_idx:
            segments.append((cur, e_idx))
        return segments

    def _boundary_anchor(
        self, slots: list[_FrameSlot], seg_start: int
    ) -> Optional[np.ndarray]:
        """Target 3D position at ``seg_start`` from the preceding segment, if contiguous."""
        if seg_start > 0 and slots[seg_start].segment_id != -1 and slots[seg_start].resolved_xyz is not None:
            return np.asarray(slots[seg_start].resolved_xyz, dtype=np.float64)
        if seg_start > 0:
            prev_slot = slots[seg_start - 1]
            if prev_slot.resolved_xyz is not None and prev_slot.segment_id != -1:
                gap = slots[seg_start].frame_idx - prev_slot.frame_idx
                if 1 <= gap <= 4:
                    dt_gap = gap * self.dt
                    px, py, pz = prev_slot.resolved_xyz
                    vx, vy, vz = prev_slot.resolved_vxyz or (0.0, 0.0, 0.0)
                    az = self.config.gravity_mps2 if prev_slot.is_airborne else 0.0
                    return np.array([
                        px + vx * dt_gap,
                        py + vy * dt_gap,
                        min(0.0, pz + vz * dt_gap + 0.5 * az * dt_gap * dt_gap),
                    ], dtype=np.float64)
        return None

    def _resolve_segment(self, slots: list[_FrameSlot], seg_start: int, seg_end: int) -> None:
        obs = [
            i for i in range(seg_start, seg_end + 1)
            if slots[i].obs_u is not None and slots[i].calib_valid and slots[i].K is not None
        ]
        if len(obs) < self.config.min_flight_frames:
            return
        duration = (slots[obs[-1]].frame_idx - slots[obs[0]].frame_idx) * self.dt
        if duration < self.config.min_flight_duration_s:
            return

        # Skip re-solving already-emitted segments unless they still overlap _emit_cursor
        if seg_end < self._emit_cursor:
            return

        boundary_xyz = self._boundary_anchor(slots, seg_start)
        anchor_key = (
            tuple(round(float(v), 1) for v in boundary_xyz)
            if boundary_xyz is not None
            else None
        )

        # Fast reuse from per-segment split cache keyed by (f0, anchor_key).
        # An interior kick/bounce breakpoint remains valid as the window extends.
        f0 = slots[seg_start].frame_idx
        f1 = slots[seg_end].frame_idx
        split_key = (f0, anchor_key)
        cached_split = self._split_cache.get(split_key)
        if cached_split is not None:
            min_f1, cached_brk_f = cached_split
            if f1 >= min_f1 and f0 < cached_brk_f < f1:
                brk_idx = next((idx for idx in range(seg_start + 1, seg_end) if slots[idx].frame_idx == cached_brk_f), None)
                if brk_idx is not None:
                    self._resolve_segment(slots, seg_start, brk_idx)
                    self._resolve_segment(slots, brk_idx, seg_end)
                    return

        cached = self._segment_cache.get(f0)
        if cached is not None:
            prev_f1, prev_n_obs, prev_p, prev_rmse, prev_anchor_key = cached
            if prev_anchor_key == anchor_key and (
                (prev_f1 == f1 and prev_n_obs == len(obs))
                or (prev_f1 <= f1 and (f1 - prev_f1) <= 5)
            ):
                tau_all = np.array([(slots[idx].frame_idx - f0) * self.dt for idx in range(seg_start, seg_end + 1)], dtype=np.float64)
                g_cached = float(prev_p[6]) if len(prev_p) >= 7 else self.config.gravity_mps2
                pos_all, vel_all = simulate_ballistic(prev_p[:6], tau_all, gravity=g_cached, drag_coeff=self.config.drag_coeff)
                obs_offsets = np.array([i - seg_start for i in obs], dtype=np.int64)
                R_arr, t_arr, fx, fy, cx, cy, k1 = self._pack_cameras(slots, obs)
                u_obs = np.array([slots[i].obs_u for i in obs], dtype=np.float64)
                v_obs = np.array([slots[i].obs_v for i in obs], dtype=np.float64)
                up, vp, z_cam = _project_points_per_frame(pos_all[obs_offsets], R_arr, t_arr, fx, fy, cx, cy, k1)
                if np.all(z_cam > 0.1) and np.all(pos_all[:, 2] <= self.config.max_underground_m + 0.2):
                    rmse_ext = float(np.sqrt(np.mean((up - u_obs) ** 2 + (vp - v_obs) ** 2)))
                    if rmse_ext <= min(self.config.max_air_reproj_px, max(3.0, prev_rmse * 1.25)):
                        self._apply_solution(
                            slots, seg_start, seg_end, pos_all, vel_all,
                            is_airborne=True, reproj_err_px=rmse_ext,
                        )
                        return

        # If the frame immediately preceding this segment OR the already-emitted
        # frontier inside this segment is well above ground, a z=0 ground fit
        # would teleport down several metres and is unphysical.
        starts_midair = (
            (seg_start > 0
             and slots[seg_start - 1].is_airborne
             and slots[seg_start - 1].resolved_xyz is not None
             and slots[seg_start - 1].resolved_xyz[2] < -0.6)
            or (seg_start < self._emit_cursor <= seg_end
                and slots[self._emit_cursor - 1].is_airborne
                and slots[self._emit_cursor - 1].resolved_xyz is not None
                and slots[self._emit_cursor - 1].resolved_xyz[2] < -0.6)
            or (boundary_xyz is not None and boundary_xyz[2] < -0.6)
        )

        # Evaluate bounded ground hypothesis H0
        gnd_ok, gnd_rmse, gnd_pos, gnd_vel = self._fit_bounded_ground(
            slots, seg_start, seg_end, obs, boundary_xyz=boundary_xyz if not starts_midair else None,
        )

        # If a straight-line ground trajectory fits tightly AND does not jump
        # horizontally from a high mid-air boundary, keep it on z=0.
        boundary_gnd_close = (
            boundary_xyz is None
            or gnd_pos is None
            or (
                float(np.hypot(gnd_pos[0, 0] - boundary_xyz[0], gnd_pos[0, 1] - boundary_xyz[1])) <= 1.2
                and float(boundary_xyz[2]) >= -0.75
            )
        )
        if gnd_ok and (
            (not starts_midair and gnd_rmse <= self.config.ground_reproj_ok_px)
            or (starts_midair and boundary_gnd_close and gnd_rmse <= 2.2)
        ):
            self._apply_solution(
                slots, seg_start, seg_end, gnd_pos, gnd_vel,
                is_airborne=False, reproj_err_px=gnd_rmse,
            )
            return

        # Evaluate 3D ballistic hypothesis H1 (standard gravity first)
        air_ok, air_rmse, air_pos, air_vel, params = self._fit_ballistic_3d(
            slots, seg_start, seg_end, obs, boundary_xyz=boundary_xyz, allow_lift=False,
        )

        # If a long driven arc (>= 14 obs) has Magnus backspin lift, allow bounded
        # effective gravity only when it achieves a tight smooth fit (<= 3.10 px)
        # so multi-arc bounces still split at the interior breakpoint.
        if (not air_ok or air_rmse > 3.2) and len(obs) >= 14:
            lift_ok, lift_rmse, lift_pos, lift_vel, lift_params = self._fit_ballistic_3d(
                slots, seg_start, seg_end, obs, boundary_xyz=boundary_xyz, allow_lift=True,
            )
            if lift_ok and lift_rmse <= 3.10 and (not air_ok or lift_rmse + 0.5 < air_rmse):
                air_ok, air_rmse, air_pos, air_vel, params = (
                    lift_ok, lift_rmse, lift_pos, lift_vel, lift_params
                )

        # If a segment is long and neither ground nor a single parabola fits
        # cleanly, a hidden kick/bounce may sit inside it (e.g. a shallow-angle
        # bounce < kink_angle_deg).  Split once at the strongest ray-velocity
        # impulse and resolve the halves separately.
        if (not air_ok or air_rmse > 3.4) and len(obs) >= 2 * self.config.min_flight_frames:
            brk = self._find_interior_breakpoint(slots, obs)
            if brk is not None:
                self._split_cache[split_key] = (f1, slots[brk].frame_idx)
                if len(self._split_cache) > 64:
                    del self._split_cache[next(iter(self._split_cache))]
                self._resolve_segment(slots, seg_start, brk)
                self._resolve_segment(slots, brk, seg_end)
                return

        if air_ok:
            # Anti-radial-degeneracy guard: when a valid z=0 ground track is
            # close in reprojection error, reject monotonic/shallow lifts that
            # merely trade radial ground movement for fake height.
            apex_h = float(np.max(-air_pos[:, 2]))
            vz_span = float(np.max(air_vel[:, 2]) - np.min(air_vel[:, 2]))
            genuine_arc = (
                starts_midair
                or not gnd_ok
                or (
                    air_rmse <= gnd_rmse * self.config.air_improvement_ratio
                    and (gnd_rmse - air_rmse) >= self.config.min_air_improvement_px
                    and (gnd_rmse > 8.5 or (apex_h >= 0.65 and vz_span >= 3.0))
                )
            )
            if genuine_arc:
                self._apply_solution(
                    slots, seg_start, seg_end, air_pos, air_vel,
                    is_airborne=True, reproj_err_px=air_rmse,
                )
                self._segment_cache[slots[seg_start].frame_idx] = (
                    slots[seg_end].frame_idx, len(obs), params, air_rmse, anchor_key,
                )
                if len(self._segment_cache) > 16:
                    oldest_key = min(self._segment_cache)
                    del self._segment_cache[oldest_key]
                logger.debug(
                    "ballistic 3D fit f=%d..%d (%d obs): rmse=%.2f px (gnd=%s) "
                    "apex=%.2f m speed=%.1f m/s",
                    slots[seg_start].frame_idx, slots[seg_end].frame_idx, len(obs),
                    air_rmse, f"{gnd_rmse:.2f}" if gnd_ok else "invalid",
                    apex_h, float(np.linalg.norm(params[3:6])),
                )
                return

        # Never drop a high mid-air ball (height > 1.0 m) down to z=0 ground!
        allow_ground_fallback = not starts_midair or (
            boundary_xyz is not None and boundary_xyz[2] > -1.0 and gnd_ok and gnd_rmse <= 4.0
        )
        if allow_ground_fallback and gnd_ok and gnd_rmse <= self.config.max_air_reproj_px * 1.5:
            self._apply_solution(
                slots, seg_start, seg_end, gnd_pos, gnd_vel,
                is_airborne=False, reproj_err_px=gnd_rmse,
            )

    def _find_interior_breakpoint(self, slots: list[_FrameSlot], obs: list[int]) -> Optional[int]:
        """Locate the strongest interior ray-acceleration / upward-impulse peak."""
        margin = max(4, self.config.min_flight_frames // 2)
        if len(obs) <= 2 * margin:
            return None
        best_score = 0.0
        best_idx: Optional[int] = None
        for k in range(margin, len(obs) - margin):
            i_prev = obs[max(0, k - 2)]
            i_curr = obs[k]
            i_next = obs[min(len(obs) - 1, k + 2)]
            d_prev = slots[i_prev].ray_dir
            d_curr = slots[i_curr].ray_dir
            d_next = slots[i_next].ray_dir
            if d_prev is None or d_curr is None or d_next is None:
                continue
            dt1 = max(1, slots[i_curr].frame_idx - slots[i_prev].frame_idx) * self.dt
            dt2 = max(1, slots[i_next].frame_idx - slots[i_curr].frame_idx) * self.dt
            w1 = (d_curr - d_prev) / dt1
            w2 = (d_next - d_curr) / dt2
            # Prioritize upward vertical impulse (kick/bounce) + total kink
            up_impulse = max(0.0, float(w1[2] - w2[2]))
            score = float(np.linalg.norm(w2 - w1)) + 1.5 * up_impulse
            if score > best_score:
                best_score = score
                best_idx = i_curr
        return best_idx if best_score > 0.08 else None

    def _apply_solution(
        self,
        slots: list[_FrameSlot],
        seg_start: int,
        seg_end: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        *,
        is_airborne: bool,
        reproj_err_px: float,
    ) -> None:
        """Write reconstructed states onto un-emitted frames (never rewrite emitted ones)."""
        self._segment_counter += 1
        seg_id = self._segment_counter
        for offset, idx in enumerate(range(seg_start, seg_end + 1)):
            if idx < self._emit_cursor:
                continue
            slot = slots[idx]
            pos = positions[offset]
            vel = velocities[offset]
            if not (np.isfinite(pos).all() and np.isfinite(vel).all()):
                continue
            slot.resolved_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
            slot.resolved_vxyz = (float(vel[0]), float(vel[1]), float(vel[2]))
            slot.is_airborne = is_airborne
            slot.reproj_err_px = float(reproj_err_px)
            slot.segment_id = seg_id
            if is_airborne:
                slot.source = "ballistic" if slot.obs_u is not None else "occluded_ballistic"
            else:
                slot.source = "ground" if slot.obs_u is not None else "occluded_ground"

    # ------------------------------------------------------- H0: ground model

    @staticmethod
    def _project_ground_homography(xy: np.ndarray, H_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ``(N, 2)`` ground coords through per-frame ``H`` matrices."""
        pts_h = np.column_stack([xy, np.ones(len(xy), dtype=np.float64)])
        proj = np.einsum("nij,nj->ni", H_arr, pts_h)
        w = proj[:, 2]
        w_safe = np.where(np.abs(w) > 1e-6, w, 1e-6)
        return proj[:, 0] / w_safe, proj[:, 1] / w_safe, w

    def _fit_bounded_ground(
        self,
        slots: list[_FrameSlot],
        seg_start: int,
        seg_end: int,
        obs: list[int],
        boundary_xyz: Optional[np.ndarray] = None,
    ) -> tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Fit a physically bounded z=0 ground motion model and check reprojection."""
        valid_gnd = [
            i for i in obs
            if slots[i].x_gnd is not None and self._inside_pitch(slots[i].x_gnd, slots[i].y_gnd)
        ]
        # A ground ball inside the pitch must have almost all observations project on pitch
        if len(valid_gnd) < max(4, int(math.ceil(0.85 * len(obs)))):
            return False, float("inf"), None, None

        t0 = slots[seg_start].frame_idx
        tau_g = np.array([(slots[i].frame_idx - t0) * self.dt for i in valid_gnd], dtype=np.float64)
        xy_g = np.array([[slots[i].x_gnd, slots[i].y_gnd] for i in valid_gnd], dtype=np.float64)

        max_acc = self.config.max_ground_accel_mps2
        max_spd = self.config.max_ball_speed_mps
        hx = self.config.pitch_length * 0.5 + self.config.pitch_margin_m + 2.0
        hy = self.config.pitch_width * 0.5 + self.config.pitch_margin_m + 2.0

        A_quad = np.column_stack([np.ones_like(tau_g), tau_g, 0.5 * tau_g * tau_g])
        coef_q, *_ = np.linalg.lstsq(A_quad, xy_g, rcond=None)
        acc_norm = float(np.hypot(coef_q[2, 0], coef_q[2, 1]))
        v_norm_q = float(np.hypot(coef_q[1, 0], coef_q[1, 1]))
        lat_acc_q = (
            abs(float(coef_q[1, 0] * coef_q[2, 1] - coef_q[1, 1] * coef_q[2, 0])) / v_norm_q
            if v_norm_q > 0.5 else acc_norm
        )

        if acc_norm <= max_acc and lat_acc_q <= self.config.max_ground_lateral_mps2:
            p0_xy, v0_xy, a_xy = coef_q[0], coef_q[1], coef_q[2]
        else:
            A_lin = np.column_stack([np.ones_like(tau_g), tau_g])
            coef_l, *_ = np.linalg.lstsq(A_lin, xy_g, rcond=None)
            p0_xy, v0_xy = coef_l[0], coef_l[1]
            a_xy = np.zeros(2, dtype=np.float64)

        tau_obs = np.array([(slots[i].frame_idx - t0) * self.dt for i in obs], dtype=np.float64)
        u_obs = np.array([slots[i].obs_u for i in obs], dtype=np.float64)
        v_obs = np.array([slots[i].obs_v for i in obs], dtype=np.float64)
        use_H = all(slots[i].H is not None for i in obs)
        if use_H:
            H_arr = np.array([slots[i].H for i in obs], dtype=np.float64)
        else:
            R_arr, t_arr, fx, fy, cx, cy, k1 = self._pack_cameras(slots, obs)

        def eval_obs_reproj(p_xy, v_xy, acc_xy):
            x = p_xy[0] + v_xy[0] * tau_obs + 0.5 * acc_xy[0] * tau_obs * tau_obs
            y = p_xy[1] + v_xy[1] * tau_obs + 0.5 * acc_xy[1] * tau_obs * tau_obs
            if use_H:
                up, vp, w_h = self._project_ground_homography(np.column_stack([x, y]), H_arr)
                ok = np.all(np.abs(w_h) > 1e-6)
            else:
                pts = np.column_stack([x, y, np.zeros_like(x)])
                up, vp, z_cam = _project_points_per_frame(pts, R_arr, t_arr, fx, fy, cx, cy, k1)
                ok = np.all(z_cam > 0.1)
            return up, vp, ok

        up, vp, ok = eval_obs_reproj(p0_xy, v0_xy, a_xy)
        rmse = float(np.sqrt(np.mean((up - u_obs) ** 2 + (vp - v_obs) ** 2))) if ok else float("inf")

        # If closed-form had moderately high reprojection error (e.g. noisy far-
        # pitch decelerating ground ball) or jumps at a boundary, refine in
        # pixel space.  Skip refinement when rmse is already way past ground
        # plausibility (> 9 px), where the ball is clearly airborne.
        boundary_gap = (
            float(np.hypot(p0_xy[0] - boundary_xyz[0], p0_xy[1] - boundary_xyz[1]))
            if boundary_xyz is not None else 0.0
        )
        if (not ok or 2.8 < rmse <= 9.0 or (boundary_gap > 0.5 and rmse <= 9.0)):
            p_init = np.array([p0_xy[0], p0_xy[1], v0_xy[0], v0_xy[1], a_xy[0], a_xy[1]], dtype=np.float64)
            lb = np.array([-hx, -hy, -max_spd, -max_spd, -max_acc, -max_acc], dtype=np.float64)
            ub = np.array([hx, hy, max_spd, max_spd, max_acc, max_acc], dtype=np.float64)
            p_init = np.clip(p_init, lb + 1e-4, ub - 1e-4)
            max_lat = self.config.max_ground_lateral_mps2

            def _lateral_accel(p):
                v_n = math.hypot(float(p[2]), float(p[3]))
                if v_n <= 0.5:
                    return math.hypot(float(p[4]), float(p[5]))
                return abs(float(p[2] * p[5] - p[3] * p[4])) / v_n

            def res_gnd(p):
                x = p[0] + p[2] * tau_obs + 0.5 * p[4] * tau_obs * tau_obs
                y = p[1] + p[3] * tau_obs + 0.5 * p[5] * tau_obs * tau_obs
                if use_H:
                    up_i, vp_i, w_i = self._project_ground_homography(np.column_stack([x, y]), H_arr)
                    pen = np.where(np.abs(w_i) <= 1e-6, 500.0, 0.0)
                else:
                    pts = np.column_stack([x, y, np.zeros_like(x)])
                    up_i, vp_i, z_c = _project_points_per_frame(pts, R_arr, t_arr, fx, fy, cx, cy, k1)
                    pen = np.where(z_c <= 0.1, (0.1 - z_c) * 500.0, 0.0)
                acc_pen = max(0.0, math.hypot(float(p[4]), float(p[5])) - max_acc) * 15.0
                lat_pen = max(0.0, _lateral_accel(p) - max_lat) * 25.0
                extra = [acc_pen, lat_pen]
                if boundary_xyz is not None:
                    extra.append((float(p[0]) - float(boundary_xyz[0])) * 2.0)
                    extra.append((float(p[1]) - float(boundary_xyz[1])) * 2.0)
                return np.concatenate([up_i - u_obs, vp_i - v_obs, pen, np.asarray(extra, dtype=np.float64)])

            res = least_squares(
                res_gnd, p_init, bounds=(lb, ub),
                loss="soft_l1", f_scale=self.config.reprojection_f_scale_px, max_nfev=15,
            )
            if (math.hypot(float(res.x[4]), float(res.x[5])) <= max_acc * 1.1
                    and _lateral_accel(res.x) <= max_lat * 1.25):
                up_r, vp_r, ok_r = eval_obs_reproj(res.x[0:2], res.x[2:4], res.x[4:6])
                if ok_r:
                    rmse_r = float(np.sqrt(np.mean((up_r - u_obs) ** 2 + (vp_r - v_obs) ** 2)))
                    if rmse_r < rmse or boundary_xyz is not None:
                        p0_xy, v0_xy, a_xy = res.x[0:2], res.x[2:4], res.x[4:6]
                        rmse, ok = rmse_r, True

        if not ok or float(np.hypot(v0_xy[0], v0_xy[1])) > max_spd:
            return False, float("inf"), None, None

        tau_all = np.array([(slots[idx].frame_idx - t0) * self.dt for idx in range(seg_start, seg_end + 1)], dtype=np.float64)
        x_all = p0_xy[0] + v0_xy[0] * tau_all + 0.5 * a_xy[0] * tau_all * tau_all
        y_all = p0_xy[1] + v0_xy[1] * tau_all + 0.5 * a_xy[1] * tau_all * tau_all
        if not np.all((np.abs(x_all) <= hx) & (np.abs(y_all) <= hy)):
            return False, float("inf"), None, None

        pos_all = np.column_stack([x_all, y_all, np.zeros_like(x_all)])
        vel_all = np.column_stack([v0_xy[0] + a_xy[0] * tau_all, v0_xy[1] + a_xy[1] * tau_all, np.zeros_like(tau_all)])
        return True, rmse, pos_all, vel_all

    # ------------------------------------------------------- H1: 3D ballistic

    def _fit_ballistic_3d(
        self,
        slots: list[_FrameSlot],
        seg_start: int,
        seg_end: int,
        obs: list[int],
        boundary_xyz: Optional[np.ndarray] = None,
        allow_lift: bool = False,
    ) -> tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Fit a 3D ballistic trajectory (gravity + drag) via pixel reprojection."""
        t0 = slots[seg_start].frame_idx
        tau_obs = np.array([(slots[i].frame_idx - t0) * self.dt for i in obs], dtype=np.float64)
        u_obs = np.array([slots[i].obs_u for i in obs], dtype=np.float64)
        v_obs = np.array([slots[i].obs_v for i in obs], dtype=np.float64)
        R_arr, t_arr, fx, fy, cx, cy, k1 = self._pack_cameras(slots, obs)

        # Ground contact hints: check preceding slot or start/end ground projection
        start_anchor = self._ground_anchor_before(slots, seg_start) if boundary_xyz is None else None
        end_anchor = self._ground_anchor_at(slots[obs[-1]])

        candidates = self._initial_guesses_3d(
            slots, seg_start, obs, tau_obs, u_obs, v_obs,
            R_arr, t_arr, fx, fy, cx, cy, k1,
            start_anchor=start_anchor, end_anchor=end_anchor,
        )
        if not candidates:
            return False, float("inf"), None, None, None

        # Pick best candidate init by reprojection error
        best_init = min(
            candidates,
            key=lambda c: self._eval_reproj_rmse(c, tau_obs, u_obs, v_obs, R_arr, t_arr, fx, fy, cx, cy, k1),
        )

        hx = self.config.pitch_length * 0.5 + self.config.pitch_margin_m + 6.0
        hy = self.config.pitch_width * 0.5 + self.config.pitch_margin_m + 6.0
        max_spd = self.config.max_ball_speed_mps
        max_h = self.config.max_ball_height_m
        lb = np.array([-hx, -hy, -max_h, -max_spd, -max_spd, -max_spd], dtype=np.float64)
        ub = np.array([hx, hy, self.config.max_underground_m, max_spd, max_spd, max_spd], dtype=np.float64)
        best_init = np.clip(best_init, lb + 1e-4, ub - 1e-4)

        g = self.config.gravity_mps2
        kd = self.config.drag_coeff
        tau_all = np.array([(slots[idx].frame_idx - t0) * self.dt for idx in range(seg_start, seg_end + 1)], dtype=np.float64)
        obs_offsets = np.array([i - seg_start for i in obs], dtype=np.int64)

        # Anchor seg_start to the preceding segment AND softly pin the already-
        # emitted frame at (_emit_cursor - 1) so growing arcs never step-jump.
        continuity_target = (0, boundary_xyz) if boundary_xyz is not None else None
        emitted_target = None
        if self._emit_cursor > 0 and seg_start < self._emit_cursor <= seg_end:
            prev_emitted = slots[self._emit_cursor - 1]
            if prev_emitted.resolved_xyz is not None:
                emitted_target = (
                    (self._emit_cursor - 1) - seg_start,
                    np.asarray(prev_emitted.resolved_xyz, dtype=np.float64),
                )

        emitted_obs_idx = None
        if emitted_target is not None:
            # Find closest observation index or evaluate emitted_target via tau
            emitted_tau = np.array([(slots[self._emit_cursor - 1].frame_idx - t0) * self.dt], dtype=np.float64)

        def residuals(p):
            pts_obs, _ = simulate_ballistic(p, tau_obs, gravity=g, drag_coeff=kd)
            up, vp, z_cam = _project_points_per_frame(pts_obs, R_arr, t_arr, fx, fy, cx, cy, k1)
            pen_cam = np.where(z_cam <= 0.1, (0.1 - z_cam) * 500.0, 0.0)
            # Penalize flying underground (z > max_underground_m)
            pen_ground = np.where(
                pts_obs[:, 2] > self.config.max_underground_m,
                (pts_obs[:, 2] - self.config.max_underground_m) * 40.0,
                0.0,
            )
            extras = []
            # Soft physical height ceiling
            max_z_above = float(np.max(-pts_obs[:, 2]))
            extras.append(max(0.0, max_z_above - max_h) * 20.0)
            # Soft speed bound
            v0_norm = float(np.linalg.norm(p[3:6]))
            extras.append(max(0.0, v0_norm - max_spd) * 10.0)
            # Weak start/end ground hints (only when physically near ground)
            if start_anchor is not None:
                extras.append((float(pts_obs[0, 0]) - start_anchor[0]) * 1.2)
                extras.append((float(pts_obs[0, 1]) - start_anchor[1]) * 1.2)
                extras.append(max(0.0, float(-pts_obs[0, 2]) - 1.8) * 3.0)
            if continuity_target is not None:
                _, c_xyz = continuity_target
                extras.append((float(p[0]) - float(c_xyz[0])) * 2.5)
                extras.append((float(p[1]) - float(c_xyz[1])) * 2.5)
                extras.append((float(p[2]) - float(c_xyz[2])) * 2.5)
            if emitted_target is not None:
                _, e_xyz = emitted_target
                pos_e, _ = simulate_ballistic(p, emitted_tau, gravity=g, drag_coeff=kd)
                extras.append((float(pos_e[0, 0]) - float(e_xyz[0])) * 3.5)
                extras.append((float(pos_e[0, 1]) - float(e_xyz[1])) * 3.5)
                extras.append((float(pos_e[0, 2]) - float(e_xyz[2])) * 3.5)
            return np.concatenate([
                up - u_obs,
                vp - v_obs,
                pen_cam,
                pen_ground,
                np.asarray(extras, dtype=np.float64),
            ])

        res = least_squares(
            residuals, best_init, bounds=(lb, ub),
            loss="soft_l1", f_scale=self.config.reprojection_f_scale_px,
            max_nfev=self.config.solve_max_nfev,
        )
        p = res.x
        g_fit = g
        pos_all, vel_all = simulate_ballistic(p, tau_all, gravity=g_fit, drag_coeff=kd)

        # Quick reprojection check before deciding on lift-aware fallback
        pts_obs_chk = pos_all[obs_offsets]
        up_chk, vp_chk, zc_chk = _project_points_per_frame(pts_obs_chk, R_arr, t_arr, fx, fy, cx, cy, k1)
        rmse_chk = (
            float(np.sqrt(np.mean((up_chk - u_obs) ** 2 + (vp_chk - v_obs) ** 2)))
            if np.all(zc_chk > 0.1) else float("inf")
        )

        # Long driven kicks with heavy backspin experience Magnus upward lift,
        # reducing effective downward acceleration below 9.81 m/s^2.  When the
        # fixed-gravity solve cannot fit a long flight (>= 14 obs), warm-start
        # a regularized 7-DOF solve allowing bounded effective gravity.
        if allow_lift and len(obs) >= 14 and (not np.isfinite(rmse_chk) or rmse_chk > 3.2 or np.any(pos_all[:, 2] > self.config.max_underground_m + 0.25)):
            g_min = max(4.8, 0.50 * g)
            g_max = 1.15 * g
            lb7 = np.append(lb, g_min)
            ub7 = np.append(ub, g_max)
            p7_init = np.clip(np.append(p, g), lb7 + 1e-4, ub7 - 1e-4)

            def residuals7(p7):
                g_eff = float(p7[6])
                pts_obs, _ = simulate_ballistic(p7[:6], tau_obs, gravity=g_eff, drag_coeff=kd)
                up, vp, z_cam = _project_points_per_frame(pts_obs, R_arr, t_arr, fx, fy, cx, cy, k1)
                pen_cam = np.where(z_cam <= 0.1, (0.1 - z_cam) * 500.0, 0.0)
                pen_ground = np.where(
                    pts_obs[:, 2] > self.config.max_underground_m,
                    (pts_obs[:, 2] - self.config.max_underground_m) * 40.0,
                    0.0,
                )
                extras = [
                    max(0.0, float(np.max(-pts_obs[:, 2])) - max_h) * 20.0,
                    max(0.0, float(np.linalg.norm(p7[3:6])) - max_spd) * 10.0,
                    (g_eff - g) * 0.45,
                ]
                if start_anchor is not None:
                    extras.append((float(pts_obs[0, 0]) - start_anchor[0]) * 1.2)
                    extras.append((float(pts_obs[0, 1]) - start_anchor[1]) * 1.2)
                    extras.append(max(0.0, float(-pts_obs[0, 2]) - 1.8) * 3.0)
                if continuity_target is not None:
                    _, c_xyz = continuity_target
                    extras.append((float(p7[0]) - float(c_xyz[0])) * 2.5)
                    extras.append((float(p7[1]) - float(c_xyz[1])) * 2.5)
                    extras.append((float(p7[2]) - float(c_xyz[2])) * 2.5)
                if emitted_target is not None:
                    _, e_xyz = emitted_target
                    pos_e, _ = simulate_ballistic(p7[:6], emitted_tau, gravity=g_eff, drag_coeff=kd)
                    extras.append((float(pos_e[0, 0]) - float(e_xyz[0])) * 6.0)
                    extras.append((float(pos_e[0, 1]) - float(e_xyz[1])) * 6.0)
                    extras.append((float(pos_e[0, 2]) - float(e_xyz[2])) * 6.0)
                return np.concatenate([
                    up - u_obs,
                    vp - v_obs,
                    pen_cam,
                    pen_ground,
                    np.asarray(extras, dtype=np.float64),
                ])

            res7 = least_squares(
                residuals7, p7_init, bounds=(lb7, ub7),
                loss="soft_l1", f_scale=self.config.reprojection_f_scale_px,
                max_nfev=self.config.solve_max_nfev,
            )
            pos7, vel7 = simulate_ballistic(res7.x[:6], tau_all, gravity=float(res7.x[6]), drag_coeff=kd)
            if np.isfinite(pos7).all() and not np.any(pos7[:, 2] > self.config.max_underground_m + 0.25):
                up7, vp7, zc7 = _project_points_per_frame(pos7[obs_offsets], R_arr, t_arr, fx, fy, cx, cy, k1)
                if np.all(zc7 > 0.1):
                    rmse7 = float(np.sqrt(np.mean((up7 - u_obs) ** 2 + (vp7 - v_obs) ** 2)))
                    if rmse7 + 0.4 < rmse_chk or not np.isfinite(rmse_chk) or np.any(pos_all[:, 2] > self.config.max_underground_m + 0.25):
                        p = res7.x
                        pos_all, vel_all = pos7, vel7

        # Physical sanity validation
        if not (np.isfinite(pos_all).all() and np.isfinite(vel_all).all()):
            return False, float("inf"), None, None, None
        if np.any(pos_all[:, 2] > self.config.max_underground_m + 0.25):
            return False, float("inf"), None, None, None
        apex_h = float(np.max(-pos_all[:, 2]))
        if apex_h < self.config.min_apex_height_m or apex_h > max_h + 2.0:
            return False, float("inf"), None, None, None
        if float(np.linalg.norm(p[3:6])) > max_spd * 1.05:
            return False, float("inf"), None, None, None
        if not np.all((np.abs(pos_all[:, 0]) <= hx + 2.0) & (np.abs(pos_all[:, 1]) <= hy + 2.0)):
            return False, float("inf"), None, None, None

        pts_obs = pos_all[obs_offsets]
        up, vp, z_cam = _project_points_per_frame(pts_obs, R_arr, t_arr, fx, fy, cx, cy, k1)
        if np.any(z_cam <= 0.1):
            return False, float("inf"), None, None, None

        rmse = float(np.sqrt(np.mean((up - u_obs) ** 2 + (vp - v_obs) ** 2)))
        if rmse > self.config.max_air_reproj_px:
            return False, rmse, None, None, None

        return True, rmse, pos_all, vel_all, p

    def _initial_guesses_3d(
        self,
        slots: list[_FrameSlot],
        seg_start: int,
        obs: list[int],
        tau_obs: np.ndarray,
        u_obs: np.ndarray,
        v_obs: np.ndarray,
        R_arr, t_arr, fx, fy, cx, cy, k1,
        *,
        start_anchor: Optional[tuple[float, float]],
        end_anchor: Optional[tuple[float, float]],
    ) -> list[np.ndarray]:
        """Generate candidate 6-DOF initializations via ray-orthogonal lstsq."""
        g = self.config.gravity_mps2
        M = len(obs)
        rays = np.array([slots[i].ray_dir for i in obs], dtype=np.float64)
        origins = np.array([slots[i].ray_origin for i in obs], dtype=np.float64)

        # Build 2 orthonormal vectors perpendicular to each viewing ray
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        alt_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        use_alt = np.abs(rays[:, 2:3]) >= 0.9
        ref = np.where(use_alt, alt_ref, up_ref)
        e1 = np.cross(rays, ref)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
        e2 = np.cross(rays, e1)

        grav_offset = np.zeros((M, 3), dtype=np.float64)
        grav_offset[:, 2] = 0.5 * g * (tau_obs ** 2)
        rhs_vec = origins - grav_offset

        A = np.empty((2 * M, 6), dtype=np.float64)
        b = np.empty(2 * M, dtype=np.float64)
        A[0::2, 0:3] = e1
        A[0::2, 3:6] = e1 * tau_obs[:, None]
        A[1::2, 0:3] = e2
        A[1::2, 3:6] = e2 * tau_obs[:, None]
        b[0::2] = np.einsum("ij,ij->i", e1, rhs_vec)
        b[1::2] = np.einsum("ij,ij->i", e2, rhs_vec)

        guesses: list[np.ndarray] = []
        p_free, *_ = np.linalg.lstsq(A, b, rcond=None)
        if np.isfinite(p_free).all():
            guesses.append(p_free)

        # Warm start from cached ballistic fit if starting at the same frame
        f0 = slots[seg_start].frame_idx
        cached = self._segment_cache.get(f0)
        if cached is not None:
            guesses.append(cached[2][:6].copy())

        # Ground-anchored linear init (stabilizes short arcs where depth is weak)
        if start_anchor is not None:
            w = 0.4
            A_aug = np.vstack([
                A,
                np.array([
                    [w, 0, 0, 0, 0, 0],
                    [0, w, 0, 0, 0, 0],
                    [0, 0, w * 0.5, 0, 0, 0],
                ]),
            ])
            b_aug = np.concatenate([b, [w * start_anchor[0], w * start_anchor[1], w * 0.5 * (-0.2)]])
            p_start, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
            if np.isfinite(p_start).all():
                guesses.append(p_start)

        if end_anchor is not None:
            T = float(tau_obs[-1])
            w = 0.4
            A_aug = np.vstack([
                A,
                np.array([
                    [w, 0, 0, w * T, 0, 0],
                    [0, w, 0, 0, w * T, 0],
                    [0, 0, w * 0.5, 0, 0, w * 0.5 * T],
                ]),
            ])
            b_aug = np.concatenate([
                b,
                [w * end_anchor[0], w * end_anchor[1], w * 0.5 * (-0.2 - 0.5 * g * T * T)],
            ])
            p_end, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
            if np.isfinite(p_end).all():
                guesses.append(p_end)

        # Fallback geometric guess if all linear solves went unphysical
        if start_anchor is not None and end_anchor is not None and tau_obs[-1] > 0.1:
            T = float(tau_obs[-1])
            vx = (end_anchor[0] - start_anchor[0]) / T
            vy = (end_anchor[1] - start_anchor[1]) / T
            vz = -0.5 * g * T
            guesses.append(np.array([start_anchor[0], start_anchor[1], -0.1, vx, vy, vz], dtype=np.float64))

        return guesses

    def _eval_reproj_rmse(self, p, tau_obs, u_obs, v_obs, R_arr, t_arr, fx, fy, cx, cy, k1) -> float:
        hx = self.config.pitch_length * 0.5 + self.config.pitch_margin_m + 10.0
        hy = self.config.pitch_width * 0.5 + self.config.pitch_margin_m + 10.0
        if (abs(p[0]) > hx or abs(p[1]) > hy or p[2] > 2.0 or p[2] < -self.config.max_ball_height_m - 5.0
                or np.linalg.norm(p[3:6]) > self.config.max_ball_speed_mps * 1.3):
            return 1e6
        pos, _ = simulate_ballistic(p, tau_obs, gravity=self.config.gravity_mps2, drag_coeff=self.config.drag_coeff)
        if np.any(pos[:, 2] > 2.0):
            return 1e6
        up, vp, z_cam = _project_points_per_frame(pos, R_arr, t_arr, fx, fy, cx, cy, k1)
        if np.any(z_cam <= 0.1):
            return 1e6
        return float(np.sqrt(np.mean((up - u_obs) ** 2 + (vp - v_obs) ** 2)))

    def _ground_anchor_before(self, slots: list[_FrameSlot], seg_start: int) -> Optional[tuple[float, float]]:
        for idx in range(seg_start, max(-1, seg_start - 4), -1):
            s = slots[idx]
            if s.resolved_xyz is not None and not s.is_airborne:
                if self._inside_pitch(s.resolved_xyz[0], s.resolved_xyz[1]):
                    return s.resolved_xyz[0], s.resolved_xyz[1]
            if s.x_gnd is not None and self._inside_pitch(s.x_gnd, s.y_gnd):
                return s.x_gnd, s.y_gnd
        return None

    def _ground_anchor_at(self, slot: _FrameSlot) -> Optional[tuple[float, float]]:
        if slot.x_gnd is not None and self._inside_pitch(slot.x_gnd, slot.y_gnd):
            return slot.x_gnd, slot.y_gnd
        return None

    @staticmethod
    def _pack_cameras(slots: list[_FrameSlot], obs: list[int]):
        m = len(obs)
        R_arr = np.empty((m, 3, 3), dtype=np.float64)
        t_arr = np.empty((m, 3), dtype=np.float64)
        fx = np.empty(m, dtype=np.float64)
        fy = np.empty(m, dtype=np.float64)
        cx = np.empty(m, dtype=np.float64)
        cy = np.empty(m, dtype=np.float64)
        k1 = np.empty(m, dtype=np.float64)
        for k, idx in enumerate(obs):
            s = slots[idx]
            R_arr[k] = s.R
            t_arr[k] = s.t
            fx[k] = s.K[0, 0]
            fy[k] = s.K[1, 1]
            cx[k] = s.K[0, 2]
            cy[k] = s.K[1, 2]
            k1[k] = s.k1
        return R_arr, t_arr, fx, fy, cx, cy, k1
