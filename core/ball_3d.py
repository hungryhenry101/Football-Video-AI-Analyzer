"""Lightweight sliding-window 3D ball trajectory reconstruction.

Solves monocular aerial depth drift: when a football rises into the air (goal
kick, long pass, cross, clearance), projecting its pixel onto the ``z = 0``
ground plane bends a straight flight violently toward the far touchline.

Approach (Scheme A.2 — ``basic_fitg`` + straight-line horizontal deceleration):
  - Buffers a short lookahead window (~1.8 s / ~45 frames by default) so
    gravity curvature past the apex is visible before deciding ground vs air.
  - Segments the buffered 2D pixel track at discontinuities (kicks, bounces,
    headers, large detection gaps) using a 2-frame symmetric velocity window.
  - Compares two lightweight physical models in 2D pixel space:
      1. Ground motion (``z = 0``): bounded constant-acceleration fit on the
         pitch plane (rolling balls and flat passes).
      2. 3D ballistic parabola (``basic_fitg`` with straight horizontal path):
             s(u) = u + c * u * (1 - u),   u = tau / T in [0, 1], c in [0, 0.7]
             x(u) = x0 + (x1 - x0) * s(u)
             y(u) = y0 + (y1 - y0) * s(u)
             z(tau) = z0 + vz * tau + 0.5 * g_eff * tau^2
         initialized by a closed-form ray-orthogonal linear solve and refined by
         bounded ``soft_l1`` pixel reprojection least squares.  Fitting
         effective gravity ``g_eff`` and scalar deceleration ``c`` handles real
         aerodynamic drag/lift and video speed/scale variance while keeping the
         BEV horizontal path strictly straight and avoiding heavy ODE solvers.
  - When an airborne arc is still mid-flight past the delay horizon, holds
    emitting that active segment briefly (up to ``max_segment_s``) until
    landing so the entire arc shares one full-flight fit.

World coordinate convention matches :mod:`core.projection_utils`:
metres, origin at pitch centre, x along length, y along width, **z down**
(ground plane ``z = 0``; height above the turf is ``h = -z >= 0``; gravity
acts in the ``+z`` direction).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from core.log import get_logger
from core.projection_utils import homography_pixel_to_ground, pixel_to_ground, pixel_to_ray

logger = get_logger(__name__)

GRAVITY_MPS2 = 9.81

MODE_GROUND = "ground"
MODE_AIRBORNE = "airborne"
MODE_MISSING = "missing"


@dataclass(frozen=True)
class Ball3DConfig:
    """Tunables for sliding-window segmentation and 3D parabola fitting."""

    # Sliding lookahead buffer (~1.8 s = 45 frames @ 25 fps; inside L=25..50)
    delay_s: float = 2.0
    max_segment_s: float = 3.5
    wait_for_landing: bool = True
    gravity_mps2: float = GRAVITY_MPS2
    min_gravity_mps2: float = 4.5
    max_gravity_mps2: float = 13.5
    max_decel_c: float = 0.7

    # Pitch
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    pitch_margin_m: float = 10.0          # generous margin for airborne out-of-play balls
    ground_bounds_margin_m: float = 2.0   # tighter margin to detect aerial z=0 overshoot

    # Discontinuity segmentation (in 2D pixel space — unaffected by z=0 drift)
    max_gap_frames: int = 10
    split_angle_deg: float = 35.0
    split_dv_px_s: float = 150.0
    split_dv_ratio: float = 0.6
    min_split_speed_px_s: float = 80.0
    min_air_obs: int = 5
    min_air_duration_s: float = 0.25

    # Ground-motion test (z = 0)
    max_ground_accel_mps2: float = 7.0
    max_ground_speed_mps: float = 34.0

    # Airborne 3D parabola validity bounds
    min_air_height_m: float = 0.6
    max_air_height_m: float = 25.0
    max_ball_speed_mps: float = 45.0
    ground_tol_m: float = 0.25            # max depth below ground to absorb noise
    endpoint_z_weight_px: float = 3.5     # soft z≈0 constraint weight (equivalent px / m)
    endpoint_xy_weight_px: float = 1.5    # optional soft player anchor weight (px / m)
    gravity_prior_weight: float = 1.2     # gentle pull toward 9.81 m/s^2
    decel_prior_weight: float = 2.0       # gentle pull toward 0 (constant horiz speed)

    # Model selection: require clear reprojection win (or ground violation)
    max_air_rmse_px: float = 10.0
    min_reproj_gain_px: float = 1.5
    min_ground_fail_px: float = 3.0
    max_nls_evals: int = 100


@dataclass(frozen=True)
class BallFrameObs:
    """Per-frame observation pushed into :class:`Ball3DReconstructor`."""

    frame_idx: int
    pixel_uv: Optional[tuple[float, float]] = None
    ground_xy: Optional[tuple[float, float]] = None
    K: Optional[np.ndarray] = None
    R: Optional[np.ndarray] = None
    t: Optional[np.ndarray] = None
    H: Optional[np.ndarray] = None
    calib_valid: bool = True
    player_xy: Optional[tuple[tuple[float, float], ...]] = None

    @property
    def has_camera(self) -> bool:
        return (
            self.calib_valid
            and self.K is not None
            and self.R is not None
            and self.t is not None
            and np.isfinite(self.K).all()
            and np.isfinite(self.R).all()
            and np.isfinite(self.t).all()
        )


@dataclass(frozen=True)
class ParabolaFit:
    """Result of fitting an endpoint-parameterized 3D ballistic parabola."""

    t_ref: float                 # segment start timestamp (seconds)
    duration_s: float            # segment span (seconds)
    params: np.ndarray           # [x0, y0, z0, x1, y1, z1, g_eff, decel_c]
    rmse_px: float
    max_err_px: float
    max_height_m: float
    horiz_speed_mps: float
    inliers: int
    used_endpoints: bool

    @property
    def gravity_mps2(self) -> float:
        return float(self.params[6])

    @property
    def decel_c(self) -> float:
        return float(self.params[7])

    def position_at(self, t_s: float, gravity: Optional[float] = None) -> np.ndarray:
        del gravity  # retained for signature compatibility; fitted g_eff lives in params[6]
        x0, y0, z0, x1, y1, z1, g_eff, decel_c = self.params
        dur = max(float(self.duration_s), 1e-6)
        tau = float(t_s) - self.t_ref
        u = tau / dur
        s = u + decel_c * u * (1.0 - u)
        vz = (z1 - z0) / dur - 0.5 * g_eff * dur
        return np.array([
            x0 + (x1 - x0) * s,
            y0 + (y1 - y0) * s,
            z0 + vz * tau + 0.5 * g_eff * tau * tau,
        ], dtype=np.float64)


@dataclass(frozen=True)
class GroundFit:
    """Result of fitting a bounded-acceleration ground-plane (z = 0) model."""

    t_ref: float
    params: np.ndarray           # [x0, y0, vx, vy, ax, ay]
    rmse_px: float
    max_err_px: float
    max_speed_mps: float
    accel_mps2: float
    out_of_bounds: bool


@dataclass(frozen=True)
class Ball3DPoint:
    """Reconstructed 3D ball state emitted for one video frame."""

    frame_idx: int
    x: Optional[float]
    y: Optional[float]
    z: Optional[float]           # z-down world metres; ground = 0, airborne < 0
    mode: str                    # "airborne" | "ground" | "missing"
    observed: bool
    pixel_uv: Optional[tuple[float, float]] = None
    ground_xy: Optional[tuple[float, float]] = None
    segment_id: Optional[int] = None
    reproj_error_px: Optional[float] = None

    @property
    def height_m(self) -> Optional[float]:
        if self.z is None:
            return None
        return max(0.0, float(-self.z))


# ------------------------------------------------------------ projection math

def _build_proj_matrices(observations: Sequence[BallFrameObs]) -> np.ndarray:
    """Stack P_i = K_i [R_i | -R_i t_i] as shape (N, 3, 4)."""
    mats = np.empty((len(observations), 3, 4), dtype=np.float64)
    for i, obs in enumerate(observations):
        R = np.asarray(obs.R, dtype=np.float64)
        t = np.asarray(obs.t, dtype=np.float64)
        K = np.asarray(obs.K, dtype=np.float64)
        mats[i] = K @ np.hstack([R, (-R @ t).reshape(3, 1)])
    return mats


def _project_batch(points_3d: np.ndarray, proj_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project point i through P_i. Returns (uv (N, 2), depths (N,))."""
    n = points_3d.shape[0]
    world_h = np.empty((n, 4), dtype=np.float64)
    world_h[:, :3] = points_3d
    world_h[:, 3] = 1.0
    img_h = np.einsum("nij,nj->ni", proj_mats, world_h)
    depths = img_h[:, 2]
    safe = np.where(np.abs(depths) > 1e-6, depths, np.sign(depths) * 1e-6 + (depths == 0) * 1e-6)
    uv = img_h[:, :2] / safe[:, None]
    return uv, depths


def _eval_endpoint_parabola_batch(
    params: np.ndarray,
    tau: np.ndarray,
    duration: float,
) -> np.ndarray:
    """Evaluate [x0, y0, z0, x1, y1, z1, g_eff, decel_c] at ``tau`` -> (N, 3)."""
    x0, y0, z0, x1, y1, z1, g_eff, decel_c = params
    dur = max(float(duration), 1e-6)
    u = tau / dur
    s = u + decel_c * u * (1.0 - u)
    vz = (z1 - z0) / dur - 0.5 * g_eff * dur

    pts = np.empty((tau.shape[0], 3), dtype=np.float64)
    pts[:, 0] = x0 + (x1 - x0) * s
    pts[:, 1] = y0 + (y1 - y0) * s
    pts[:, 2] = z0 + vz * tau + 0.5 * g_eff * tau * tau
    return pts


def _obs_ground_xy(obs: BallFrameObs) -> Optional[tuple[float, float]]:
    """Best available z = 0 ground projection for an observation."""
    if obs.ground_xy is not None:
        gx, gy = obs.ground_xy
        if np.isfinite(gx) and np.isfinite(gy):
            return float(gx), float(gy)
    if obs.pixel_uv is None:
        return None
    u, v = obs.pixel_uv
    pt = None
    if obs.H is not None and np.isfinite(obs.H).all():
        pt = homography_pixel_to_ground(u, v, obs.H)
    elif obs.has_camera:
        pt = pixel_to_ground(u, v, obs.K, obs.R, obs.t)
    if pt is None or not np.isfinite(pt).all():
        return None
    return float(pt[0]), float(pt[1])


# --------------------------------------------------------------- segmenting

def find_split_indices(
    valid_obs: Sequence[BallFrameObs],
    fps: float,
    config: Ball3DConfig,
) -> list[int]:
    """Find indices within ``valid_obs`` where a new free-flight segment starts.

    Operates purely on 2D pixel motion (unaffected by z = 0 aerial drift), so
    kicks, bounces, headers, deflections, and large detection gaps all produce
    clean segment boundaries.
    """
    n = len(valid_obs)
    if n <= 1:
        return [0] if n == 1 else []

    splits = [0]
    dt_base = 1.0 / max(fps, 1.0)
    cos_thresh = math.cos(math.radians(config.split_angle_deg))

    # Compare velocity over a short symmetric window (up to 2 frames on each
    # side) so 1-2 px detector jitter never triggers false mid-flight splits,
    # while real kicks and bounces stay sharp.
    for i in range(1, n):
        gap = valid_obs[i].frame_idx - valid_obs[i - 1].frame_idx
        if gap <= 0 or gap > config.max_gap_frames:
            splits.append(i)
            continue
        if i >= n - 1:
            continue

        gap_next = valid_obs[i + 1].frame_idx - valid_obs[i].frame_idx
        if gap_next <= 0 or gap_next > config.max_gap_frames:
            continue

        prev_idx = i - 1
        if i >= 2 and (valid_obs[i - 1].frame_idx - valid_obs[i - 2].frame_idx) <= config.max_gap_frames:
            prev_idx = i - 2
        next_idx = i + 1
        if i + 2 < n and (valid_obs[i + 2].frame_idx - valid_obs[i + 1].frame_idx) <= config.max_gap_frames:
            next_idx = i + 2

        dt_prev = (valid_obs[i].frame_idx - valid_obs[prev_idx].frame_idx) * dt_base
        dt_next = (valid_obs[next_idx].frame_idx - valid_obs[i].frame_idx) * dt_base
        if dt_prev <= 0.0 or dt_next <= 0.0:
            continue

        p_prev = np.asarray(valid_obs[prev_idx].pixel_uv, dtype=np.float64)
        p_curr = np.asarray(valid_obs[i].pixel_uv, dtype=np.float64)
        p_next = np.asarray(valid_obs[next_idx].pixel_uv, dtype=np.float64)
        v_prev = (p_curr - p_prev) / dt_prev
        v_next = (p_next - p_curr) / dt_next

        s_prev = float(np.linalg.norm(v_prev))
        s_next = float(np.linalg.norm(v_next))
        max_speed = max(s_prev, s_next)
        if max_speed < config.min_split_speed_px_s:
            continue

        dv = float(np.linalg.norm(v_next - v_prev))
        if dv >= max(config.split_dv_px_s, config.split_dv_ratio * max_speed):
            splits.append(i)
            continue

        if s_prev >= config.min_split_speed_px_s and s_next >= config.min_split_speed_px_s:
            cos_angle = float(np.dot(v_prev, v_next) / (s_prev * s_next))
            if cos_angle < cos_thresh:
                splits.append(i)

    return splits


# ------------------------------------------------------------ model fitting

def _linear_parabola_init(
    observations: Sequence[BallFrameObs],
    tau: np.ndarray,
    gravity: float,
    anchor_start_z: bool = False,
    anchor_end_z: bool = False,
    endpoint_z_weight: float = 0.0,
) -> Optional[np.ndarray]:
    """Closed-form ray-orthogonal least-squares initializer -> [x0, y0, z0, vx, vy, vz]."""
    rows = []
    rhs = []
    eye3 = np.eye(3, dtype=np.float64)

    for i, obs in enumerate(observations):
        u, v = obs.pixel_uv
        origin, direction = pixel_to_ray(u, v, obs.K, obs.R, obs.t)
        proj = eye3 - np.outer(direction, direction)
        g_vec = np.array([0.0, 0.0, 0.5 * gravity * tau[i] * tau[i]], dtype=np.float64)
        block = np.hstack([proj, proj * tau[i]])
        rows.append(block)
        rhs.append(proj @ (origin - g_vec))

    if endpoint_z_weight > 0.0:
        w = float(endpoint_z_weight)
        if anchor_start_z:
            rows.append(np.array([[0.0, 0.0, w, 0.0, 0.0, 0.0]], dtype=np.float64))
            rhs.append(np.array([0.0], dtype=np.float64))
        if anchor_end_z:
            t_end = float(tau[-1])
            rows.append(np.array([[0.0, 0.0, w, 0.0, 0.0, w * t_end]], dtype=np.float64))
            rhs.append(np.array([-w * 0.5 * gravity * t_end * t_end], dtype=np.float64))

    A = np.vstack(rows)
    b = np.concatenate(rhs)
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 6 or not np.isfinite(sol).all():
        return None
    return sol.astype(np.float64)


def _to_endpoint_init(
    pv_init: np.ndarray,
    duration: float,
    gravity: float,
) -> np.ndarray:
    """Convert [x0, y0, z0, vx, vy, vz] -> [x0, y0, z0, x1, y1, z1, g_eff, decel_c]."""
    x0, y0, z0, vx, vy, vz = pv_init
    x1 = x0 + vx * duration
    y1 = y0 + vy * duration
    z1 = z0 + vz * duration + 0.5 * gravity * duration * duration
    return np.array([x0, y0, z0, x1, y1, z1, gravity, 0.0], dtype=np.float64)


def fit_parabola_3d(
    observations: Sequence[BallFrameObs],
    fps: float,
    config: Optional[Ball3DConfig] = None,
    anchor_start_z: bool = True,
    anchor_end_z: bool = True,
    start_xy_anchor: Optional[tuple[float, float]] = None,
    end_xy_anchor: Optional[tuple[float, float]] = None,
) -> Optional[ParabolaFit]:
    """Fit a straight-chord 3D parabola (``basic_fitg`` + scalar horizontal decel).

    Parameterizes the trajectory by endpoints ``(x0, y0, z0)`` and
    ``(x1, y1, z1)`` plus effective gravity ``g_eff`` and horizontal
    deceleration factor ``c``.  Because ``z0`` and ``z1`` are both directly
    bounded by ``ground_tol_m``, the convex-upward vertical arc can never dip
    underground between endpoints.
    """
    cfg = config or Ball3DConfig()
    cam_obs = [o for o in observations if o.pixel_uv is not None and o.has_camera]
    if len(cam_obs) < cfg.min_air_obs:
        return None

    t_abs = np.array([o.frame_idx / max(fps, 1.0) for o in cam_obs], dtype=np.float64)
    t_ref = float(t_abs[0])
    tau = t_abs - t_ref
    duration = float(tau[-1])
    if duration < cfg.min_air_duration_s:
        return None

    uv_obs = np.array([o.pixel_uv for o in cam_obs], dtype=np.float64)
    proj_mats = _build_proj_matrices(cam_obs)
    gravity = cfg.gravity_mps2
    w_z = cfg.endpoint_z_weight_px
    w_xy = cfg.endpoint_xy_weight_px

    # Build initializers: free-ray, endpoint-anchored, plus direct ground-chord seed.
    candidates: list[tuple[np.ndarray, bool]] = []
    free_pv = _linear_parabola_init(cam_obs, tau, gravity)
    if free_pv is not None:
        candidates.append((_to_endpoint_init(free_pv, duration, gravity), False))
    if anchor_start_z or anchor_end_z:
        anc_pv = _linear_parabola_init(
            cam_obs, tau, gravity,
            anchor_start_z=anchor_start_z,
            anchor_end_z=anchor_end_z,
            endpoint_z_weight=2.0,
        )
        if anc_pv is not None:
            candidates.append((_to_endpoint_init(anc_pv, duration, gravity), True))

    g_start = _obs_ground_xy(cam_obs[0])
    g_end = _obs_ground_xy(cam_obs[-1])
    if g_start is not None and g_end is not None:
        half_l_clip = cfg.pitch_length / 2.0 + cfg.pitch_margin_m
        half_w_clip = cfg.pitch_width / 2.0 + cfg.pitch_margin_m
        candidates.append((np.array([
            np.clip(g_start[0], -half_l_clip, half_l_clip),
            np.clip(g_start[1], -half_w_clip, half_w_clip),
            0.0,
            np.clip(g_end[0], -half_l_clip, half_l_clip),
            np.clip(g_end[1], -half_w_clip, half_w_clip),
            0.0 if anchor_end_z else -1.5,
            gravity,
            0.15,
        ], dtype=np.float64), True))

    if not candidates:
        return None

    half_l = cfg.pitch_length / 2.0 + cfg.pitch_margin_m
    half_w = cfg.pitch_width / 2.0 + cfg.pitch_margin_m
    # z is down: bounding z0 and z1 in [-max_air_height_m, ground_tol_m]
    # guarantees z(t) <= ground_tol_m across the entire segment.
    lb = np.array([
        -half_l, -half_w, -cfg.max_air_height_m,
        -half_l, -half_w, -cfg.max_air_height_m,
        cfg.min_gravity_mps2, 0.0,
    ], dtype=np.float64)
    ub = np.array([
        half_l, half_w, cfg.ground_tol_m,
        half_l, half_w, cfg.ground_tol_m,
        cfg.max_gravity_mps2, cfg.max_decel_c,
    ], dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        pts = _eval_endpoint_parabola_batch(params, tau, duration)
        uv_pred, depths = _project_batch(pts, proj_mats)
        err = (uv_pred - uv_obs).reshape(-1)
        behind = depths <= 0.2
        if np.any(behind):
            err[np.repeat(behind, 2)] = 500.0

        scale = 1.0 if anchor_end_z else 3.0
        priors = [
            cfg.gravity_prior_weight * scale * (params[6] - gravity),
            cfg.decel_prior_weight * scale * params[7],
        ]
        if anchor_start_z and w_z > 0.0:
            priors.append(w_z * params[2])
        if anchor_end_z and w_z > 0.0:
            priors.append(w_z * params[5])
        if start_xy_anchor is not None and w_xy > 0.0:
            priors.append(w_xy * (params[0] - start_xy_anchor[0]))
            priors.append(w_xy * (params[1] - start_xy_anchor[1]))
        if end_xy_anchor is not None and w_xy > 0.0:
            priors.append(w_xy * (params[3] - end_xy_anchor[0]))
            priors.append(w_xy * (params[4] - end_xy_anchor[1]))
        return np.concatenate([err, np.asarray(priors, dtype=np.float64)])

    best_fit: Optional[ParabolaFit] = None
    for init_params, used_anc in candidates:
        x0 = np.clip(init_params, lb + 1e-3, ub - 1e-3)
        try:
            res = least_squares(
                residuals,
                x0,
                bounds=(lb, ub),
                loss="soft_l1",
                f_scale=3.0,
                max_nfev=cfg.max_nls_evals,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(res.x).all():
            continue

        pts = _eval_endpoint_parabola_batch(res.x, tau, duration)
        uv_pred, depths = _project_batch(pts, proj_mats)
        if np.any(depths <= 0.2) or not np.isfinite(uv_pred).all():
            continue

        errs = np.linalg.norm(uv_pred - uv_obs, axis=1)
        rmse_px = float(np.sqrt(np.mean(errs * errs)))
        max_err_px = float(np.max(errs))
        max_height_m = float(-np.min(pts[:, 2]))

        chord_dist = float(math.hypot(res.x[3] - res.x[0], res.x[4] - res.x[1]))
        horiz_speed = chord_dist / duration
        peak_horiz_speed = horiz_speed * (1.0 + float(res.x[7]))

        if np.max(pts[:, 2]) > cfg.ground_tol_m:
            continue
        if max_height_m > cfg.max_air_height_m:
            continue
        if peak_horiz_speed > cfg.max_ball_speed_mps:
            continue
        if np.any(np.abs(pts[:, 0]) > half_l) or np.any(np.abs(pts[:, 1]) > half_w):
            continue

        candidate = ParabolaFit(
            t_ref=t_ref,
            duration_s=duration,
            params=res.x.copy(),
            rmse_px=rmse_px,
            max_err_px=max_err_px,
            max_height_m=max_height_m,
            horiz_speed_mps=horiz_speed,
            inliers=len(cam_obs),
            used_endpoints=bool(used_anc or anchor_start_z or anchor_end_z),
        )
        if best_fit is None or candidate.rmse_px < best_fit.rmse_px:
            best_fit = candidate

    return best_fit


def fit_ground_motion(
    observations: Sequence[BallFrameObs],
    fps: float,
    config: Optional[Ball3DConfig] = None,
) -> Optional[GroundFit]:
    """Fit a physically bounded ground-plane (``z = 0``) trajectory.

    Uses ``[x0 + vx*t + 0.5*ax*t^2, y0 + vy*t + 0.5*ay*t^2, 0]`` with
    ``||a|| <= max_ground_accel_mps2`` and evaluates its 2D pixel reprojection
    error on the same camera frames used by :func:`fit_parabola_3d`.
    """
    cfg = config or Ball3DConfig()
    cam_obs = [o for o in observations if o.pixel_uv is not None and o.has_camera]
    if len(cam_obs) < 3:
        return None

    ground_pts = []
    valid_obs = []
    for obs in cam_obs:
        g = _obs_ground_xy(obs)
        if g is not None:
            ground_pts.append(g)
            valid_obs.append(obs)
    if len(valid_obs) < 3:
        return None

    g_arr = np.asarray(ground_pts, dtype=np.float64)
    t_abs = np.array([o.frame_idx / max(fps, 1.0) for o in valid_obs], dtype=np.float64)
    t_ref = float(t_abs[0])
    tau = t_abs - t_ref

    half_l = cfg.pitch_length / 2.0 + cfg.ground_bounds_margin_m
    half_w = cfg.pitch_width / 2.0 + cfg.ground_bounds_margin_m
    out_of_bounds = bool(
        np.any(np.abs(g_arr[:, 0]) > half_l) or np.any(np.abs(g_arr[:, 1]) > half_w)
    )

    design = np.column_stack([np.ones_like(tau), tau, 0.5 * tau * tau])
    try:
        cx, _, _, _ = np.linalg.lstsq(design, g_arr[:, 0], rcond=None)
        cy, _, _, _ = np.linalg.lstsq(design, g_arr[:, 1], rcond=None)
    except np.linalg.LinAlgError:
        return None

    a_max = cfg.max_ground_accel_mps2
    v_max = cfg.max_ground_speed_mps
    init = np.array([
        np.clip(cx[0], -half_l, half_l),
        np.clip(cy[0], -half_w, half_w),
        np.clip(cx[1], -v_max, v_max),
        np.clip(cy[1], -v_max, v_max),
        np.clip(cx[2], -a_max, a_max),
        np.clip(cy[2], -a_max, a_max),
    ], dtype=np.float64)

    lb = np.array([-half_l, -half_w, -v_max, -v_max, -a_max, -a_max], dtype=np.float64)
    ub = np.array([half_l, half_w, v_max, v_max, a_max, a_max], dtype=np.float64)
    uv_obs = np.array([o.pixel_uv for o in valid_obs], dtype=np.float64)
    proj_mats = _build_proj_matrices(valid_obs)

    def residuals(params: np.ndarray) -> np.ndarray:
        x0, y0, vx, vy, ax, ay = params
        pts = np.zeros((tau.shape[0], 3), dtype=np.float64)
        pts[:, 0] = x0 + vx * tau + 0.5 * ax * tau * tau
        pts[:, 1] = y0 + vy * tau + 0.5 * ay * tau * tau
        uv_pred, depths = _project_batch(pts, proj_mats)
        err = (uv_pred - uv_obs).reshape(-1)
        behind = depths <= 0.2
        if np.any(behind):
            err[np.repeat(behind, 2)] = 500.0
        accel_mag = math.hypot(ax, ay)
        accel_penalty = np.array([20.0 * max(0.0, accel_mag - a_max)], dtype=np.float64)
        return np.concatenate([err, accel_penalty])

    try:
        res = least_squares(
            residuals,
            np.clip(init, lb + 1e-3, ub - 1e-3),
            bounds=(lb, ub),
            loss="soft_l1",
            f_scale=3.0,
            max_nfev=cfg.max_nls_evals,
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(res.x).all():
        return None

    x0, y0, vx, vy, ax, ay = res.x
    pts = np.zeros((tau.shape[0], 3), dtype=np.float64)
    pts[:, 0] = x0 + vx * tau + 0.5 * ax * tau * tau
    pts[:, 1] = y0 + vy * tau + 0.5 * ay * tau * tau
    uv_pred, depths = _project_batch(pts, proj_mats)
    if np.any(depths <= 0.2) or not np.isfinite(uv_pred).all():
        return None

    errs = np.linalg.norm(uv_pred - uv_obs, axis=1)
    vx_t = vx + ax * tau
    vy_t = vy + ay * tau
    max_speed = float(np.max(np.hypot(vx_t, vy_t)))
    accel_mag = float(math.hypot(ax, ay))

    return GroundFit(
        t_ref=t_ref,
        params=res.x.copy(),
        rmse_px=float(np.sqrt(np.mean(errs * errs))),
        max_err_px=float(np.max(errs)),
        max_speed_mps=max_speed,
        accel_mps2=accel_mag,
        out_of_bounds=out_of_bounds,
    )


def _should_use_airborne(
    air_fit: Optional[ParabolaFit],
    ground_fit: Optional[GroundFit],
    config: Ball3DConfig,
) -> bool:
    """Decide whether a segment is airborne 3D flight or ground motion."""
    if air_fit is None:
        return False
    if air_fit.max_height_m < config.min_air_height_m:
        return False
    if air_fit.rmse_px > config.max_air_rmse_px:
        return False
    if ground_fit is None:
        return True

    if ground_fit.out_of_bounds and air_fit.rmse_px <= max(ground_fit.rmse_px, 4.0):
        return True

    gain = ground_fit.rmse_px - air_fit.rmse_px
    if gain < config.min_reproj_gain_px:
        return False
    if ground_fit.rmse_px >= config.min_ground_fail_px:
        return True
    return air_fit.rmse_px < ground_fit.rmse_px * 0.65


# ------------------------------------------------- sliding-window orchestrator

class Ball3DReconstructor:
    """Buffers observations over a short lookahead window and emits 3D ball points.

    Typical usage in a frame loop::

        recon = Ball3DReconstructor(fps=fps, config=Ball3DConfig(...))
        for frame_idx in ...:
            obs = BallFrameObs(frame_idx=frame_idx, pixel_uv=uv, K=K, R=R, t=t, H=H)
            for pt in recon.push_frame(obs):
                ...  # emitted with ~delay_s latency
        for pt in recon.flush():
            ...      # drain tail frames at end of video
    """

    def __init__(self, fps: float, config: Optional[Ball3DConfig] = None):
        self.fps = float(fps) if fps else 25.0
        self.config = config or Ball3DConfig()
        self.delay_frames = max(0, int(round(self.fps * self.config.delay_s)))
        self.max_segment_frames = max(self.delay_frames + 1, int(round(self.fps * self.config.max_segment_s)))

        self._buffer: deque[BallFrameObs] = deque()
        self._segment_cache: dict[int, tuple[int, int, bool, Optional[ParabolaFit], Optional[GroundFit], bool]] = {}
        self._next_segment_id = 1
        self._last_emitted_frame = -1

        self.emitted_count = 0
        self.airborne_frame_count = 0
        self.ground_frame_count = 0
        self.airborne_segments_seen: set[int] = set()

        logger.debug(
            "Ball3DReconstructor: fps=%.2f delay=%d frames (%.2fs) max_seg=%d g=[%.1f..%.1f]",
            self.fps, self.delay_frames, self.config.delay_s,
            self.max_segment_frames, self.config.min_gravity_mps2, self.config.max_gravity_mps2,
        )

    def push_frame(self, obs: BallFrameObs) -> list[Ball3DPoint]:
        """Push one frame's observation and return any newly ready 3D points."""
        self._buffer.append(obs)
        cutoff = obs.frame_idx - (self.delay_frames + self.max_segment_frames)
        while self._buffer and self._buffer[0].frame_idx < cutoff:
            self._buffer.popleft()

        emit_up_to = obs.frame_idx - self.delay_frames
        return self._emit_ready(emit_up_to, flushing=False)

    def flush(self) -> list[Ball3DPoint]:
        """Drain all remaining buffered frames at the end of a video/clip."""
        if not self._buffer:
            return []
        return self._emit_ready(self._buffer[-1].frame_idx, flushing=True)

    def _emit_ready(self, emit_up_to: int, flushing: bool) -> list[Ball3DPoint]:
        ready = [o for o in self._buffer if self._last_emitted_frame < o.frame_idx <= emit_up_to]
        if not ready:
            return []

        valid_obs = [o for o in self._buffer if o.pixel_uv is not None]
        splits = find_split_indices(valid_obs, self.fps, self.config)

        segments = []
        for idx, start_pos in enumerate(splits):
            end_pos = splits[idx + 1] if idx + 1 < len(splits) else len(valid_obs)
            seg_obs = valid_obs[start_pos:end_pos]
            if not seg_obs:
                continue
            closed_end = idx + 1 < len(splits)
            segments.append((seg_obs[0].frame_idx, seg_obs[-1].frame_idx, seg_obs, closed_end))

        latest_frame = self._buffer[-1].frame_idx
        out: list[Ball3DPoint] = []
        for obs in ready:
            if not flushing and self.config.wait_for_landing and self.delay_frames > 0:
                matched = self._match_segment(obs.frame_idx, segments)
                if matched is not None:
                    seg_start, seg_end, seg_obs, closed_end = matched
                    _, _, _, is_air = self._get_or_fit_segment(
                        seg_start, seg_end, seg_obs, closed_end, force=flushing,
                    )
                    # Hold an active mid-air segment briefly until landing (or
                    # max_segment_frames) so the entire arc shares one closed fit.
                    if is_air and not closed_end and (latest_frame - seg_start) < self.max_segment_frames:
                        break

            pt = self._reconstruct_frame(obs, segments, force_fit=flushing)
            out.append(pt)
            self._last_emitted_frame = obs.frame_idx
            self.emitted_count += 1
            if pt.mode == MODE_AIRBORNE:
                self.airborne_frame_count += 1
                if pt.segment_id is not None:
                    self.airborne_segments_seen.add(pt.segment_id)
            elif pt.mode == MODE_GROUND:
                self.ground_frame_count += 1

        if self._buffer:
            oldest = self._buffer[0].frame_idx
            stale = [k for k in self._segment_cache if k < oldest - 5]
            for k in stale:
                self._segment_cache.pop(k, None)
        return out

    @staticmethod
    def _match_segment(
        frame_idx: int,
        segments: Sequence[tuple[int, int, Sequence[BallFrameObs], bool]],
    ) -> Optional[tuple[int, int, Sequence[BallFrameObs], bool]]:
        for seg in segments:
            if seg[0] <= frame_idx <= seg[1]:
                return seg
        return None

    def _get_or_fit_segment(
        self,
        seg_start: int,
        seg_end: int,
        seg_obs: Sequence[BallFrameObs],
        closed_end: bool,
        force: bool = False,
    ) -> tuple[int, Optional[ParabolaFit], Optional[GroundFit], bool]:
        cached = self._segment_cache.get(seg_start)
        seg_len = len(seg_obs)
        if cached is not None:
            seg_id, cached_len, cached_closed, air_fit, ground_fit, is_air = cached
            if cached_len == seg_len and cached_closed == closed_end:
                return seg_id, air_fit, ground_fit, is_air
            if not force and not closed_end and not cached_closed and (seg_len - cached_len) < 5:
                return seg_id, air_fit, ground_fit, is_air
        else:
            seg_id = self._next_segment_id
            self._next_segment_id += 1

        air_fit = fit_parabola_3d(
            seg_obs,
            self.fps,
            self.config,
            anchor_start_z=True,
            anchor_end_z=closed_end,
        )
        ground_fit = fit_ground_motion(seg_obs, self.fps, self.config)
        is_air = _should_use_airborne(air_fit, ground_fit, self.config)
        if is_air and air_fit is not None:
            logger.debug(
                "segment %d [%d..%d] (%d obs, closed=%s): AIRBORNE apex=%.2fm "
                "v_xy=%.1fm/s g_eff=%.2f c=%.2f reproj=%.2fpx (ground=%.2fpx, oob=%s)",
                seg_id, seg_start, seg_end, len(seg_obs), closed_end,
                air_fit.max_height_m, air_fit.horiz_speed_mps,
                air_fit.gravity_mps2, air_fit.decel_c, air_fit.rmse_px,
                ground_fit.rmse_px if ground_fit else float("nan"),
                ground_fit.out_of_bounds if ground_fit else "n/a",
            )
        self._segment_cache[seg_start] = (seg_id, seg_len, closed_end, air_fit, ground_fit, is_air)
        return seg_id, air_fit, ground_fit, is_air

    def _reconstruct_frame(
        self,
        obs: BallFrameObs,
        segments: Sequence[tuple[int, int, Sequence[BallFrameObs], bool]],
        force_fit: bool = False,
    ) -> Ball3DPoint:
        ground_xy = _obs_ground_xy(obs)
        matched = self._match_segment(obs.frame_idx, segments)

        if matched is not None:
            seg_start, seg_end, seg_obs, closed_end = matched
            seg_id, air_fit, ground_fit, is_air = self._get_or_fit_segment(
                seg_start, seg_end, seg_obs, closed_end, force=force_fit,
            )
            if is_air and air_fit is not None:
                t_s = obs.frame_idx / max(self.fps, 1.0)
                pt3 = air_fit.position_at(t_s)
                return Ball3DPoint(
                    frame_idx=obs.frame_idx,
                    x=float(pt3[0]),
                    y=float(pt3[1]),
                    z=float(pt3[2]),
                    mode=MODE_AIRBORNE,
                    observed=obs.pixel_uv is not None,
                    pixel_uv=obs.pixel_uv,
                    ground_xy=ground_xy,
                    segment_id=seg_id,
                    reproj_error_px=air_fit.rmse_px,
                )
            if ground_xy is not None:
                return Ball3DPoint(
                    frame_idx=obs.frame_idx,
                    x=ground_xy[0],
                    y=ground_xy[1],
                    z=0.0,
                    mode=MODE_GROUND,
                    observed=obs.pixel_uv is not None,
                    pixel_uv=obs.pixel_uv,
                    ground_xy=ground_xy,
                    segment_id=seg_id,
                    reproj_error_px=None if ground_fit is None else ground_fit.rmse_px,
                )

        if ground_xy is not None:
            return Ball3DPoint(
                frame_idx=obs.frame_idx,
                x=ground_xy[0],
                y=ground_xy[1],
                z=0.0,
                mode=MODE_GROUND,
                observed=obs.pixel_uv is not None,
                pixel_uv=obs.pixel_uv,
                ground_xy=ground_xy,
                segment_id=None,
            )

        return Ball3DPoint(
            frame_idx=obs.frame_idx,
            x=None,
            y=None,
            z=None,
            mode=MODE_MISSING,
            observed=False,
            pixel_uv=obs.pixel_uv,
            ground_xy=None,
            segment_id=None,
        )
