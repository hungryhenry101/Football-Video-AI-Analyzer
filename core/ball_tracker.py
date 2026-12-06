from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from scipy.stats import chi2
from core.log import TRACE, get_logger
from core.projection_utils import homography_pixel_to_ground, pixel_to_ground, pixel_to_3d

logger = get_logger(__name__)

PITCH_HALF_LENGTH = 105.0 / 2
PITCH_HALF_WIDTH = 68.0 / 2

TENTATIVE = "TENTATIVE"
TRACKING = "TRACKING"
OCCLUDED = "OCCLUDED"
LOST = "LOST"

FALLBACK_STATIC_MARKS = ((0.0, 0.0), (41.5, 0.0), (-41.5, 0.0))


@dataclass(frozen=True)
class BallCandidate:
    # pixel
    u: float
    v: float
    # BEV world metres; None if unprojectable
    x: float | None
    y: float | None
    width_px: float
    height_px: float
    conf: float
    z_est: float | None = None # pixel_to_3d z; diagnostics only


@dataclass(frozen=True)
class BallTrackerConfig:
    """Every tunable in one place; Q/R stay at their base values this round."""

    chi2_thres: float = 0.95
    n_occ_s: float = 0.5           # -> N_occ = max(1, round(fps * n_occ_s))
    n_drop_s: float = 4.0          # -> N_drop = max(N_occ, round(fps * n_drop_s))
    gate_max_m: float = 8.0        # Euclidean cap on the tier-1 gate, on top of chi2
    gate_margin_m: float = 1.0     # slack on the physical (tier-2) radius
    reacquire_after: int = 2       # frames since the last update before reacquiring
    reacquire_confirm: int = 2     # candidates needed to confirm a reacquisition
    reacquire_confirm_window: int = 3  # frames allowed between those candidates
    reacquire_radius_m: float = 3.0
    static_radius_m: float = 0.75
    pitch_margin_m: float = 1.0
    # Outer pitch size, used by the bounds gate.  A manual anchor may describe a
    # youth pitch; the default stays the adult 105x68.
    pitch_length: float = PITCH_HALF_LENGTH * 2.0
    pitch_width: float = PITCH_HALF_WIDTH * 2.0
    foot_band_frac: float = 0.25
    ball_max_speed_mps: float = 45.0
    process_noise_xy: float = 0.05
    process_noise_v: float = 6.0

    # Pixel-space continuity fallback for high aerial balls whose z=0 ground
    # intersection bends past gate_max_m, leaves the pitch, or goes above horizon.
    enable_pixel_continuity: bool = True
    pixel_gate_base_px: float = 55.0
    pixel_gate_per_miss_px: float = 30.0
    pixel_gate_max_px: float = 180.0
    pixel_conf_min: float = 0.18


class BallDetector:
    def __init__(self, model_path, device):
        self.model = YOLO(model_path)
        self.device = device

    def detect(self, frame):
        detections = self.model(
            frame,
            conf=0.15,
            iou=0.45,
            imgsz=1280,
            classes=[0],
            device=self.device,
            verbose=False
        )
        if detections and detections[0].boxes is not None:
            logger.trace("detect: %d ball box(es)", len(detections[0].boxes))
        else:
            logger.trace("detect: no ball boxes")
        return detections

    def get_candidates(self, detections, K=None, R=None, t=None, H=None):
        """Turn YOLO output into candidates with BEV ground positions.
        the tracker uses z=0 projection.

        Pass either ``H`` (world->image ground homography, the pitchcal LK
        path) or ``K, R, t`` (the camera form).  ``z_est`` is diagnostic and
        needs the camera; it stays ``None`` on the homography path.
        """
        if H is None and (K is None or R is None or t is None):
            raise ValueError("get_candidates needs either H or K, R, t")
        if not detections:
            return []
        result = detections[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else [1.0] * len(boxes)

        candidates = []
        for box, conf in zip(boxes, confs):
            x1, y1, x2, y2 = (float(v) for v in box)
            width = x2 - x1
            height = y2 - y1
            if width <= 0 or height <= 0:
                continue
            u, v = (x1 + x2) / 2, (y1 + y2) / 2

            ground = (homography_pixel_to_ground(u, v, H) if H is not None
                      else pixel_to_ground(u, v, K, R, t))
            if ground is None or not np.isfinite(ground).all():
                gx = gy = None
            else:
                gx, gy = float(ground[0]), float(ground[1])
                if not (np.isfinite(gx) and np.isfinite(gy)):
                    gx = gy = None

            z_est = None
            if K is not None and R is not None and t is not None:
                try:
                    point3d = pixel_to_3d(u, v, width, K, R, t)
                except (np.linalg.LinAlgError, ValueError):
                    point3d = None
                if point3d is not None and np.isfinite(point3d).all():
                    z_est = float(point3d[2])

            candidates.append(BallCandidate(
                u=u, v=v, x=gx, y=gy,
                width_px=width, height_px=height,
                conf=float(conf), z_est=z_est,
            ))
        logger.trace("candidates: %d raw box(es) -> %d candidate(s)",
                     len(boxes), len(candidates))
        return candidates


FRAME_FIELDS = [
    "frame_idx", "calib_score", "calib_reinit", "calib_frames_lost", "calib_valid",
    "state", "miss_count", "reject_count", "reacq_count",
    "n_raw", "n_plausible", "n_candidates", "accepted",
    "best_d2", "best_dist_m", "gate_chi2", "gate_m",
    "stat_gate_m", "phys_gate_m",
    "pred_x", "pred_y", "meas_x", "meas_y", "innov_x", "innov_y",
]

CANDIDATE_FIELDS = [
    "frame_idx", "cand_idx", "u", "v", "x", "y", "width_px", "height_px",
    "conf", "z_est", "d2", "dist_m", "plausible", "tier", "accepted", "reject_reason",
]


def _format_record(fields, record):
    """``field=value`` pairs, skipping missing values; floats are compact."""
    parts = []
    for field in fields:
        value = record.get(field)
        if value is None:
            continue
        parts.append(f"{field}={value:.4g}" if isinstance(value, float) else f"{field}={value}")
    return " ".join(parts)


def _fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_point(x, y):
    return "-" if x is None or y is None else f"({x:.2f}, {y:.2f})"

class BallTracker:
    """TENTATIVE -> TRACKING <-> OCCLUDED -> LOST state machine.

    Counters are the only state; the state itself is derived at the end of
    each frame.  The Kalman filter predicts exactly once per frame.
    """

    def __init__(
        self,
        fps,
        config: BallTrackerConfig | None = None,
        static_marks=None,
        chi2_thres=None,
    ):
        if chi2_thres is not None and config is None:
            config = BallTrackerConfig(chi2_thres=chi2_thres)
        self.config = config or BallTrackerConfig()
        self.fps = float(fps) if fps else 25.0
        self.dt = 1.0 / self.fps
        self.n_occ = max(1, round(self.fps * self.config.n_occ_s))
        self.n_drop = max(self.n_occ, round(self.fps * self.config.n_drop_s))
        self.gate_threshold = chi2.ppf(self.config.chi2_thres, df=2)

        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        dt = self.dt
        self.kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)
        self.kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)
        self.kf.Q = np.diag([
            self.config.process_noise_xy, self.config.process_noise_xy,
            self.config.process_noise_v, self.config.process_noise_v,
        ]).astype(np.float64)
        self.kf.R = np.eye(2) * 0.25

        # Image-plane Kalman filter [u, v, vu, vv] for aerial continuity when
        # the z=0 ground projection diverges or leaves the pitch/horizon.
        self.pixel_kf = KalmanFilter(dim_x=4, dim_z=2)
        self.pixel_kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)
        self.pixel_kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)
        self.pixel_kf.Q = np.diag([4.0, 4.0, 2500.0, 2500.0]).astype(np.float64)
        self.pixel_kf.R = np.eye(2) * 9.0
        self._has_pixel_track = False
        self._pixel_pred = None

        self.state = TENTATIVE
        self.miss_count = 0        # frames since the last kf.update()
        self.reject_count = 0      # consecutive plausible-but-not-gated frames
        self.reacq_count = 0       # candidates seen since the confirm anchor
        self._dropped = False      # track discarded after N_drop
        self._frame_counter = 0    # process_frame() calls, for time windows

        self._last_accepted = None     # (x, y) of the last accepted measurement
        self.last_accepted_pixel = None
        self.last_accepted_pixel_frame = None
        self.last_accepted_conf = 0.0
        self._confirm_anchor = None    # (x, y) of the first candidate in a run
        self._confirm_entry = None     # the anchor candidate itself
        self._confirm_frame = None     # frame counter when the anchor was set

        marks = list(static_marks) if static_marks else list(FALLBACK_STATIC_MARKS)
        self.static_marks = [(float(x), float(y)) for x, y in marks]

        #: Structured copy of the most recent frame, using ``FRAME_FIELDS``.
        #: Handy in a notebook or when writing a debug CSV; not otherwise used.
        self.last_frame_record: dict = {}
        logger.debug(
            "BallTracker: fps=%.2f dt=%.4f n_occ=%d n_drop=%d gate_chi2=%.3f "
            "gate_max=%.1fm max_speed=%.1fm/s reacquire_after=%d confirm=%d window=%d",
            self.fps, self.dt, self.n_occ, self.n_drop, self.gate_threshold,
            self.config.gate_max_m, self.config.ball_max_speed_mps,
            self.config.reacquire_after, self.config.reacquire_confirm,
            self.config.reacquire_confirm_window,
        )

    # ---------------------------------------------------------------- public

    def process_frame(
        self,
        candidates,
        player_boxes=None,
        frame_idx=None,
        calib_score=None,
        calib_reinit=False,
        calib_frames_lost=None,
        calib_valid=True,
    ):
        """Advance one frame. Returns the BEV (x, y) to draw, or None."""
        candidates = list(candidates or [])
        player_boxes = self._normalise_boxes(player_boxes)
        state_before = self.state
        dropped_before = self._dropped
        self._frame_counter += 1
        self._stat_gate_m = None
        self._phys_gate_m = None

        acquisition = self.state in (TENTATIVE, LOST)
        pred = None
        best = None
        accepted = False

        # Predict exactly once per frame; TENTATIVE has no track yet.
        self._pixel_pred = None
        if self.state != TENTATIVE:
            pred = self._predict()
            if self._has_pixel_track and not (self.state == LOST and (self._dropped or self.miss_count >= self.n_drop)):
                self.pixel_kf.predict()
                self.pixel_kf.P = (self.pixel_kf.P + self.pixel_kf.P.T) / 2
                if np.isfinite(self.pixel_kf.x).all():
                    self._pixel_pred = (float(self.pixel_kf.x[0].item()), float(self.pixel_kf.x[1].item()))
                else:
                    self._has_pixel_track = False

        # Build entries after _pixel_pred is ready so aerial continuity can
        # preserve candidates whose z=0 ground projection leaves the pitch/horizon.
        entries, n_plausible = self._build_entries(candidates, acquisition, player_boxes)

        if not calib_valid:
            # Calibration is stale: advance the track without trusting pixels.
            for entry in entries:
                entry["reason"] = "calib_invalid"
            self.reject_count = 0
            self._reset_confirm()
            if self.state != TENTATIVE:
                self.miss_count += 1
                self.state = OCCLUDED if self.miss_count < self.n_occ else LOST
                if self.state == LOST and self.miss_count >= self.n_drop:
                    self._dropped = True

        elif self.state == TENTATIVE:
            best = self._try_confirm([e for e in entries if e["plausible"]])
            if best is not None:
                accepted = True
                self._last_accepted = (best["x"], best["y"])
                self.state = TRACKING

        else:
            if self.state in (TRACKING, OCCLUDED):
                best, accepted, recoverable = self._gate_and_update(entries, pred)
                if not accepted:
                    if any(e["plausible"] for e in entries):
                        self.reject_count += 1
                    else:
                        self.reject_count = 0
                    self.miss_count += 1
                    self.state = OCCLUDED if self.miss_count < self.n_occ else LOST

                    # Physics-plausible candidates start the confirmation run;
                    # once LOST, the prediction is stale enough that any
                    # filtered candidate is a reacquisition candidate.
                    if self.miss_count >= self.config.reacquire_after:
                        if self.state == LOST:
                            recoverable = [e for e in entries if e["plausible"]]
                        best, accepted = self._try_reacquire(recoverable)
                        if accepted:
                            self._last_accepted = (best["x"], best["y"])

            elif self.state == LOST:
                best, accepted = self._try_reacquire(
                    [e for e in entries if e["plausible"]])
                if accepted:
                    self._last_accepted = (best["x"], best["y"])
                else:
                    if any(e["plausible"] for e in entries):
                        self.reject_count += 1
                    else:
                        self.reject_count = 0
                    self.miss_count += 1
                    if self.miss_count >= self.n_drop:
                        self._dropped = True

        if accepted:
            self.miss_count = 0
            self.reject_count = 0
            self._dropped = False
            if best is not None:
                self.last_accepted_pixel = (float(best["u"]), float(best["v"]))
                self.last_accepted_conf = float(best["conf"])
                self.last_accepted_pixel_frame = (
                    frame_idx if frame_idx is not None else self._frame_counter - 1
                )

        if self.state != state_before:
            logger.debug(
                "state %s -> %s (miss=%d reject=%d reacq=%d dropped=%s)",
                state_before, self.state, self.miss_count, self.reject_count,
                self.reacq_count, self._dropped,
            )
        if self._dropped and not dropped_before:
            logger.debug("track dropped after %d missed frames", self.miss_count)

        self._log_frame(
            frame_idx if frame_idx is not None else self._frame_counter - 1,
            calib_score, calib_reinit, calib_frames_lost, calib_valid,
            pred, best, accepted, len(candidates), n_plausible, entries,
        )

        position = self._output_position()
        return position

    def get_position(self):
        """Current BEV position, or None with no confirmed / dropped track."""
        if self.state == TENTATIVE or self._dropped:
            return None
        return float(self.kf.x[0].item()), float(self.kf.x[1].item())

    def get_velocity(self):
        """Kalman filter velocity (vx, vy) in m/s, or None without a track."""
        if self.get_position() is None:
            return None
        return float(self.kf.x[2].item()), float(self.kf.x[3].item())

    def accepted_pixel_at(self, frame_idx):
        """Pixel and confidence of the measurement accepted on this frame.

        Returns ``(None, 0.0)`` when no measurement was accepted on
        ``frame_idx`` -- the last accepted pixel may belong to an earlier
        frame, and the 3D reconstruction tracks the observed path only.
        """
        if self.last_accepted_pixel_frame != frame_idx:
            return None, 0.0
        return self.last_accepted_pixel, self.last_accepted_conf

    # --------------------------------------------------------------- logging

    def _log_frame(
        self, frame_idx, calib_score, calib_reinit, calib_frames_lost, calib_valid,
        pred, best, accepted, n_raw, n_plausible, entries,
    ):
        """Emit the per-frame debug line and the per-candidate TRACE lines.

        ``record`` follows ``FRAME_FIELDS`` and is kept on the instance so a
        caller can inspect the same values without parsing the log.
        """
        measured = best if accepted else None
        meas_x = None if measured is None else measured["x"]
        meas_y = None if measured is None else measured["y"]
        pred_x, pred_y = pred if pred is not None else (None, None)
        innov_x = innov_y = None
        if pred_x is not None and meas_x is not None:
            innov_x = meas_x - pred_x
            innov_y = meas_y - pred_y

        record = {
            "frame_idx": frame_idx,
            "calib_score": calib_score,
            "calib_reinit": int(bool(calib_reinit)),
            "calib_frames_lost": calib_frames_lost,
            "calib_valid": int(bool(calib_valid)),
            "state": self.state,
            "miss_count": self.miss_count,
            "reject_count": self.reject_count,
            "reacq_count": self.reacq_count,
            "n_raw": n_raw,
            # plausible: usable for association (not blocked by a static mark /
            # foot band); candidates: passed the always-on filters
            "n_plausible": sum(entry["plausible"] for entry in entries),
            "n_candidates": n_plausible,
            "accepted": int(accepted),
            "best_d2": None if measured is None else measured.get("d2"),
            "best_dist_m": None if measured is None else measured.get("dist_m"),
            "gate_chi2": self.gate_threshold,
            "gate_m": self.config.gate_max_m,
            "stat_gate_m": self._stat_gate_m,
            "phys_gate_m": self._phys_gate_m,
            "pred_x": pred_x,
            "pred_y": pred_y,
            "meas_x": meas_x,
            "meas_y": meas_y,
            "innov_x": innov_x,
            "innov_y": innov_y,
        }
        self.last_frame_record = record

        logger.debug(
            "calib=%s score=%s | state=%s miss=%d reject=%d reacq=%d dropped=%s | "
            "raw=%d plausible=%d candidates=%d accepted=%s | gates stat=%s phys=%s | "
            "pred=%s meas=%s innov=%s best_d2=%s dist=%s",
            "valid" if calib_valid else "stale", _fmt(calib_score),
            record["state"], self.miss_count, self.reject_count, self.reacq_count,
            self._dropped, n_raw, record["n_plausible"], record["n_candidates"], accepted,
            _fmt(self._stat_gate_m), _fmt(self._phys_gate_m),
            _fmt_point(pred_x, pred_y), _fmt_point(meas_x, meas_y),
            _fmt_point(innov_x, innov_y),
            _fmt(record["best_d2"], 3), _fmt(record["best_dist_m"], 3),
        )

        if not logger.isEnabledFor(TRACE):
            return
        for index, entry in enumerate(entries):
            candidate = {
                "frame_idx": frame_idx,
                "cand_idx": index,
                "u": entry["u"],
                "v": entry["v"],
                "x": entry["x"],
                "y": entry["y"],
                "width_px": entry["width_px"],
                "height_px": entry["height_px"],
                "conf": entry["conf"],
                "z_est": entry["z_est"],
                "d2": entry["d2"],
                "dist_m": entry["dist_m"],
                "plausible": entry["plausible"],
                "tier": entry["tier"],
                "accepted": entry["accepted"],
                "reject_reason": entry["reason"],
            }
            logger.trace("cand %s", _format_record(CANDIDATE_FIELDS, candidate))

    # ------------------------------------------------------------- decisions

    def _predict(self):
        if self.state == LOST and (self._dropped or self.miss_count >= self.n_drop):
            return None
        self.kf.predict()
        self.kf.P = (self.kf.P + self.kf.P.T) / 2
        if not (np.isfinite(self.kf.x).all() and np.isfinite(self.kf.P).all()):
            self._invalidate()
            return None
        return float(self.kf.x[0].item()), float(self.kf.x[1].item())

    def _gate_and_update(self, entries, pred):
        """Tier 1 updates the KF; tier 2 is only eligible for reacquisition.

        A covariance gate alone rejects a correctly detected fast ball as soon
        as the filter has coasted for a few frames, so a physical bound (max
        ball speed over the time since the last update) keeps those candidates
        alive. They never update the filter directly: a single false positive
        must not teleport the track.
        """
        if pred is None:
            return None, False, []
        elapsed = max(self.miss_count + 1, 1) * self.dt
        self._phys_gate_m = self.config.ball_max_speed_mps * elapsed + self.config.gate_margin_m
        self._stat_gate_m = self._statistical_gate_radius()

        passing = []
        recoverable = []
        for entry in entries:
            if not entry["plausible"]:
                continue
            if entry["aerial_only"]:
                entry["d2"], entry["dist_m"] = np.inf, np.inf
                entry["reason"] = "aerial_pixel"
                continue
            d2, dist = self._innovation_stats(entry["x"], entry["y"])
            entry["d2"], entry["dist_m"] = d2, dist
            if not np.isfinite(d2):
                entry["reason"] = "nan_d2"
                if dist <= self._phys_gate_m:
                    entry["tier"] = 2
                    recoverable.append(entry)
            elif d2 < self.gate_threshold and dist <= self.config.gate_max_m:
                entry["tier"] = 1
                passing.append(entry)
            elif dist <= self._phys_gate_m and entry["acq_reason"] is not None:
                # Physically reachable, but a static mark or a player's feet:
                # too weak to rebuild a track on.
                entry["reason"] = entry["acq_reason"]
            elif dist <= self._phys_gate_m:
                entry["tier"] = 2
                entry["reason"] = "gate_recoverable"
                recoverable.append(entry)
            else:
                entry["reason"] = "gate"

        if not passing:
            aerial = self._pixel_continuity_fallback(entries)
            if aerial is not None:
                return aerial, True, []
            return None, False, recoverable

        best = min(passing, key=lambda e: e["d2"])
        self.kf.update(np.array([best["x"], best["y"]], dtype=np.float64))
        if not (np.isfinite(self.kf.x).all() and np.isfinite(self.kf.P).all()):
            self._invalidate()
            return None, False, []
        self._update_pixel_kf(best["u"], best["v"], reset=not self._has_pixel_track)
        best["accepted"] = 1
        best["reason"] = "accepted"
        self.state = TRACKING
        self._reset_confirm()
        return best, True, []

    def _pixel_gate_radius(self):
        return min(
            self.config.pixel_gate_max_px,
            self.config.pixel_gate_base_px + self.config.pixel_gate_per_miss_px * self.miss_count,
        )

    def _pixel_continuity_fallback(self, entries):
        """Keep an active track alive in pixel space during high aerial flight."""
        if not self.config.enable_pixel_continuity or self._pixel_pred is None:
            return None
        pu, pv = self._pixel_pred
        gate_px = self._pixel_gate_radius()
        candidates = []
        for entry in entries:
            if not entry["plausible"]:
                continue
            if entry["acq_reason"] is not None:
                continue
            if entry["conf"] < self.config.pixel_conf_min:
                continue
            p_dist = float(np.hypot(entry["u"] - pu, entry["v"] - pv))
            if p_dist <= gate_px:
                candidates.append((p_dist, entry))
        if not candidates:
            return None
        _, best = min(candidates, key=lambda item: item[0])
        self._update_pixel_kf(best["u"], best["v"], reset=False)
        # Re-center the 2D ground KF loosely when the z=0 point is still inside
        # the pitch so landing back on turf reconnects cleanly without dragging
        # velocity along the fake aerial curve.
        if not best["aerial_only"] and best["x"] is not None and best["y"] is not None:
            self.kf.x[0, 0] = best["x"]
            self.kf.x[1, 0] = best["y"]
            self.kf.x[2, 0] *= 0.5
            self.kf.x[3, 0] *= 0.5
            self.kf.P = np.diag([4.0, 4.0, 40.0, 40.0]).astype(np.float64)
            self._last_accepted = (best["x"], best["y"])
        best["accepted"] = 1
        best["tier"] = 1
        best["aerial_pixel"] = True
        best["reason"] = "accepted_aerial_pixel"
        self.state = TRACKING
        self._reset_confirm()
        return best

    def _update_pixel_kf(self, u, v, reset=False):
        if reset or not self._has_pixel_track:
            self.pixel_kf.x = np.array([[float(u)], [float(v)], [0.0], [0.0]], dtype=np.float64)
            self.pixel_kf.P = np.diag([16.0, 16.0, 2500.0, 2500.0]).astype(np.float64)
            self._has_pixel_track = True
            return
        self.pixel_kf.update(np.array([float(u), float(v)], dtype=np.float64))
        if not (np.isfinite(self.pixel_kf.x).all() and np.isfinite(self.pixel_kf.P).all()):
            self._has_pixel_track = False

    def _statistical_gate_radius(self):
        S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
        return float(np.sqrt(self.gate_threshold * max(float(np.trace(S)) / 2.0, 0.0)))

    def _try_reacquire(self, entries):
        """Confirm a candidate over frames, then hard-reset the filter."""
        plausible = [e for e in entries if e["plausible"] and not e["aerial_only"]]
        if self._last_accepted is not None:
            elapsed = max(self.miss_count, 1) * self.dt
            ax, ay = self._last_accepted
            plausible = [
                e for e in plausible
                if np.hypot(e["x"] - ax, e["y"] - ay) / elapsed
                <= self.config.ball_max_speed_mps
            ]
        if not plausible and self._confirm_anchor is None:
            return None, False
        # An active run survives empty frames; _confirm() expires it once the
        # confirmation window is exceeded.
        confirmed = self._confirm(plausible)
        if confirmed is None:
            return None, False
        self._set_track(confirmed)
        return confirmed, True

    def _try_confirm(self, plausible):
        if not plausible and self._confirm_anchor is None:
            return None
        confirmed = self._confirm(plausible)
        if confirmed is None:
            return None
        self._set_track(confirmed)
        return confirmed

    def _confirm(self, entries):
        """Confirm a candidate over a small frame window, around an anchor.

        Missing a frame does not discard the run: detectors drop the ball for
        one or two frames constantly. The run is only dropped once it has been
        quiet for longer than ``reacquire_confirm_window``, or when the
        candidate jumps outside the radius for the elapsed time.
        """
        now = self._frame_counter
        if self._confirm_anchor is None:
            if not entries:
                return None
            self._start_confirm(max(entries, key=lambda e: e["conf"]), now)
            return self._confirm_entry if self.config.reacquire_confirm <= 1 else None

        gap = now - self._confirm_frame
        if gap > self.config.reacquire_confirm_window:
            self._reset_confirm()
            if entries:
                self._start_confirm(max(entries, key=lambda e: e["conf"]), now)
            return None
        if not entries:
            return None

        radius = max(
            self.config.reacquire_radius_m,
            self.config.ball_max_speed_mps * gap * self.dt * 1.5,
        )
        ax, ay = self._confirm_anchor
        nearby = [e for e in entries if np.hypot(e["x"] - ax, e["y"] - ay) <= radius]
        if not nearby:
            self._reset_confirm()
            self._start_confirm(max(entries, key=lambda e: e["conf"]), now)
            return None
        chosen = min(nearby, key=lambda e: np.hypot(e["x"] - ax, e["y"] - ay))
        self.reacq_count += 1
        if self.reacq_count < self.config.reacquire_confirm:
            return None
        return chosen

    def _start_confirm(self, entry, frame):
        self._confirm_anchor = (entry["x"], entry["y"])
        self._confirm_entry = entry
        self._confirm_frame = frame
        self.reacq_count = 1

    def _set_track(self, entry):
        """Hard reset the KF to a confirmed measurement (init or reacquire)."""
        entry["accepted"] = 1
        entry["reason"] = "accepted"
        entry["tier"] = max(entry.get("tier", 0), 2)
        vx = vy = 0.0
        if self._confirm_anchor is not None and self.reacq_count > 1:
            ax, ay = self._confirm_anchor
            elapsed = (self._frame_counter - self._confirm_frame) * self.dt
            if elapsed > 0:
                vx = (entry["x"] - ax) / elapsed
                vy = (entry["y"] - ay) / elapsed
        limit = self.config.ball_max_speed_mps
        vx = float(np.clip(vx, -limit, limit))
        vy = float(np.clip(vy, -limit, limit))
        self.kf.x = np.array([[entry["x"]], [entry["y"]], [vx], [vy]], dtype=np.float64)
        self.kf.P = np.eye(4, dtype=np.float64) * 0.1
        self._update_pixel_kf(entry["u"], entry["v"], reset=True)
        self._dropped = False
        self.state = TRACKING
        self.miss_count = 0
        self.reject_count = 0
        self._reset_confirm()

    def _invalidate(self):
        logger.warning(
            "Kalman filter diverged (non-finite state); invalidating the track "
            "after %d missed frame(s)", self.miss_count,
        )
        self.state = LOST
        self._dropped = True
        self._has_pixel_track = False
        self.miss_count = max(self.miss_count, self.n_drop)
        self._reset_confirm()

    def _reset_confirm(self):
        self.reacq_count = 0
        self._confirm_anchor = None
        self._confirm_entry = None
        self._confirm_frame = None

    def _output_position(self):
        if self.state == TRACKING:
            return self.get_position()
        if self.state == OCCLUDED and not self._dropped:
            return float(self.kf.x[0].item()), float(self.kf.x[1].item())
        return None

    def _innovation_stats(self, x, y):
        innovation = np.array([[x], [y]], dtype=np.float64) - self.kf.H @ self.kf.x
        S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
        S = (S + S.T) / 2
        dist = float(np.hypot(innovation[0, 0], innovation[1, 0]))
        try:
            solved = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError:
            return np.inf, dist
        d2 = float(np.asarray(innovation.T @ solved).item())
        return d2, dist

    # -------------------------------------------------------------- filtering

    def _filter(self, cand, acquisition, player_boxes):
        """Return (passes_always_on, plausible, reason, acquisition_reason, aerial_only)."""
        if (not np.isfinite(cand.width_px) or not np.isfinite(cand.height_px)
                or cand.width_px <= 0 or cand.height_px <= 0):
            return False, False, "bbox_shape", None, False
        if not (2.0 <= cand.width_px <= 80.0):
            return False, False, "bbox_shape", None, False
        if not (0.5 <= cand.height_px / cand.width_px <= 2.0):
            return False, False, "bbox_shape", None, False

        ground_ok = (
            cand.x is not None and cand.y is not None
            and np.isfinite(cand.x) and np.isfinite(cand.y)
        )
        margin = self.config.pitch_margin_m
        inside = ground_ok and (
            abs(cand.x) <= self.config.pitch_length / 2.0 + margin
            and abs(cand.y) <= self.config.pitch_width / 2.0 + margin
        )

        if not ground_ok or not inside:
            if (not acquisition and self.config.enable_pixel_continuity
                    and self._pixel_pred is not None
                    and cand.conf >= self.config.pixel_conf_min
                    and not self._in_foot_band(cand.u, cand.v, player_boxes)):
                pu, pv = self._pixel_pred
                if np.hypot(cand.u - pu, cand.v - pv) <= self._pixel_gate_radius():
                    return True, True, "aerial_pixel", None, True
            return False, False, ("unprojectable" if not ground_ok else "outside_pitch"), None, False

        acq_reason = self._acquisition_reason(cand, player_boxes)
        if acquisition and acq_reason is not None:
            return True, False, acq_reason, acq_reason, False
        return True, True, "none", acq_reason, False

    def _acquisition_reason(self, cand, player_boxes):
        for mx, my in self.static_marks:
            if np.hypot(cand.x - mx, cand.y - my) < self.config.static_radius_m:
                return "static_mark"
        if self._in_foot_band(cand.u, cand.v, player_boxes):
            return "foot_band"
        return None

    def _in_foot_band(self, u, v, player_boxes):
        frac = self.config.foot_band_frac
        for x1, y1, x2, y2 in player_boxes:
            width = x2 - x1
            height = y2 - y1
            if width <= 0 or height <= 0:
                continue
            top = y2 - frac * height
            if (x1 - 0.15 * width) <= u <= (x2 + 0.15 * width) and top <= v <= y2:
                return True
        return False

    @staticmethod
    def _normalise_boxes(boxes):
        if boxes is None:
            return []
        array = np.asarray(boxes, dtype=np.float64)
        if array.size == 0:
            return []
        array = array.reshape(-1, 4)
        return array[np.isfinite(array).all(axis=1)]

    def _build_entries(self, candidates, acquisition, player_boxes):
        entries = []
        n_plausible = 0
        for cand in candidates:
            always_ok, plausible, reason, acq_reason, aerial_only = self._filter(
                cand, acquisition, player_boxes)
            if always_ok:
                n_plausible += 1
            entries.append({
                "u": cand.u, "v": cand.v, "x": cand.x, "y": cand.y,
                "width_px": cand.width_px, "height_px": cand.height_px,
                "conf": cand.conf, "z_est": cand.z_est,
                "plausible": int(plausible), "accepted": 0, "tier": 0,
                "aerial_only": aerial_only, "aerial_pixel": False,
                "reason": reason, "acq_reason": acq_reason,
                "d2": None, "dist_m": None,
            })
        return entries, n_plausible