"""Unit and physics tests for 3D ball trajectory reconstruction and aerial tracking."""

from __future__ import annotations

import time

import numpy as np
import pytest

from core.anchor_bootstrap import homography_from_camera
from core.ball_3d import Ball3DConfig, Ball3DReconstructor, simulate_ballistic
from core.ball_tracker import OCCLUDED, TRACKING, BallCandidate, BallDetector, BallTracker
from core.projection_utils import homography_pixel_to_ground, project_3d_to_pixel


# Real 960x540 camera from input_vids/test1.mp4 (matches tests/test_pitch_tracker.py).
FOCAL, PAN0, TILT0, ROLL0 = 1179.2, 2.148, 74.801, -0.280
CAM_POS = np.array([-1.813, 73.705, -17.503], dtype=np.float64)


def _camera(pan_deg=PAN0, tilt_deg=TILT0, roll_deg=ROLL0, focal=FOCAL, pos=CAM_POS):
    p, t, r = np.radians([pan_deg, tilt_deg, roll_deg])
    rot_tilt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])
    rot_pan = np.array([[np.cos(p), -np.sin(p), 0.0], [np.sin(p), np.cos(p), 0.0], [0.0, 0.0, 1.0]])
    rot_roll = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
    K = np.array([[focal, 0.0, 480.0], [0.0, focal, 270.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = (rot_pan @ rot_tilt @ rot_roll).T
    return K, R, np.asarray(pos, dtype=np.float64)


def _low_angle_camera():
    """Low sideline camera (z = -6 m) where high kicks cross above the pitch/horizon."""
    return _camera(pan_deg=-15.0, tilt_deg=83.0, roll_deg=0.0, focal=950.0, pos=np.array([0.0, 46.0, -6.0]))


def _run_sequence(points_3d, cameras, fps=25.0, noise_px=0.0, drop_frames=(), seed=7, config=None):
    """Simulate BallTracker + Ball3DReconstructor over a 3D trajectory."""
    rng = np.random.default_rng(seed)
    tracker = BallTracker(fps=fps)
    reconstructor = Ball3DReconstructor(fps=fps, config=config or Ball3DConfig())
    outputs = []

    for frame_idx, (pt, (K, R, t)) in enumerate(zip(points_3d, cameras)):
        H = homography_from_camera(K, R, t)
        if frame_idx in drop_frames:
            cands = []
        else:
            uv = project_3d_to_pixel(pt, K, R, t)
            u = float(uv[0]) + (float(rng.normal(0.0, noise_px)) if noise_px > 0 else 0.0)
            v = float(uv[1]) + (float(rng.normal(0.0, noise_px)) if noise_px > 0 else 0.0)
            gnd = homography_pixel_to_ground(u, v, H)
            gx = float(gnd[0]) if gnd is not None and np.isfinite(gnd).all() else None
            gy = float(gnd[1]) if gnd is not None and np.isfinite(gnd).all() else None
            cands = [BallCandidate(u=u, v=v, x=gx, y=gy, width_px=6.5, height_px=6.5, conf=0.75)]

        pred = tracker.process_frame(cands, player_boxes=[], frame_idx=frame_idx, calib_valid=True)
        accepted_uv = (
            tracker.last_accepted_pixel
            if tracker.last_accepted_pixel_frame == frame_idx
            else None
        )
        outputs.extend(
            reconstructor.push_frame(
                frame_idx=frame_idx,
                pixel_uv=accepted_uv,
                conf=tracker.last_accepted_conf if accepted_uv is not None else 0.0,
                K=K, R=R, t=t, H=H,
                calib_valid=True,
                tracker_state=tracker.state,
                fallback_xy=pred,
                fallback_vxy=tracker.get_velocity(),
            )
        )
    outputs.extend(reconstructor.flush())
    return outputs, tracker


def test_ground_pass_stays_on_ground_without_false_height():
    fps = 25.0
    n = 45
    tau = np.arange(n) / fps
    # Ball rolls from (-20, 5, 0) at 12 m/s with gentle turf friction (-1.2 m/s^2)
    pts = np.column_stack([
        -20.0 + 12.0 * tau - 0.6 * tau ** 2,
        5.0 + 2.0 * tau - 0.1 * tau ** 2,
        np.zeros(n),
    ])
    cams = [_camera() for _ in range(n)]
    out, _ = _run_sequence(pts, cams, fps=fps, noise_px=1.0)
    assert len(out) == n
    # Skip first tentative frame; rest should stay grounded
    tracked = [p for p in out[2:] if p.x is not None]
    assert len(tracked) >= n - 4
    assert all(not p.is_airborne for p in tracked)
    assert max(p.height_m for p in tracked) == 0.0


def test_ground_one_touch_pass_does_not_hallucinate_flight():
    fps = 25.0
    n = 50
    pts = []
    for i in range(n):
        if i < 25:
            t = i / fps
            pts.append([-15.0 + 10.0 * t, 10.0, 0.0])
        else:
            t = (i - 25) / fps
            pts.append([-5.0, 10.0 - 11.0 * t, 0.0])
    pts = np.array(pts, dtype=np.float64)
    cams = [_camera() for _ in range(n)]
    out, _ = _run_sequence(pts, cams, fps=fps, noise_px=0.8)
    tracked = [p for p in out[3:] if p.x is not None]
    assert len(tracked) >= 40
    assert sum(1 for p in tracked if p.is_airborne) == 0


def test_long_kick_eliminates_bev_curve_with_panning_camera():
    fps = 25.0
    n_gnd = 12
    n_air = 55  # 2.2 s flight with air drag, apex ~ 6.0 m
    pts_gnd = np.column_stack([
        np.linspace(-38.0, -35.0, n_gnd),
        np.full(n_gnd, 4.0),
        np.zeros(n_gnd),
    ])
    p0 = np.array([-35.0, 4.0, -0.1, 24.0, -2.0, -11.5], dtype=np.float64)
    tau_air = np.arange(1, n_air + 1) / fps
    pts_air, _ = simulate_ballistic(p0, tau_air, gravity=9.81, drag_coeff=0.012)
    # Truncate right before hitting z > 0
    valid_air = pts_air[pts_air[:, 2] <= 0.0]
    pts = np.vstack([pts_gnd, valid_air])

    # Pan camera gently to follow the long kick
    cams = [_camera(pan_deg=PAN0 + (i - 20) * 0.35) for i in range(len(pts))]

    # Raw z=0 ground projection error at apex is huge (> 10 m)
    raw_errs = []
    for pt, (K, R, t) in zip(pts[n_gnd:], cams[n_gnd:]):
        uv = project_3d_to_pixel(pt, K, R, t)
        H = homography_from_camera(K, R, t)
        gnd = homography_pixel_to_ground(float(uv[0]), float(uv[1]), H)
        if gnd is not None:
            raw_errs.append(float(np.hypot(gnd[0] - pt[0], gnd[1] - pt[1])))
    assert max(raw_errs) > 12.0

    # 3D reconstruction fixes BEV ground footprint and recovers height even with noise + dropouts
    out, _ = _run_sequence(pts, cams, fps=fps, noise_px=1.2, drop_frames=(22, 23, 40))
    air_out = out[n_gnd + 2:-2]
    errs_xy = [np.hypot(p.x - gt[0], p.y - gt[1]) for p, gt in zip(air_out, pts[n_gnd + 2:-2]) if p.x is not None]
    errs_z = [abs(p.z - gt[2]) for p, gt in zip(air_out, pts[n_gnd + 2:-2]) if p.z is not None]
    assert len(errs_xy) >= len(air_out) - 2
    assert float(np.mean(errs_xy)) < 2.5
    assert float(np.max(errs_xy)) < 5.0
    assert float(np.mean(errs_z)) < 2.0
    assert any(p.is_airborne and p.height_m > 4.0 for p in air_out)


def test_low_angle_high_ball_survives_outside_pitch_projection():
    """When z=0 projection leaves the pitch on a low camera, tracking and 3D survive."""
    fps = 25.0
    cam = _low_angle_camera()
    H = homography_from_camera(*cam)

    n_gnd = 8
    pts_gnd = np.column_stack([
        np.linspace(-25.0, -22.0, n_gnd),
        np.full(n_gnd, 2.0),
        np.zeros(n_gnd),
    ])
    p0 = np.array([-22.0, 2.0, -0.1, 18.0, -1.0, -10.5], dtype=np.float64)
    tau_air = np.arange(1, 46) / fps
    pts_air, _ = simulate_ballistic(p0, tau_air, gravity=9.81, drag_coeff=0.012)
    pts_air = pts_air[pts_air[:, 2] <= 0.0]
    pts = np.vstack([pts_gnd, pts_air])
    cams = [cam for _ in range(len(pts))]

    # Confirm the raw z=0 projection leaves the 68m pitch width near apex
    outside_count = 0
    for pt in pts[n_gnd:]:
        uv = project_3d_to_pixel(pt, *cam)
        gnd = homography_pixel_to_ground(float(uv[0]), float(uv[1]), H)
        if gnd is None or abs(gnd[1]) > 35.0:
            outside_count += 1
    assert outside_count >= 10

    out, tracker = _run_sequence(pts, cams, fps=fps, noise_px=1.0)
    assert tracker.state in (TRACKING, OCCLUDED)
    air_out = out[n_gnd + 2:-2]
    errs_xy = [np.hypot(p.x - gt[0], p.y - gt[1]) for p, gt in zip(air_out, pts[n_gnd + 2:-2]) if p.x is not None]
    assert len(errs_xy) >= len(air_out) - 2
    assert float(np.mean(errs_xy)) < 2.5


def test_bounce_splits_into_two_ballistic_arcs():
    fps = 25.0
    cam = _camera()
    # Small ground lead-in
    pts_gnd = np.column_stack([np.linspace(-30.0, -28.0, 6), np.zeros(6), np.zeros(6)])
    # Arc 1: ~1.2 s
    p1 = np.array([-28.0, 0.0, -0.05, 16.0, 1.0, -6.0], dtype=np.float64)
    tau1 = np.arange(1, 31) / fps
    arc1, v1 = simulate_ballistic(p1, tau1, gravity=9.81, drag_coeff=0.012)
    arc1 = arc1[arc1[:, 2] <= 0.0]
    # Bounce restitution at landing
    land_pos = arc1[-1].copy()
    land_pos[2] = 0.0
    land_vel = v1[len(arc1) - 1].copy()
    land_vel[2] = -0.65 * abs(land_vel[2])
    land_vel[0] *= 0.85
    land_vel[1] *= 0.85
    p2 = np.concatenate([land_pos, land_vel])
    tau2 = np.arange(1, 22) / fps
    arc2, _ = simulate_ballistic(p2, tau2, gravity=9.81, drag_coeff=0.012)
    arc2 = arc2[arc2[:, 2] <= 0.0]

    pts = np.vstack([pts_gnd, arc1, arc2])
    cams = [cam for _ in range(len(pts))]
    out, _ = _run_sequence(pts, cams, fps=fps, noise_px=0.8)

    # Check arc 1 apex height (~1.8 m) and post-bounce positions remain accurate
    mid1 = len(pts_gnd) + len(arc1) // 2
    assert out[mid1].is_airborne
    assert out[mid1].height_m > 1.0
    errs_xy = [np.hypot(p.x - gt[0], p.y - gt[1]) for p, gt in zip(out[len(pts_gnd):], pts[len(pts_gnd):]) if p.x is not None]
    assert float(np.mean(errs_xy)) < 2.0


def test_reconstructor_runtime_speed():
    fps = 25.0
    cam = _camera()
    # 150 frames: 50 ground + 50 high kick + 50 ground
    pts_g1 = np.column_stack([np.linspace(-40.0, -30.0, 50), np.zeros(50), np.zeros(50)])
    arc, _ = simulate_ballistic(np.array([-30.0, 0.0, -0.1, 20.0, -2.0, -9.8]), np.arange(1, 51) / fps)
    arc = np.clip(arc, None, [60, 40, 0.0])
    pts_g2 = np.column_stack([np.linspace(arc[-1, 0], arc[-1, 0] + 10.0, 50), np.full(50, arc[-1, 1]), np.zeros(50)])
    pts = np.vstack([pts_g1, arc, pts_g2])
    cams = [cam for _ in range(len(pts))]

    t0 = time.perf_counter()
    out, _ = _run_sequence(pts, cams, fps=fps, noise_px=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(out) == len(pts)
    # Should stay comfortably fast (< 10 ms/frame on CPU)
    assert elapsed_ms / len(pts) < 10.0


def test_radial_ground_roll_with_off_centre_homography_does_not_stall():
    """Regression: a radial ground pass away from the camera with an off-centre
    tracked H must not trigger fake 3D lifting that stalls BEV (x, y)."""
    fps = 25.0
    n = 35
    tau = np.arange(n) / fps
    # Ball rolls radially away from camera toward right touchline/corner
    pts = np.column_stack([
        38.0 + 9.0 * tau - 1.2 * tau ** 2,
        28.0 - 8.5 * tau + 1.0 * tau ** 2,
        np.zeros(n),
    ])
    # True camera has shifted principal point (+90 px in cx), while pitchcal
    # supplies the centred-principal (K_approx, R_approx, t_approx) alongside H.
    K_true, R_true, t_true = _camera(pan_deg=PAN0 + 14.0, focal=1050.0)
    K_true[0, 2] += 90.0
    H_true = homography_from_camera(K_true, R_true, t_true)
    K_approx, R_approx, t_approx = _camera(pan_deg=PAN0 + 14.0, focal=1050.0)

    tracker = BallTracker(fps=fps)
    reconstructor = Ball3DReconstructor(fps=fps)
    out = []
    rng = np.random.default_rng(11)
    for frame_idx, pt in enumerate(pts):
        uv = project_3d_to_pixel(pt, K_true, R_true, t_true)
        u = float(uv[0] + rng.normal(0.0, 0.8))
        v = float(uv[1] + rng.normal(0.0, 0.8))
        gnd = homography_pixel_to_ground(u, v, H_true)
        cands = [BallCandidate(u=u, v=v, x=float(gnd[0]), y=float(gnd[1]),
                               width_px=5.5, height_px=5.5, conf=0.6)]
        pred = tracker.process_frame(cands, player_boxes=[], frame_idx=frame_idx, calib_valid=True)
        uv_acc = tracker.last_accepted_pixel if tracker.last_accepted_pixel_frame == frame_idx else None
        out.extend(reconstructor.push_frame(
            frame_idx=frame_idx, pixel_uv=uv_acc, conf=0.6,
            K=K_approx, R=R_approx, t=t_approx, H=H_true,
            calib_valid=True, tracker_state=tracker.state,
            fallback_xy=pred, fallback_vxy=tracker.get_velocity(),
        ))
    out.extend(reconstructor.flush())

    tracked = [p for p in out[3:] if p.x is not None]
    assert len(tracked) >= 25
    assert all(not p.is_airborne for p in tracked)
    # BEV must progress steadily along the ground rather than stalling
    total_travel = np.hypot(tracked[-1].x - tracked[0].x, tracked[-1].y - tracked[0].y)
    assert total_travel > 8.0


def test_adjacent_airborne_segments_stay_continuous():
    """Regression: splitting two adjacent airborne arcs must not jump at boundary."""
    fps = 25.0
    cam = _camera()
    p1 = np.array([-25.0, 2.0, -0.1, 14.0, 0.5, -7.5], dtype=np.float64)
    arc1, v1 = simulate_ballistic(p1, np.arange(0, 22) / fps, gravity=9.81, drag_coeff=0.012)
    # Mid-air header at frame 21 redirects trajectory smoothly from arc1[-1]
    p2_pos = arc1[-1].copy()
    p2_vel = np.array([12.0, -5.0, -5.5], dtype=np.float64)
    arc2, _ = simulate_ballistic(np.concatenate([p2_pos, p2_vel]), np.arange(1, 25) / fps,
                                 gravity=9.81, drag_coeff=0.012)
    pts = np.vstack([arc1, arc2[arc2[:, 2] <= 0.0]])
    cams = [cam for _ in range(len(pts))]

    out, _ = _run_sequence(pts, cams, fps=fps, noise_px=1.0)
    valid = [p for p in out if p.x is not None]
    steps = [
        np.hypot(b.x - a.x, b.y - a.y)
        for a, b in zip(valid[:-1], valid[1:])
        if b.frame_idx - a.frame_idx == 1
    ]
    assert max(steps) < 2.2
