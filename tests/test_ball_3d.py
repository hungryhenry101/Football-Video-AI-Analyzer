"""Tests for core.ball_3d lightweight sliding-window 3D parabola reconstruction."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from core.anchor_bootstrap import homography_from_camera
from core.ball_3d import (
    GRAVITY_MPS2,
    MODE_AIRBORNE,
    MODE_GROUND,
    Ball3DConfig,
    Ball3DReconstructor,
    BallFrameObs,
    find_split_indices,
    fit_ground_motion,
    fit_parabola_3d,
)
from core.projection_utils import pixel_to_ground, project_3d_to_pixel


def make_broadcast_camera(
    cam_pos=(-0.0, 55.0, -18.0),
    look_at=(0.0, 0.0, 0.0),
    focal=900.0,
    width=960,
    height=540,
):
    """Build a realistic broadcast pinhole camera in z-down world coords."""
    t = np.asarray(cam_pos, dtype=np.float64)
    target = np.asarray(look_at, dtype=np.float64)
    forward = target - t
    forward /= np.linalg.norm(forward)

    # World up is -z (since z points down).
    world_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)

    R = np.vstack([right, down, forward])
    K = np.array([
        [focal, 0.0, width / 2.0],
        [0.0, focal, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K, R, t


def simulate_parabola(
    p0,
    v0,
    fps=25.0,
    duration_s=1.8,
    start_frame=0,
    noise_px=0.0,
    rng=None,
    drag_coeff=0.0,
    cam_fn=None,
):
    """Generate observations and ground-truth 3D points for a ballistic flight."""
    n = int(round(duration_s * fps)) + 1
    dt = 1.0 / fps
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()

    # Sub-step integration so optional air drag is accurate.
    substeps = 20
    sub_dt = dt / substeps

    obs_list = []
    gt_list = []
    for i in range(n):
        frame_idx = start_frame + i
        K, R, t = cam_fn(frame_idx) if cam_fn else make_broadcast_camera()
        uv = project_3d_to_pixel(p, K, R, t)
        if noise_px > 0.0 and rng is not None:
            uv = uv + rng.normal(0.0, noise_px, size=2)
        gxy = pixel_to_ground(float(uv[0]), float(uv[1]), K, R, t)
        obs_list.append(BallFrameObs(
            frame_idx=frame_idx,
            pixel_uv=(float(uv[0]), float(uv[1])),
            ground_xy=(float(gxy[0]), float(gxy[1])) if gxy is not None else None,
            K=K,
            R=R,
            t=t,
            H=homography_from_camera(K, R, t),
            calib_valid=True,
        ))
        gt_list.append(p.copy())

        if i < n - 1:
            for _ in range(substeps):
                speed = float(np.linalg.norm(v))
                acc = np.array([0.0, 0.0, GRAVITY_MPS2], dtype=np.float64)
                if drag_coeff > 0.0:
                    acc -= drag_coeff * speed * v
                v = v + acc * sub_dt
                p = p + v * sub_dt

    return obs_list, np.asarray(gt_list, dtype=np.float64)


def run_reconstructor(obs_list, fps=25.0, config=None):
    recon = Ball3DReconstructor(fps=fps, config=config)
    out = []
    for obs in obs_list:
        out.extend(recon.push_frame(obs))
    out.extend(recon.flush())
    return recon, out


def lateral_error_to_line(xy, start_xy, end_xy):
    """Perpendicular distance (m) from points ``xy`` (N,2) to line segment."""
    d = end_xy - start_xy
    length = float(np.linalg.norm(d))
    if length < 1e-9:
        return np.linalg.norm(xy - start_xy, axis=1)
    u = d / length
    rel = xy - start_xy
    proj = np.outer(rel @ u, u)
    return np.linalg.norm(rel - proj, axis=1)


def test_long_pass_straightens_aerial_depth_drift():
    """A 40 m high cross bends wildly in z=0 projection; 3D parabola straightens it."""
    rng = np.random.default_rng(7)
    # Kick from (-20, 10, 0) to (+20, 10, 0) in 1.6 s -> apex h ≈ 3.1 m (let's do 2.0 s -> h ≈ 4.9 m)
    fps = 25.0
    T = 2.0
    p0 = (-20.0, 8.0, 0.0)
    v0 = (20.0, 0.0, -0.5 * GRAVITY_MPS2 * T)
    obs, gt = simulate_parabola(p0, v0, fps=fps, duration_s=T, noise_px=0.8, rng=rng)

    # Confirm raw z=0 projection genuinely suffers huge aerial depth drift.
    raw_xy = np.array([o.ground_xy for o in obs])
    raw_lat_err = lateral_error_to_line(raw_xy, gt[0, :2], gt[-1, :2])
    assert np.max(raw_lat_err) > 10.0, f"expected large z=0 drift, got {np.max(raw_lat_err):.2f} m"

    recon, pts = run_reconstructor(obs, fps=fps)
    assert len(pts) == len(obs)
    assert [p.frame_idx for p in pts] == [o.frame_idx for o in obs]
    assert all(p.mode == MODE_AIRBORNE for p in pts)
    assert len(recon.airborne_segments_seen) == 1

    rec_xyz = np.array([[p.x, p.y, p.z] for p in pts])
    rec_lat_err = lateral_error_to_line(rec_xyz[:, :2], gt[0, :2], gt[-1, :2])
    horiz_rmse = float(np.sqrt(np.mean(np.sum((rec_xyz[:, :2] - gt[:, :2]) ** 2, axis=1))))
    vert_rmse = float(np.sqrt(np.mean((rec_xyz[:, 2] - gt[:, 2]) ** 2)))

    assert np.max(rec_lat_err) < 0.8
    assert horiz_rmse < 0.8
    assert vert_rmse < 0.6


def test_pure_gravity_robust_to_air_drag_and_noise():
    """Even on a drag-affected long ball + 1.5 px noise, basic_parabola stays straight."""
    rng = np.random.default_rng(13)
    fps = 25.0
    p0 = (-30.0, 5.0, 0.0)
    v0 = (28.0, -3.0, -13.0)
    obs, gt = simulate_parabola(
        p0, v0, fps=fps, duration_s=2.0, noise_px=1.5, rng=rng, drag_coeff=0.012,
    )
    # Trim after ground impact (z > 0)
    above = np.where(gt[:, 2] <= 0.05)[0]
    obs = obs[: above[-1] + 1]
    gt = gt[: above[-1] + 1]

    raw_xy = np.array([o.ground_xy for o in obs])
    raw_max_drift = float(np.max(lateral_error_to_line(raw_xy, gt[0, :2], gt[-1, :2])))
    assert raw_max_drift > 15.0

    _, pts = run_reconstructor(obs, fps=fps)
    airborne = [p for p in pts if p.mode == MODE_AIRBORNE]
    assert len(airborne) >= len(obs) * 0.9

    rec_xyz = np.array([[p.x, p.y, p.z] for p in pts])
    rec_max_drift = float(np.max(lateral_error_to_line(rec_xyz[:, :2], gt[0, :2], gt[-1, :2])))
    rec_self_curve = float(np.max(lateral_error_to_line(rec_xyz[:, :2], rec_xyz[0, :2], rec_xyz[-1, :2])))
    vert_rmse = float(np.sqrt(np.mean((rec_xyz[:, 2] - gt[:, 2]) ** 2)))
    # Streaming output eliminates >70% of the 31+ m aerial drift without drag
    # modeling; the slight ~2.4 m shift occurs only while refitting an open arc
    # before landing is observed.
    assert rec_max_drift < raw_max_drift * 0.30
    assert rec_self_curve < raw_max_drift * 0.12
    assert vert_rmse < 1.3

    # Once the full segment is known, the horizontal path is strictly straight.
    full_fit = fit_parabola_3d(obs, fps, Ball3DConfig(), anchor_start_z=True, anchor_end_z=True)
    assert full_fit is not None
    full_xy = np.array([full_fit.position_at(o.frame_idx / fps)[:2] for o in obs])
    assert float(np.max(lateral_error_to_line(full_xy, full_xy[0], full_xy[-1]))) < 1e-6


def test_flat_ground_pass_stays_ground():
    """A rolling / flat ground pass with friction deceleration must not lift into the air."""
    rng = np.random.default_rng(21)
    fps = 25.0
    K, R, t = make_broadcast_camera()
    H = homography_from_camera(K, R, t)

    obs = []
    p0 = np.array([-18.0, 6.0], dtype=np.float64)
    v0 = np.array([16.0, -2.5], dtype=np.float64)
    a = -2.2 * v0 / np.linalg.norm(v0)
    for i in range(40):
        tau = i / fps
        xy = p0 + v0 * tau + 0.5 * a * tau * tau
        uv = project_3d_to_pixel(np.array([xy[0], xy[1], 0.0]), K, R, t)
        uv = uv + rng.normal(0.0, 0.8, size=2)
        gxy = pixel_to_ground(float(uv[0]), float(uv[1]), K, R, t)
        obs.append(BallFrameObs(
            frame_idx=i,
            pixel_uv=(float(uv[0]), float(uv[1])),
            ground_xy=(float(gxy[0]), float(gxy[1])),
            K=K, R=R, t=t, H=H, calib_valid=True,
        ))

    _, pts = run_reconstructor(obs, fps=fps)
    assert len(pts) == len(obs)
    assert all(p.mode == MODE_GROUND for p in pts)
    assert all(p.z == 0.0 for p in pts)


def test_partial_flight_still_reconstructs():
    """A flight cut mid-air (never seen landing) should still be classified airborne."""
    rng = np.random.default_rng(5)
    fps = 25.0
    p0 = (-15.0, 4.0, 0.0)
    v0 = (18.0, 0.0, -10.5)
    # Keep only first 1.2 s of a ~2.1 s flight (ball still high at end).
    obs, gt = simulate_parabola(p0, v0, fps=fps, duration_s=1.2, noise_px=0.5, rng=rng)
    assert gt[-1, 2] < -4.0  # definitely still airborne

    _, pts = run_reconstructor(obs, fps=fps)
    assert all(p.mode == MODE_AIRBORNE for p in pts)
    rec_xy = np.array([[p.x, p.y] for p in pts])
    raw_xy = np.array([o.ground_xy for o in obs])
    raw_lat = lateral_error_to_line(raw_xy, gt[0, :2], gt[-1, :2])
    lat_err = lateral_error_to_line(rec_xy, gt[0, :2], gt[-1, :2])
    assert np.max(lat_err) < 2.0
    assert np.max(lat_err) < np.max(raw_lat) * 0.25
    assert float(np.max(lateral_error_to_line(rec_xy, rec_xy[0], rec_xy[-1]))) < 1e-6


def test_real_match_low_effective_gravity_and_decel():
    """Long flight with drag slowdown + low effective gravity (like test1.mp4 f191..254)."""
    rng = np.random.default_rng(42)
    fps = 25.0
    dur = 2.52
    n = int(round(dur * fps)) + 1
    K, R, t = make_broadcast_camera(cam_pos=(-1.8, 73.7, -17.5), look_at=(0.0, 0.0, 0.0), focal=1060.0)
    H = homography_from_camera(K, R, t)

    obs = []
    gt = []
    p0 = np.array([-29.4, 9.5, 0.0])
    p1 = np.array([11.2, 8.8, 0.0])
    g_eff = 5.9
    c = 0.30
    for i in range(n):
        tau = i / fps
        u = tau / dur
        s = u + c * u * (1.0 - u)
        vz = -0.5 * g_eff * dur
        p = np.array([
            p0[0] + (p1[0] - p0[0]) * s,
            p0[1] + (p1[1] - p0[1]) * s,
            vz * tau + 0.5 * g_eff * tau * tau,
        ])
        uv = project_3d_to_pixel(p, K, R, t) + rng.normal(0.0, 0.8, size=2)
        gxy = pixel_to_ground(float(uv[0]), float(uv[1]), K, R, t)
        obs.append(BallFrameObs(
            frame_idx=i, pixel_uv=(float(uv[0]), float(uv[1])),
            ground_xy=(float(gxy[0]), float(gxy[1])), K=K, R=R, t=t, H=H,
        ))
        gt.append(p)
    gt = np.asarray(gt)

    raw_xy = np.array([o.ground_xy for o in obs])
    raw_drift = float(np.max(lateral_error_to_line(raw_xy, p0[:2], p1[:2])))
    assert raw_drift > 20.0

    _, pts = run_reconstructor(obs, fps=fps)
    assert all(p.mode == MODE_AIRBORNE for p in pts)
    rec_xyz = np.array([[p.x, p.y, p.z] for p in pts])
    rec_drift = float(np.max(lateral_error_to_line(rec_xyz[:, :2], p0[:2], p1[:2])))
    rec_self_curve = float(np.max(lateral_error_to_line(rec_xyz[:, :2], rec_xyz[0, :2], rec_xyz[-1, :2])))
    assert rec_drift < 2.2
    assert rec_drift < raw_drift * 0.12
    assert rec_self_curve < 1e-6
    assert float(np.sqrt(np.mean((rec_xyz[:, 2] - gt[:, 2]) ** 2))) < 0.45


def test_multi_segment_kick_and_bounce():
    """Detect kick/bounce discontinuities and reconstruct each flight independently."""
    fps = 25.0
    # First flight: 1.4 s arc landing at (6, 4, 0)
    T1 = 1.4
    obs1, _ = simulate_parabola((-15.0, 4.0, 0.0), (15.0, 0.0, -0.5 * GRAVITY_MPS2 * T1),
                                fps=fps, duration_s=T1, start_frame=0)
    # Second bounce: 0.9 s smaller hop starting right after landing (exclude duplicate frame)
    T2 = 0.9
    obs2, _ = simulate_parabola((6.0, 4.0, 0.0), (10.0, 2.0, -0.5 * GRAVITY_MPS2 * T2),
                                fps=fps, duration_s=T2, start_frame=len(obs1) - 1)
    combined = obs1 + obs2[1:]

    splits = find_split_indices(combined, fps, Ball3DConfig())
    assert len(splits) >= 2
    assert any(abs(s - (len(obs1) - 1)) <= 2 for s in splits[1:])

    recon, pts = run_reconstructor(combined, fps=fps)
    assert len(pts) == len(combined)
    assert len(recon.airborne_segments_seen) >= 2


def test_interpolates_mid_flight_detection_dropout():
    """Missing detections during an airborne arc are filled along the 3D parabola."""
    fps = 25.0
    T = 1.6
    obs, gt = simulate_parabola((-16.0, 6.0, 0.0), (20.0, 0.0, -0.5 * GRAVITY_MPS2 * T),
                                fps=fps, duration_s=T)
    drop_indices = set(range(18, 23))  # 5-frame detector dropout mid-air
    obs_with_gaps = []
    for o in obs:
        if o.frame_idx in drop_indices:
            obs_with_gaps.append(BallFrameObs(
                frame_idx=o.frame_idx, pixel_uv=None, ground_xy=None,
                K=o.K, R=o.R, t=o.t, H=o.H, calib_valid=True,
            ))
        else:
            obs_with_gaps.append(o)

    _, pts = run_reconstructor(obs_with_gaps, fps=fps)
    for idx in drop_indices:
        pt = pts[idx]
        assert pt.mode == MODE_AIRBORNE
        assert pt.observed is False
        err = float(np.linalg.norm(np.array([pt.x, pt.y, pt.z]) - gt[idx]))
        assert err < 0.25


def test_panning_ptz_camera_long_ball():
    """Per-frame camera motion (panning PTZ) is handled accurately."""
    rng = np.random.default_rng(99)
    fps = 25.0
    T = 1.8

    def pan_cam(frame_idx):
        look_x = -12.0 + 0.55 * frame_idx
        return make_broadcast_camera(cam_pos=(0.0, 58.0, -20.0), look_at=(look_x, 0.0, 0.0))

    obs, gt = simulate_parabola(
        (-22.0, 5.0, 0.0), (24.0, -2.0, -0.5 * GRAVITY_MPS2 * T),
        fps=fps, duration_s=T, noise_px=0.8, rng=rng, cam_fn=pan_cam,
    )
    _, pts = run_reconstructor(obs, fps=fps)
    assert all(p.mode == MODE_AIRBORNE for p in pts)
    rec_xyz = np.array([[p.x, p.y, p.z] for p in pts])
    rmse_3d = float(np.sqrt(np.mean(np.sum((rec_xyz - gt) ** 2, axis=1))))
    assert rmse_3d < 1.0


def test_homography_only_falls_back_gracefully():
    """Without camera K/R/t, homography-only input returns MODE_GROUND without error."""
    K, R, t = make_broadcast_camera()
    H = homography_from_camera(K, R, t)
    obs = [
        BallFrameObs(frame_idx=i, pixel_uv=(480.0 + i * 5.0, 300.0 - i),
                     ground_xy=None, K=None, R=None, t=None, H=H)
        for i in range(15)
    ]
    _, pts = run_reconstructor(obs, fps=25.0)
    assert len(pts) == 15
    assert all(p.mode == MODE_GROUND and p.z == 0.0 for p in pts)


def test_solver_speed_is_lightweight():
    """One segment fit should run in well under 25 ms on CPU."""
    rng = np.random.default_rng(3)
    fps = 25.0
    T = 1.8
    obs, _ = simulate_parabola(
        (-20.0, 6.0, 0.0), (22.0, 0.0, -0.5 * GRAVITY_MPS2 * T),
        fps=fps, duration_s=T, noise_px=0.8, rng=rng,
    )
    cfg = Ball3DConfig()
    # Warm up
    fit_parabola_3d(obs, fps, cfg)
    start = time.perf_counter()
    runs = 10
    for _ in range(runs):
        air = fit_parabola_3d(obs, fps, cfg)
        grd = fit_ground_motion(obs, fps, cfg)
        assert air is not None and grd is not None
    per_fit_ms = (time.perf_counter() - start) * 1000.0 / runs
    assert per_fit_ms < 25.0, f"expected lightweight fit (<25 ms), got {per_fit_ms:.1f} ms"
