"""Drawing and frame buffering for the ball views.

Everything here is presentation, so ``main.py`` only pushes the per-frame
state in and receives finished frames back.

The 3D reconstructor (``core/ball_3d.py``) needs a lookahead window before it
can finalize a frame, while the camera view for that frame has already been
rendered by the time the frame loop reaches it.  ``Ball3DView`` is the delay
line between the two: it holds the rendered camera frames until their
``Ball3DPoint`` arrives, draws the ball on both views, and hands each finished
pair to the caller's ``emit`` callback.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Callable, Optional

import cv2

from core.ball_3d import Ball3DConfig, Ball3DReconstructor, Ball3DPoint, ball_near_player
from core.ball_tracker import OCCLUDED
from core.broadtrack_calib import PitchGeometry

HUD_POSITION = (10, 30)
BALL_COLOUR = (0, 255, 255)  # BGR yellow


def compose_bev(template, player_dots, hud_text):
    """Static pitch image + player dots + the one-line ball HUD."""
    canvas = template.copy()
    for px, py, colour in player_dots:
        cv2.circle(canvas, (px, py), 4, colour, -1)
    cv2.putText(canvas, hud_text, HUD_POSITION, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    return canvas


def draw_tracked_ball_bev(canvas, geometry: PitchGeometry, prediction, state: str) -> None:
    """2D fallback: the tracker's ground-plane position, hollow when occluded."""
    if prediction is None:
        return
    px, py = geometry.world_to_bev_px(prediction[0], prediction[1])
    thickness = 2 if state == OCCLUDED else -1
    cv2.circle(canvas, (px, py), 5, BALL_COLOUR, thickness)


def draw_3d_ball_bev(bev_canva, geometry: PitchGeometry, pt: Ball3DPoint, trail: deque) -> None:
    """Render reconstructed ground position, trail, and height cue on BEV."""
    if pt.x is None or pt.y is None:
        trail.clear()
        return
    gx, gy = geometry.world_to_bev_px(pt.x, pt.y)
    if trail and math.hypot(gx - trail[-1][0], gy - trail[-1][1]) > 15.0 * geometry.bev_scale:
        trail.clear()
    trail.append((gx, gy))
    for i in range(1, len(trail)):
        cv2.line(bev_canva, trail[i - 1], trail[i], (180, 230, 255), 1)

    height_m = pt.height_m
    if pt.is_airborne and height_m >= 0.3:
        # True ground footprint shadow + elevated ball marker connected by drop line
        cv2.circle(bev_canva, (gx, gy), 4, (50, 50, 50), -1)
        elev_px = max(6, gy - int(round(height_m * 4.0)))
        cv2.line(bev_canva, (gx, gy), (gx, elev_px), (200, 255, 255), 1)
        color = (255, 255, 0)  # cyan-yellow for 3D airborne
        if pt.occluded:
            cv2.circle(bev_canva, (gx, elev_px), 5, color, 2)
        else:
            cv2.circle(bev_canva, (gx, elev_px), 5, color, -1)
        cv2.putText(
            bev_canva, f"{height_m:.1f}m", (gx + 7, elev_px + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
        )
    else:
        thickness = 2 if pt.occluded else -1
        cv2.circle(bev_canva, (gx, gy), 5, BALL_COLOUR, thickness)


def draw_3d_ball_cam(cam_canva, pt: Ball3DPoint) -> None:
    """Annotate 3D height and reconstructed pixel position on camera view."""
    if not pt.is_airborne or pt.pixel_uv is None:
        return
    u, v = int(round(pt.pixel_uv[0])), int(round(pt.pixel_uv[1]))
    cv2.circle(cam_canva, (u, v), 7, (255, 255, 0), 2)
    cv2.putText(
        cam_canva, f"h={pt.height_m:.1f}m", (u + 8, max(16, v - 6)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2,
    )


class Ball3DView:
    """Delay line between the frame loop and the 3D solver.

    ``emit(cam_canva, bev_canva)`` writes/shows one finished frame and returns
    ``False`` when the user asked to quit.
    """

    def __init__(
        self,
        reconstructor: Ball3DReconstructor,
        geometry: PitchGeometry,
        bev_template,
        emit: Callable[[object, object], bool],
    ):
        self._reconstructor = reconstructor
        self._geometry = geometry
        self._bev_template = bev_template
        self._emit = emit
        self._frames: deque[dict] = deque()
        self._trail: deque[tuple[int, int]] = deque(maxlen=25)

    @classmethod
    def create(cls, *, fps, buffer_s, pitch_length, pitch_width,
               geometry, bev_template, emit) -> "Ball3DView":
        """Build the reconstructor from run parameters and wrap it."""
        reconstructor = Ball3DReconstructor(
            fps=fps,
            config=Ball3DConfig(
                buffer_s=buffer_s,
                pitch_length=pitch_length,
                pitch_width=pitch_width,
            ),
        )
        return cls(reconstructor, geometry, bev_template, emit)

    @property
    def buffer_s(self) -> float:
        return self._reconstructor.config.buffer_s

    @property
    def delay_frames(self) -> int:
        return self._reconstructor.delay_frames

    def push_frame(
        self,
        *,
        frame_idx: int,
        cam_canva,
        player_dots,
        hud_text: str,
        pixel_uv: Optional[tuple[float, float]],
        conf: float,
        K,
        R,
        t,
        H,
        k1: float,
        calib_valid: bool,
        tracker_state: str,
        fallback_xy: Optional[tuple[float, float]],
        fallback_vxy: Optional[tuple[float, float]],
        player_boxes,
    ) -> bool:
        """Buffer one frame; return ``False`` when the user quit."""
        self._frames.append({
            "cam_canva": cam_canva,
            "player_dots": player_dots,
            "hud_text": hud_text,
        })
        emitted = self._reconstructor.push_frame(
            frame_idx=frame_idx,
            pixel_uv=pixel_uv,
            conf=conf,
            K=K, R=R, t=t, H=H, k1=k1,
            calib_valid=calib_valid,
            tracker_state=tracker_state,
            fallback_xy=fallback_xy,
            fallback_vxy=fallback_vxy,
            near_player=ball_near_player(pixel_uv, player_boxes),
        )
        return self._emit_ready(emitted)

    def flush(self) -> bool:
        """Emit the frames still held back at end-of-video."""
        return self._emit_ready(self._reconstructor.flush())

    def _emit_ready(self, points: list[Ball3DPoint]) -> bool:
        for point in points:
            if not self._emit_frame(point):
                return False
        return True

    def _emit_frame(self, point: Ball3DPoint) -> bool:
        item = self._frames.popleft()
        bev_canva = compose_bev(self._bev_template, item["player_dots"], item["hud_text"])
        draw_3d_ball_bev(bev_canva, self._geometry, point, self._trail)
        draw_3d_ball_cam(item["cam_canva"], point)
        return self._emit(item["cam_canva"], bev_canva)
