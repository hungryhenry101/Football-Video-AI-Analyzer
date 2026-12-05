"""Cluster tracked people into 2 teams

Given a list of return from ``PlayerTracker.update``: [{id, bbox, cls, conf, mask}]
as well as ``PlayerPositionFilter.update``: [{track_id: (x, y)}]

Two stages:
1. ``identify_jersey_colour`` extract a single colour from every mask
2. ``cluster_colours`` finds the two teams among those per-player colours

Colour is in CIE-Lab. Clustering uses ``a``/``b`` plus ``L`` with weight.

Players outside both team colours are left as outliers.
``OutlierClassifier`` (``core.outlier_classifier``) handles them.
"""

from __future__ import annotations

import cv2
import numpy as np
from collections import deque, defaultdict, Counter
from typing import NamedTuple

from core.log import TRACE, get_logger
from core.outlier_classifier import GOALKEEPER, REFEREE, OutlierClassifier

logger = get_logger(__name__)

PITCH_LENGTH = 105.0

TEAM_A = 0
TEAM_B = 1

PLAYER = "player"

ROLE_COLOURS = {REFEREE: (0, 255, 255), GOALKEEPER: (255, 0, 255)}
UNKNOWN_COLOUR = (128, 128, 128)

# the weight of Lightness in clustering
L_WEIGHT = 1.0 / 2.5

REF_DIST_FACTOR = 2.4 # distance from the nearest team colour, relative to the spread of the tighter team
REF_DIST_FLOOR = 25.0 # floor for ref dist

TORSO_TOP = 0.20 # head and hair
TORSO_BOTTOM = 0.55 # shorts and socks


class Assignment(NamedTuple):
    """
    Hashable, so a whole history can be voted on as-is. ``team`` is
    ``TEAM_A``/``TEAM_B``, or None for a keeper or the referee.
    """
    team: int | None
    role: str


class TeamAssigner:
    """Assign a team and a role to each tracked person.

    Args:
        min_pixels: fewest torso pixels worth clustering.
        max_samples: cap on the pixels fed to a per-player k-means.
        pitch_length, pitch_width: world pitch size in metres
    """

    def __init__(
        self,
        min_pixels: int = 30,
        max_samples: int = 1000,
        pitch_length: float = PITCH_LENGTH,
        pitch_width: float = 68.0,
    ):
        self.min_pixels = min_pixels
        self.max_samples = max_samples
        self.pitch_length = float(pitch_length)
        self.pitch_width = float(pitch_width)
        self.outlier_classifier = OutlierClassifier(pitch_length, pitch_width)

        self._kernel = np.ones((3, 3), np.uint8)
        self._criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            20,
            1.0,
        )

        self.team_colours: dict[int, np.ndarray] = {} # team -> (3,) mean [L, a, b]
        self.colour_acc: dict[int, deque] = defaultdict(lambda: deque(maxlen=20)) # id -> [LAB of each det]
        self.assign_acc: dict[int, deque] = defaultdict(lambda: deque(maxlen=20)) # id -> [Assignments of each det]
        self.voted_colours: dict[int, np.ndarray] = {} # id -> mean LAB of the history
        self.voted_assignments: dict[int, Assignment] = {} # id -> voted assignments
        self.off_pitch: set[int] = set() # ids off pitch
        logger.debug(
            "TeamAssigner: min_pixels=%d max_samples=%d L_WEIGHT=%.2f "
            "REF_DIST_FACTOR=%.1f REF_DIST_FLOOR=%.1f lateral=%.1fm",
            self.min_pixels, self.max_samples, L_WEIGHT, REF_DIST_FACTOR,
            REF_DIST_FLOOR, self.outlier_classifier.max_lateral,
        )

    # ---------------------------------------------------------------- stage 1

    def torso_lab(self, obj, frame):
        """extract LAB colour from players' torso

        Args:
            obj: the return from ``PlayerTracker.update``.
            frame: the BGR frame ``obj["bbox"]`` refers to.

        Returns:
            (N, 3) float32 CIE-Lab ``[L, a, b]``
            or None if the player is too small to read a colour from.
        """
        mask = obj.get("mask")
        if mask is None:
            logger.trace("torso: id=%s has no mask", int(obj["id"]))
            return None

        x1, y1, x2, y2 = (int(p) for p in obj["bbox"])
        h = y2 - y1
        if h <= 0 or x2 <= x1:
            return None

        top = int(TORSO_TOP * h)
        bottom = int(TORSO_BOTTOM * h)
        band = mask[top:bottom]
        if band.size == 0:
            logger.trace("torso: id=%s torso band is empty", int(obj["id"]))
            return None

        # The border must count as 0: erode's default treats everything outside
        band = cv2.erode(
            band, self._kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        torso_px = int(np.count_nonzero(band))
        if torso_px < self.min_pixels:
            logger.trace("torso: id=%s only %d torso px (min %d)",
                         int(obj["id"]), torso_px, self.min_pixels)
            return None

        crop = frame[y1 + top : y1 + bottom, x1:x2]
        if crop.shape[:2] != band.shape:
            logger.trace("torso: id=%s bbox runs off the frame", int(obj["id"]))
            return None  # bbox ran off the edge of the frame

        pixels = crop[band.astype(bool)].reshape(-1, 1, 3)
        if len(pixels) < self.min_pixels:
            logger.trace("torso: id=%s only %d usable px (min %d)",
                         int(obj["id"]), len(pixels), self.min_pixels)
            return None

        lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        return lab.astype(np.float32)

    def identify_jersey_colour(self, obj, frame):
        """Extract a single colour from a player

        Args:
            obj: the return from ``PlayerTracker.update``.
            frame: the BGR frame ``obj["bbox"]`` refers to.

        Returns:
            (3,) float32 CIE-Lab ``[L, a, b]`` — OpenCV's channel order — or
            None if the player is too small to read a colour from.
        """
        lab = self.torso_lab(obj, frame)
        if lab is None:
            return None
        colour = self._dominant_lab(lab)
        logger.trace(
            "colour: id=%s torso_px=%d lab=(%.1f, %.1f, %.1f)",
            int(obj["id"]), len(lab), colour[0], colour[1], colour[2],
        )
        return colour

    def _dominant_lab(self, lab):
        """
        The larger of two k-means clusters over (N, 3) Lab pixels.
        The split itself is on chroma only
        """
        if len(lab) < 2:
            return lab.mean(axis=0)

        if len(lab) > self.max_samples:
            rng = np.random.default_rng(0)
            lab = lab[rng.choice(len(lab), self.max_samples, replace=False)]

        labels, _ = self._kmeans(lab[:, 1:], 2, attempts=3)
        counts = np.bincount(labels, minlength=2)
        return lab[labels == counts.argmax()].mean(axis=0)

    def _kmeans(self, data, k, attempts):
        """ ``cv2.kmeans``, made reproducible """
        cv2.setRNGSeed(0)
        _, labels, centres = cv2.kmeans(
            np.ascontiguousarray(data, np.float32),
            k,
            None,
            self._criteria,
            attempts,
            cv2.KMEANS_PP_CENTERS,
        )
        return labels.ravel(), centres

    # ---------------------------------------------------------------- stage 2

    def cluster_colours(self, colours, k: int = 2):
        """K-means over one colour vector per player.
        Args:
            colours: (N, D) array, one row per player.
            k: number of clusters.
        Returns:
            ``(labels (N,), centres (k, D))``;
            With fewer than ``k`` players every player is its own cluster
        """
        data = np.ascontiguousarray(colours, dtype=np.float32)
        if len(data) < k:
            return np.arange(len(data)), data.copy()

        return self._kmeans(data, k, attempts=10)


    # ------------------------------------------------------------- per frame

    def update(self, frame, tracked_objects, on_pitch_pos):
        """With history data and new detections, re-cluster every known player.
        Args:
            frame: current frame
            tracked_objects: as returned by ``PlayerTracker.update``.
            on_pitch_pos: ``{id: (x, y)}`` world metres, by PlayerPositionFilter.update()
        Returns:
            ``{id: {"team": TEAM_A | TEAM_B | None, "role": str}}``
        """
        detected = {obj["id"] for obj in tracked_objects}
        self.off_pitch = detected - on_pitch_pos.keys()
        on_pitch = [obj for obj in tracked_objects if obj["id"] in on_pitch_pos]
        logger.debug(
            "update: %d detected, %d on pitch, %d off pitch",
            len(detected), len(on_pitch), len(self.off_pitch),
        )

        for obj in on_pitch:
            colour = self.identify_jersey_colour(obj, frame)
            if colour is None:
                continue
            self.colour_acc[obj["id"]].append(colour)
        self.team_colours = {}

        # Mean the history once here, not on every read: it is the same dict
        self.voted_colours = {
            tid: np.mean(np.stack(list(c)), axis=0).astype(np.float32)
            for tid, c in self.colour_acc.items()
        }

        ppl_on_pitch = {obj["id"] for obj in on_pitch}
        # players detected on-pitch, or not detected in this frame
        ids = [tid for tid in self.voted_colours if tid in ppl_on_pitch or tid not in detected]
        if len(ids) < 2: # one player only
            logger.debug("update: clustering skipped, %d candidate player(s)", len(ids))
            return None

        colours = np.stack([self.voted_colours[tid] for tid in ids]) # tid stands for track-id
        features = self.lab_cv2kmeans(colours)
        labels, centres = self.cluster_colours(features)
        labels, centres = self.sort_label(labels, centres, features)

        dist = np.linalg.norm(features[:, None, :] - centres[None, :, :], axis=2)
        nearest = dist.min(axis=1)

        spreads = []
        for cluster in range(len(centres)):
            members = features[labels == cluster]
            if len(members):
                spreads.append(
                    np.median(np.linalg.norm(members - centres[cluster], axis=1))
                )
        threshold = max(
            REF_DIST_FLOOR,
            REF_DIST_FACTOR * (min(spreads) if spreads else 0.0),
        )
        logger.debug(
            "update: %d players clustered; largest nearest distance %.2f, "
            "outlier threshold %.2f",
            len(ids), float(nearest.max()) if len(nearest) else 0.0, threshold,
        )

        outlier_ids = {
            int(tid) for tid, dist in zip(ids, nearest)
            if dist > threshold and tid in on_pitch_pos
        }

        team_groups = [set(), set()]
        for tid, label, dist in zip(ids, labels, nearest):
            if dist <= threshold:
                self.assign_acc[tid].append(Assignment(int(label), PLAYER))
                if tid in on_pitch_pos:
                    team_groups[int(label)].add(int(tid))

        # Keepers and referees are both colour outliers.
        # OutlierClassifier ranks them against the outfield players, not a
        # fixed distance.
        roles = self.outlier_classifier.update(
            on_pitch_pos, outlier_ids, team_groups
        )
        if outlier_ids:
            logger.debug(
                "update: outlier tracks %s, roles %s",
                sorted(outlier_ids),
                {int(tid): role for tid, role in sorted(roles.items())},
            )

        # voting the current assignments
        self.voted_assignments = {
            tid: Counter(history).most_common(1)[0][0]
            for tid, history in self.assign_acc.items() if history
        }
        # A role track must never fall back to a team colour.
        # Otherwise an id switch, or a kit that merges with a team cluster,
        # would draw the keeper/referee as a player.
        for tid in self.outlier_classifier.role_history_ids():
            self.voted_assignments.pop(tid, None)
        # Roles are already temporally filtered.
        # They override the vote instead of joining it, so the hysteresis is
        # not applied twice.
        for tid, role in roles.items():
            self.voted_assignments[tid] = Assignment(None, role)
        if logger.isEnabledFor(TRACE):
            for tid in sorted(self.voted_assignments):
                assignment = self.voted_assignments[tid]
                logger.trace("assign: id=%s team=%s role=%s",
                             int(tid), assignment.team, assignment.role)

        # Each team's jersey colour for drawing, remove L's weight
        for team in (TEAM_A, TEAM_B):
            members = [
                self.voted_colours[tid]
                for tid, a in self.voted_assignments.items()
                if a.team == team
            ]
            if members:
                self.team_colours[team] = np.mean(members, axis=0)

    # ---------------------------------------------------------------- drawing

    def draw_colour(self, tid):
        """BGR swatch for a track id. """
        assignment = self.voted_assignments.get(tid)
        if assignment is None:
            return UNKNOWN_COLOUR
        if assignment.team is not None:
            lab = self.team_colours.get(assignment.team)
            if lab is not None:
                return lab_to_bgr(lab)
        return ROLE_COLOURS.get(assignment.role, UNKNOWN_COLOUR)

    @staticmethod
    def lab_cv2kmeans(colours):
        """Clustering ``(a, b, L * L_WEIGHT)``"""
        features = np.empty_like(colours, dtype=np.float32)
        features[:, 0] = colours[:, 1]  # a
        features[:, 1] = colours[:, 2]  # b
        features[:, 2] = colours[:, 0] * L_WEIGHT  # L, weighted
        return features

    @staticmethod
    def sort_label(labels, centres, features):
        """ kmeans produces random label, so we need to sort it for binding teams.
            Team A always has lower `a`
        """
        keys = []
        for cluster in range(len(centres)):
            members = features[labels == cluster]
            keys.append(tuple(np.median(members, axis=0)) if len(members) else (np.inf,) * 3)

        order = sorted(range(len(centres)), key=lambda cluster: keys[cluster])
        remap = np.empty(len(order), dtype=int)
        remap[order] = np.arange(len(order))
        return remap[labels], centres[order]


def lab_to_bgr(lab):
    """The BGR triple a float CIE-Lab colour corresponds to.

    OpenCV's 8-bit Lab: L, a and b all span 0-255, with a = b = 128 neutral.
    """
    pixel = np.rint(np.clip(lab, 0, 255)).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0]
    return int(b), int(g), int(r)