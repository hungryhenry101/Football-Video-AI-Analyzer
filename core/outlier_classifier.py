"""Classify colour outliers as goalkeepers or referees.

Only outliers reach this module.
Outfield players are references for relative depth.

For each goal:
1. Take one team's outfield players on that side.
2. Count how many are farther from the goal than the track.
3. Depth is that fraction.
4. Repeat for the other team, keeping the larger value.

A goalkeeper is usually deep near their own goal. A referee is usually
shallower, often near the centre circle.
"""

from __future__ import annotations

import math

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

from core.log import TRACE, get_logger

logger = get_logger(__name__)

PITCH_LENGTH = 105.0

GOALKEEPER = "goalkeeper"
REFEREE = "referee"

ROLE_WINDOW = 60
ROLE_MIN_OBSERVATIONS = 4
ROLE_HANDOVER_MIN_OBSERVATIONS = 3
REFEREE_MIN_OBSERVATIONS = 12
ROLE_FORGET_UPDATES = 200
ROLE_MIN_REFERENCE_PLAYERS = 4

GOALKEEPER_MAX_LATERAL = 22.0    # metres from the goal centre
GOALKEEPER_LATERAL_FRACTION = 0.70
GOALKEEPER_DEPTH = 0.65          # deeper than this fraction of a team's outfield players
GOALKEEPER_KEEP_DEPTH = 0.40     # below this the keeper role is released
GOALKEEPER_CANDIDATE_MARGIN = 0.15  # only tracks close to the deepest count as keepers
GOALKEEPER_HANDOVER_DEPTH = 0.55
GOALKEEPER_SWITCH_MARGIN = 0.10
GOALKEEPER_SWITCH_DISTANCE_RATIO = 0.85
GOALKEEPER_SWITCH_GRACE = 3
GOALKEEPER_HANDOVER_GAP = 30
REFEREE_CROSS_FRACTION = 0.25
CROSS_HALF_MARGIN = 2.0
REFEREE_PROMOTE_DEPTH = 0.95


class _GoalEvidence(NamedTuple):
    depth: dict[int, float]       # end -> mean fraction of players farther from that goal
    mean_distance: dict[int, float]
    lateral_fraction: float
    cross_fraction: float


class _RoleSample(NamedTuple):
    depth_right: float
    depth_left: float
    distance_right: float
    distance_left: float
    lateral_clear: bool
    x: float


@dataclass
class _RoleState:
    window: deque = field(default_factory=lambda: deque(maxlen=ROLE_WINDOW))
    role: str | None = None
    end: int = 0
    updates_since_seen: int = 0
    had_role: bool = False


class OutlierClassifier:
    """Classify outlier tracks as goalkeepers or referees.

    A keeper is deep near one goal. A referee is shallower, often central.
    Each goal is judged independently. At most one keeper is reported per goal.
    """

    def __init__(
        self,
        pitch_length: float = PITCH_LENGTH,
        pitch_width: float = 68.0,
    ):
        self.pitch_length = float(pitch_length)
        self.pitch_width = float(pitch_width)
        self.max_lateral = min(
            GOALKEEPER_MAX_LATERAL, self.pitch_width / 2 - 5.0
        )
        self._states: dict[int, _RoleState] = {}

    def reset(self) -> None:
        self._states.clear()

    def update(self, positions, outlier_ids, team_groups):
        """Update role evidence.

        ``team_groups`` holds the outfield ids of each team.
        """
        positions = {
            int(tid): (float(point[0]), float(point[1]))
            for tid, point in positions.items()
        }
        observed_outliers = {int(tid) for tid in outlier_ids} & positions.keys()
        references = [
            [positions[tid] for tid in group if tid in positions]
            for group in team_groups
        ]
        references = [
            group for group in references
            if len(group) >= ROLE_MIN_REFERENCE_PLAYERS
        ]

        for tid, point in positions.items():
            state = self._states.get(tid)
            if state is None:
                state = self._states[tid] = _RoleState()
            state.updates_since_seen = 0
            if references and (tid in observed_outliers or state.role is not None):
                state.window.append(self._sample(point, references))

        for tid, state in self._states.items():
            if tid not in positions:
                state.updates_since_seen += 1

        evidence = {
            tid: self._evidence(state.window)
            for tid, state in self._states.items()
            if len(state.window) >= ROLE_HANDOVER_MIN_OBSERVATIONS
        }

        self._release_shallow_goalkeepers(evidence)
        self._select_goalkeepers(evidence)
        self._select_referees(evidence, observed_outliers)

        if logger.isEnabledFor(TRACE):
            for tid, stats in sorted(evidence.items()):
                logger.trace(
                    "role: id=%s n=%d depth(R=%.2f L=%.2f) distance(R=%.1f L=%.1f) "
                    "lateral=%.2f cross=%.2f role=%s",
                    tid, len(self._states[tid].window),
                    stats.depth[1], stats.depth[-1],
                    stats.mean_distance[1], stats.mean_distance[-1],
                    stats.lateral_fraction, stats.cross_fraction,
                    self._states[tid].role,
                )

        roles = {
            tid: state.role
            for tid, state in self._states.items()
            if state.role is not None
        }
        self._forget_old_tracks()
        return roles

    def _sample(self, point, references):
        x, y = point
        depth = {1: 0.0, -1: 0.0}
        distance = {1: 0.0, -1: 0.0}
        for end in (1, -1):
            goal_x = end * self.pitch_length / 2
            distance[end] = math.hypot(x - goal_x, y)
            if end * x <= 0:
                continue
            ranks = []
            for group in references:
                side = [(px, py) for px, py in group if end * px > 0]
                if len(side) < ROLE_MIN_REFERENCE_PLAYERS:
                    continue
                ranks.append(
                    sum(math.hypot(px - goal_x, py) > distance[end]
                        for px, py in side)
                    / len(side)
                )
            if ranks:
                depth[end] = max(ranks)
        return _RoleSample(
            depth[1], depth[-1], distance[1], distance[-1],
            abs(y) <= self.max_lateral, x,
        )

    def _evidence(self, window):
        lateral = float(np.mean([s.lateral_clear for s in window]))
        xs = np.array([s.x for s in window])
        cross = float(min(
            np.mean(xs < -CROSS_HALF_MARGIN),
            np.mean(xs > CROSS_HALF_MARGIN),
        ))
        return _GoalEvidence(
            {
                1: float(np.mean([s.depth_right for s in window])),
                -1: float(np.mean([s.depth_left for s in window])),
            },
            {
                1: float(np.mean([s.distance_right for s in window])),
                -1: float(np.mean([s.distance_left for s in window])),
            },
            lateral,
            cross,
        )

    def role_history_ids(self):
        """Ids that have held a role.

        Their team votes must be stripped so they are never drawn as players.
        """
        return {tid for tid, state in self._states.items() if state.had_role}

    def _goalkeeper_candidate(self, stats, end):
        return (
            stats.cross_fraction < REFEREE_CROSS_FRACTION
            and stats.lateral_fraction >= GOALKEEPER_LATERAL_FRACTION
            and stats.depth[end] >= GOALKEEPER_DEPTH
        )

    def _handover_candidate(self, stats, end):
        return (
            stats.cross_fraction < REFEREE_CROSS_FRACTION
            and stats.lateral_fraction >= GOALKEEPER_LATERAL_FRACTION
            and stats.depth[end] >= GOALKEEPER_HANDOVER_DEPTH
        )

    def _release_shallow_goalkeepers(self, evidence):
        for tid, state in self._states.items():
            if state.role != GOALKEEPER:
                continue
            stats = evidence.get(tid)
            if stats is not None and stats.depth[state.end] < GOALKEEPER_KEEP_DEPTH:
                self._release(tid)

    def _best_depth(self, evidence, end):
        return max(
            (
                stats.depth[end]
                for tid, stats in evidence.items()
                if len(self._states[tid].window) >= ROLE_MIN_OBSERVATIONS
                and self._states[tid].updates_since_seen <= GOALKEEPER_SWITCH_GRACE
                and self._goalkeeper_candidate(stats, end)
            ),
            default=0.0,
        )

    def _competitive(self, stats, end, best_depth):
        return (
            self._goalkeeper_candidate(stats, end)
            and stats.depth[end] >= best_depth - GOALKEEPER_CANDIDATE_MARGIN
        )

    def _select_goalkeepers(self, evidence):
        for end in (1, -1):
            incumbents = [
                tid for tid, state in self._states.items()
                if state.role == GOALKEEPER and state.end == end
            ]
            handover = any(
                GOALKEEPER_SWITCH_GRACE < self._states[tid].updates_since_seen
                <= GOALKEEPER_HANDOVER_GAP
                for tid in incumbents
            )
            best_depth = self._best_depth(evidence, end)

            challenger = None
            challenger_key = None
            for tid, stats in evidence.items():
                state = self._states[tid]
                if state.role == GOALKEEPER:
                    continue
                if state.updates_since_seen > GOALKEEPER_SWITCH_GRACE:
                    continue
                is_candidate = (
                    len(state.window) >= ROLE_MIN_OBSERVATIONS
                    and self._competitive(stats, end, best_depth)
                )
                is_handover = (
                    handover
                    and len(state.window) >= ROLE_HANDOVER_MIN_OBSERVATIONS
                    and self._handover_candidate(stats, end)
                )
                if not (is_candidate or is_handover):
                    continue
                if (state.role == REFEREE and not is_handover
                        and not self._promote_referee(tid, stats, end)):
                    continue
                key = (stats.depth[end], -stats.mean_distance[end])
                if challenger_key is None or key > challenger_key:
                    challenger, challenger_key = tid, key

            if challenger is None:
                continue
            if not incumbents:
                self._commit_goalkeeper(challenger, end)
                continue

            incumbent = incumbents[0]
            for extra in incumbents[1:]:
                self._release(extra)
            incumbent_stats = evidence.get(incumbent)
            if incumbent_stats is None:
                self._release(incumbent)
                self._commit_goalkeeper(challenger, end)
                continue
            if self._states[incumbent].updates_since_seen > GOALKEEPER_SWITCH_GRACE:
                self._release(incumbent)
                self._commit_goalkeeper(challenger, end)
                continue
            challenger_stats = evidence[challenger]
            if (
                challenger_stats.depth[end]
                > incumbent_stats.depth[end] + GOALKEEPER_SWITCH_MARGIN
                or challenger_stats.mean_distance[end]
                < GOALKEEPER_SWITCH_DISTANCE_RATIO * incumbent_stats.mean_distance[end]
            ):
                self._release(incumbent)
                self._commit_goalkeeper(challenger, end)

    def _promote_referee(self, tid, stats, end):
        return (
            len(self._states[tid].window) >= ROLE_WINDOW
            and stats.depth[end] >= REFEREE_PROMOTE_DEPTH
        )

    def _select_referees(self, evidence, observed_outliers):
        best_depth = {end: self._best_depth(evidence, end) for end in (1, -1)}
        for tid in observed_outliers:
            state = self._states.get(tid)
            if state is None or state.role is not None or state.had_role:
                continue
            stats = evidence.get(tid)
            if stats is None or len(state.window) < REFEREE_MIN_OBSERVATIONS:
                continue
            if any(
                self._competitive(stats, end, best_depth[end])
                for end in (1, -1)
            ):
                continue
            state.role = REFEREE
            state.had_role = True

    def _commit_goalkeeper(self, tid, end):
        state = self._states[tid]
        state.role = GOALKEEPER
        state.end = end
        state.had_role = True

    def _release(self, tid):
        state = self._states[tid]
        state.role = None
        state.end = 0

    def _forget_old_tracks(self):
        for tid in [
            tid for tid, state in self._states.items()
            if state.updates_since_seen > ROLE_FORGET_UPDATES
        ]:
            del self._states[tid]
