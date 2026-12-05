"""Goalkeeper/referee role tests, driven directly with world positions."""

from __future__ import annotations

from core.outlier_classifier import (
    GOALKEEPER,
    GOALKEEPER_SWITCH_GRACE,
    REFEREE,
    ROLE_FORGET_UPDATES,
    ROLE_HANDOVER_MIN_OBSERVATIONS,
    ROLE_MIN_OBSERVATIONS,
    ROLE_WINDOW,
    OutlierClassifier,
)

# Two teams of outfield players used as the relative-depth reference. Their
# distances to the right goal run from 9 m to 98 m.
TEAM_A = {
    100: (44.0, -5.0), 101: (40.0, 8.0), 102: (34.0, -12.0),
    103: (28.0, 2.0), 104: (20.0, -8.0), 105: (12.0, 12.0),
    106: (0.0, -18.0), 107: (-15.0, 5.0), 108: (-30.0, -10.0),
    109: (-40.0, 15.0), 110: (-20.0, 0.0), 111: (-5.0, -12.0),
}
TEAM_B = {
    200: (46.0, 5.0), 201: (38.0, -6.0), 202: (30.0, 10.0),
    203: (22.0, -3.0), 204: (14.0, 6.0), 205: (2.0, -10.0),
    206: (-12.0, 14.0), 207: (-25.0, -5.0), 208: (-35.0, 8.0),
    209: (-45.0, -12.0), 210: (-18.0, 2.0), 211: (-8.0, 12.0),
}
REFERENCE = {**TEAM_A, **TEAM_B}
TEAM_GROUPS = [set(TEAM_A), set(TEAM_B)]


def update(classifier, positions, outlier_ids):
    return classifier.update(
        {**REFERENCE, **positions}, set(outlier_ids), TEAM_GROUPS
    )


def run_updates(classifier, positions, outlier_ids, updates):
    roles = {}
    for _ in range(updates):
        roles = update(classifier, positions, outlier_ids)
    return roles


def role_of(classifier, tid):
    return classifier._states[tid].role


def test_referee_at_centre_circle_never_becomes_goalkeeper():
    classifier = OutlierClassifier()
    roles = run_updates(classifier, {1: (21.0, 3.0)}, {1}, 40)
    assert roles == {1: REFEREE}


def test_referee_returns_to_referee_when_keeper_is_back():
    classifier = OutlierClassifier()
    run_updates(classifier, {1: (21.0, 3.0)}, {1}, 40)

    positions = {1: (21.0, 3.0), 2: (49.0, 7.0)}
    roles = run_updates(classifier, positions, set(positions), 10)

    assert roles[1] == REFEREE
    assert roles[2] == GOALKEEPER


def test_assistant_referee_on_the_touchline_is_not_a_keeper():
    classifier = OutlierClassifier()
    roles = run_updates(classifier, {3: (39.5, 34.5)}, {3}, 40)
    assert roles == {3: REFEREE}


def test_keeper_needs_sustained_evidence():
    classifier = OutlierClassifier()
    for _ in range(ROLE_MIN_OBSERVATIONS - 1):
        assert update(classifier, {4: (49.0, 6.0)}, {4}) == {}

    assert update(classifier, {4: (49.0, 6.0)}, {4}) == {4: GOALKEEPER}


def test_both_goals_can_have_a_keeper():
    classifier = OutlierClassifier()
    positions = {10: (50.0, 6.0), 11: (-50.0, -6.0)}

    roles = run_updates(classifier, positions, set(positions), 10)

    assert roles[10] == GOALKEEPER
    assert roles[11] == GOALKEEPER
    assert classifier._states[10].end == 1
    assert classifier._states[11].end == -1


def test_only_one_keeper_per_goal():
    classifier = OutlierClassifier()
    positions = {20: (49.0, 7.0), 21: (49.5, 8.0)}

    roles = run_updates(classifier, positions, set(positions), 20)

    assert sum(role == GOALKEEPER for role in roles.values()) == 1
    assert sum(role == REFEREE for role in roles.values()) == 0


def test_keeper_at_the_penalty_arc_is_still_a_keeper():
    classifier = OutlierClassifier()
    roles = run_updates(classifier, {22: (31.5, 0.0)}, {22}, 20)
    assert roles == {22: GOALKEEPER}


def test_referee_farther_out_stays_a_referee():
    classifier = OutlierClassifier()
    roles = run_updates(classifier, {23: (22.5, -9.0)}, {23}, 40)
    assert roles == {23: REFEREE}


def test_depth_is_relative_not_absolute():
    # Everyone is pushed up; the keeper is 35 m from his goal, but still the
    # deepest player, so he is a keeper without any distance limit.
    team = {100: (5.0, 0.0), 101: (0.0, 10.0), 102: (-5.0, -8.0),
            103: (10.0, 5.0), 104: (2.0, -3.0), 105: (-2.0, 6.0),
            106: (8.0, -4.0)}
    classifier = OutlierClassifier()
    positions = {**team, 1: (17.5, 0.0)}

    roles = {}
    for _ in range(10):
        roles = classifier.update(positions, {1}, [set(team)])

    assert roles[1] == GOALKEEPER


def test_new_track_takes_over_after_id_switch():
    classifier = OutlierClassifier()
    run_updates(classifier, {30: (49.0, 7.0)}, {30}, 12)
    assert role_of(classifier, 30) == GOALKEEPER

    roles = {}
    for _ in range(ROLE_MIN_OBSERVATIONS):
        roles = update(classifier, {31: (49.2, 7.2)}, {31})
        assert roles.get(31) != REFEREE

    assert roles[31] == GOALKEEPER
    assert role_of(classifier, 30) is None


def test_outfield_player_near_goal_is_not_a_keeper():
    classifier = OutlierClassifier()
    roles = run_updates(classifier, {40: (49.0, 7.0)}, set(), 40)
    assert roles == {}


def test_keeper_survives_a_brief_excursion():
    classifier = OutlierClassifier()
    run_updates(classifier, {50: (49.0, 7.0)}, {50}, 20)
    assert role_of(classifier, 50) == GOALKEEPER

    for _ in range(10):
        roles = update(classifier, {50: (5.0, 2.0)}, {50})

    assert roles.get(50) == GOALKEEPER


def test_keeper_is_released_when_no_longer_deep():
    classifier = OutlierClassifier()
    run_updates(classifier, {500: (49.0, 7.0)}, {500}, 20)
    assert role_of(classifier, 500) == GOALKEEPER

    # A full window at the centre: the relative depth collapses, so the role
    # is released; the track never falls back to a referee or a team.
    roles = {}
    for _ in range(ROLE_WINDOW + 1):
        roles = update(classifier, {500: (10.0, 5.0)}, {500})

    assert role_of(classifier, 500) is None
    assert roles.get(500) is None
    assert 500 in classifier.role_history_ids()


def test_unseen_keeper_keeps_his_role_until_the_track_is_forgotten():
    classifier = OutlierClassifier()
    run_updates(classifier, {51: (49.0, 7.0)}, {51}, 20)

    for _ in range(ROLE_FORGET_UPDATES - 1):
        roles = update(classifier, {}, set())
    assert roles.get(51) == GOALKEEPER

    for _ in range(2):
        update(classifier, {}, set())
    assert 51 not in classifier._states


def test_superseded_keeper_is_never_drawn_as_a_player():
    classifier = OutlierClassifier()
    run_updates(classifier, {52: (49.0, 7.0)}, {52}, 12)

    for _ in range(ROLE_MIN_OBSERVATIONS):
        roles = update(classifier, {53: (49.2, 7.2)}, {53})
    assert roles[53] == GOALKEEPER
    assert role_of(classifier, 52) is None
    assert 52 in classifier.role_history_ids()


def test_referee_role_is_permanent_when_the_kit_matches_a_team():
    classifier = OutlierClassifier()
    run_updates(classifier, {60: (0.0, 0.0)}, {60}, 20)
    assert role_of(classifier, 60) == REFEREE

    for _ in range(100):
        roles = update(classifier, {60: (0.0, 20.0)}, set())

    assert roles.get(60) == REFEREE


def test_referee_can_be_promoted_only_on_strong_goal_evidence():
    classifier = OutlierClassifier()
    run_updates(classifier, {70: (10.0, 0.0)}, {70}, 20)
    assert role_of(classifier, 70) == REFEREE

    for _ in range(ROLE_WINDOW):
        update(classifier, {70: (32.0, 0.0)}, {70})
    assert role_of(classifier, 70) == REFEREE

    for _ in range(ROLE_WINDOW + 1):
        roles = update(classifier, {70: (46.0, 3.0)}, {70})
    assert roles[70] == GOALKEEPER


def test_dead_keeper_track_is_not_relabelled():
    classifier = OutlierClassifier()
    run_updates(classifier, {1: (49.0, 7.0)}, {1}, 12)
    assert role_of(classifier, 1) == GOALKEEPER

    roles = {}
    for _ in range(40):
        roles = update(classifier, {2: (21.0, 3.0)}, {2})

    assert roles[2] == REFEREE
    assert roles.get(1) == GOALKEEPER
    assert 1 in classifier.role_history_ids()


def test_keeper_survives_a_short_detection_gap():
    classifier = OutlierClassifier()
    run_updates(classifier, {61: (49.0, 7.0)}, {61}, 20)

    roles = {}
    for _ in range(10):
        roles = update(classifier, {}, set())

    assert roles.get(61) == GOALKEEPER


def test_lateral_limit_is_clipped_on_a_narrow_pitch():
    classifier = OutlierClassifier(pitch_length=90.0, pitch_width=44.0)

    assert classifier.max_lateral < 22.0
    roles = run_updates(classifier, {70: (40.0, 21.0)}, {70}, 40)

    assert roles == {70: REFEREE}


def test_keeper_roaming_outside_the_box_is_still_a_keeper():
    classifier = OutlierClassifier()
    roles = {}
    for i in range(20):
        point = (-49.0, 5.0) if i % 2 == 0 else (-22.0, 5.0)
        roles = update(classifier, {1: point}, {1})

    assert roles == {1: GOALKEEPER}


def test_id_switch_to_a_roaming_keeper_still_binds():
    classifier = OutlierClassifier()
    run_updates(classifier, {30: (-49.0, 5.0)}, {30}, 20)
    assert role_of(classifier, 30) == GOALKEEPER

    roles = {}
    for i in range(20):
        point = (-49.0, 5.0) if i % 2 == 0 else (-22.0, 5.0)
        roles = update(classifier, {31: point}, {31})
        assert roles.get(31) != REFEREE

    assert roles[31] == GOALKEEPER
    assert role_of(classifier, 30) is None


def test_id_switch_handover_allows_a_track_a_little_farther_out():
    classifier = OutlierClassifier()
    run_updates(classifier, {40: (-49.0, 5.0)}, {40}, 20)
    assert role_of(classifier, 40) == GOALKEEPER

    roles = {}
    for _ in range(10):
        roles = update(classifier, {41: (-23.0, 5.0)}, {41})

    assert roles[41] == GOALKEEPER


def test_handover_does_not_promote_the_referee_from_the_centre_circle():
    classifier = OutlierClassifier()
    run_updates(classifier, {50: (-49.0, 5.0)}, {50}, 20)

    roles = {}
    for _ in range(40):
        roles = update(classifier, {51: (21.0, 3.0)}, {51})

    assert roles[51] == REFEREE
    assert role_of(classifier, 50) == GOALKEEPER


def test_handover_binds_a_replacement_keeper_without_the_full_window():
    classifier = OutlierClassifier()
    run_updates(classifier, {60: (-49.0, 5.0)}, {60}, 20)

    updates = max(ROLE_HANDOVER_MIN_OBSERVATIONS, GOALKEEPER_SWITCH_GRACE + 1)
    roles = {}
    for _ in range(updates):
        roles = update(classifier, {61: (-49.0, 5.0)}, {61})

    assert roles[61] == GOALKEEPER
    assert role_of(classifier, 60) is None
