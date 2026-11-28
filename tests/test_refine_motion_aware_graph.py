import numpy as np

from src.refine_gap_translation import refine_gaps
from src.refine_motion_aware_graph import refine_motion_aware_graph


def turning_trajectory(step_angle_deg, gap_distance):
    intervals = np.full(15, 0.1)
    intervals[6] = 0.3
    timestamps = np.concatenate(([0.0], np.cumsum(intervals)))
    poses = [np.eye(4)]
    angle = np.radians(step_angle_deg)
    rotation = np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)],
    ])
    for index in range(15):
        step = np.eye(4)
        step[:3, :3] = rotation
        step[0, 3] = gap_distance if index == 6 else 1.0
        poses.append(poses[-1] @ step)
    poses = np.stack(poses)
    adjacent = np.linalg.solve(poses[:-1], poses[1:])
    skips = adjacent[:-1] @ adjacent[1:]
    skips[:, 0, 3] -= 0.2
    return poses, skips, timestamps


def test_high_turning_and_gap_disagreement_falls_back_to_local_bridge():
    poses, skips, timestamps = turning_trajectory(4.0, 5.0)
    expected, _ = refine_gaps(poses, timestamps, 0.1)
    refined, diagnostics = refine_motion_aware_graph(
        poses, skips, timestamps, 0.1
    )

    assert diagnostics["graph"]["accepted"]
    assert diagnostics["turning_risk"]
    assert diagnostics["gap_risk"]
    assert diagnostics["risk_fallback"]
    assert diagnostics["selected_mode"] == "local_gap_reanchor_risk_fallback"
    np.testing.assert_allclose(refined, expected["gap_guard_reanchored"])


def test_fallback_requires_both_turning_and_gap_risk():
    poses, skips, timestamps = turning_trajectory(1.0, 5.0)
    _, diagnostics = refine_motion_aware_graph(
        poses, skips, timestamps, 0.1
    )

    assert diagnostics["graph"]["accepted"]
    assert not diagnostics["turning_risk"]
    assert diagnostics["gap_risk"]
    assert not diagnostics["risk_fallback"]
    assert diagnostics["selected_mode"] == "graph_plus_gap_reanchor"


def test_clean_high_turning_motion_keeps_the_graph():
    poses, skips, timestamps = turning_trajectory(4.0, 3.0)
    timestamps = np.arange(len(poses)) * 0.1
    _, diagnostics = refine_motion_aware_graph(
        poses, skips, timestamps, 0.1
    )

    assert diagnostics["graph"]["accepted"]
    assert diagnostics["turning_risk"]
    assert not diagnostics["gap_risk"]
    assert not diagnostics["risk_fallback"]

