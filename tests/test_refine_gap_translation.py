import numpy as np

from src.refine_gap_translation import refine_gaps


def trajectory_from_steps(steps):
    poses = [np.eye(4)]
    for step in steps:
        poses.append(poses[-1] @ step)
    return np.stack(poses)


def make_step(translation, rotation_deg=0.0):
    step = np.eye(4)
    angle = np.radians(rotation_deg)
    step[:3, :3] = np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)],
    ])
    step[:3, 3] = translation
    return step


def test_6dof_guard_only_changes_eligible_gap():
    steps = np.stack([
        make_step([1.0, 0.0, 0.0], 3.0),
        make_step([2.0, 0.0, 0.0], 1.0),
        make_step([1.0, 0.0, 0.0], 3.0),
    ])
    poses = trajectory_from_steps(steps)
    time_s = np.array([0.0, 0.1, 0.3, 0.4])

    output, diagnostics = refine_gaps(
        poses, time_s, nominal_period=0.1, gap_factor=1.5,
        rotation_bridge_min_deg=5.0,
    )
    refined_steps = np.linalg.solve(output["gap_guard_6dof"][:-1],
                                    output["gap_guard_6dof"][1:])

    np.testing.assert_allclose(refined_steps[[0, 2]], steps[[0, 2]], atol=1e-12)
    assert len(diagnostics) == 1
    assert diagnostics[0][-1] == 1
    assert diagnostics[0][-3] > 5.0
    assert not np.allclose(refined_steps[1, :3, :3], steps[1, :3, :3])


def test_rotation_guard_retains_openvo_below_threshold():
    steps = np.stack([
        make_step([0.1, 0.0, 0.0], 0.2),
        make_step([0.2, 0.0, 0.0], 0.5),
        make_step([0.1, 0.0, 0.0], 0.2),
    ])
    output, diagnostics = refine_gaps(
        trajectory_from_steps(steps), np.array([0.0, 0.1, 0.3, 0.4]),
        nominal_period=0.1, gap_factor=1.5, rotation_bridge_min_deg=8.0,
    )
    refined_steps = np.linalg.solve(output["gap_guard_6dof"][:-1],
                                    output["gap_guard_6dof"][1:])

    np.testing.assert_allclose(refined_steps[1, :3, :3], steps[1, :3, :3], atol=1e-12)
    assert diagnostics[0][-1] == 0


def test_invalid_rotation_threshold_is_rejected():
    poses = np.stack([np.eye(4), np.eye(4)])
    with np.testing.assert_raises(ValueError):
        refine_gaps(poses, np.array([0.0, 0.1]), 0.1,
                    rotation_bridge_min_deg=-1.0)


def test_reanchored_guard_applies_gap_then_rejoins_openvo():
    steps = np.stack([
        make_step([0.1, 0.0, 0.0], 2.0),
        make_step([0.5, 0.1, 0.0], 1.0),
        make_step([0.1, 0.0, 0.0], 2.0),
        make_step([0.1, 0.0, 0.0], 2.0),
        make_step([0.1, 0.0, 0.0], 2.0),
    ])
    direct = trajectory_from_steps(steps)
    output, diagnostics = refine_gaps(
        direct,
        np.array([0.0, 0.1, 0.3, 0.4, 0.5, 0.6]),
        nominal_period=0.1,
        gap_factor=1.5,
        rotation_bridge_min_deg=5.0,
        recovery_s=0.2,
    )

    reanchored = output["gap_guard_reanchored"]
    np.testing.assert_allclose(reanchored[:2], direct[:2], atol=1e-12)
    np.testing.assert_allclose(
        reanchored[2], output["gap_guard_6dof"][2], atol=1e-12
    )
    np.testing.assert_allclose(reanchored[4:], direct[4:], atol=1e-12)
    assert len(diagnostics) == 1


def test_invalid_recovery_duration_is_rejected():
    poses = np.stack([np.eye(4), np.eye(4)])
    with np.testing.assert_raises(ValueError):
        refine_gaps(poses, np.array([0.0, 0.1]), 0.1, recovery_s=0.0)
