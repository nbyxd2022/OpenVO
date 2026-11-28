import numpy as np

from src.refine_cycle_graph import _solve_pentadiagonal, refine_cycle_graph


def trajectory(step_lengths):
    poses = [np.eye(4)]
    for length in step_lengths:
        step = np.eye(4)
        step[0, 3] = length
        poses.append(poses[-1] @ step)
    return np.stack(poses)


def skip_transforms(lengths):
    edges = np.tile(np.eye(4), (len(lengths), 1, 1))
    edges[:, 0, 3] = lengths
    return edges


def position_rmse(poses, truth):
    return np.sqrt(np.mean(np.square(poses[:, 0, 3] - truth[:, 0, 3])))


def test_coherent_skip_edges_reduce_systematic_translation_drift():
    truth = trajectory(np.ones(11))
    direct = trajectory(np.full(11, 1.1))
    refined, diagnostics = refine_cycle_graph(
        direct,
        skip_transforms(np.full(10, 2.0)),
        np.arange(12) * 0.1,
        0.1,
    )

    assert diagnostics["accepted"]
    assert diagnostics["coherence"] > 0.99
    assert position_rmse(refined, truth) < position_rmse(direct, truth)
    np.testing.assert_allclose(refined[:, :3, :3], direct[:, :3, :3])
    np.testing.assert_allclose(refined[0], direct[0])


def test_incoherent_cycles_fall_back_to_openvo_exactly():
    direct = trajectory(np.ones(11))
    residuals = np.tile(np.array([-0.2, 0.2]), 5)
    refined, diagnostics = refine_cycle_graph(
        direct,
        skip_transforms(2.0 + residuals),
        np.arange(12) * 0.1,
        0.1,
    )

    assert not diagnostics["accepted"]
    assert diagnostics["coherence"] < 1e-12
    np.testing.assert_array_equal(refined, direct)


def test_skip_edges_crossing_a_gap_are_excluded():
    direct = trajectory(np.ones(6))
    timestamps = np.array([0.0, 0.1, 0.2, 0.4, 0.5, 0.6, 0.7])
    refined, diagnostics = refine_cycle_graph(
        direct,
        skip_transforms(np.full(5, 1.8)),
        timestamps,
        0.1,
        min_regular_edges=1,
    )

    assert diagnostics["accepted"]
    assert diagnostics["regular_skip_edges"] == 3
    assert np.isfinite(refined).all()


def test_invalid_timestamps_are_rejected():
    direct = trajectory(np.ones(3))
    with np.testing.assert_raises(ValueError):
        refine_cycle_graph(
            direct,
            skip_transforms(np.ones(2)),
            np.array([0.0, 0.1, 0.1, 0.3]),
            0.1,
        )


def test_tangent_projection_suppresses_lateral_skip_corrections():
    direct = np.tile(np.eye(4), (12, 1, 1))
    direct[:, 2, 3] = np.arange(12)
    skips = np.tile(np.eye(4), (10, 1, 1))
    skips[:, 0, 3] = 0.2
    skips[:, 2, 3] = 2.0

    isotropic, isotropic_diagnostics = refine_cycle_graph(
        direct, skips, np.arange(12) * 0.1, 0.1
    )
    tangent, tangent_diagnostics = refine_cycle_graph(
        direct, skips, np.arange(12) * 0.1, 0.1, normal_gain=0.0
    )

    assert isotropic_diagnostics["accepted"]
    assert tangent_diagnostics["accepted"]
    assert np.max(np.abs(isotropic[:, 0, 3])) > 0.01
    np.testing.assert_allclose(tangent[:, 0, 3], 0.0, atol=1e-10)
    np.testing.assert_allclose(tangent[:, 2, 3], direct[:, 2, 3], atol=1e-10)


def test_normal_gain_is_bounded():
    direct = trajectory(np.ones(3))
    with np.testing.assert_raises(ValueError):
        refine_cycle_graph(
            direct,
            skip_transforms(np.full(2, 2.0)),
            np.arange(4) * 0.1,
            0.1,
            normal_gain=1.1,
        )


def test_pentadiagonal_solver_matches_dense_reference():
    rng = np.random.default_rng(7)
    count = 40
    lower = np.zeros((count, count))
    lower[np.arange(count), np.arange(count)] = 2.0 + rng.random(count)
    lower[np.arange(1, count), np.arange(count - 1)] = rng.uniform(
        -0.2, 0.2, count - 1
    )
    lower[np.arange(2, count), np.arange(count - 2)] = rng.uniform(
        -0.1, 0.1, count - 2
    )
    matrix = lower @ lower.T
    right_hand_side = rng.normal(size=(count, 3))
    lower_one = np.concatenate(([0.0], np.diag(matrix, -1)))
    lower_two = np.concatenate(([0.0, 0.0], np.diag(matrix, -2)))

    actual = _solve_pentadiagonal(
        np.diag(matrix), lower_one, lower_two, right_hand_side
    )
    expected = np.linalg.solve(matrix, right_hand_side)

    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
