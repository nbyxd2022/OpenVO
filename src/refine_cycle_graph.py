"""Frozen-OpenVO multi-edge consistency refinement.

The released adjacent trajectory remains the primary estimate.  Redundant
two-step OpenVO predictions are admitted only on regular (non-gap) intervals and
only when their cycle residuals have a coherent direction.  Accepted skip edges
refine global positions with robust weighted least squares; rotations and the
first pose are preserved exactly.
"""

import numpy as np


def _validate_transform_array(name, values, length):
    values = np.asarray(values, dtype=float)
    if values.shape != (length, 4, 4) or not np.isfinite(values).all():
        raise ValueError(f"{name} must have shape ({length}, 4, 4) and be finite")
    if not np.allclose(values[:, 3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
        raise ValueError(f"{name} must contain homogeneous transforms")
    return values


def _solve_pentadiagonal(diagonal, lower_one, lower_two, right_hand_side):
    """Solve a symmetric positive-definite system with half-bandwidth two."""
    count = len(diagonal)
    cholesky_diagonal = np.empty(count)
    cholesky_one = np.zeros(count)
    cholesky_two = np.zeros(count)
    for index in range(count):
        if index >= 2:
            cholesky_two[index] = (
                lower_two[index] / cholesky_diagonal[index - 2]
            )
        if index >= 1:
            cross = (
                cholesky_two[index] * cholesky_one[index - 1]
                if index >= 2
                else 0.0
            )
            cholesky_one[index] = (
                lower_one[index] - cross
            ) / cholesky_diagonal[index - 1]
        pivot = (
            diagonal[index]
            - cholesky_one[index] ** 2
            - cholesky_two[index] ** 2
        )
        if not np.isfinite(pivot) or pivot <= 1e-12:
            raise np.linalg.LinAlgError("Position graph is not positive definite")
        cholesky_diagonal[index] = np.sqrt(pivot)

    intermediate = np.empty_like(right_hand_side)
    for index in range(count):
        value = right_hand_side[index].copy()
        if index >= 1:
            value -= cholesky_one[index] * intermediate[index - 1]
        if index >= 2:
            value -= cholesky_two[index] * intermediate[index - 2]
        intermediate[index] = value / cholesky_diagonal[index]

    solution = np.empty_like(right_hand_side)
    for index in range(count - 1, -1, -1):
        value = intermediate[index].copy()
        if index + 1 < count:
            value -= cholesky_one[index + 1] * solution[index + 1]
        if index + 2 < count:
            value -= cholesky_two[index + 2] * solution[index + 2]
        solution[index] = value / cholesky_diagonal[index]
    return solution


def _solve_positions(initial, measurements, skip_weight, robust_scale, iterations):
    node_count = len(initial)
    sources = np.asarray([item[0] for item in measurements], dtype=int)
    destinations = np.asarray([item[1] for item in measurements], dtype=int)
    if np.any(destinations <= sources) or np.any(destinations - sources > 2):
        raise ValueError("The banded position solver supports one- and two-step edges")
    targets = np.asarray([
        initial[source, :3, :3] @ transform[:3, 3]
        for source, _, transform, _ in measurements
    ])
    base_weights = np.asarray([
        skip_weight if is_skip else 1.0
        for _, _, _, is_skip in measurements
    ])
    destination_indices = destinations - 1
    source_present = sources > 0
    source_indices = sources[source_present] - 1
    weights = base_weights.copy()
    solution = None
    for _ in range(iterations):
        diagonal = np.zeros(node_count - 1)
        lower_one = np.zeros(node_count - 1)
        lower_two = np.zeros(node_count - 1)
        right_hand_side = np.zeros((node_count - 1, 3))
        weighted_targets = weights[:, None] * targets
        np.add.at(diagonal, destination_indices, weights)
        np.add.at(right_hand_side, destination_indices, weighted_targets)
        np.add.at(diagonal, source_indices, weights[source_present])
        np.add.at(
            right_hand_side,
            source_indices,
            -weighted_targets[source_present],
        )
        coupled_destinations = destination_indices[source_present]
        coupled_sources = source_indices
        coupled_weights = weights[source_present]
        separation = coupled_destinations - coupled_sources
        np.add.at(
            lower_one,
            coupled_destinations[separation == 1],
            -coupled_weights[separation == 1],
        )
        np.add.at(
            lower_two,
            coupled_destinations[separation == 2],
            -coupled_weights[separation == 2],
        )
        solution = _solve_pentadiagonal(
            diagonal, lower_one, lower_two, right_hand_side
        )
        predicted = solution[destination_indices].copy()
        predicted[source_present] -= solution[source_indices]
        residual = np.linalg.norm(predicted - targets, axis=1)
        weights = base_weights / (1.0 + np.square(residual / robust_scale))

    result = initial.copy()
    result[0, :3, 3] = 0.0
    result[1:, :3, 3] = solution
    predicted = solution[destination_indices].copy()
    predicted[source_present] -= solution[source_indices]
    residual = np.linalg.norm(predicted - targets, axis=1)
    return result, residual


def refine_cycle_graph(
    poses,
    skip_edges,
    timestamps_s,
    nominal_period,
    *,
    gap_factor=1.5,
    skip_weight=3.0,
    robust_scale=0.05,
    coherence_threshold=0.65,
    normal_gain=1.0,
    min_regular_edges=8,
    iterations=8,
):
    """Refine an OpenVO trajectory with consistency-gated two-step edges.

    Args:
        poses: ``[N,4,4]`` adjacent-chain absolute poses.
        skip_edges: ``[N-2,4,4]`` OpenVO predictions for pairs ``i -> i+2``.
        timestamps_s: increasing timestamps for the N observed frames.
        nominal_period: expected regular inter-frame duration in seconds.
        normal_gain: retained fraction of each skip-edge cycle residual that is
            orthogonal to the baseline two-frame chord.  ``1`` reproduces the
            isotropic graph and ``0`` admits tangent corrections only.

    Returns:
        ``(refined_poses, diagnostics)``.  When the gate rejects the redundant
        edges, ``refined_poses`` is an exact copy of ``poses``.
    """
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 3:
        raise ValueError("poses must have shape [N, 4, 4] with N >= 3")
    poses = _validate_transform_array("poses", poses, len(poses))
    skip_edges = _validate_transform_array("skip_edges", skip_edges, len(poses) - 2)
    timestamps_s = np.asarray(timestamps_s, dtype=float)
    if timestamps_s.shape != (len(poses),) or not np.isfinite(timestamps_s).all():
        raise ValueError("timestamps_s must contain one finite value per pose")
    intervals = np.diff(timestamps_s)
    if np.any(intervals <= 0):
        raise ValueError("timestamps_s must be strictly increasing")
    for name, value in (
        ("nominal_period", nominal_period),
        ("gap_factor", gap_factor),
        ("skip_weight", skip_weight),
        ("robust_scale", robust_scale),
        ("coherence_threshold", coherence_threshold),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(normal_gain) or not 0.0 <= normal_gain <= 1.0:
        raise ValueError("normal_gain must be finite and between zero and one")
    if not isinstance(min_regular_edges, int) or min_regular_edges < 1:
        raise ValueError("min_regular_edges must be a positive integer")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")

    # Work in the first-camera coordinate frame and restore the input frame at
    # the end.  This keeps the first pose and all rotations exactly unchanged.
    origin = poses[0]
    initial = np.linalg.solve(origin, poses)
    adjacent = np.linalg.solve(initial[:-1], initial[1:])
    regular_intervals = intervals <= gap_factor * nominal_period
    regular_skip = regular_intervals[:-1] & regular_intervals[1:]

    composed = adjacent[:-1] @ adjacent[1:]
    cycle_vectors = skip_edges[:, :3, 3] - composed[:, :3, 3]
    selected_vectors = cycle_vectors[regular_skip]
    mean_magnitude = (
        float(np.linalg.norm(selected_vectors, axis=1).mean())
        if len(selected_vectors)
        else 0.0
    )
    coherence = (
        float(np.linalg.norm(selected_vectors.mean(axis=0)) / mean_magnitude)
        if mean_magnitude > 0
        else 0.0
    )
    accepted = (
        int(regular_skip.sum()) >= min_regular_edges
        and coherence >= coherence_threshold
    )
    diagnostics = {
        "accepted": bool(accepted),
        "coherence": coherence,
        "coherence_threshold": float(coherence_threshold),
        "normal_gain": float(normal_gain),
        "regular_skip_edges": int(regular_skip.sum()),
        "total_skip_edges": int(len(skip_edges)),
        "cycle_translation_mean_m": mean_magnitude,
        "skip_weight": float(skip_weight),
        "robust_scale_m": float(robust_scale),
    }
    if not accepted:
        diagnostics["constraint_residual_mean_m"] = None
        diagnostics["constraint_residual_p90_m"] = None
        return poses.copy(), diagnostics

    measurements = [
        (index, index + 1, adjacent[index], False)
        for index in range(len(adjacent))
    ]
    for source in np.flatnonzero(regular_skip):
        transform = skip_edges[source].copy()
        if normal_gain < 1.0:
            baseline_translation = composed[source, :3, 3]
            magnitude = np.linalg.norm(baseline_translation)
            if magnitude > 1e-9:
                tangent = baseline_translation / magnitude
                cycle = transform[:3, 3] - baseline_translation
                tangent_cycle = tangent * np.dot(tangent, cycle)
                normal_cycle = cycle - tangent_cycle
                transform[:3, 3] = (
                    baseline_translation
                    + tangent_cycle
                    + normal_gain * normal_cycle
                )
            else:
                transform[:3, 3] = (
                    baseline_translation
                    + normal_gain * (transform[:3, 3] - baseline_translation)
                )
        measurements.append((source, source + 2, transform, True))
    refined, residual = _solve_positions(
        initial, measurements, skip_weight, robust_scale, iterations
    )
    refined = origin @ refined
    diagnostics["constraint_residual_mean_m"] = float(residual.mean())
    diagnostics["constraint_residual_p90_m"] = float(np.quantile(residual, 0.9))
    return refined, diagnostics
