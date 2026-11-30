"""Scale-consistent global graph with time-gap local recovery.

Frozen OpenVO provides adjacent and redundant two-step predictions.  A coherent
cycle residual can still be a systematic scale bias, so directional coherence
alone is not a sufficient graph-safety test.  This wrapper additionally checks
the median translation disagreement normalized by the adjacent-chain motion.
Global corrections are used only when both tests pass; otherwise the method
falls back to the drift-neutral local gap bridge.
"""

import numpy as np

try:
    from .refine_cycle_graph import refine_cycle_graph
    from .refine_gap_translation import refine_gaps
except ImportError:  # Support scripts that put ``src`` directly on sys.path.
    from refine_cycle_graph import refine_cycle_graph
    from refine_gap_translation import refine_gaps


DEFAULT_NORMALIZED_CYCLE_MEDIAN_THRESHOLD = 0.10


def normalized_cycle_translation_median(
    poses,
    skip_edges,
    timestamps_s,
    nominal_period,
    *,
    gap_factor=1.5,
    min_chain_translation=1e-6,
):
    """Return a dimensionless robust disagreement score and edge count."""
    poses = np.asarray(poses, dtype=float)
    skip_edges = np.asarray(skip_edges, dtype=float)
    timestamps_s = np.asarray(timestamps_s, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 3:
        raise ValueError("poses must have shape [N, 4, 4] with N >= 3")
    if skip_edges.shape != (len(poses) - 2, 4, 4):
        raise ValueError("skip_edges must have shape [N-2, 4, 4]")
    if timestamps_s.shape != (len(poses),):
        raise ValueError("timestamps_s must contain one value per pose")
    for name, value in (
        ("nominal_period", nominal_period),
        ("gap_factor", gap_factor),
        ("min_chain_translation", min_chain_translation),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    intervals = np.diff(timestamps_s)
    if np.any(intervals <= 0):
        raise ValueError("timestamps_s must be strictly increasing")

    origin = poses[0]
    relative = np.linalg.solve(origin, poses)
    adjacent = np.linalg.solve(relative[:-1], relative[1:])
    chain = adjacent[:-1] @ adjacent[1:]
    regular_intervals = intervals <= gap_factor * nominal_period
    regular_skip = regular_intervals[:-1] & regular_intervals[1:]
    chain_translation = chain[:, :3, 3]
    skip_translation = skip_edges[:, :3, 3]
    chain_norm = np.linalg.norm(chain_translation, axis=1)
    usable = regular_skip & (chain_norm > min_chain_translation)
    if not np.any(usable):
        return None, 0
    disagreement = np.linalg.norm(
        skip_translation[usable] - chain_translation[usable], axis=1
    ) / chain_norm[usable]
    return float(np.median(disagreement)), int(usable.sum())


def refine_scale_consistent_graph(
    poses,
    skip_edges,
    timestamps_s,
    nominal_period,
    *,
    normalized_cycle_threshold=DEFAULT_NORMALIZED_CYCLE_MEDIAN_THRESHOLD,
    graph_kwargs=None,
    gap_kwargs=None,
):
    """Apply graph plus gap recovery only when multi-scale translation agrees."""
    if not np.isfinite(normalized_cycle_threshold) or normalized_cycle_threshold <= 0:
        raise ValueError("normalized_cycle_threshold must be finite and positive")
    graph_kwargs = {} if graph_kwargs is None else dict(graph_kwargs)
    gap_kwargs = {} if gap_kwargs is None else dict(gap_kwargs)
    gap_factor = graph_kwargs.get("gap_factor", 1.5)

    graph, graph_diagnostics = refine_cycle_graph(
        poses,
        skip_edges,
        timestamps_s,
        nominal_period,
        **graph_kwargs,
    )
    score, regular_edge_count = normalized_cycle_translation_median(
        poses,
        skip_edges,
        timestamps_s,
        nominal_period,
        gap_factor=gap_factor,
    )
    scale_risk = score is None or score > normalized_cycle_threshold
    local_variants, local_diagnostics = refine_gaps(
        poses,
        timestamps_s,
        nominal_period,
        **gap_kwargs,
    )
    risk_fallback = bool(graph_diagnostics["accepted"] and scale_risk)
    if graph_diagnostics["accepted"] and not scale_risk:
        combined_variants, combined_diagnostics = refine_gaps(
            graph,
            timestamps_s,
            nominal_period,
            **gap_kwargs,
        )
        output = combined_variants["gap_guard_reanchored"]
        selected_mode = "scale_consistent_graph_plus_gap_reanchor"
    else:
        combined_diagnostics = local_diagnostics
        output = local_variants["gap_guard_reanchored"]
        selected_mode = (
            "local_gap_reanchor_scale_fallback"
            if risk_fallback
            else "local_gap_reanchor_graph_rejected"
        )

    diagnostics = {
        "selected_mode": selected_mode,
        "risk_fallback": risk_fallback,
        "scale_risk": bool(scale_risk),
        "normalized_cycle_median": score,
        "normalized_cycle_threshold": float(normalized_cycle_threshold),
        "regular_cycle_edges": regular_edge_count,
        "graph": graph_diagnostics,
        "local_bridge_count": len(local_diagnostics),
        "selected_bridge_count": len(combined_diagnostics),
    }
    return output, diagnostics
