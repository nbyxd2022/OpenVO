"""Temporal-gap and scale-consistent refinement for frozen OpenVO.

The final V2 rule first applies the frozen scale-consistency decision to the
redundant translation graph.  It then replaces every supported dropped-frame
transition with a time-aware two-sided motion forecast.  The corrected SE(3)
state is propagated persistently; it is never forced back to the original
OpenVO trajectory.  Rotation is bridged only for predicted turns above the
frozen angular threshold, while translation is bridged for every eligible gap.
"""

from __future__ import annotations

import numpy as np

try:
    from .refine_cycle_graph import refine_cycle_graph
    from .refine_gap_translation import refine_gaps
    from .refine_scale_consistent_graph import (
        DEFAULT_NORMALIZED_CYCLE_MEDIAN_THRESHOLD,
        normalized_cycle_translation_median,
    )
except ImportError:  # Support scripts that put ``src`` directly on sys.path.
    from refine_cycle_graph import refine_cycle_graph
    from refine_gap_translation import refine_gaps
    from refine_scale_consistent_graph import (
        DEFAULT_NORMALIZED_CYCLE_MEDIAN_THRESHOLD,
        normalized_cycle_translation_median,
    )


DEFAULT_GAP_FACTOR = 1.5
DEFAULT_ROTATION_BRIDGE_MIN_DEG = 8.0


def refine_persistent_gap_bridge(
    poses,
    timestamps_s,
    nominal_period,
    *,
    gap_factor=DEFAULT_GAP_FACTOR,
    rotation_bridge_min_deg=DEFAULT_ROTATION_BRIDGE_MIN_DEG,
):
    """Bridge supported time gaps and keep the corrected downstream state."""
    variants, diagnostics = refine_gaps(
        poses,
        timestamps_s,
        nominal_period,
        gap_factor=gap_factor,
        rotation_bridge_min_deg=rotation_bridge_min_deg,
        # ``refine_gaps`` also exposes the legacy reanchored ablation.  Its
        # recovery duration is irrelevant to the persistent output selected
        # here but must remain a valid value for the shared implementation.
        recovery_s=0.5,
    )
    return variants["gap_guard_6dof"], diagnostics


def refine_tgsc_vo(
    poses,
    skip_edges,
    timestamps_s,
    nominal_period,
    *,
    normalized_cycle_threshold=DEFAULT_NORMALIZED_CYCLE_MEDIAN_THRESHOLD,
    graph_kwargs=None,
    gap_factor=DEFAULT_GAP_FACTOR,
    rotation_bridge_min_deg=DEFAULT_ROTATION_BRIDGE_MIN_DEG,
):
    """Apply the frozen scale gate followed by persistent temporal bridging."""
    if not np.isfinite(normalized_cycle_threshold) or normalized_cycle_threshold <= 0:
        raise ValueError("normalized_cycle_threshold must be finite and positive")
    graph_kwargs = {} if graph_kwargs is None else dict(graph_kwargs)
    graph_gap_factor = graph_kwargs.get("gap_factor", 1.5)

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
        gap_factor=graph_gap_factor,
    )
    scale_risk = score is None or score > normalized_cycle_threshold
    use_graph = bool(graph_diagnostics["accepted"] and not scale_risk)
    selected = graph if use_graph else poses
    output, gap_diagnostics = refine_persistent_gap_bridge(
        selected,
        timestamps_s,
        nominal_period,
        gap_factor=gap_factor,
        rotation_bridge_min_deg=rotation_bridge_min_deg,
    )

    risk_fallback = bool(graph_diagnostics["accepted"] and scale_risk)
    if use_graph:
        selected_mode = "scale_consistent_graph_plus_persistent_gap_bridge"
    elif risk_fallback:
        selected_mode = "persistent_gap_bridge_scale_fallback"
    else:
        selected_mode = "persistent_gap_bridge_graph_rejected"
    diagnostics = {
        "selected_mode": selected_mode,
        "risk_fallback": risk_fallback,
        "scale_risk": bool(scale_risk),
        "normalized_cycle_median": score,
        "normalized_cycle_threshold": float(normalized_cycle_threshold),
        "regular_cycle_edges": regular_edge_count,
        "graph": graph_diagnostics,
        "gap_factor": float(gap_factor),
        "rotation_bridge_min_deg": float(rotation_bridge_min_deg),
        "bridge_count": len(gap_diagnostics),
        "rotation_bridge_count": int(sum(row[-1] for row in gap_diagnostics)),
    }
    return output, diagnostics
