"""Motion-aware safety gate for the frozen-OpenVO trajectory refinements.

The global cycle graph is useful on regular motion, but a coherent cycle bias
is not sufficient evidence when irregular gaps coincide with strong turning.
This wrapper detects that interaction using OpenVO outputs only.  At high risk
it falls back to the local gap bridge; otherwise it keeps the cycle-graph plus
local-reanchor result.
"""

import numpy as np

try:
    from .refine_cycle_graph import refine_cycle_graph
    from .refine_gap_translation import refine_gaps
except ImportError:  # Support direct scripts that put ``src`` on sys.path.
    from refine_cycle_graph import refine_cycle_graph
    from refine_gap_translation import refine_gaps


DEFAULT_TURNING_P90_THRESHOLD_DEG_S = 30.0
DEFAULT_RELATIVE_GAP_DISAGREEMENT_THRESHOLD = 0.20


def _step_rotation_angles_deg(poses):
    steps = np.linalg.solve(poses[:-1], poses[1:])
    traces = np.trace(steps[:, :3, :3], axis1=1, axis2=2)
    cosines = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosines))


def refine_motion_aware_graph(
    poses,
    skip_edges,
    timestamps_s,
    nominal_period,
    *,
    turning_p90_threshold_deg_s=DEFAULT_TURNING_P90_THRESHOLD_DEG_S,
    relative_gap_disagreement_threshold=(
        DEFAULT_RELATIVE_GAP_DISAGREEMENT_THRESHOLD
    ),
    graph_kwargs=None,
    gap_kwargs=None,
):
    """Combine graph and local refinements with a turning-gap risk fallback.

    The two frozen risk signals are computed before any ground-truth access:

    * the 90th percentile of adjacent OpenVO angular speed; and
    * the mean relative disagreement between each direct long-gap translation
      and the coordinate-aligned, two-sided constant-velocity bridge.

    The graph result is rejected only when both thresholds are exceeded.  A
    rejected or high-risk graph falls back to the drift-neutral local bridge.
    """
    poses = np.asarray(poses, dtype=float)
    for name, value in (
        ("turning_p90_threshold_deg_s", turning_p90_threshold_deg_s),
        (
            "relative_gap_disagreement_threshold",
            relative_gap_disagreement_threshold,
        ),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    graph_kwargs = {} if graph_kwargs is None else dict(graph_kwargs)
    gap_kwargs = {} if gap_kwargs is None else dict(gap_kwargs)
    graph, graph_diagnostics = refine_cycle_graph(
        poses,
        skip_edges,
        timestamps_s,
        nominal_period,
        **graph_kwargs,
    )
    local_variants, local_diagnostics = refine_gaps(
        poses,
        timestamps_s,
        nominal_period,
        **gap_kwargs,
    )

    timestamps_s = np.asarray(timestamps_s, dtype=float)
    angular_speeds_deg_s = _step_rotation_angles_deg(poses) / np.diff(timestamps_s)
    turning_p90_deg_s = float(np.quantile(angular_speeds_deg_s, 0.9))
    relative_gap_disagreements = np.asarray(
        [diagnostic[8] for diagnostic in local_diagnostics], dtype=float
    )
    relative_gap_disagreement_mean = (
        float(relative_gap_disagreements.mean())
        if len(relative_gap_disagreements)
        else 0.0
    )
    turning_risk = turning_p90_deg_s > turning_p90_threshold_deg_s
    gap_risk = (
        relative_gap_disagreement_mean > relative_gap_disagreement_threshold
    )
    risk_fallback = bool(
        graph_diagnostics["accepted"] and turning_risk and gap_risk
    )

    if graph_diagnostics["accepted"] and not risk_fallback:
        combined_variants, combined_diagnostics = refine_gaps(
            graph,
            timestamps_s,
            nominal_period,
            **gap_kwargs,
        )
        output = combined_variants["gap_guard_reanchored"]
        selected_mode = "graph_plus_gap_reanchor"
    else:
        combined_diagnostics = local_diagnostics
        output = local_variants["gap_guard_reanchored"]
        selected_mode = (
            "local_gap_reanchor_risk_fallback"
            if risk_fallback
            else "local_gap_reanchor_graph_rejected"
        )

    diagnostics = {
        "selected_mode": selected_mode,
        "risk_fallback": risk_fallback,
        "turning_risk": bool(turning_risk),
        "gap_risk": bool(gap_risk),
        "turning_p90_deg_s": turning_p90_deg_s,
        "turning_p90_threshold_deg_s": float(turning_p90_threshold_deg_s),
        "relative_gap_disagreement_mean": relative_gap_disagreement_mean,
        "relative_gap_disagreement_threshold": float(
            relative_gap_disagreement_threshold
        ),
        "graph": graph_diagnostics,
        "local_bridge_count": len(local_diagnostics),
        "selected_bridge_count": len(combined_diagnostics),
    }
    return output, diagnostics

