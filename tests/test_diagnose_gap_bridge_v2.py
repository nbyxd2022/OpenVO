import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = (
    Path(__file__).parents[1]
    / "runs"
    / "gap_pose_graph"
    / "diagnose_gap_bridge_v2.py"
)
SPEC = importlib.util.spec_from_file_location("diagnose_gap_bridge_v2", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_recovery_anchor_uses_nominal_half_second_window():
    time_s = np.arange(12, dtype=float) * 0.1
    nominal, actual = MODULE.recovery_anchor(2, [2], 0, time_s, 0.5)

    assert nominal == 8
    assert actual == 8


def test_recovery_anchor_stops_at_next_eligible_gap():
    time_s = np.arange(12, dtype=float) * 0.1
    nominal, actual = MODULE.recovery_anchor(2, [2, 6], 0, time_s, 0.5)

    assert nominal == 8
    assert actual == 6


def test_empty_summary_group_and_percent_are_report_safe():
    summary = MODULE.summarize([{
        "missing_frames": 2,
        "crossed_ineligible_gap_count": 0,
        "gap_baseline_translation_m": 1.0,
        "gap_local_translation_m": 0.5,
        "gap_baseline_rotation_deg": 2.0,
        "gap_local_rotation_deg": 1.0,
        "recovery_step_count": 1,
        "recovery_baseline_translation_m": 0.1,
        "recovery_local_translation_m": 0.2,
        "recovery_baseline_rotation_deg": 0.1,
        "recovery_local_rotation_deg": 0.2,
        "velocity_agreement_weight": 0.5,
        "relative_velocity_disagreement": 0.1,
        "forecast_to_direct_distance_ratio": 1.0,
        "normalized_gap_risk": 0.1,
        "translation_correction_m": 0.2,
    }])

    empty = summary["crosses_ineligible_gap"]
    assert empty["bridge_count"] == 0
    assert empty["gap_translation_relative_reduction"] is None
    assert MODULE._format_percent(None) == "n/a"
