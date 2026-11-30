"""Focused tests for the frozen full-KITTI dropout statistics."""

import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from full_dropout_analysis import (  # noqa: E402
    PRIMARY_METHODS,
    degradation_comparison,
    extract_metric_cubes,
    gap_length_summary,
    hierarchical_paired_summary,
    step_errors,
)


def test_primary_methods_include_frozen_scale_consistent_method():
    assert "scale_consistent" in PRIMARY_METHODS
    assert PRIMARY_METHODS.index("scale_consistent") > PRIMARY_METHODS.index(
        "combined"
    )


def test_hierarchical_summary_uses_positive_values_for_error_reduction():
    baseline = np.arange(1.0, 56.0).reshape(11, 5)
    method = 0.8 * baseline
    result = hierarchical_paired_summary(
        baseline, method, np.random.default_rng(4), 500
    )
    assert np.isclose(result["relative_reduction_of_mean"], 0.2)
    assert result["relative_reduction_95ci"][0] > 0
    assert result["condition_win_tie_loss"] == [55, 0, 0]
    assert result["sequence_win_tie_loss"] == [11, 0, 0]


def test_degradation_advantage_is_positive_when_method_is_more_robust():
    clean_baseline = np.full(11, 10.0)
    dropout_baseline = np.full((11, 5), 15.0)
    clean_method = np.full(11, 9.0)
    dropout_method = np.full((11, 5), 11.0)
    result = degradation_comparison(
        clean_baseline,
        dropout_baseline,
        clean_method,
        dropout_method,
        np.random.default_rng(9),
        500,
    )
    assert np.isclose(result["baseline_relative_degradation"], 0.5)
    assert np.isclose(result["method_relative_degradation"], 2.0 / 9.0)
    assert result["degradation_advantage_95ci"][0] > 0


def test_hierarchical_summary_handles_zero_reference_without_nan():
    values = np.zeros((11, 5))
    result = hierarchical_paired_summary(
        values, values, np.random.default_rng(11), 100
    )
    assert result["relative_reduction_of_mean"] is None
    assert result["relative_reduction_95ci"] == [None, None]
    assert result["mean_improvement_95ci"] == [0.0, 0.0]


def test_step_errors_measure_relative_translation_and_rotation():
    truth = np.tile(np.eye(4), (3, 1, 1))
    estimate = truth.copy()
    truth[1, 0, 3] = 1.0
    truth[2, 0, 3] = 2.0
    estimate[1, 0, 3] = 1.25
    estimate[2, 0, 3] = 2.0
    translation, rotation = step_errors(estimate, truth)
    assert np.allclose(translation, [0.25, 0.25])
    assert np.allclose(rotation, 0.0)


def test_extract_metric_cubes_and_gap_length_summary():
    metrics = (
        "translation_percent",
        "rotation_deg_per_100m",
        "ATE_m",
        "scale_error",
    )
    report = {"conditions": {}}
    for condition_index in range(2):
        methods = {}
        for method_index, method in enumerate(("baseline", "local")):
            sequences = {}
            for sequence_index, sequence in enumerate(("00", "01")):
                value = 1.0 + condition_index + method_index + sequence_index
                sequences[sequence] = {metric: value for metric in metrics}
            methods[method] = {"sequences": sequences}
        report["conditions"][f"mask_{condition_index:02d}"] = {"methods": methods}
    sequences, conditions, cubes = extract_metric_cubes(
        report, methods=("baseline", "local")
    )
    assert sequences == ["00", "01"]
    assert conditions == ["mask_00", "mask_01"]
    assert cubes["baseline"]["ATE_m"].shape == (2, 2)

    records = []
    for length, baseline, local in ((1, 1.0, 0.8), (2, 2.0, 1.0)):
        record = {"missing_frames": length}
        for method, value in (("baseline", baseline), ("local", local)):
            record[f"gap_{method}_translation_m"] = value
            record[f"gap_{method}_rotation_deg"] = value / 2
            record[f"recovery_{method}_translation_m"] = value / 4
            record[f"recovery_{method}_rotation_deg"] = value / 8
        records.append(record)
    rows = gap_length_summary(records, ("baseline", "local"))
    local_all = next(
        row for row in rows
        if row["missing_frames"] == "all" and row["method"] == "local"
    )
    assert np.isclose(local_all["gap_translation_m_relative_reduction"], 0.4)
