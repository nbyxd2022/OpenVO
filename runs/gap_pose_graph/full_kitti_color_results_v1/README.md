# Genuine-color KITTI 00--10 V1 results

This directory archives the completed held-out V1 evaluation of frozen OpenVO
refinements on genuine KITTI color camera `image_2` input.  Depth preparation
covered all 23,201 frames in odometry sequences 00--10.  The clean evaluation
contains 11 sequences, and the irregular-dropout evaluation contains five
pre-registered masks per sequence (55 conditions total).

## Frozen protocol

- Comparison protocol: `docs/comparison-experiment-protocol.md` v1.1.
- Dropout base seed: `20271130`.
- Removed fraction: 20%, with missing blocks of one to five frames.
- Manifest SHA-256:
  `bf61849cbbdc0f09a3a8ddbd7b3dfc90514fa892c67d3bb339eab48078b86aa3`.
- Final method: scale-consistent translation graph with the frozen local
  6-DoF gap bridge and 0.5-second reanchor.
- Corresponding local code history: `e3369ba`, followed by launch robustness
  fix `d1c85f7` (the latter does not change inference results).

The archived `dropout_manifest.json` has the same hash as
`runs/gap_pose_graph/color_holdout_masks_20271130.json` committed before the
held-out results were inspected.

## Primary findings

Relative to the released OpenVO baseline, the final method changed mean clean
translation drift from 8.666% to 8.064% (6.95% reduction) and mean dropout
translation drift from 14.514% to 14.149% (2.51% reduction; hierarchical 95%
CI 1.27%--3.89%).  Dropout ATE changed from 180.957 m to 179.151 m (1.00%
reduction).  Nine of eleven sequences improved in dropout translation drift.

At 7,739 evaluated gap transitions, mean gap translation error changed from
0.834 m to 0.177 m (78.71% reduction), and mean gap rotation error changed from
0.799 degrees to 0.408 degrees (48.87% reduction).  This local gain coexisted
with increased recovery-window error and a dropout scale-error increase from
0.0658 to 0.0973.  The strict clean-to-dropout degradation rule therefore did
not support an unqualified overall dropout-robustness claim.

## Raw-output correction note

The raw `analysis/summary.json` records its `rule_source` as comparison protocol
v1.0.  This is a report-metadata typo: the genuine-color masks, threshold, main
method, and decision rules were frozen in protocol v1.1.  Raw generated files
are preserved unchanged here; `analyze_full_dropout.py` was corrected after
archival so later reports state v1.1.  This correction does not alter any
metric, confidence interval, gate decision, or trajectory.

## Contents

- `clean_kitti_metrics.json` and `clean_validation_report.json`: clean results;
- `dropout_kitti_metrics.json` and `validation_report.json`: all 55 dropout
  conditions;
- `analysis/`: ablation tables, per-sequence and gap-length tables, figures,
  summary, and generated report;
- `dropout_manifest.json`: immutable held-out masks;
- `pipeline.log` and `watchdog.log`: execution and completion evidence;
- `full_kitti_report.md`: generated clean/dropout comparison.

The much larger edge caches and condition trajectories remain on the server and
are required for bridge-V2 offline diagnostics.  They are not duplicated in
this compact result archive.
