# Frozen full-KITTI dropout result

This directory archives the completed 55-condition internal experiment: KITTI
00--10, five pre-registered irregular 20% block-dropout masks per sequence, and
six frozen internal methods. The run completed on 2026-11-30 without failed
conditions. Statistical analysis used 20,000 paired hierarchical bootstrap
replicates, sampling sequences first and masks within each sampled sequence.

## Input qualification

This run is an important internal result, but it is not the final color-KITTI
result. Sequences 05 and 07 used genuine `image_2` color frames. Sequences 00,
01, 02, 03, 04, 06, 08, 09, and 10 used `image_0` grayscale frames replicated
over three channels. All compared methods saw identical frames, depths,
timestamps, and dropout masks, so the paired ablation remains valid. A genuine
color `image_2` rerun is required for the final paper protocol.

## Frozen decision

The complete `directional_combined` method supports **short-term gap
robustness**, but not global improvement or full-trajectory dropout robustness:

- dropout `t_rel`: 13.816% baseline versus 14.288% complete method, a 3.41%
  regression; 95% interval for relative improvement `[-16.18%, +4.07%]`;
- clean `t_rel`: 8.714% baseline versus 9.117% complete method, a 4.63%
  regression;
- per-sequence dropout `t_rel`: 8 wins, 0 ties, and 3 losses; KITTI 01 regressed
  by 48.82% and dominates the pooled mean;
- clean-to-dropout degradation: 58.56% baseline versus 56.72% complete method,
  but the degradation advantage interval includes zero;
- gap-local translation error: 1.061 m baseline versus 0.248 m complete method,
  a 76.63% reduction with 95% interval `[70.80%, 84.21%]`;
- gap-local rotation error: 0.687 degrees baseline versus 0.366 degrees complete
  method, a 46.77% reduction with 95% interval `[35.40%, 56.35%]`.

The local bridge alone is the strongest short-term component: translation error
falls by 80.74% and rotation error by 46.77%, while its full-trajectory dropout
`t_rel` is essentially neutral (+0.04%, interval crosses zero). The translation
graph does not improve the gap transition itself and causes the global
regression, principally through KITTI 01.

The gap-length trend is physically consistent with the intended trigger. The
complete method is neutral/slightly worse for one missing frame, then reduces
translation error by 54.89%, 69.78%, 78.54%, and 83.96% for two through five
consecutively missing frames. Rotation reductions for the same lengths are
9.11%, 42.56%, 54.76%, and 59.90%.

## Files

- `dropout_manifest.json`: frozen masks and seeds;
- `validation_report.json`: raw 55-condition validation diagnostics;
- `dropout_kitti_metrics.json`: raw KITTI metrics for every condition/method;
- `full_kitti_report.md`: initial clean/dropout aggregate report;
- `analysis/summary.json`: complete statistics and claim gates;
- `analysis/report.md`: concise six-method table;
- `analysis/*.csv`: ablation, per-sequence, and gap-length tables;
- `analysis/figures/`: PNG and PDF figures.
