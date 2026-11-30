# Frozen OpenVO cross-edge oracle diagnostic

This diagnostic asks whether a direct frozen-OpenVO two-step prediction contains
useful information beyond composing the corresponding two one-step predictions.
It uses the 55 registered full-KITTI dropout conditions (11 sequences, five
frozen masks).  All predictions are read from the original edge caches; no model
inference is rerun.

The oracle uses ground truth and is **not a deployable method**.  Its purpose is
to measure whether an image-based reliability selector has enough potential to
justify further development.

## Protocol

For every retained-frame triplet `(i, i+1, i+2)`:

- `chain` composes the cached `i -> i+1` and `i+1 -> i+2` predictions;
- `direct` uses the independently decoded cached `i -> i+2` prediction;
- the local oracle selects the candidate with lower ground-truth translation
  error;
- the trajectory oracle inserts the direct skip constraint only when it wins;
  otherwise it inserts the composed edge as a neutral constraint in the existing
  translation graph;
- graph rotations remain identical to the adjacent-chain baseline.

`regular` triplets contain no missing original frame inside the two-step span.
`contains_gap` triplets contain at least one missing original frame.

## Main results

| Scope | Edges | Direct win rate | Chain mean error | Direct mean error | Oracle mean error | Oracle reduction vs chain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | 77,192 | 74.33% | 0.1162 m | 0.1134 m | 0.0820 m | 29.43% |
| Contains a gap | 15,513 | 19.52% | 0.8524 m | 1.3417 m | 0.8247 m | 3.25% |

The candidates are complementary on regular spans: the direct prediction wins
often, but not always, and ideal selection reduces local translation error by
29.43% relative to always composing adjacent edges.  Across an existing dropout
gap, however, the direct two-step prediction is usually worse and provides only
a 3.25% oracle gain over the chain.

The KITTI trajectory metrics below pool all 55 condition-sequence pairs with
equal weight.

| Variant | `t_rel` | Relative change vs baseline | ATE | Relative change vs baseline |
| --- | ---: | ---: | ---: | ---: |
| Adjacent-chain baseline | 13.816% | — | 165.738 m | — |
| Current gated translation graph | 14.318% | -3.63% | 174.477 m | -5.27% |
| Oracle-selected translation graph | 13.475% | +2.47% | 162.969 m | +1.67% |

Thus a correct edge-selection mechanism would both remove the current graph's
aggregate regression and deliver a modest net improvement.  It improves ATE in
50 of 55 conditions, but it is not a large standalone upper bound.

## Sequence-level diagnosis

| Seq. | Direct win rate on regular spans | Chain / direct mean error | Local oracle reduction | Baseline / current / oracle `t_rel` |
| --- | ---: | ---: | ---: | ---: |
| 00 | 82.07% | 0.1266 / 0.0859 m | 35.93% | 19.152 / 18.229 / 18.194% |
| 01 | 8.94% | 0.2693 / 0.8106 m | 1.44% | 18.405 / 27.650 / 18.382% |
| 02 | 74.87% | 0.1069 / 0.0828 m | 29.43% | 13.317 / 13.223 / 13.145% |
| 03 | 50.51% | 0.0527 / 0.0522 m | 23.13% | 7.999 / 8.131 / 7.973% |
| 04 | 71.83% | 0.1015 / 0.0879 m | 26.98% | 6.704 / 6.704 / 7.417% |
| 05 | 82.38% | 0.1048 / 0.0712 m | 35.55% | 12.797 / 12.187 / 12.145% |
| 06 | 81.47% | 0.1080 / 0.0761 m | 33.05% | 23.922 / 23.757 / 23.753% |
| 07 | 81.42% | 0.1198 / 0.0752 m | 40.24% | 16.164 / 15.507 / 15.298% |
| 08 | 78.83% | 0.1123 / 0.0849 m | 30.14% | 13.444 / 12.801 / 12.705% |
| 09 | 67.87% | 0.0868 / 0.0711 m | 28.01% | 7.926 / 7.926 / 7.804% |
| 10 | 80.28% | 0.1023 / 0.0684 m | 37.98% | 12.150 / 11.384 / 11.407% |

Sequence 01 is not a marginal threshold failure.  Its direct regular-span edge
has roughly three times the mean translation error of the composed edge and wins
only 8.94% of comparisons.  Ideal selection almost exactly restores the baseline
`t_rel` while preserving useful corrections elsewhere.

Sequence 04 is the important counterexample.  Its local oracle improves edge
error, yet the graph worsens trajectory `t_rel` by 10.64%.  Therefore local
candidate correctness alone is insufficient: a deployable method also needs a
safe way to apply corrections, such as confidence-dependent weighting, bounded
correction magnitude, or a trajectory-level acceptance test.

## Decision

The diagnostic supports continuing with an observation-based reliability model
for **regular redundant cross-frame constraints**, while retaining the existing
time-gap local bridge for actual dropout gaps.  The next experiment should test
whether image/depth reprojection can predict direct-vs-chain preference and must
compare against fixed down-weighting and simple correction clipping.  A valid
method must reject the harmful 01 edges and avoid the 04 trajectory-level
failure without sacrificing the consistent gains on 00, 05, 07, 08, and 10.

## Files

- `report.json`: edge statistics and trajectory ATE summaries.
- `kitti_metrics.json`: matched sparse-ground-truth KITTI segment metrics.
- `trajectories.csv`: condition-level ATE and path-length summaries.
- `edges.csv.gz`: all 92,705 pair-level oracle comparisons.

Reproduce with `runs/gap_pose_graph/analyze_cross_edge_oracle.py`, followed by
`runs/gap_pose_graph/evaluate_condition_kitti.py` on the exported condition
trajectories.
