# Reliability study and final method direction

## Research question

The frozen OpenVO baseline exhibits two different failure modes under irregular
frame availability:

1. a long retained-frame interval is locally difficult to estimate after one or
   more frames disappear; and
2. redundant regular two-step predictions can reduce drift, but a systematic
   cross-scale bias can also contaminate an otherwise usable trajectory.

The resulting method is provisionally named **TGSC-VO: Temporal-Gap and
Scale-Consistency Refinement for Visual Odometry**.  It retains frozen OpenVO and
adds two inference-time components:

- **Temporal-gap local bridge:** repairs eligible dropout transitions and
  reanchors the following trajectory without retraining;
- **Multi-scale translation-consistency gate:** admits the global translation
  graph only when direct two-step predictions and their adjacent-chain
  counterparts agree in normalized scale.

This is one coherent story: the local component repairs missing-time motion,
while the global component uses temporal redundancy only when it is safe.

## Evidence chain

### 1. Oracle study: useful information exists

On 77,192 regular two-step edges, the direct OpenVO prediction wins 74.33% of
local translation comparisons.  Selecting the better candidate with ground
truth would reduce mean local translation error from 0.1162 m to 0.0820 m
(29.43%).  The graph-level Oracle improves pooled `t_rel` by 2.47% and ATE by
1.67% relative to the reproduced OpenVO baseline.

Sequence 01 exposes the missing reliability mechanism: its direct edge wins
only 8.94%, and the current graph changes `t_rel` from 18.405% to 27.650%.

See `cross_edge_oracle/README.md` for the full diagnostic.

### 2. Metric-depth reprojection: rejected

A parameter-free reprojection selector was evaluated on 1,079 uniformly sampled
regular edges from sequences 00, 01, 04, and 07.  It used Shi–Tomasi/LK tracks,
essential-matrix RANSAC, Metric3Dv2 source depth, estimated intrinsics, and the
same adjacent-chain rotation for both translation candidates.

- overall selection accuracy: 39.94%;
- balanced accuracy: 38.03%;
- selected mean translation error: 0.2827 m;
- always-chain mean translation error: 0.1592 m;
- on 01 it selected the harmful direct edge 84.67% of the time and raised mean
  error from 0.2699 m to 0.7514 m.

Metric depth and OpenVO share a scale bias, so better pixel reprojection does not
imply better metric motion.  This selector must not be included in the proposed
method.  Raw results are stored in `reprojection_probe_v1/`.

### 3. Relative correction clipping: useful but insufficient control

A simple dimensionless trust-region control clips the direct-minus-chain
translation correction to a fixed fraction of chain motion.  The best tested
control, 2.5%, improves pooled `t_rel` by 0.67%, but its ATE is 0.04% worse than
baseline.  It reduces the 01 failure rather than identifying it.  This is an
important simple baseline for the final comparison, not the final method.

Raw results are stored in `relative_cycle_clip_v1/`.

### 4. Multi-scale consistency gate: retained

The deployable score is

```text
median_i ||t_direct(i,i+2) - t_chain(i,i+2)|| / ||t_chain(i,i+2)||
```

computed only on regular two-step spans.  It is dimensionless, scale invariant,
uses only frozen OpenVO predictions and timestamps, and requires neither ground
truth nor scene labels.  The frozen exploratory threshold is 0.10: global graph
corrections are rejected when their median disagreement exceeds 10%; the local
gap bridge remains active.

Across five masks, sequence 01 scores 0.1410–0.1478.  Every other sequence scores
0.0154–0.0428, providing a substantial separation from the frozen threshold.
The gate rejects exactly the five 01 conditions and accepts the other 50.

## Pooled full-sequence results

All rows use the same 55 condition-sequence pairs and matched sparse ground
truth.  Positive change means improvement over the reproduced OpenVO baseline.

| Variant | `t_rel` | `t_rel` change | ATE | ATE change |
| --- | ---: | ---: | ---: | ---: |
| Reproduced OpenVO | 13.816% | — | 165.738 m | — |
| Local bridge only | 13.811% | +0.04% | 165.657 m | +0.05% |
| Current translation graph | 14.318% | -3.63% | 174.477 m | -5.27% |
| 2.5% clipping + local bridge | 13.723% | +0.67% | 165.806 m | -0.04% |
| Scale gate + graph | 13.478% | +2.45% | 163.395 m | +1.41% |
| **Scale gate + graph + local bridge** | **13.470%** | **+2.51%** | **163.314 m** | **+1.46%** |
| Ground-truth edge-selection Oracle | 13.475% | +2.47% | 162.969 m | +1.67% |

The final combined method improves ATE in 53/55 conditions.  Its per-sequence
`t_rel` improves on 9/11 sequences; the remaining exploratory regressions are
03 (-2.37%) and 06 (-0.20%).  Sequence 01 changes from a 48.82% regression with
the unsafe graph to a 1.69% improvement with the final combined method.

The local bridge remains independently important even though its whole-trajectory
gain is small: at dropout transitions it reduces translation error by 80.74%
and rotation error by 46.77%.  The global gate contributes the long-trajectory
drift improvement and prevents systematic scale contamination.

## Validity boundary

The 0.10 threshold was selected during exploratory analysis of the existing
mixed-input KITTI 00–10 results.  These results therefore establish mechanism
and development performance, not final blind generalization.  The threshold
must now remain frozen for:

1. genuine-color 00/01 reruns;
2. new registered dropout masks/seeds;
3. the eventual complete genuine-color KITTI 00–10 evaluation; and
4. at least one external dataset or additional VO baseline if resources permit.

The paper must report the failed reprojection selector and the 2.5% clipping
control as ablations.  This demonstrates that the retained gain does not come
from arbitrary graph down-weighting or from using another biased depth estimate
to validate OpenVO.
