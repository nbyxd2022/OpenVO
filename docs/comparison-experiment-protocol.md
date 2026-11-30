# Authoritative comparison experiment protocol

**Status:** frozen before genuine-color validation results

**Protocol version:** 1.1

**Frozen on:** 2026-11-30

**Scope:** OpenVO-based temporal-gap and scale-consistent visual odometry

This document is the single source of truth for the remaining comparison
experiments. Results do not authorize changing the protocol retroactively. Any
necessary deviation must be recorded in the change log at the end of this file,
assigned a new protocol version, justified without reference to whether it
improves the reported score, and reported in the thesis.

## 1. Research question and allowed claims

The primary research question is:

> With all released OpenVO and preprocessing weights frozen, can a
> time-gap-aware local bridge plus multi-scale translation-consistency gate
> reduce the accuracy degradation caused by irregularly missing frames while
> preventing unsafe redundant constraints from degrading full trajectories?

The method remains based on OpenVO. External systems demonstrate that the
problem is relevant beyond one implementation; they do not change the method's
technical foundation.

Three levels of claim are allowed, selected only after the frozen experiments:

1. **Global improvement:** the complete method improves full-trajectory KITTI
   translation drift under both clean and dropout conditions, without a
   material rotation or failure-rate regression.
2. **Dropout robustness:** clean performance is statistically unchanged or
   mixed, but dropout degradation and absolute dropout error improve reliably.
3. **Short-term gap robustness:** full-trajectory metrics do not improve
   reliably, but translation and rotation errors across missing-frame gaps do.

The thesis must use the narrowest claim supported by all results. It must not
claim general VO superiority or state of the art solely from KITTI.

## 2. Frozen hypotheses

- **H1 — Local bridge:** time-gap-aware 6-DoF bridging and drift-neutral
  reanchoring reduce pose error at missing-frame gaps.
- **H2 — Scale-consistency safety:** normalized agreement between direct
  two-step predictions and adjacent-chain composition identifies systematic
  cross-scale translation risk before graph refinement.
- **H3 — Complementarity:** the local bridge repairs missing-time transitions,
  while the accepted redundant graph constraints reduce longer-horizon drift.
- **H4 — Clean safety:** the complete method does not materially degrade clean
  full-sequence translation and rotation metrics.
- **H5 — Irregular-gap robustness:** the complete method has lower absolute
  dropout error and lower clean-to-dropout degradation than released OpenVO.

## 3. Frozen implementation

All OpenVO, WildCamera, Metric3Dv2, and MaskFlowNet weights remain frozen. The
main method is:

1. released OpenVO relative-pose inference with the measured timestamp for each
   observed frame pair;
2. the original cycle-coherence gate;
3. a frozen multi-scale safety score equal to the median regular-span value of
   `||t_direct - t_chain|| / ||t_chain||`;
4. rejection of the global translation graph when that score exceeds `0.10`;
5. isolated-gap 6-DoF bridging followed by a drift-neutral `0.5 s` reanchor,
   whether the global graph is accepted or rejected.

Frozen graph weights, robust loss parameters, coherence gate, `0.10`
scale-consistency threshold, gap detector, and reanchor duration must not be
retuned using genuine-color KITTI 00--10 results.

The released checkpoint must be identified by hash and configuration in the
final report. Until its training-data composition is confirmed, results may be
called results of the **released checkpoint**, but not necessarily zero-shot
KITTI generalization.

## 4. Datasets and input conditions

### 4.1 Core dataset

The mandatory core evaluation uses all KITTI odometry sequences 00--10 with
public ground truth. No sequence may be silently excluded. All methods in a
comparison table receive the exact same camera stream, retained frame indices,
and timestamps.

Current internal paired experiments remain valid because released OpenVO and
all ablations use identical inputs. Before an external-method table is produced,
the image stream must be standardized across every method, preferably KITTI
`image_2` for all sequences. If only a different common stream is available,
that stream and its calibration must be disclosed. Results from mixed camera
streams must not be presented as a direct external ranking.

### 4.2 Mandatory conditions

1. **Clean 10 Hz:** every frame in each complete sequence.
2. **Irregular block dropout:** five pre-registered masks per sequence, about
   20% frames removed after exact rounding, separated missing blocks of 1--5
   frames, and both endpoints retained.

The mixed-input development manifest used base seed `20270201`.  The mandatory
genuine-color held-out manifest uses the newly pre-registered base seed
`20271130`, is generated without consulting images, poses, or model errors, and
produces 55 condition-sequence runs. The same immutable held-out manifest is
used for every method in the final color table.

The pre-generated manifest is archived as
`runs/gap_pose_graph/color_holdout_masks_20271130.json` with SHA-256
`bf61849cbbdc0f09a3a8ddbd7b3dfc90514fa892c67d3bb339eab48078b86aa3`.

### 4.3 Mandatory temporal reference conditions

After the two core conditions are complete, released OpenVO and the complete
method are evaluated with uniform subsampling at:

- 5 Hz, retaining every second KITTI frame;
- 2.5 Hz, retaining every fourth KITTI frame.

These conditions connect the study to OpenVO's published observation-rate
experiment while keeping irregular dropout as the primary contribution.

### 4.4 Supplementary stress conditions

These are run only after all mandatory tables are complete:

- irregular dropout rates of 10% and 30%;
- isolated random dropout versus contiguous block dropout at equal removal rate;
- longer out-of-distribution bursts if time and storage permit.

Supplementary conditions cannot replace the mandatory 20% block-dropout result.
Low-speed campus data is outside the current core protocol and may only be
added later as cross-dataset validation.

## 5. Mandatory internal ablation

The following seven rows form the main ablation table:

| ID | Method | Local bridge | Translation graph | Scale gate | Direction projection |
|---|---|---:|---:|---:|---:|
| A0 | Released OpenVO |  |  |  |  |
| A1 | OpenVO + Local | yes |  |  |  |
| A2 | OpenVO + Gated Graph |  | yes |  |  |
| A3 | OpenVO + Gated Graph + Local | yes | yes |  |  |
| A4 | OpenVO + Directional Graph |  | yes |  | yes |
| A5 | OpenVO + Directional Graph + Local | yes | yes |  | yes |
| A6 | OpenVO + Scale-Consistent Graph + Local | yes | yes | yes |  |

`A6` is the complete method. Every row reuses the same exact-condition OpenVO
edge predictions. The ungated graph, metric-depth reprojection selector, simple
2.5% correction clipping, and the earlier `30 deg/s AND 20%` hard gate are
reported as negative/control ablations rather than promoted to the main method.

The ablation must be reported for both clean 10 Hz and the frozen 20% irregular
dropout protocol.

## 6. External baselines

### 6.1 Mandatory baselines

The external comparison is performed in the following priority order:

1. **ZeroVO:** closest calibration-light, metric-scale learned VO baseline and
   the fairest external comparison to OpenVO.
2. **DPVO:** strong learned, optimization-based VO baseline with official KITTI
   evaluation and pretrained weights.
3. **ORB-SLAM3 monocular:** representative traditional geometric system.

All three are required for the final thesis unless an unrecoverable build,
weight, or license problem is documented with the attempted versions and error.

### 6.2 Conditional baseline

**Metric3Dv2 + DROID-SLAM (M+DS)** should be included if time and storage allow,
because it appears in the OpenVO paper and isolates a strong SLAM backend using
metric depth. DROID-SLAM without metric scale may also be reported in the
scale-aligned track.

### 6.3 Optional baselines

XVO and TartanVO are optional. TartanVO must not appear in the no-alignment
metric-scale table if ground-truth poses are used to determine its scale. DPVO
with loop closure (DPV-SLAM) and default ORB-SLAM3 with loop closure may be
reported only as separately labelled SLAM references.

### 6.4 VO/SLAM configuration rules

- Primary DPVO uses its VO configuration with loop closure disabled.
- Primary ORB-SLAM3 uses monocular input with loop closing disabled. If that
  requires a small source patch, the patch is archived and disclosed.
- Default ORB-SLAM3 with loop closure, DPV-SLAM, or another full SLAM system is
  never ranked in the same column without an explicit `SLAM + loop closure`
  label.
- Official pretrained weights and official KITTI/default configurations are
  used. Per-sequence or per-mask tuning is prohibited.
- Every stochastic external system is run five times. Report the median and
  range or interquartile range, plus every tracking failure. Deterministic
  methods need one verified run.

Published numbers are placed in a separate `reported by authors` table. They
must not be mixed with locally rerun results as though they shared identical
inputs, preprocessing, hardware, or evaluation code.

## 7. Two non-mixing fairness tracks

### 7.1 Track M — open-world metric scale

Track M is the primary track for the OpenVO-based contribution:

- no ground-truth pose or scale is used at inference;
- estimated intrinsics are used for calibration-light methods;
- no SE(3) or Sim(3) trajectory fitting is applied;
- predicted and reference trajectories are expressed relative to their first
  pose only;
- methods that require ground-truth scale fitting are marked `N/A` rather than
  given an unfair metric-scale score.

Primary Track M methods are released OpenVO, the six internal variants, ZeroVO,
and M+DS if its metric-scale protocol is reproduced without ground-truth scale.

### 7.2 Track S — calibrated scale-aligned monocular shape

Track S permits a broader comparison:

- every method receives the same true KITTI camera intrinsics;
- one global Sim(3) alignment is permitted and explicitly reported;
- primary metrics are Sim(3)-aligned ATE and globally scale-aligned KITTI
  relative translation/rotation errors;
- OpenVO and the complete method are rerun under the same calibrated condition.

Track S includes DPVO, ORB-SLAM3, DROID-SLAM, OpenVO, and the complete method.
Track M and Track S values must never share one ranking column.

## 8. Metrics

### 8.1 Full-trajectory metrics

The primary metric is KITTI relative translation drift `t_rel` in percent over
100--800 m segments. Mandatory secondary metrics are:

- `r_rel` in degrees per 100 m;
- ATE in metres;
- scale error where metric scale is defined;
- output completeness and failure/reinitialization count.

For Track M, ATE uses first-pose alignment only. ATE is a secondary accumulated
drift diagnostic and cannot alone establish superiority because long sequences
and individual trajectory shapes can dominate it.

For each method, dropout robustness is also reported as:

```text
relative degradation = (dropout error - clean error) / clean error
```

Absolute dropout error and relative degradation must be shown together.

### 8.2 Gap-local metrics

At transitions spanning missing frames, report:

- mean and median translation error in metres;
- mean and median rotation error in degrees;
- error grouped by the number of consecutively missing frames;
- error during the fixed `0.5 s` recovery horizon;
- number of eligible gaps and successfully bridged gaps.

Ground truth is used only offline to calculate these values. No runtime decision
may inspect it.

### 8.3 Efficiency metrics

Report separately:

- camera-intrinsic and depth preprocessing time;
- core VO inference time;
- refinement time;
- complete wall-clock time;
- peak GPU memory;
- effective pose-update frequency;
- number of neural-network edge evaluations.

Hardware, software environment, batch size, asynchronous mode, and inclusion or
exclusion of visualization must be recorded. An accuracy gain obtained by more
inference calls is not described as a computational saving.

## 9. Statistical analysis

- All comparisons are paired using identical sequence, condition, and mask.
- Frames and multiple masks from one sequence are not treated as independent
  samples.
- The primary uncertainty estimate is a deterministic hierarchical bootstrap:
  sample KITTI sequences with replacement, then sample masks within the selected
  sequence for dropout results.
- Report paired mean difference, paired relative improvement, 95% confidence
  interval, sequence-level win/tie/loss count, and condition-level
  win/tie/loss count.
- Also report official pooled KITTI segment metrics and equal-sequence means;
  neither may silently replace the other.
- A missing or failed trajectory remains a failure. It is not removed from the
  denominator or replaced by the best successful trial.

## 10. Frozen decision rules

### 10.1 Global-improvement claim

The complete method may claim global improvement only if all conditions hold:

1. mean `t_rel` is lower than released OpenVO on clean and dropout data;
2. the paired 95% interval for dropout `t_rel` improvement excludes zero;
3. mean `r_rel` does not regress by more than 5% relative on clean or dropout
   data;
4. at least 6 of 11 sequences improve in dropout `t_rel`;
5. trajectory failure count does not increase.

### 10.2 Dropout-robustness claim

If the clean `t_rel` requirement fails, the work is restricted to dropout
robustness when:

1. dropout `t_rel` and relative degradation both improve;
2. the paired 95% interval for dropout `t_rel` improvement excludes zero;
3. dropout `r_rel` does not regress by more than 5% relative;
4. trajectory failure count does not increase.

### 10.3 Short-term claim

If full-trajectory improvement is not reliable, the claim is restricted to
short-term gap robustness only when paired gap-local translation and rotation
errors improve with intervals excluding zero. Global ATE improvements may still
be reported as observations but not as the primary conclusion.

## 11. Required thesis tables and figures

### Tables

1. Released-checkpoint reproduction and clean KITTI 00--10 evaluation.
2. Seven-row internal ablation on clean and irregular dropout conditions.
3. External Track M metric-scale comparison.
4. External Track S calibrated, scale-aligned comparison.
5. Uniform 10/5/2.5 Hz temporal-reference comparison.
6. Runtime, memory, update rate, completeness, and failure comparison.

### Figures

1. Clean and dropout trajectories on representative straight and turning
   sequences, including KITTI 09/10 where applicable.
2. Paired per-sequence improvement plot rather than only aggregate bars.
3. Gap-local translation and rotation error versus missing-block length.
4. Clean-to-dropout degradation plot for every external method.
5. Directional correction diagnostics showing tangent and normal components on
   at least one improving and one failing turn.

Qualitative examples are selected using predeclared categories or accompanied by
the complete quantitative distribution; they must not be cherry-picked as the
only evidence.

## 12. Execution order and gates

1. Finish and archive the current clean full KITTI 00--10 run.
2. Run and archive the frozen 55-condition internal dropout experiment.
3. Produce the seven-row ablation and apply the decision rules before installing
   or tuning external systems.
4. Standardize one KITTI camera stream for every external method.
5. Reproduce ZeroVO, then DPVO, then ORB-SLAM3 on a short smoke sequence.
6. Run each external method on clean 00--10.
7. Run each verified external method on the identical frozen dropout manifest.
8. Add M+DS if resources permit.
9. Run the mandatory 5 Hz and 2.5 Hz temporal-reference conditions.
10. Only then run supplementary severity and dropout-pattern experiments.

No external baseline is allowed to delay or replace the core internal ablation.
No new method parameter is chosen from final full-sequence results.

## 13. Reproducibility records

For every row in a final table, archive:

- repository URL and exact commit;
- environment file and CUDA/PyTorch versions;
- checkpoint filename and SHA-256 hash;
- complete command and configuration;
- input camera stream and calibration source;
- retained-frame manifest and timestamp handling;
- raw trajectory, raw log, runtime, peak memory, and failure status;
- evaluation command and generated JSON report.

Relevant current implementation files:

- `src/refine_cycle_graph.py`
- `src/refine_gap_translation.py`
- `runs/gap_pose_graph/validate_nonoverlap_windows.py`
- `runs/gap_pose_graph/generate_full_dropout_protocol.py`
- `runs/gap_pose_graph/run_full_dropout_pipeline.py`
- `runs/gap_pose_graph/evaluate_full_kitti.py`
- `runs/gap_pose_graph/evaluate_condition_kitti.py`
- `runs/gap_pose_graph/render_kitti_report.py`
- `src/full_dropout_analysis.py`
- `runs/gap_pose_graph/analyze_full_dropout.py`
- `runs/gap_pose_graph/plot_full_dropout.py`

The frozen internal result is analyzed with one command after all 55 conditions
finish:

```bash
python runs/gap_pose_graph/analyze_full_dropout.py \
  --repo "$PWD" \
  --clean-metrics runs/gap_pose_graph/full_kitti_results/clean_kitti_metrics.json \
  --dropout-metrics /path/to/full_kitti_dropout_v1/dropout_kitti_metrics.json \
  --validation-report /path/to/full_kitti_dropout_v1/validation/report.json \
  --condition-trajectories /path/to/full_kitti_dropout_v1/condition_trajectories \
  --output /path/to/full_kitti_dropout_v1/analysis
```

This command enforces 11 sequences, five masks, all six internal methods, and 55
validation rows. It writes the hierarchical paired-bootstrap statistics, clean
to dropout degradation, per-gap errors by missing-block length, the frozen claim
decision, CSV/JSON/Markdown tables, and PNG/PDF figures. The default bootstrap
seed and repetition count are part of the archived protocol and must not be
changed after result inspection.

## 14. Primary sources for baseline protocol

- OpenVO paper and evaluation protocol:
  <https://arxiv.org/html/2602.19035v2>
- OpenVO official implementation:
  <https://github.com/PhucNDA/OpenVO>
- ZeroVO official implementation:
  <https://github.com/h2xlab/ZeroVO>
- DPVO official implementation:
  <https://github.com/princeton-vl/DPVO>
- ORB-SLAM3 official implementation:
  <https://github.com/UZ-SLAMLab/ORB_SLAM3>
- DROID-SLAM official implementation:
  <https://github.com/princeton-vl/DROID-SLAM>
- TartanVO official implementation:
  <https://github.com/castacks/tartanvo>

## 15. Change log

- **v1.0 — 2026-11-28:** Initial protocol frozen before inspecting full-sequence
  comparison results. Mandatory internal ablation, external baselines, fairness
  tracks, metrics, statistics, claim gates, and execution order established.
- **v1.1 — 2026-11-30:** Development results showed that direction projection
  contributed little and did not prevent systematic scale contamination on
  sequence 01.  Replaced it as the complete method with the ground-truth-free
  normalized multi-scale translation-consistency gate.  Frozen the `0.10`
  threshold before genuine-color evaluation and registered new color-validation
  masks starting at seed `20271130`; retained direction projection, reprojection
  scoring, and correction clipping as required ablations.
