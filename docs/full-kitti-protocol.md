# Frozen full-KITTI evaluation protocol

The authoritative comparison design, external-baseline policy, statistics, and
claim gates are defined in `docs/comparison-experiment-protocol.md`. If the two
documents differ, that comparison protocol takes precedence.

## Purpose

The complete KITTI odometry sequences 00--10 test whether the improvements seen
on short, non-overlapping windows survive long-term trajectory accumulation. No
network weight is trained or fine-tuned. The clean experiment is run first; the
dropout experiment starts only after clean results have been archived.

## Clean evaluation

- Sequences: all public-ground-truth KITTI odometry sequences 00--10.
- Input: every frame in temporal order, measured timestamps, estimated camera
  intrinsics, and cached Metric3Dv2 depth.
- Methods: frozen OpenVO baseline and seven deterministic refinement ablations.
- Primary metric: KITTI translation error over 100--800 m segments.
- Secondary metrics: KITTI rotation error, ATE without alignment, and scale
  error. ATE alone is not used to claim a global improvement.
- Alignment: none; each estimate and reference is only expressed relative to its
  own first pose by the evaluator.

## Pre-registered irregular dropout

`generate_full_dropout_protocol.py` creates five deterministic masks per
sequence. Each removes approximately 20% of frames exactly after rounding, in
separated contiguous blocks of 1--5 frames. The first and last frames are always
retained. Seeds start at `20270201`; sequence and mask indices deterministically
produce distinct masks. Images, poses, and model errors are never consulted.

This yields 55 dropout condition-sequence runs. The same manifest is immutable
on resume. Changing mask count, rate, or seed requires a new work directory and
must be reported as a separate experiment.

The `20270201` manifest is the archived mixed-input development protocol. The
genuine-color held-out validation defined by comparison protocol v1.1 uses the
same generator and parameters with newly pre-registered base seed `20271130`.
The two manifests remain separately labelled and are not pooled as though both
were blind tests.

## Cache validity

The released OpenVO translation LSTM interprets a two-dimensional batch as an
unbatched temporal sequence. Consequently, predictions depend on exact batch
composition. A final edge prediction from one dropout mask must not be reused
for another mask, even when the physical source and destination frames match.

Each exact condition is therefore inferred once and stored in its own compressed
edge cache. All refinement ablations reuse that cache. Resume logic checks
the complete retained-frame vector and expected edge count before accepting a
cache, preventing stale or cross-mask results from being silently reused.

## Dropout metrics

For each condition, ground truth is subset to the same retained frames and both
trajectories are reindexed contiguously. KITTI-style segment errors remain based
on travelled distance. The evaluator's nominal speed field is invalid after
reindexing and is not used. Results report:

- equal-sequence means inside each mask;
- equal condition-sequence pooled means across all masks;
- per-sequence values to expose concentrated gains or regressions;
- gap-local translation and rotation errors from the validation report.

## Frozen decision rule

The directional combined method is considered a global improvement only if it
reduces mean KITTI translation error without a material rotation regression and
the gain is not confined to a small subset of sequences. If only gap-local error
improves reliably, the claim is narrowed to short-term robustness under
irregular frame loss. Clean-sequence deterioration is always reported.

The one-command dropout runner is `run_full_dropout_pipeline.py`. It creates or
verifies the frozen manifest, resumes exact-condition caches, evaluates matched
sparse trajectories, and writes a Markdown comparison against the archived
clean metrics.
