# Tangent-projected OpenVO refinement under irregular frame gaps

## Scope

This experiment keeps the released OpenVO network and all preprocessing models
frozen.  It studies driving trajectories with irregularly missing frames.  The
current evidence is limited to KITTI odometry sequences 05, 07, 09, and 10; it
does not yet establish cross-dataset or low-speed-campus generalization.

## Method

The adjacent OpenVO estimates remain the primary trajectory.  OpenVO is also
queried for regular two-frame edges.  Let

```
t_base = translation of the two composed adjacent estimates
t_skip = translation of the direct two-frame OpenVO estimate
r      = t_skip - t_base
u      = t_base / ||t_base||
```

The original graph admits the full cycle residual `r`.  The directional graph
admits only its component along the baseline two-frame chord:

```
r_tangent = u (u^T r)
t_directional = t_base + r_tangent
```

This is implemented by `normal_gain=0` in `refine_cycle_graph`.  The default is
still `normal_gain=1`, so prior results remain reproducible.  The original
cycle-coherence gate (`0.65`), adjacent/skip weights (`1/3`), robust scale
(`0.05 m`), eight IRLS iterations, and fixed rotations are unchanged.  The
result is followed by the existing isolated-gap 6-DoF bridge and drift-neutral
`0.5 s` reanchor.

The earlier `30 deg/s AND 20% gap disagreement` hard gate did not trigger on
the first blind set.  It is retained as a negative ablation, not treated as the
main contribution.

## Frozen evaluation protocol

The three batches contain 20 mutually non-overlapping 151-frame windows and
140 conditions.  Window selection used ground-truth path length and cumulative
rotation, but never OpenVO error.  Runtime decisions use no ground truth.

| Batch | Windows | Conditions | Dropout seeds | Role |
|---|---:|---:|---|---|
| Development | 8 | 48 | 20261201--20261205 | graph and local-rule development |
| First blind | 8 | 48 | 20261221--20261225 | exposed turning failures |
| Directional holdout | 4 | 44 | 20270101--20270110 | independent test of tangent projection |

Each dropout mask removes 30 of 151 frames in ten variable-length contiguous
blocks.  Clean and dropout trajectories share the same window.  Reported ATE
uses the first pose as a fixed origin without post-hoc similarity alignment.

## Directional holdout result

The third batch was not used to choose the tangent projection.

| Subset | OpenVO ATE | Original combined | Directional combined |
|---|---:|---:|---:|
| Overall (44) | 2.889 m | 2.439 m (-15.58%) | **2.397 m (-17.04%)** |
| Dropout (40) | 2.797 m | 2.372 m (-15.21%) | **2.329 m (-16.73%)** |
| Straight / lower-turn (22) | 2.884 m | 1.992 m (-30.93%) | **1.984 m (-31.19%)** |
| Turning (22) | 2.895 m | 2.887 m (-0.28%) | **2.810 m (-2.95%)** |

The directional method improved 33/44 conditions and worsened 9.  Material
regressions above `0.1 m` fell from 9 with the original combined method to 5.

## Three-batch aggregate

Pooled over all 140 conditions, mean ATE changes from `5.864 m` for frozen
OpenVO to `5.234 m` for the directional combined method, a `10.75%` reduction.
It improves 117 conditions, worsens 16, and has 10 material regressions above
`0.1 m`.  The original combined method improves 110, worsens 23, and has 16
material regressions.

To avoid treating masks from one trajectory as independent samples, confidence
intervals use a deterministic bootstrap over the 20 windows with equal window
weight:

| Subset | Directional reduction | 95% cluster-bootstrap interval |
|---|---:|---:|
| Overall | **10.28%** | **[5.56%, 17.26%]** |
| Dropout | **8.77%** | **[4.42%, 15.76%]** |
| Turning | **3.61%** | **[1.15%, 6.18%]** |

Against the original combined method, tangent projection lowers per-window ATE
by another `0.082 m` on average, with a paired 95% interval of
`[0.036, 0.140] m`.  It is better on 16/20 windows and worse on one.  On the ten
turning windows it is better on nine, worse on none, and gains `0.120 m` with a
paired interval of `[0.046, 0.221] m`.

## Interpretation and limits

The evidence supports tangent projection as a structural improvement over the
isotropic translation graph: it increases straight and turning accuracy without
introducing a sample-level threshold.  It does not eliminate every failure.
The older KITTI-10 high-turn/high-gap-conflict cases and some new KITTI-05/09
conditions show that more than one failure mechanism remains.

The results must not yet be described as general VO superiority.  They cover
short KITTI windows, use weights that may include KITTI training data, and do
not compare against other VO systems.  A later cross-dataset study and full
sequence evaluation are required.

## Reproducibility

- Core graph: `src/refine_cycle_graph.py`
- Gap bridge: `src/refine_gap_translation.py`
- Frozen evaluator: `runs/gap_pose_graph/validate_nonoverlap_windows.py`
- Window selection: `runs/gap_pose_graph/select_motion_windows.py`
- Archived selections and reports: `runs/gap_pose_graph/directional_results/`

