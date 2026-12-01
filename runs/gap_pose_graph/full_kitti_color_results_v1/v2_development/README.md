# TGSC-V2 development record

This directory records the post-V1 mechanism diagnosis and cached-trajectory
development sweep.  It is **not** a final held-out result: the same five V1
dropout masks were inspected while selecting the V2 mechanism.  V2 must be
evaluated on newly preregistered masks before its performance is claimed.

## Frozen V2 rule after this sweep

- use the frozen scale-consistency gate for the redundant translation graph;
- bridge every supported irregular interval (`gap_factor = 1.5`) with the
  time-scaled two-sided translation forecast;
- bridge rotation only when the predicted gap rotation exceeds 8 degrees;
- propagate the corrected SE(3) state persistently and never force it back to
  the original OpenVO trajectory;
- use one retained post-gap step as lookahead (one-frame output latency).

## Development evidence

The original V1 0.5-second reanchor caused recovery-step translation error to
increase by 244.73%; correction magnitude and recovery penalty had Pearson
correlation 0.982.  Persistent bridging removes that artificial recovery
penalty.

Directly on baseline OpenVO, persistent SE(3) bridging reduced pooled dropout
`t_rel` from 14.514% to 8.381% (42.25%) and ATE from 180.96 m to 90.99 m
(49.72%).  The paired hierarchical-bootstrap 95% interval for the `t_rel`
gain was [29.05%, 53.10%], with 11/11 sequence wins and 52/55 condition wins.

The complete scale-consistent plus persistent-bridge system reduced `t_rel` to
7.864% (45.82%), ATE to 89.36 m (50.62%), and won all 55 development
conditions.  Its paired hierarchical-bootstrap 95% interval for `t_rel` gain
was [33.24%, 55.87%].

Unconditionally bridging rotation was worse than the frozen 8-degree rule
(44.31% versus 45.82% `t_rel` gain for the complete system), supporting the
large-turn rotation gate.  These values are development evidence only.

The post-freeze holdout is preregistered in
`runs/gap_pose_graph/tgsc_v2_holdout_masks_20271201.json` with SHA-256
`1c4ab3cd91f6010b1778487c2dd0311c0478595cd37f54d806ce61062e0ee582`.
