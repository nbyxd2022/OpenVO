# Full KITTI 00--10 clean-sequence archive

This directory archives the frozen full-sequence clean evaluation completed on
2026-11-29. The raw trajectories and depth caches remain on the experiment
server because of their size. `clean_kitti_metrics.json` and
`clean_validation_report.json` are copied verbatim from that run.

The primary comparison is released OpenVO (`baseline`) versus the complete
direction-aware method (`directional_combined`). Clean sequences contain no
temporal gaps, so the local gap bridge is inactive and the complete method is
equivalent to the directional graph on this condition.

The released baseline closely reproduces the OpenVO paper on KITTI 00--10:
`t_rel=8.714%`, `r_rel=3.442 deg/100m`, and `ATE=92.689 m`. The complete method
improves eight sequences and is rejected on two, but has a severe regression on
KITTI 01. Consequently, the official all-sequence clean mean worsens to
`t_rel=9.117%` and `ATE=104.301 m`. This failure is retained and must not be
silently excluded from final reporting.
