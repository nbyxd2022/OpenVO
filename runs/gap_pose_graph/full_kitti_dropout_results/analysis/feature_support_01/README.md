# KITTI 01 dropout feature-support audit

This audit measures every retained-frame transition that crosses one or more
missing frames in the five frozen KITTI 01 masks. It uses up to 2,000
Shi--Tomasi corners, pyramidal KLT tracking, a 1.5-pixel forward/backward check,
and essential-matrix RANSAC followed by `recoverPose`. Ground truth is used only
to associate image support with the already measured OpenVO step error.

The 386 gap transitions contain substantial visual support. The median number
of forward/backward-valid tracks is 215 (5th percentile 72), the median pose
inlier count is 103 (5th percentile 23.5), and 93.0% pass the frozen geometry
quality rule. Only 4/386 transitions have fewer than 20 valid tracks and 17/386
have fewer than 20 pose inliers.

| Missing frames | Pairs | Tracks median / p05 | Pose inliers median / p05 | Geometry valid | Baseline translation error median |
|---:|---:|---:|---:|---:|---:|
| 1 | 92 | 244 / 145.8 | 111 / 43.6 | 93.5% | 1.094 m |
| 2 | 76 | 223.5 / 103.8 | 95 / 28.8 | 90.8% | 3.144 m |
| 3 | 76 | 226.5 / 105.8 | 127 / 49.8 | 94.7% | 5.822 m |
| 4 | 82 | 192.5 / 46.1 | 92.5 / 13.0 | 91.5% | 7.898 m |
| 5 | 60 | 166 / 43.5 | 85.5 / 22.6 | 95.0% | 9.262 m |

Translation error is strongly associated with missing-frame count (Spearman
rho 0.852), but only weakly with pose-inlier count (rho -0.185). Among the 27
transitions with at least 10 m translation error, the median valid-track and
pose-inlier counts remain 155 and 82, and all 27 pass the geometry rule. Within
the five-missing-frame group, the correlations between error and valid tracks
or pose inliers are -0.017 and 0.009.

Therefore KITTI 01's large dropout error cannot be attributed primarily to a
lack of sparse correspondences. The evidence instead points to interval/scale
handling or another ill-conditioned part of the motion estimator. Match count
alone must not be used to claim that a frame pair is fundamentally
unrecoverable; an observability claim also requires parallax, depth,
candidate-separability, and uncertainty evidence.

- `pairs.csv` contains every audited transition and its corresponding errors.
- `summary.json` contains the frozen grouped counts and percentiles.
