# Full KITTI 00--10 evaluation

No trajectory alignment or scale fitting is applied. Lower is better.

## Clean sequences

| Method | t_rel (%) | gain | r_rel (deg/100m) | gain | ATE (m) | gain |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 8.6660 | +0.00% | 3.3627 | +0.00% | 90.4843 | +0.00% |
| local | 8.6660 | +0.00% | 3.3627 | +0.00% | 90.4843 | +0.00% |
| gated_graph | 9.2085 | -6.26% | 3.3627 | +0.00% | 104.6511 | -15.66% |
| combined | 9.2085 | -6.26% | 3.3627 | +0.00% | 104.6511 | -15.66% |
| scale_consistent | 8.0637 | +6.95% | 3.3627 | +0.00% | 88.5338 | +2.16% |
| directional_graph | 9.1859 | -6.00% | 3.3627 | +0.00% | 104.8698 | -15.90% |
| directional_combined | 9.1859 | -6.00% | 3.3627 | +0.00% | 104.8698 | -15.90% |
| motion_aware | 9.2085 | -6.26% | 3.3627 | +0.00% | 104.6511 | -15.66% |
| ungated_graph | 8.9841 | -3.67% | 3.3627 | +0.00% | 103.1881 | -14.04% |

### Scale-consistent method by sequence

| Sequence | baseline t_rel | method t_rel | gain | baseline ATE | method ATE | gain |
|---|---:|---:|---:|---:|---:|---:|
| 00 | 10.9051 | 9.5980 | +11.99% | 120.6431 | 118.4788 | +1.79% |
| 01 | 6.0300 | 6.0300 | +0.00% | 114.6838 | 114.6838 | +0.00% |
| 02 | 9.4619 | 9.4619 | +0.00% | 237.1855 | 237.1855 | +0.00% |
| 03 | 4.6266 | 4.6266 | +0.00% | 10.5199 | 10.5199 | +0.00% |
| 04 | 4.4653 | 4.4653 | +0.00% | 12.6015 | 12.6015 | +0.00% |
| 05 | 10.2004 | 9.1892 | +9.91% | 94.5528 | 90.7601 | +4.01% |
| 06 | 9.1665 | 8.3432 | +8.98% | 56.1703 | 54.4210 | +3.11% |
| 07 | 11.4672 | 10.2807 | +10.35% | 51.8953 | 48.3770 | +6.78% |
| 08 | 10.1710 | 9.2867 | +8.69% | 145.5428 | 140.4344 | +3.51% |
| 09 | 6.9532 | 6.9532 | +0.00% | 59.9621 | 59.9621 | +0.00% |
| 10 | 11.8787 | 10.4653 | +11.90% | 91.5706 | 86.4477 | +5.59% |

## Irregular block dropout

The table pools condition-sequence pairs with equal weight.

| Method | t_rel (%) | gain | r_rel (deg/100m) | gain | ATE (m) | gain |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 14.5137 | +0.00% | 5.1816 | +0.00% | 180.9572 | +0.00% |
| local | 14.4890 | +0.17% | 5.1713 | +0.20% | 180.8765 | +0.04% |
| gated_graph | 15.0037 | -3.38% | 5.1816 | +0.00% | 189.1219 | -4.51% |
| combined | 14.9815 | -3.22% | 5.1713 | +0.20% | 189.0422 | -4.47% |
| scale_consistent | 14.1491 | +2.51% | 5.1713 | +0.20% | 179.1507 | +1.00% |
| directional_graph | 14.9758 | -3.18% | 5.1816 | +0.00% | 188.8345 | -4.35% |
| directional_combined | 14.9540 | -3.03% | 5.1713 | +0.20% | 188.7546 | -4.31% |
| motion_aware | 14.9815 | -3.22% | 5.1713 | +0.20% | 189.0422 | -4.47% |
| ungated_graph | 15.0429 | -3.65% | 5.1816 | +0.00% | 188.4708 | -4.15% |

## Interpretation rule

The main method is accepted as a global improvement only if it improves mean KITTI translation error without a material rotation regression and does not concentrate its gain in a small subset of sequences. ATE is reported as a secondary drift diagnostic, not used alone to claim KITTI superiority.
