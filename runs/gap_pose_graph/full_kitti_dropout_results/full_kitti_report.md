# Full KITTI 00--10 evaluation

No trajectory alignment or scale fitting is applied. Lower is better.

## Clean sequences

| Method | t_rel (%) | gain | r_rel (deg/100m) | gain | ATE (m) | gain |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 8.7136 | +0.00% | 3.4416 | +0.00% | 92.6892 | +0.00% |
| local | 8.7136 | +0.00% | 3.4416 | +0.00% | 92.6892 | +0.00% |
| directional_graph | 9.1167 | -4.63% | 3.4416 | +0.00% | 104.3009 | -12.53% |
| directional_combined | 9.1167 | -4.63% | 3.4416 | +0.00% | 104.3009 | -12.53% |
| combined | 9.1490 | -5.00% | 3.4416 | +0.00% | 104.2558 | -12.48% |
| gated_graph | 9.1490 | -5.00% | 3.4416 | +0.00% | 104.2558 | -12.48% |
| motion_aware | 9.1490 | -5.00% | 3.4416 | +0.00% | 104.2558 | -12.48% |
| ungated_graph | 9.0092 | -3.39% | 3.4416 | +0.00% | 103.8530 | -12.04% |

### Directional combined by sequence

| Sequence | baseline t_rel | method t_rel | gain | baseline ATE | method ATE | gain |
|---|---:|---:|---:|---:|---:|---:|
| 00 | 10.8228 | 9.3393 | +13.71% | 119.5356 | 116.9973 | +2.12% |
| 01 | 6.2446 | 18.8654 | -202.11% | 141.5591 | 305.7200 | -115.97% |
| 02 | 9.6607 | 8.9092 | +7.78% | 227.9581 | 215.6379 | +5.40% |
| 03 | 4.7423 | 4.4430 | +6.31% | 9.1847 | 6.4605 | +29.66% |
| 04 | 4.2423 | 4.2423 | +0.00% | 12.5259 | 12.5259 | +0.00% |
| 05 | 10.2004 | 9.1404 | +10.39% | 94.5540 | 91.5466 | +3.18% |
| 06 | 9.1918 | 8.3410 | +9.26% | 56.6304 | 55.0404 | +2.81% |
| 07 | 11.4672 | 10.2515 | +10.60% | 51.8948 | 48.3856 | +6.76% |
| 08 | 10.0326 | 8.9558 | +10.73% | 155.8712 | 150.0163 | +3.76% |
| 09 | 6.9817 | 6.9817 | +0.00% | 55.2512 | 55.2512 | +0.00% |
| 10 | 12.2635 | 10.8136 | +11.82% | 94.6166 | 89.7283 | +5.17% |

## Irregular block dropout

The table pools condition-sequence pairs with equal weight.

| Method | t_rel (%) | gain | r_rel (deg/100m) | gain | ATE (m) | gain |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 13.8164 | +0.00% | 5.0150 | +0.00% | 165.7377 | +0.00% |
| local | 13.8114 | +0.04% | 5.0124 | +0.05% | 165.6566 | +0.05% |
| directional_graph | 14.2892 | -3.42% | 5.0150 | +0.00% | 174.2111 | -5.11% |
| directional_combined | 14.2875 | -3.41% | 5.0124 | +0.05% | 174.1349 | -5.07% |
| combined | 14.3154 | -3.61% | 5.0124 | +0.05% | 174.4001 | -5.23% |
| gated_graph | 14.3180 | -3.63% | 5.0150 | +0.00% | 174.4765 | -5.27% |
| motion_aware | 14.3154 | -3.61% | 5.0124 | +0.05% | 174.4001 | -5.23% |
| ungated_graph | 14.3197 | -3.64% | 5.0150 | +0.00% | 174.0313 | -5.00% |

## Interpretation rule

The main method is accepted as a global improvement only if it improves mean KITTI translation error without a material rotation regression and does not concentrate its gain in a small subset of sequences. ATE is reported as a secondary drift diagnostic, not used alone to claim KITTI superiority.
