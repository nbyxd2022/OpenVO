# Full KITTI irregular-dropout analysis

All parameters and masks were frozen before this analysis. Positive gain means lower error.

## 7-method ablation

| Method | Clean t_rel | Dropout t_rel | Dropout gain (95% CI) | Dropout r_rel | Dropout ATE | Seq. W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 8.666% | 14.514% | +0.00% [+0.00%, +0.00%] | 5.182 | 180.957 m | 0/11/0 |
| local | 8.666% | 14.489% | +0.17% [-0.43%, +1.10%] | 5.171 | 180.877 m | 4/0/7 |
| gated_graph | 9.208% | 15.004% | -3.38% [-15.73%, +3.65%] | 5.182 | 189.122 m | 6/3/2 |
| combined | 9.208% | 14.981% | -3.22% [-15.21%, +3.68%] | 5.171 | 189.042 m | 8/0/3 |
| scale_consistent | 8.064% | 14.149% | +2.51% [+1.27%, +3.89%] | 5.171 | 179.151 m | 9/0/2 |
| directional_graph | 9.186% | 14.976% | -3.18% [-15.96%, +3.94%] | 5.182 | 188.834 m | 6/3/2 |
| directional_combined | 9.186% | 14.954% | -3.03% [-15.12%, +3.95%] | 5.171 | 188.755 m | 8/0/3 |

## Complete method

- Clean t_rel change: +6.95%.
- Dropout t_rel change: +2.51%, 95% CI [+1.27%, +3.89%].
- Baseline clean-to-dropout degradation: +67.48%.
- Method clean-to-dropout degradation: +75.47%.
- Gap translation change: +81.83%.
- Gap rotation change: +48.53%.
- Frozen decision: **global improvement**.

## Diagnostics

- Gap transitions evaluated: 7739.
- Graph accepted/rejected: 37/18.
- Local/combined bridges: 537/537.
- Scale-consistency graph uses/fallbacks: 32/5.
