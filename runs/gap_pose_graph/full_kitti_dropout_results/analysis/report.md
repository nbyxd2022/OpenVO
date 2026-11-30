# Full KITTI irregular-dropout analysis

All parameters and masks were frozen before this analysis. Positive gain means lower error.

## Six-method ablation

| Method | Clean t_rel | Dropout t_rel | Dropout gain (95% CI) | Dropout r_rel | Dropout ATE | Seq. W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 8.714% | 13.816% | +0.00% [+0.00%, +0.00%] | 5.015 | 165.738 m | 0/11/0 |
| local | 8.714% | 13.811% | +0.04% [-0.60%, +0.97%] | 5.012 | 165.657 m | 3/0/8 |
| gated_graph | 9.149% | 14.318% | -3.63% [-16.62%, +3.85%] | 5.015 | 174.477 m | 7/2/2 |
| directional_graph | 9.117% | 14.289% | -3.42% [-16.58%, +4.16%] | 5.015 | 174.211 m | 7/2/2 |
| combined | 9.149% | 14.315% | -3.61% [-16.44%, +3.82%] | 5.012 | 174.400 m | 8/0/3 |
| directional_combined | 9.117% | 14.288% | -3.41% [-16.18%, +4.07%] | 5.012 | 174.135 m | 8/0/3 |

## Complete method

- Clean t_rel change: -4.63%.
- Dropout t_rel change: -3.41%, 95% CI [-16.18%, +4.07%].
- Baseline clean-to-dropout degradation: +58.56%.
- Method clean-to-dropout degradation: +56.72%.
- Gap translation change: +76.63%.
- Gap rotation change: +46.77%.
- Frozen decision: **short-term gap robustness**.

## Diagnostics

- Gap transitions evaluated: 7757.
- Graph accepted/rejected: 42/13.
- Local/combined bridges: 551/551.
