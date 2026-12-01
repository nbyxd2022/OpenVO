# Gap recovery V2 development sweep

This is a development-set mechanism sweep, not a held-out final result.

| method | t_rel | gain | ATE | gain | gap t gain | recovery t gain | W/L |
|---|---:|---:|---:|---:|---:|---:|---:|
| selected_all_gaps | 7.8636% | 45.82% | 89.3613 m | 50.62% | 79.30% | 12.74% | 11/0 |
| full_carry | 7.8861% | 45.66% | 89.6775 m | 50.44% | 78.81% | 12.74% | 11/0 |
| selected_all_gaps_all_rotation | 8.0821% | 44.31% | 91.7277 m | 49.31% | 79.30% | 12.74% | 11/0 |
| selected_all_rotation | 8.1319% | 43.97% | 91.5974 m | 49.38% | 78.81% | 12.74% | 11/0 |
| baseline_all_gaps | 8.3815% | 42.25% | 90.9898 m | 49.72% | 78.13% | 0.00% | 11/0 |
| baseline_full_carry | 8.3918% | 42.18% | 91.2610 m | 49.57% | 78.06% | -0.00% | 11/0 |
| baseline_all_gaps_all_rotation | 8.5764% | 40.91% | 93.3706 m | 48.40% | 78.13% | -0.00% | 10/1 |
| baseline_all_rotation | 8.6181% | 40.62% | 93.1940 m | 48.50% | 78.06% | -0.00% | 10/1 |
| baseline | 14.5137% | 0.00% | 180.9572 m | 0.00% | 0.00% | 0.00% | 0/0 |

Best method t_rel relative-gain 95% CI: [33.24%, 55.87%].
Condition W/T/L: [55, 0, 0]; sequence W/T/L: [11, 0, 0].