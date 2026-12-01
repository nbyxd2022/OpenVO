# Gap bridge V2 diagnostic

This diagnostic uses ground truth only for offline error attribution.
No proposed online rule may use these errors or labels.

- Conditions: 55
- Missing blocks: 7739
- V1-eligible bridges: 6197
- Ineligible blocks: 1542
- Bridges whose reanchor crosses an ineligible gap: 16
- Archived/recomputed maximum pose difference: 5.002e-12

| Group | bridges | gap t reduction | recovery t reduction | gap r reduction | recovery r reduction |
|---|---:|---:|---:|---:|---:|
| all | 6197 | 80.29% | -244.73% | 51.63% | -104.75% |
| crosses ineligible gap | 16 | 87.40% | -317.88% | 28.31% | -52.54% |
| does not cross | 6181 | 80.27% | -244.55% | 51.67% | -104.87% |

Correction/recovery-translation-penalty Pearson correlation: 0.9824635204903317
