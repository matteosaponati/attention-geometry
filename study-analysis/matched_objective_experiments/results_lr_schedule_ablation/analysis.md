# Learning-rate schedule ablation

The comparison contains 220 exactly paired runs: 11 widths, five seeds, two datasets, and two objectives. The baseline warms linearly to 0.001 over 50 steps and then decays linearly; the ablation uses a constant learning rate of 0.001 with no warmup or decay.

The summed learning rates over 1,000 steps are 0.501 for the baseline and 1.000 for constant LR. Constant LR therefore has 1.996 times the integrated nominal step size; this is a practical schedule-removal test, not an exposure-matched isolation of schedule shape.

## Mean endpoint results

| Objective / data | Native forward | Native backward | Final WQK symmetry | Update symmetry | Relative update energy |
|---|---:|---:|---:|---:|---:|
| MLM / reciprocal | 0.697 -> 0.762 | 0.697 -> 0.762 | 0.443 -> 0.568 | 0.695 -> 0.720 | 2.054 -> 5.248 |
| MLM / irreversible | 0.157 -> 0.168 | 0.145 -> 0.159 | 0.322 -> 0.423 | 0.525 -> 0.578 | 1.145 -> 2.819 |
| AR / reciprocal | 0.909 -> 0.959 | 0.909 -> 0.959 | 0.085 -> 0.131 | 0.125 -> 0.167 | 2.376 -> 5.010 |
| AR / irreversible | 0.627 -> 0.728 | 0.004 -> 0.004 | 0.075 -> 0.101 | 0.108 -> 0.122 | 1.773 -> 4.824 |

## Qualitative contrast check

All values below are paired mean differences. Matching signs across schedules indicate that the qualitative contrast survived.

| Contrast | Metric | Baseline | Constant LR |
|---|---|---:|---:|
| MLM: reciprocal - irreversible | Native backward accuracy | 0.551 | 0.603 |
| AR: reciprocal - irreversible | Native backward accuracy | 0.905 | 0.955 |
| Reciprocal: MLM - AR | Final WQK symmetry | 0.358 | 0.437 |
| Irreversible: MLM - AR | Final WQK symmetry | 0.247 | 0.322 |

## Interpretation

Constant LR converged successfully in every run, so warmup and decay were not required for numerical stability. It generally produced larger parameter movement and changed several endpoint magnitudes, especially at narrow widths. The central reciprocal versus irreversible behavioral separation and the higher final WQK symmetry of MLM relative to target-only AR retained the same sign under both schedules.

Because constant LR nearly doubles integrated nominal step size, absolute symmetry and update-energy values should be described as schedule-sensitive rather than invariant.
