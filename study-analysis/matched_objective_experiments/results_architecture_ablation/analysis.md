# One-layer MLP architecture ablation (no warm-up)

The comparison contains 220 exactly paired runs: 11 widths, 5 seeds, two datasets, and two objectives. Both architectures use a constant learning rate of 0.001 for 1,000 steps, with no warm-up or decay.

The baseline is the one-layer, one-head attention-only model. The new model adds one pre-normalized 4x GELU feed-forward block with a residual connection after self-attention. All baseline parameters are initialized identically before the MLP-specific parameters are drawn.

## Mean endpoint results

Each cell is `attention only -> attention + MLP` and averages all widths and seeds in that condition.

| Objective / data | Native forward | Native backward | Final WQK symmetry | Update symmetry | Relative update energy |
|---|---:|---:|---:|---:|---:|
| MLM / reciprocal | 0.762 -> 0.793 | 0.762 -> 0.794 | 0.568 -> 0.549 | 0.720 -> 0.720 | 5.248 -> 2.976 |
| MLM / irreversible | 0.168 -> 0.308 | 0.159 -> 0.313 | 0.423 -> 0.485 | 0.578 -> 0.684 | 2.819 -> 2.169 |
| AR / reciprocal | 0.959 -> 0.989 | 0.959 -> 0.989 | 0.131 -> 0.112 | 0.167 -> 0.154 | 5.010 -> 2.493 |
| AR / irreversible | 0.728 -> 0.804 | 0.004 -> 0.004 | 0.101 -> 0.096 | 0.122 -> 0.125 | 4.824 -> 2.507 |

## Paired MLP effects

Deltas are `attention + MLP - attention only`; intervals are normal-approximation 95% confidence intervals over the 55 paired width/seed runs in each row.

| Objective / data | Metric | Mean delta | 95% CI | Positive pairs |
|---|---|---:|---:|---:|
| MLM / reciprocal | Native forward accuracy | 0.031 | [0.001, 0.062] | 53% |
|  | Native backward accuracy | 0.032 | [0.002, 0.063] | 51% |
|  | Final WQK symmetry | -0.019 | [-0.061, 0.022] | 20% |
|  | WQK update symmetry | 0.000 | [-0.028, 0.029] | 31% |
|  | Relative update energy | -2.271 | [-3.400, -1.142] | 20% |
| MLM / irreversible | Native forward accuracy | 0.140 | [0.118, 0.161] | 95% |
|  | Native backward accuracy | 0.154 | [0.132, 0.177] | 95% |
|  | Final WQK symmetry | 0.062 | [0.010, 0.113] | 47% |
|  | WQK update symmetry | 0.106 | [0.050, 0.162] | 58% |
|  | Relative update energy | -0.650 | [-1.203, -0.096] | 33% |
| AR / reciprocal | Native forward accuracy | 0.031 | [0.005, 0.057] | 69% |
|  | Native backward accuracy | 0.031 | [0.005, 0.056] | 76% |
|  | Final WQK symmetry | -0.019 | [-0.035, -0.003] | 25% |
|  | WQK update symmetry | -0.013 | [-0.031, 0.005] | 31% |
|  | Relative update energy | -2.518 | [-3.288, -1.747] | 4% |
| AR / irreversible | Native forward accuracy | 0.076 | [0.046, 0.107] | 93% |
|  | Native backward accuracy | -0.000 | [-0.000, 0.000] | 38% |
|  | Final WQK symmetry | -0.005 | [-0.021, 0.011] | 42% |
|  | WQK update symmetry | 0.002 | [-0.017, 0.022] | 55% |
|  | Relative update energy | -2.317 | [-2.926, -1.707] | 7% |

## Qualitative contrast check

All values below are paired mean differences. Matching signs across architectures indicate that the qualitative contrast survived adding the MLP.

| Contrast | Metric | Attention only | Attention + MLP |
|---|---|---:|---:|
| MLM: reciprocal - irreversible | Native backward accuracy | 0.603 | 0.481 |
| AR: reciprocal - irreversible | Native backward accuracy | 0.955 | 0.985 |
| Reciprocal: MLM - AR | Final WQK symmetry | 0.437 | 0.437 |
| Irreversible: MLM - AR | Final WQK symmetry | 0.322 | 0.389 |

## Interpretation

Adding the MLP most consistently improves the irreversible tasks. Pooled native accuracy rises by +0.140 forward and +0.154 backward for MLM, and irreversible AR forward accuracy rises by +0.076. The MLP does not change irreversible AR backward accuracy, which remains near zero as expected from the information-losing mapping.

The reciprocal accuracy gains are almost entirely narrow-width convergence effects. Reciprocal MLM forward accuracy changes by +0.210 at d=8 and +0.141 at d=12, but by at most 0.007 from d=16 upward. Reciprocal AR changes by +0.332 at d=8 and by at most 0.004 from d=12 upward because the attention-only model is already saturated. In contrast, the irreversible MLM forward gain averages +0.199 even across d>=48.

The WQK geometry changes are smaller and width-dependent. Pooled final WQK symmetry increases for irreversible MLM by +0.062, decreases for reciprocal AR by -0.019, and has intervals spanning zero in the other two conditions. Relative WQK update energy is lower in all four pooled conditions. The main reciprocal-versus-irreversible behavioral contrasts and the higher MLM-versus-AR WQK symmetry both retain their signs.

## Scope notes

Across the width grid, mean parameter count changes from 79,601 to 179,246 (2.25x). Consequently, this is an architectural-capacity ablation: any changes include both the MLP computation and its added parameters.

The confidence intervals summarize paired variation over widths and seeds; they are descriptive because widths are deliberately heterogeneous experimental conditions rather than exchangeable samples from a population.
