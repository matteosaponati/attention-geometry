# Effect of removing the attention softmax

The completed experiment contains 220 finite runs and is exactly paired to the
multi-head direct-WQK model with `WV`, `WO`, and attention softmax.

## Selected median results

Each cell reports `raw scores / softmax` at the same width and paired seeds.
Accuracy is the common MLM diagnostic for MLM-trained models and native
right-target causal accuracy for AR-trained models.

| Width | Objective / data | Accuracy | Final WQK symmetry | Lambda |
|---:|---|---:|---:|---:|
| 24 | MLM / reciprocal | 0.848 / 0.848 | 0.165 / 0.587 | 0.180 / 0.989 |
| 24 | MLM / irreversible | 0.017 / 0.132 | 0.023 / 0.485 | 0.026 / 0.581 |
| 24 | AR / reciprocal | 1.000 / 1.000 | 0.041 / 0.131 | 0.272 / 0.709 |
| 24 | AR / irreversible | 0.922 / 0.658 | 0.029 / 0.089 | 0.268 / 0.868 |
| 64 | MLM / reciprocal | 0.857 / 0.857 | 0.078 / 0.460 | 0.086 / 0.470 |
| 64 | MLM / irreversible | 0.430 / 0.424 | 0.047 / 0.466 | 0.112 / 0.660 |
| 64 | AR / reciprocal | 1.000 / 1.000 | 0.014 / 0.051 | 0.086 / 0.261 |
| 64 | AR / irreversible | 0.999 / 0.996 | 0.009 / 0.056 | 0.115 / 0.445 |
| 128 | MLM / reciprocal | 0.847 / 0.847 | 0.021 / 0.316 | 0.072 / 0.320 |
| 128 | MLM / irreversible | 0.421 / 0.423 | 0.014 / 0.280 | 0.083 / 0.393 |
| 128 | AR / reciprocal | 1.000 / 1.000 | 0.008 / 0.032 | 0.060 / 0.174 |
| 128 | AR / irreversible | 0.999 / 1.000 | 0.010 / 0.032 | 0.082 / 0.254 |
| 256 | MLM / reciprocal | 0.850 / 0.850 | 0.003 / 0.220 | 0.058 / 0.277 |
| 256 | MLM / irreversible | 0.426 / 0.465 | 0.004 / 0.154 | 0.061 / 0.289 |
| 256 | AR / reciprocal | 1.000 / 1.000 | 0.002 / 0.015 | 0.049 / 0.137 |
| 256 | AR / irreversible | 0.949 / 1.000 | 0.002 / 0.011 | 0.118 / 0.191 |

## Interpretation

Removing softmax almost eliminates the final symmetry signal once the model is
wide. At width 256, both MLM datasets and both AR datasets end with median
`WQK` symmetry between 0.002 and 0.004. The paired softmax MLM runs retain
symmetry of 0.220 and 0.154. The objective-dependent symmetry gap therefore
depends strongly on the softmax even after `WV` and `WO` are present.

This collapse in symmetry does not imply a comparable collapse in task
performance. At widths 64–128, the raw-score model essentially matches the
softmax model on all four conditions. Reciprocal accuracy remains saturated at
larger widths, although irreversible AR falls from 1.000 to 0.949 at width 256.
Narrow irreversible MLM is the main failure regime.

Raw-score training also moves `WQK` much less. At width 256, median lambda is
0.049–0.118 without softmax, versus 0.137–0.289 with softmax. Learned `WV` and
`WO` can carry the necessary transformation while the direct score matrix
stays close to its nonsymmetric initialization.

The result strengthens the causal interpretation of the earlier softmax
comparison: row normalization and competition between attention positions are
what drive the large MLM symmetry response. Symmetry is not itself necessary
for high task accuracy in the raw-score model.
