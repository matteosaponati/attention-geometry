# Standard multi-head attention plus MLP result

The completed experiment contains 220 finite runs for factorized
`WQ`/`WK`/`WV`, learned `WO`, per-head softmax, and a width-`4d` GELU MLP.

## Selected median results

Accuracy is the common MLM diagnostic for MLM-trained models and native
right-target causal accuracy for AR-trained models. `Headwise symmetry` is the
energy-weighted primary metric; `aggregate symmetry` is measured after summing
the effective matrices of all heads.

| Width | Objective / data | Accuracy | Headwise symmetry | Aggregate symmetry | Lambda |
|---:|---|---:|---:|---:|---:|
| 24 | MLM / reciprocal | 0.848 | 0.599 | 0.735 | 2.599 |
| 24 | MLM / irreversible | 0.286 | 0.560 | 0.703 | 2.918 |
| 24 | AR / reciprocal | 1.000 | 0.112 | 0.128 | 1.723 |
| 24 | AR / irreversible | 0.928 | 0.161 | 0.178 | 2.167 |
| 64 | MLM / reciprocal | 0.857 | 0.259 | 0.572 | 0.753 |
| 64 | MLM / irreversible | 0.431 | 0.196 | 0.604 | 1.172 |
| 64 | AR / reciprocal | 1.000 | 0.030 | 0.066 | 0.454 |
| 64 | AR / irreversible | 0.937 | 0.035 | 0.069 | 0.525 |
| 128 | MLM / reciprocal | 0.847 | 0.118 | 0.482 | 0.439 |
| 128 | MLM / irreversible | 0.424 | 0.059 | 0.478 | 0.618 |
| 128 | AR / reciprocal | 1.000 | 0.015 | 0.036 | 0.227 |
| 128 | AR / irreversible | 0.998 | 0.018 | 0.055 | 0.321 |
| 256 | MLM / reciprocal | 0.850 | 0.050 | 0.406 | 0.369 |
| 256 | MLM / irreversible | 0.474 | 0.022 | 0.359 | 0.450 |
| 256 | AR / reciprocal | 1.000 | 0.006 | 0.019 | 0.162 |
| 256 | AR / irreversible | 0.997 | 0.008 | 0.021 | 0.342 |

## Comparison with the paired no-MLP layer

Adding the MLP preserves the central objective effect: the effective query-key
geometry is substantially more symmetric under MLM than under AR. It usually
reduces both headwise symmetry and query-key movement at moderate and large
widths. At width 128, the paired median reduction in lambda is 0.137 and 0.156
for reciprocal and irreversible MLM, and 0.061 and 0.139 for the corresponding
AR conditions.

The MLP improves the narrow-width irreversible tasks. At width 24, median
irreversible accuracy rises from 0.211 to 0.286 under MLM and from 0.668 to
0.928 under AR. At widths 64 and 128, accuracy is mostly unchanged. Width-256
irreversible MLM has genuine seed-level variation: the five runs span the
usual approximately 0.43 regime and higher forward-dominant solutions, giving
a median of 0.474 and a visible IQR.

As in the no-MLP experiment, aggregate symmetry remains much larger than
headwise symmetry at high width. The added MLP therefore absorbs some of the
required transformation and reduces the amount of movement in the query-key
path, without removing the aligned cross-head structure or the MLM-versus-AR
separation.
