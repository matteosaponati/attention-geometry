# Standard multi-head attention result

The completed experiment contains 220 finite runs for factorized
`WQ`/`WK`/`WV`, learned `WO`, per-head softmax, and no MLP.

## Selected median results

Accuracy is the common MLM diagnostic for MLM-trained models and native
right-target causal accuracy for AR-trained models. `Headwise symmetry` is the
energy-weighted primary metric; `aggregate symmetry` is measured after summing
the effective matrices of all heads.

| Width | Objective / data | Accuracy | Headwise symmetry | Aggregate symmetry | Lambda |
|---:|---|---:|---:|---:|---:|
| 24 | MLM / reciprocal | 0.848 | 0.648 | 0.767 | 4.382 |
| 24 | MLM / irreversible | 0.211 | 0.559 | 0.673 | 3.572 |
| 24 | AR / reciprocal | 1.000 | 0.132 | 0.146 | 2.384 |
| 24 | AR / irreversible | 0.668 | 0.170 | 0.188 | 2.812 |
| 64 | MLM / reciprocal | 0.856 | 0.328 | 0.631 | 1.016 |
| 64 | MLM / irreversible | 0.433 | 0.299 | 0.669 | 1.712 |
| 64 | AR / reciprocal | 1.000 | 0.044 | 0.084 | 0.577 |
| 64 | AR / irreversible | 0.937 | 0.048 | 0.076 | 1.011 |
| 128 | MLM / reciprocal | 0.847 | 0.148 | 0.549 | 0.576 |
| 128 | MLM / irreversible | 0.426 | 0.075 | 0.546 | 0.782 |
| 128 | AR / reciprocal | 1.000 | 0.018 | 0.048 | 0.288 |
| 128 | AR / irreversible | 0.997 | 0.020 | 0.052 | 0.434 |
| 256 | MLM / reciprocal | 0.849 | 0.065 | 0.484 | 0.464 |
| 256 | MLM / irreversible | 0.431 | 0.019 | 0.370 | 0.473 |
| 256 | AR / reciprocal | 1.000 | 0.007 | 0.028 | 0.186 |
| 256 | AR / irreversible | 1.000 | 0.008 | 0.023 | 0.288 |

## Interpretation

Standard multi-head attention preserves the qualitative objective effect:
effective query-key geometry is substantially more symmetric under MLM than
under AR. The per-head gap is largest at moderate width and shrinks as the
number of fixed-width heads grows. At width 256, reciprocal MLM remains about
nine times more symmetric than reciprocal AR on the headwise metric.

The aggregate matrix tells a complementary story. At width 256, reciprocal
MLM has headwise symmetry 0.065 but aggregate symmetry 0.484; irreversible MLM
has 0.019 versus 0.370. The heads therefore contain aligned structure that
becomes strongly symmetric when their effective score matrices are summed,
even though individual rank-16 head matrices are only weakly symmetric.

Performance is strong. Reciprocal accuracy saturates from width 24 onward.
Irreversible MLM reaches approximately 0.42–0.43 from width 48 onward, while
irreversible AR approaches one by widths 96–128 and reaches 1.000 median at
width 256.

Compared with the paired direct-WQK model with `WV` and `WO`, accuracy is
mostly similar. Factorization improves irreversible MLM at width 24
(0.211 versus 0.132), while the direct model is somewhat better on
irreversible AR at width 64 (0.996 versus 0.937). At width 256 both
parameterizations saturate AR, while direct-WQK has slightly higher
irreversible MLM accuracy (0.465 versus 0.431).
