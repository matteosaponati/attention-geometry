# Two-layer standard multi-head attention result

The completed experiment contains 220 finite runs for two standard
attention-plus-MLP blocks. Primary WQK geometry is energy-weighted across all
heads in both layers.

## Selected median results

Accuracy is the common MLM diagnostic for MLM-trained models and native
right-target causal accuracy for AR-trained models.

| Width | Objective / data | Accuracy | Combined symmetry | Layer 1 | Layer 2 | Lambda |
|---:|---|---:|---:|---:|---:|---:|
| 24 | MLM / reciprocal | 0.848 | 0.382 | 0.502 | 0.247 | 1.239 |
| 24 | MLM / irreversible | 0.250 | 0.304 | 0.376 | 0.151 | 0.909 |
| 24 | AR / reciprocal | 1.000 | 0.220 | 0.136 | 0.307 | 1.259 |
| 24 | AR / irreversible | 0.937 | 0.280 | 0.146 | 0.469 | 1.381 |
| 64 | MLM / reciprocal | 0.857 | 0.169 | 0.179 | 0.165 | 0.419 |
| 64 | MLM / irreversible | 0.422 | 0.153 | 0.193 | 0.101 | 0.672 |
| 64 | AR / reciprocal | 1.000 | 0.061 | 0.046 | 0.076 | 0.361 |
| 64 | AR / irreversible | 0.995 | 0.096 | 0.072 | 0.140 | 0.487 |
| 128 | MLM / reciprocal | 0.847 | 0.069 | 0.064 | 0.072 | 0.267 |
| 128 | MLM / irreversible | 0.427 | 0.063 | 0.074 | 0.063 | 0.521 |
| 128 | AR / reciprocal | 1.000 | 0.021 | 0.024 | 0.019 | 0.172 |
| 128 | AR / irreversible | 1.000 | 0.032 | 0.036 | 0.029 | 0.294 |
| 256 | MLM / reciprocal | 0.849 | 0.029 | 0.025 | 0.033 | 0.253 |
| 256 | MLM / irreversible | 0.438 | 0.027 | 0.027 | 0.026 | 0.616 |
| 256 | AR / reciprocal | 1.000 | 0.008 | 0.009 | 0.007 | 0.127 |
| 256 | AR / irreversible | 0.986 | 0.021 | 0.024 | 0.014 | 0.464 |

## Depth comparison

Accuracy is largely preserved once width is sufficient. Reciprocal MLM and AR
saturate from width 12, and irreversible tasks recover by widths 24–32. The
main narrow-width change is irreversible MLM, which remains near chance at
widths 12–16 and has median accuracy 0.250 at width 24, versus 0.286 in the
paired one-layer model.

Depth weakens the original objective-based symmetry separation. Relative to
one layer, reciprocal-MLM combined symmetry falls by paired medians of 0.214,
0.090, 0.051, and 0.021 at widths 24, 64, 128, and 256. AR symmetry instead
increases at moderate widths. At width 24, layer 2 is substantially more
symmetric under AR than layer 1, especially for irreversible data (0.469
versus 0.146), explaining the elevated combined AR symmetry.

At high width all per-head scores become small, and the data-direction effect
can rival the objective effect: at width 256, irreversible AR symmetry is
0.021 versus 0.008 for reciprocal AR, while the two MLM values are 0.027–0.029.
Thus, the strong one-layer MLM-versus-AR geometry is not invariant to depth.

Total lambda is usually smaller than in the one-layer model at moderate
widths because movement is distributed across twice as much initialized
query-key energy. This is not universal: at width 256, irreversible MLM and AR
lambda increase to 0.616 and 0.464, respectively. The layer-specific columns
should therefore be used when attributing where the depth-induced movement
occurs.
