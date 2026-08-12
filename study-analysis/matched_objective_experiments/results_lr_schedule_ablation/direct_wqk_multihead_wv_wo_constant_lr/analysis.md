# Effect of adding the value/output pathway

The completed experiment contains 220 runs and is exactly seed-paired to the
multi-head direct-WQK model without `WV` and `WO`.

## Selected median results

Each cell reports `with WV/WO / without WV/WO` at the same width and paired
seeds. Accuracy is the common MLM diagnostic for MLM-trained models and native
right-target causal accuracy for AR-trained models.

| Width | Objective / data | Accuracy | Final WQK symmetry | Lambda |
|---:|---|---:|---:|---:|
| 24 | MLM / reciprocal | 0.848 / 0.847 | 0.587 / 0.824 | 0.989 / 2.951 |
| 24 | MLM / irreversible | 0.132 / 0.131 | 0.485 / 0.587 | 0.581 / 0.841 |
| 24 | AR / reciprocal | 1.000 / 0.998 | 0.131 / 0.250 | 0.709 / 2.230 |
| 24 | AR / irreversible | 0.658 / 0.498 | 0.089 / 0.237 | 0.868 / 2.178 |
| 64 | MLM / reciprocal | 0.857 / 0.857 | 0.460 / 0.655 | 0.470 / 1.204 |
| 64 | MLM / irreversible | 0.424 / 0.239 | 0.466 / 0.626 | 0.660 / 1.275 |
| 64 | AR / reciprocal | 1.000 / 1.000 | 0.051 / 0.081 | 0.261 / 0.808 |
| 64 | AR / irreversible | 0.996 / 0.613 | 0.056 / 0.122 | 0.445 / 0.955 |
| 128 | MLM / reciprocal | 0.847 / 0.847 | 0.316 / 0.477 | 0.320 / 0.633 |
| 128 | MLM / irreversible | 0.423 / 0.421 | 0.280 / 0.478 | 0.393 / 0.862 |
| 128 | AR / reciprocal | 1.000 / 1.000 | 0.032 / 0.037 | 0.174 / 0.393 |
| 128 | AR / irreversible | 1.000 / 0.932 | 0.032 / 0.077 | 0.254 / 0.642 |
| 256 | MLM / reciprocal | 0.850 / 0.850 | 0.220 / 0.293 | 0.277 / 0.352 |
| 256 | MLM / irreversible | 0.465 / 0.424 | 0.154 / 0.316 | 0.289 / 0.535 |
| 256 | AR / reciprocal | 1.000 / 1.000 | 0.015 / 0.017 | 0.137 / 0.238 |
| 256 | AR / irreversible | 1.000 / 0.955 | 0.011 / 0.035 | 0.191 / 0.422 |

## Interpretation

Adding `WV` and `WO` preserves the qualitative objective separation: the MLM
runs finish with much more symmetric `WQK` than the AR runs. It nevertheless
reduces both final `WQK` symmetry and relative `WQK` update energy in nearly
every matched condition. The learned value/output pathway can carry more of
the required transformation, so the direct score matrix no longer needs to
move as far or become as symmetric.

The largest functional gain is on the irreversible mapping. At width 64,
irreversible MLM accuracy rises from 0.239 to 0.424 and irreversible AR from
0.613 to 0.996. At widths 128 and 256, irreversible AR reaches 1.000 median
accuracy. Reciprocal accuracy was already saturated and therefore changes
little.

These results show that the strong symmetry difference is not caused only by
the absence of a value/output pathway: it remains after adding that pathway.
Its magnitude is partly architecture-dependent, however, because `WV` and
`WO` absorb work that previously had to be expressed through `WQK`.
