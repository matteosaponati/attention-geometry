# Multi-head direct-WQK result

The completed comparison contains 220 runs and is exactly paired to the
single-head direct-WQK softmax sweep. Widths 8–16 are one-head identity
controls; genuine multi-head attention begins at width 24.

## Selected median results

Each cell reports `multi-head / single-head` at the same width and paired
seeds.

| Width | Objective / data | Native accuracy | Final WQK symmetry | Lambda |
|---:|---|---:|---:|---:|
| 24 | MLM / reciprocal | 0.847 / 0.849 | 0.824 / 0.833 | 2.951 / 2.490 |
| 24 | MLM / irreversible | 0.131 / 0.205 | 0.587 / 0.695 | 0.841 / 1.811 |
| 64 | MLM / reciprocal | 0.857 / 0.857 | 0.655 / 0.554 | 1.204 / 0.576 |
| 64 | MLM / irreversible | 0.239 / 0.223 | 0.626 / 0.633 | 1.275 / 1.102 |
| 128 | MLM / reciprocal | 0.847 / 0.847 | 0.477 / 0.305 | 0.634 / 0.257 |
| 128 | MLM / irreversible | 0.421 / 0.212 | 0.478 / 0.384 | 0.862 / 0.421 |
| 256 | MLM / reciprocal | 0.850 / 0.850 | 0.293 / 0.120 | 0.352 / 0.130 |
| 256 | MLM / irreversible | 0.424 / 0.216 | 0.316 / 0.114 | 0.535 / 0.125 |
| 128 | AR / reciprocal | 1.000 / 1.000 | 0.037 / 0.024 | 0.393 / 0.153 |
| 128 | AR / irreversible | 0.932 / 0.903 | 0.077 / 0.053 | 0.642 / 0.325 |
| 256 | AR / reciprocal | 1.000 / 1.000 | 0.017 / 0.008 | 0.238 / 0.078 |
| 256 | AR / irreversible | 0.955 / 0.913 | 0.035 / 0.034 | 0.422 / 0.247 |

## Interpretation

At larger widths, multi-head splitting preserves the strong MLM-versus-AR
symmetry separation and generally increases relative WQK movement. It also
prevents MLM final symmetry from decaying as quickly with width: at width 256,
both MLM datasets retain symmetry near 0.30, compared with approximately 0.12
in the one-head model.

Reciprocal-task accuracy is already saturated and changes little. The largest
behavioral improvement appears for irreversible MLM at widths 128–256, where
multi-head accuracy is approximately twice the one-head value. Irreversible AR
also improves at the largest widths, while the width-24 and width-64 effects
are mixed. Because the parameter count and initialization are matched, these
differences can be attributed to head partitioning rather than extra capacity.
