# Direct-WQK softmax training dynamics at width 128

## Method

This control reruns the exact width-128 conditions from the completed softmax
and no-softmax direct-WQK sweeps: five paired seeds, two objectives, and two
datasets for each architecture, for 40 runs in total. Checkpoints are recorded
every 50 optimizer steps. The rerun endpoint geometry matches the stored
completed-sweep metrics.

The plotted quantities are

```text
s(Delta WQK(t)) = <Delta WQK(t), Delta WQK(t)^T> / ||Delta WQK(t)||_F^2
lambda(t)       = ||Delta WQK(t)||_F^2 / ||WQK(0)||_F^2
```

Every line is the median across five paired seeds and every error bar spans the
interquartile range.

## Endpoint medians

| Objective / data | Update symmetry: softmax | Update symmetry: no softmax | Lambda: softmax | Lambda: no softmax | Lambda ratio |
|---|---:|---:|---:|---:|---:|
| MLM / reciprocal | 0.838 | 0.340 | 0.257 | 0.032 | 8.2x |
| MLM / irreversible | 0.865 | 0.221 | 0.420 | 0.042 | 9.9x |
| AR / reciprocal | 0.117 | 0.106 | 0.153 | 0.033 | 4.6x |
| AR / irreversible | 0.167 | 0.063 | 0.325 | 0.056 | 5.8x |

## Dynamics

For reciprocal MLM with softmax, cumulative-update symmetry rises from `0.473`
at step 50 to `0.836` at step 100 and then remains near `0.85`. Without
softmax, it is only `0.122` at step 100, reaches `0.370` by step 200, and then
plateaus near `0.34`.

For irreversible MLM, the softmax update reaches `0.818` by step 200 and
`0.862` by step 500. The no-softmax median remains near `0.10` through step 250
and later rises to approximately `0.22`, with substantial seed-to-seed
variation that includes antisymmetric updates.

The AR update symmetry stays low throughout training in both architectures.
Softmax has little effect on reciprocal-AR update symmetry at the endpoint,
but it increases irreversible-AR update symmetry modestly.

The lambda trajectories provide the other half of the explanation. Softmax
lambda continues growing throughout all 1,000 steps, whereas the no-softmax
trajectories flatten early at much smaller values. Thus the final softmax
symmetry difference under MLM comes from both a rapidly established symmetric
update direction and much larger cumulative parameter movement. Under AR, the
dominant softmax effect is increased movement rather than a strongly symmetric
direction.
