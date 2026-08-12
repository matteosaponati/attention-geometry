# Parameter-matched multi-head direct-WQK experiment

This directory contains the completed 220-run width sweep for the one-layer
multi-head direct-WQK model with attention softmax.

## Architecture

For a layer-normalized hidden sequence `H` of width `d`, the model retains one
trainable square matrix `WQK` of shape `d x d`. Its transformed channels and
the normalized hidden channels are partitioned into `n_heads` slices of width
`d_head`:

```text
Q       = H WQK
Q_h     = head_slice_h(Q)
K_h     = head_slice_h(H)
V_h     = head_slice_h(H)
scores_h = Q_h K_h^T / sqrt(d_head)
A_h      = softmax(scores_h)
Y         = H + concatenate_h(A_h V_h)
```

For autoregressive training, the causal mask is applied independently in each
head before softmax. There is no separate `WQ`, `WK`, or `WV`, no attention
output projection, and no MLP. The token and position embeddings and the
hidden-to-vocabulary classifier remain trainable.

When `n_heads = 1`, these equations are exactly the preceding single-head
direct-WQK softmax model.

## Head schedule

The policy targets a head width of 16 and requires a minimum head width of 8.
For each embedding width, the exact divisor giving a head width closest to 16
is selected. Narrow widths that cannot support a useful split remain
single-head.

| Embedding width | Heads | Head width |
|---:|---:|---:|
| 8 | 1 | 8 |
| 12 | 1 | 12 |
| 16 | 1 | 16 |
| 24 | 2 | 12 |
| 32 | 2 | 16 |
| 48 | 3 | 16 |
| 64 | 4 | 16 |
| 96 | 6 | 16 |
| 128 | 8 | 16 |
| 192 | 12 | 16 |
| 256 | 16 | 16 |

## Comparability

The multi-head and single-head sweeps use exactly the same paired seeds,
initial `WQK`, embeddings, classifier, optimizer, learning-rate schedule,
training batches, masks, and evaluation protocol. Both architectures contain
the same number of trainable parameters at every width because multi-head
attention partitions the columns of one square `WQK` rather than allocating a
new full matrix per head.

Widths 8, 12, and 16 have one head and reproduce the single-head endpoint
geometry, accuracy, and parameter counts exactly. At larger widths, the only
architectural changes are per-head score scaling and per-head softmax/mixing.

## Sweep

The sweep uses 11 embedding widths, five paired seeds, two objectives, and two
datasets. Every run uses 1,000 optimizer steps, batch size 32, AdamW, and a
constant learning rate of `1e-3`, with zero warm-up and no decay.

Every plotted point is the median across five paired seeds and every error bar
spans the interquartile range. The PNG figures have transparent backgrounds.
