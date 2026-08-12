# Multi-head direct-WQK with WV/WO and no attention softmax

This directory contains the completed 220-run width sweep for the one-layer
multi-head direct-WQK model with learned value and attention-output
projections, using raw attention scores instead of a softmax.

## Architecture

For a layer-normalized hidden sequence `H` of width `d`:

```text
Q        = H WQK
K        = H
V        = H WV
Q_h      = head_slice_h(Q)
K_h      = head_slice_h(K)
V_h      = head_slice_h(V)
scores_h = Q_h K_h^T / sqrt(d_head)
A_h      = scores_h
Z        = concatenate_h(A_h V_h)
Y        = H + Z WO
```

There is no attention softmax. For autoregressive training, future-position
scores are set to zero independently in each head. There is no separate `WQ`
or `WK`, and there is no MLP. Token and position embeddings and the
hidden-to-vocabulary classifier remain trainable.

## Exact softmax pairing

Every initial trainable parameter is bit-identical to the paired softmax
experiment: the initial direct matrix is the same `WQ @ WK.T`, `WV` and `WO`
use the same Xavier draws, and all embeddings and classifier parameters are
unchanged. The runs also share seeds, batches, masks, optimizer, schedule,
head allocation, and evaluation data. The attention softmax is the only
experimental difference.

## Head schedule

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

## Sweep

The sweep uses 11 embedding widths, five paired seeds, two objectives, and two
datasets. Every run uses 1,000 AdamW steps, batch size 32, a constant learning
rate of `1e-3`, and zero warm-up. Every plotted point is the median across five
seeds and every error bar spans the interquartile range. Figure backgrounds are
transparent.
