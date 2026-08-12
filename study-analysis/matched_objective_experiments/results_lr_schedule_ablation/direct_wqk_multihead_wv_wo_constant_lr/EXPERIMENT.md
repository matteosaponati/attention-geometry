# Multi-head direct-WQK experiment with WV and WO

This directory contains the completed 220-run width sweep for the one-layer
multi-head direct-WQK model with attention softmax and learned value and
attention-output projections.

## Architecture

For a layer-normalized hidden sequence `H` of width `d`, the model retains one
trainable direct score matrix `WQK` and adds trainable square matrices `WV` and
`WO`:

```text
Q        = H WQK
K        = H
V        = H WV
Q_h      = head_slice_h(Q)
K_h      = head_slice_h(K)
V_h      = head_slice_h(V)
scores_h = Q_h K_h^T / sqrt(d_head)
A_h      = softmax(scores_h)
Z        = concatenate_h(A_h V_h)
Y        = H + Z WO
```

For autoregressive training, the causal mask is applied independently in each
head before softmax. There is no separate `WQ` or `WK`, and there is no MLP.
Token and position embeddings and the hidden-to-vocabulary classifier remain
trainable.

This is not yet standard self-attention: its scores still use one directly
optimized `WQK` instead of factorized `WQ` and `WK` projections.

## Initialization and pairing

The initial direct matrix is the exact `WQ @ WK.T` draw used by the paired
baseline. `WV` uses the already paired Xavier draw that the factorized model
would receive. `WO` is an appended Xavier draw, made only after every shared
parameter has been initialized. Consequently, the initial `WQK`, embeddings,
classifier, data batches, masks, optimizer, schedule, and evaluation batches
are bit-identical to the preceding multi-head direct-WQK sweep.

Adding `WV` and `WO` introduces exactly `2 d^2` trainable parameters. The
comparison therefore isolates the value/output pathway as an architectural
ablation, while intentionally allowing the extra pathway its usual learned
capacity.

## Head schedule

The same policy as the preceding multi-head sweep targets a head width of 16
and requires a minimum head width of 8. Narrow widths remain single-head.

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
