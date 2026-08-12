# Standard multi-head attention without an MLP

This directory contains the completed 220-run width sweep for a one-layer
standard multi-head self-attention core with factorized query and key
projections, learned value and output projections, and per-head softmax.

## Architecture

For a layer-normalized hidden sequence `H` of width `d`:

```text
Q        = H WQ
K        = H WK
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
head before softmax. The layer has no MLP, attention biases, or dropout. Token
and position embeddings and the hidden-to-vocabulary classifier remain
trainable.

## Initialization and pairing

`WQ`, `WK`, `WV`, and `WO` use the same Xavier draws underlying the paired
direct-WQK experiment. In particular, that experiment's initial direct matrix
is exactly `WQ @ WK.T`; `WV`, `WO`, the embeddings, and the classifier are
bit-identical. Training and evaluation seeds, batches, masks, optimizer, and
schedule are also paired. Replacing one direct `d x d` matrix with separate
`WQ` and `WK` adds exactly `d^2` trainable parameters.

## Multi-head WQK geometry

Each head has an effective score matrix

```text
M_h = WQ[:, head_h] @ WK[:, head_h].T .
```

The primary symmetry metric plotted as `wqk_final_symmetry` is the
energy-weighted per-head score

```text
sum_h <M_h, M_h.T> / sum_h ||M_h||_F^2 .
```

Lambda and update symmetry are computed over the same stack of per-head
matrices. These definitions reduce exactly to the preceding effective
`WQ @ WK.T` metrics for a one-head model. The symmetry of the aggregate matrix
`sum_h M_h = WQ @ WK.T` is retained separately as
`wqk_aggregate_final_symmetry` in `metrics.csv`.

## Head schedule

The policy targets a head width of 16 and requires a minimum head width of 8.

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
