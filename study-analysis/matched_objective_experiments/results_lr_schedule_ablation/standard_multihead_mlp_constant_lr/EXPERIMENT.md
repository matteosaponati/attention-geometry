# Standard multi-head attention with an MLP

This directory contains the completed 220-run width sweep for a one-layer
standard multi-head self-attention block with factorized query and key
projections, learned value and output projections, per-head softmax, and a
post-attention MLP residual block.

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
U        = layer_norm(Y)
F        = GELU(U Wup + bup) Wdown + bdown
output   = Y + F
```

The MLP hidden width is `4d`. For autoregressive training, the causal mask is
applied independently in each head before softmax. The layer has no attention
biases or dropout. Token and position embeddings and the
hidden-to-vocabulary classifier remain trainable.

## Pairing with the no-MLP experiment

The experiment is exactly paired with `standard_multihead_constant_lr`.
`WQ`, `WK`, `WV`, `WO`, the embeddings, and the classifier are initialized
bit-identically; the MLP draws are appended only after all shared parameters
have been initialized. Training and evaluation seeds, batches, masks,
optimizer, learning-rate schedule, and head schedule are unchanged. The MLP
adds `8d^2 + 5d` trainable parameters.

## Multi-head WQK geometry

Each head has an effective score matrix

```text
M_h = WQ[:, head_h] @ WK[:, head_h].T .
```

The primary `wqk_final_symmetry` metric is the energy-weighted symmetry across
the stack of head matrices. Lambda and update symmetry use the same stack.
The symmetry of the aggregate matrix `sum_h M_h = WQ @ WK.T` is retained as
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
rate of `1e-3`, and zero warm-up. Figure points are medians across five seeds;
error bars span the interquartile range and backgrounds are transparent.
