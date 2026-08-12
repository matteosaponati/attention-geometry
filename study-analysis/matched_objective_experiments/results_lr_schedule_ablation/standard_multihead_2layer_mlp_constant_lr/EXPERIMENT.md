# Two-layer standard multi-head attention with MLPs

This directory contains the completed 220-run width sweep for a two-layer
standard transformer core. Each layer has factorized query/key projections,
learned value and output projections, per-head softmax, and a post-attention
width-`4d` GELU MLP residual block.

## Architecture

Starting from token-plus-position representations `X`, each layer `l` applies:

```text
H_l      = layer_norm(X_l)
Q_l      = H_l WQ_l
K_l      = H_l WK_l
V_l      = H_l WV_l
scores_h = Q_l,h K_l,h^T / sqrt(d_head)
A_l,h    = softmax(scores_h)
Z_l      = concatenate_h(A_l,h V_l,h)
Y_l      = H_l + Z_l WO_l
U_l      = layer_norm(Y_l)
F_l      = GELU(U_l Wup_l + bup_l) Wdown_l + bdown_l
X_(l+1)  = Y_l + F_l
```

The vocabulary classifier is applied after layer 2. For autoregressive
training, the causal mask is applied independently in every head and layer
before softmax. There are no attention biases or dropout.

## Pairing with the one-layer model

The experiment is exactly paired with `standard_multihead_mlp_constant_lr`.
The embeddings, classifier, and every layer-1 parameter are initialized
bit-identically; all layer-2 draws are appended afterwards. Training and
evaluation seeds, batches, masks, optimizer, learning-rate schedule, and head
schedule are unchanged. The second block adds `12d^2 + 5d` trainable
parameters.

## Two-layer WQK geometry

For layer `l` and head `h`, the effective score matrix is

```text
M_l,h = WQ_l[:, head_h] @ WK_l[:, head_h].T .
```

The primary symmetry figure uses the energy-weighted score over the full stack
of matrices from both layers:

```text
sum_l,h <M_l,h, M_l,h^T> / sum_l,h ||M_l,h||_F^2 .
```

The primary lambda figure similarly reports total relative query-key movement:

```text
lambda = sum_l,h ||M_l,h(final) - M_l,h(initial)||_F^2
         / sum_l,h ||M_l,h(initial)||_F^2 .
```

Layer-specific symmetry, update symmetry, aggregate symmetry, and lambda are
retained in `metrics.csv`; checkpoint versions are retained in
`history_d128.csv`.

## Head schedule

Both layers use the same schedule, targeting a head width of 16 with a minimum
head width of 8.

| Embedding width | Heads per layer | Head width |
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
