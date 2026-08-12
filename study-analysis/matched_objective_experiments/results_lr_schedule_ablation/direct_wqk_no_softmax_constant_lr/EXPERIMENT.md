# Direct-WQK experiment without attention softmax

This directory contains the completed 220-run sweep for the simplified
one-layer, single-head direct-WQK model without attention normalization.

For a layer-normalized hidden sequence `H`, the attention block is

```text
scores = H WQK H^T / sqrt(d)
A      = scores
Y      = H + A H
```

For autoregressive training, coefficients above the causal diagonal are set to
zero. No softmax or other normalization is applied to the remaining attention
coefficients. The vocabulary softmax used to define the token-prediction
cross-entropy objective is retained.

`WQK` is the only trainable attention matrix. There are no separate `WQ`,
`WK`, or `WV` matrices, no attention-output projection, and no MLP. Token and
position embeddings and the hidden-to-vocabulary classifier remain trainable.

The direct matrix is initialized to the exact `WQ @ WK.T` produced by the
paired factorized initialization, after which the factors are discarded. The
initial trainable parameters and paired seeds therefore match the preceding
direct-WQK softmax sweep exactly; the attention softmax is the intended model
difference.

The sweep uses 11 embedding dimensions (`8`, `12`, `16`, `24`, `32`, `48`,
`64`, `96`, `128`, `192`, and `256`), five paired seeds, two objectives, and
two datasets. Every run uses 1,000 optimizer steps, batch size 32, AdamW, and a
constant learning rate of `1e-3`, with zero warm-up and no learning-rate decay.

Every plotted point is the median across five paired seeds, and every error bar
spans the interquartile range. The PNG figures have transparent backgrounds.
