# Direct-WQK no-warmup experiment

This directory contains the completed 220-run sweep for the simplified
single-head attention model.

For a layer-normalized hidden sequence `H`, the attention block is

```text
scores = H WQK H^T / sqrt(d)
A      = softmax(scores)
Y      = H + A H
```

For autoregressive training, the usual causal mask is applied to `scores`
before the softmax. `WQK` is the only trainable attention matrix. There are no
separate `WQ`, `WK`, `WV`, attention-output projection, or MLP parameters. The
token and position embeddings and the hidden-to-vocabulary classifier remain
trainable because they are required to represent inputs and make token
predictions.

The direct matrix is initialized to the exact `WQ @ WK.T` produced by the
paired factorized initialization, after which the factors are discarded and
`WQK` is optimized directly.

The sweep uses 11 embedding dimensions, 5 paired seeds, 2 objectives, and 2
datasets. Every run uses 1,000 optimizer steps, batch size 32, AdamW, and a
constant learning rate of `1e-3`, with zero warm-up and no learning-rate decay.
