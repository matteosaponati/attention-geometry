# MLM sequence-length sweep

This directory contains the completed complementary sequence-length experiment.
The embedding dimension is fixed at 256 while sequence length varies over
`16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256`.

Every sequence contains equal source and target halves. The target half is
constructed with the same reciprocal or irreversible mapping as the original
experiment and then reversed. All tested lengths are divisible by 16, so each
half is divisible by 8.

The model is the standard one-layer, one-head factorized attention-only model
with `WQ`, `WK`, and `WV`, residual connection, layer normalization, and no MLP.
Only uniform 15% MLM is trained. Each dataset/length condition has five paired
seeds and uses 1,000 AdamW steps, batch size 32, a constant learning rate of
`1e-3`, zero warm-up, and no learning-rate decay.

All figures show the median across five seeds with interquartile-range error
bars and have transparent backgrounds.
