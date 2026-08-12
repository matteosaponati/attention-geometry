# Controlled masked-language-model width sweep

This run changes only the synthetic token distribution and embedding/WQK
dimension relative to the original one-layer MLM experiment.

- Architecture: token and positional embeddings, pre-layer normalization,
  one-head bidirectional self-attention, value projection, residual connection,
  and vocabulary output; no MLP.
- Objective: masked-token cross-entropy with 15% masking.
- Dataset: length-16 palindrome/copy sequences, generated online from a
  256-token Zipf distribution with exponent 1.0.
- Dimensions: 8, 12, 16, 20, 24, 32, 48, 64, 128, and 256.
- Training: 1,000 AdamW steps, batch size 16, peak learning rate 0.001,
  50 warmup steps followed by linear decay, weight decay 0.01.
- Repeats: five independent seeds per dimension.
- Validation: 64 generated batches per run.
- Symmetry analysis: exact decomposition of
  `WQK_final = WQK_initial + U`, including update symmetry, relative update
  energy, cross terms, and the counterfactual score at fixed `lambda = 1`.
- Counterfactual performance: replace only the trained attention bilinear form
  with `WQK_initial + alpha * U`, choosing `alpha` so `lambda = 1`; keep the
  trained embeddings, value projection, residual path, and vocabulary output
  fixed; evaluate factual and counterfactual models on identical validation
  batches.
