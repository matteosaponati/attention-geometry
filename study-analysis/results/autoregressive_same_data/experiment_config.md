# Autoregressive control on the same data

- Existing baselines: uniform 15% MLM and right-target-only MLM, both with
  bidirectional attention.
- New matched causal condition: triangular attention mask and next-token loss
  on a 30% sample of the eight right-half targets, with a forced nonempty loss
  mask. This matches the target-only MLM supervised-token budget.
- New standard autoregressive condition: triangular attention mask and
  next-token loss at all 15 prediction positions.
- Data: the exact same reciprocal and irreversible sequences as before.
- Dimensions: 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256.
- 1000 AdamW steps, learning rate 0.001, batch size
  32, and 5 paired seeds per width and condition.
- Attention has one head and no MLP in every condition.
- Primary directionality uses Definition 3.2 with gamma = 1.0; gamma 1.5 and
  2.0 plus a threshold-free variance contrast are retained as robustness
  checks.
- Causal evaluation reports next-token accuracy. Source accuracy covers the
  seven unpredictable source-to-source transitions; target accuracy covers the
  eight right-half targets. MLM baseline accuracy uses uniform diagnostic
  masks and is therefore shown as an objective-specific performance measure,
  not as an exactly identical likelihood.
