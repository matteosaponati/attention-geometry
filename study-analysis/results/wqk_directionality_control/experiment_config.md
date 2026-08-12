# WQK directionality control

- Architecture, optimizer, data generator, validation, and seeds match the
  preceding directionality factorial experiment.
- Dimensions: 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256.
- 1000 AdamW steps, peak learning rate 0.001, batch size
  32, and 5 paired seeds per condition and width.
- Four cases: reciprocal versus irreversible data crossed with uniform 15%
  masking versus right-target-only masking. Attention is non-causal throughout.
- Primary directionality score: Definition 3.2 with gamma = 1.0.
- Threshold robustness: gamma in (1.0, 1.5, 2.0).
- The threshold-free variance contrast is
  (Var(row norms) - Var(column norms)) / their sum, with the same sign convention.
