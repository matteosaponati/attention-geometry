# WQK directionality control: result

## Design

- 220 independently trained models: 11 embedding dimensions x 5 paired seeds x
  4 conditions.
- The four conditions cross reciprocal versus irreversible left-to-right data
  with uniform 15% masking versus right-target-only masking.
- Architecture, optimizer, learning-rate schedule, data generator, number of
  steps, and diagnostic evaluation match the preceding factorial experiment.
- Attention is non-causal in every condition. `target_only` therefore isolates
  asymmetric supervision, not a complete autoregressive objective.
- The primary statistic is Definition 3.2 directionality with gamma = 1.0.
  Positive values indicate row dominance and negative values column dominance.
- The score was measured on initialization, the cumulative update
  `U_QK = W_QK(final) - W_QK(initial)`, and the final `W_QK`.
- Robustness checks use gamma = 1.5 and 2.0 and a threshold-free signed
  row-versus-column norm-variance contrast.

## Decisive result

For the widths at which the models are reliably in the learned regime
(dimensions 32--256), pooled mean +/- approximate 95% intervals across the 35
width-seed runs per condition are:

| Data | Objective | Update symmetry | Update directionality | Final directionality |
|---|---|---:|---:|---:|
| Reciprocal | Uniform masks | +0.733 +/- 0.026 | +0.058 +/- 0.039 | +0.030 +/- 0.037 |
| Irreversible | Uniform masks | +0.677 +/- 0.042 | +0.045 +/- 0.034 | +0.019 +/- 0.027 |
| Reciprocal | Target-only | +0.012 +/- 0.004 | +0.008 +/- 0.028 | +0.001 +/- 0.029 |
| Irreversible | Target-only | +0.014 +/- 0.005 | +0.002 +/- 0.034 | -0.008 +/- 0.033 |

Target-only masking almost completely removes update symmetry, but it does not
replace it with directionality. In particular, it does not produce the
negative score expected for column dominance. The conclusion is the same for
the reciprocal and irreversible datasets.

The matched target-only minus uniform-mask directionality contrast is
`-0.051 +/- 0.054` for reciprocal data and `-0.044 +/- 0.039` for irreversible
data. Thus asymmetric supervision does not increase the paper directionality
score in this model.

The gamma sensitivity curves fluctuate more strongly for gamma = 2 because
only a few rows and columns cross the stricter threshold. They do not reveal a
stable negative target-only effect. The threshold-free variance contrast also
does not show column dominance: its pooled target-only means are +0.027 for
reciprocal and +0.067 for irreversible data, compared with +0.165 and +0.229
under uniform masking.

## Interpretation

Symmetry and directionality are genuinely distinct here. The target-only
updates are asymmetric but not directional in the row/column-outlier sense of
Definition 3.2.

This most likely occurs because target-only masking is not equivalent to
autoregressive training. Attention remains bidirectional, right-half tokens
can still serve as context, both halves have the same uniform token marginal,
and the same vocabulary embeddings are shared across source and target roles.
Consequently, no token or learned coordinate direction is repeatedly forced to
act as context much more often than as a prediction target. The role imbalance
is positional, but the directionality score is measured in embedding-coordinate
space.

The next experiment required to test the paper's autoregressive mechanism is a
matched causal-language-model condition: use a triangular causal attention
mask and next-token loss while keeping the architecture, token entropy,
sequence length, optimizer, dimensions, steps, and seeds fixed. If the proposed
mechanism is present in this synthetic setup, that condition should produce
negative `d(U_QK)` and a higher magnitude than both uniform MLM and target-only
MLM.
