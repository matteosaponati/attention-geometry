# Autoregressive training on the same data: result

## Design

- Same one-layer, one-head, no-MLP model, reciprocal and irreversible sequence
  generators, dimensions, initializations, paired seeds, AdamW configuration,
  learning-rate schedule, and 1,000 update steps as the preceding experiment.
- 220 new causal trainings: 11 dimensions x 5 seeds x 2 datasets x 2 causal
  objectives.
- `matched_causal`: triangular attention mask; a 30% sample of the eight
  right-half next-token losses, with the same forced-nonempty rule as the
  previous target-only MLM. This matches the supervised-token budget.
- `standard_ar`: triangular attention mask and next-token loss at all 15
  prediction positions.
- These are combined with the 220 existing uniform-MLM and target-only-MLM
  runs, giving 440 runs in the four-objective comparison.
- The causal backward pass was checked against numerical finite differences for
  WQ, WK, WV, and the output projection. A separate test verified that changing
  future tokens leaves an earlier causal prediction exactly unchanged.

## Learned-width summary

For dimensions 32--256, pooled means across the 35 width-seed runs per cell
are:

| Data | Objective | Update symmetry | Paper directionality, gamma=1 | Variance directionality | Right-target accuracy |
|---|---|---:|---:|---:|---:|
| Reciprocal | Uniform MLM | +0.733 | +0.058 | +0.165 | 0.856 |
| Reciprocal | Target-only MLM | +0.012 | +0.008 | +0.027 | 0.856 |
| Reciprocal | Matched causal | +0.103 | +0.007 | -0.087 | 1.000 |
| Reciprocal | Standard AR | +0.100 | -0.014 | +0.024 | 1.000 |
| Irreversible | Uniform MLM | +0.677 | +0.045 | +0.229 | 0.242 |
| Irreversible | Target-only MLM | +0.014 | +0.002 | +0.067 | 0.425 |
| Irreversible | Matched causal | +0.088 | -0.018 | -0.072 | 0.814 |
| Irreversible | Standard AR | +0.073 | +0.004 | +0.032 | 0.806 |

MLM target accuracy is measured with uniform diagnostic masks, whereas causal
target accuracy is next-token accuracy. The performance numbers demonstrate
learning within each objective but are not identical conditional likelihoods.

## Main conclusion

The paper's thresholded directionality score remains near zero. For dimensions
32--256, the approximate pooled 95% intervals are:

- Matched causal, reciprocal: `+0.007 +/- 0.034`.
- Standard AR, reciprocal: `-0.014 +/- 0.034`.
- Matched causal, irreversible: `-0.018 +/- 0.032`.
- Standard AR, irreversible: `+0.004 +/- 0.031`.

Thus, on these data, a causal attention mask is not sufficient to create a few
outlier columns of the kind measured by Definition 3.2. Final-WQK
directionality is also near zero.

There is nevertheless a weaker, distributed column effect in the loss-matched
causal condition. Its threshold-free row/column norm-variance contrast is
negative for both datasets (`-0.087` reciprocal and `-0.072` irreversible).
Relative to target-only MLM, the matched causal change is
`-0.114 +/- 0.056` and `-0.138 +/- 0.044`, respectively. This effect is also
visible, less consistently, with the stricter gamma=1.5 paper threshold. It is
not concentrated enough to survive the primary gamma=1 outlier-mass score.

Standard all-position autoregressive training removes this distributed column
bias. Seven of its fifteen next-token losses are source-to-source transitions
between independent random tokens. Their accuracy remains at chance
(`approximately 1/256`) while their gradients contribute to every update. In
addition, each token type has the same uniform marginal at every position and
there are no token identities specialized as predominantly context or target.
These two properties plausibly prevent persistent coordinate-specific outlier
columns.

The null directionality result is not caused by failure to learn the structured
part of the data. Reciprocal right-target accuracy reaches 1.0, and irreversible
accuracy rises from roughly 0.55 at dimension 32 to 0.94 at dimension 256.

## Interpretation

The combined result separates three phenomena:

1. Uniform bidirectional MLM creates strong WQK symmetry.
2. Asymmetric or causal supervision greatly reduces symmetry.
3. Directionality in the Definition 3.2 sense requires more than reduced
   symmetry and more than a causal mask: the data/objective must repeatedly
   assign particular token or feature directions unequal context-versus-target
   roles.

The clean next control would preserve the causal objective and entropy while
introducing matched role-specialized source and target codebooks. That would
test whether token-role imbalance converts the diffuse negative variance effect
into the outlier-column directionality measured by the paper score.
