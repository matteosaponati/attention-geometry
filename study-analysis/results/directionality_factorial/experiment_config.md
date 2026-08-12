# Data-directionality x gradient-directionality factorial

## Architecture and training

- One-layer, one-head, no-MLP bidirectional self-attention MLM.
- Sequence length 16, vocabulary size 256, batch size 32.
- 1,000 AdamW steps with peak learning rate 0.001 and 50 warmup steps.
- Dimensions: 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, and 256.
- Five paired seeds at every width and condition.
- Total trained models: 330.
- All validation metrics use the same uniform 15% diagnostic masks, regardless
  of the training objective.

## Data factor

All sequences are generated online from eight independent uniform source
tokens. Every position has an exactly uniform 256-token marginal distribution.
The right half is stored in reverse order to preserve the same positional
layout across conditions.

1. `reciprocal`: a fixed-point-free involution, `P == inverse(P)`.
2. `directed`: disjoint four-cycles, `P != inverse(P)`, but still bijective.
3. `irreversible`: write each source as `A_i = 2 R_i + B_i`; the target is
   `C_i = R_i + 128 (R_{i+1} mod 2)`. Targets are uniform and deterministically
   predictable from sources, but the independent bit `B_i` is absent from all
   targets, giving a reverse Bayes ceiling of 50%.

## Gradient factor

1. `bidirectional`: mask 15% of all 16 positions.
2. `target_only`: mask 30% of the eight right-hand targets.

Both regimes therefore mask 2.4 tokens per sequence in expectation. Attention
remains non-causal and bidirectional in every condition; only the locations
receiving masked-token loss differ.

## Interpretation guardrails

The irreversible forward rule combines two source tokens and is empirically
harder for the one-head model, so its raw accuracy is not matched to the
bijective conditions. Source- and target-half accuracies are reported
separately. The primary causal contrast for gradient reciprocity is within each
data condition, where only the mask/loss regime changes.
