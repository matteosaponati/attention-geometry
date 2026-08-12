# Matched MLM versus target-only autoregressive experiment

This directory is a standalone, reproducible implementation of the requested
width sweep. It compares two datasets and two training objectives while
holding the model, optimizer, initialization scheme, training budget, and
paired seeds fixed.

## Experimental grid

- Embedding dimensions: `8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256`.
- Five paired random seeds per width.
- Two data conditions: reciprocal directed 2-cycles and irreversible
  left-to-right relations with information loss.
- Two objectives: uniform masked language modeling and matched target-only
  autoregressive next-token prediction.
- Total: 11 widths × 5 seeds × 2 datasets × 2 objectives = 220 models.

The same seed at a given width and repeat initializes every condition with the
same parameters and the same source-token stream. This makes within-seed
contrasts paired.

## Data generation

Every sequence has length 16. The first eight positions are independent,
uniformly sampled source tokens from a vocabulary of size 256. The last eight
positions contain the corresponding right-hand targets in reverse order, as
in the earlier experiments.

### Reciprocal directed 2-cycles

A fixed random permutation of the vocabulary is partitioned into 128 pairs.
Each pair defines the two directed edges `a → b` and `b → a`. The resulting
mapping is a fixed-point-free involution: applying it twice returns the source.
Forward and reverse prediction are therefore equally well-defined.

### Irreversible left-to-right with information loss

Write source token `A_i` as `A_i = 2 R_i + B_i`. The target is

```text
C_i = R_i + 128 (R_{i+1} mod 2).
```

The target is deterministic from the sources and remains uniform over the
256-token vocabulary, but the independent bit `B_i` is discarded everywhere.
Consequently, reverse source recovery has a Bayes ceiling of 50% even though
forward prediction is deterministic.

## Model and optimizer

The model matches the prior controls:

```text
token embedding + position embedding
    → pre-layer normalization
    → one-head self-attention
    → residual connection
    → vocabulary projection
```

There is one transformer layer, one attention head, and no feed-forward/MLP
block. `WQ`, `WK`, and `WV` are square matrices whose size equals the embedding
dimension. Parameters use float32; the square matrices and vocabulary output
use Xavier-normal initialization. Token and position embeddings use a normal
distribution with standard deviation 0.02.

Training uses AdamW for 1,000 optimizer steps with batch size 32, `beta1=0.9`,
`beta2=0.999`, `epsilon=1e-8`, and weight decay 0.01 on `WQ`, `WK`, `WV`, and
the vocabulary output matrix. The learning rate warms linearly to `0.001` over
50 steps and then decays linearly to zero. No gradient clipping is applied.

## Objectives and matched prediction budget

### Uniform MLM

Each of the 16 positions is selected independently with probability 0.15,
replaced by a dedicated `[MASK]` token, and scored with masked-token
cross-entropy. Self-attention is bidirectional.

### Target-only autoregressive

Self-attention uses a triangular causal mask. Only next-token predictions whose
target lies in the eight-position right-hand half are eligible for loss, and
each is selected independently with probability 0.30. Inputs are not replaced
by `[MASK]` for this objective.

Both objectives therefore supervise `16 × 0.15 = 8 × 0.30 = 2.4` tokens per
sequence in expectation. Sampling is not forced to be nonempty per sequence,
which preserves that exact expectation; the runner records the realized mean
as `selected_tokens_per_sequence`. A batch-global safeguard selects one token
only in the vanishingly unlikely event that an entire batch has no selected
position.

## Common diagnostic and symmetry measurements

The overall panel uses the same transfer diagnostic for both objectives:
uniform 15% masks, bidirectional attention, and token-aligned masked-token
prediction.

Backward source accuracy is evaluated natively for each objective. The uniform
MLM column uses masked source-half reconstruction from the right context. For
target-only AR, the complete sequence is reversed so that the eight right-hand
targets form the causal prefix and the original sources form the eight
next-token predictions. This is causal right-to-left generation with no
`[MASK]` tokens and is the exact directional counterpart of the forward AR
metric.

Forward target accuracy is evaluated natively for each objective. The uniform
MLM column uses masked target-half reconstruction. The target-only AR column
uses causal next-token accuracy over all eight right-hand targets. Thus the
forward panel measures whether each model learned its intended prediction task
without introducing an attention, position-alignment, or `[MASK]` mismatch.

For an autoregressively trained model, only the overall MLM diagnostic remains
an intentionally out-of-objective transfer probe. Native causal forward target
accuracy is logged as `causal_target_accuracy`, and native causal backward
source accuracy is logged as `causal_backward_source_accuracy`.

For a square matrix `M`, the bounded symmetry score is

```text
s(M) = <M, M^T>_F / ||M||_F^2,
```

which lies in `[-1, 1]`. The effective attention interaction is
`WQK = WQ WK^T`. The run records symmetry of the final `WQK`, final `WQ`, final
`WK`, and the cumulative update `ΔWQK = WQK_final - WQK_initial`. The relative
update-energy factor is

```text
lambda = ||ΔWQK||_F^2 / ||WQK_initial||_F^2.
```

The width-128 training curves also report Definition 3.2 directionality of the
overall `WQK`. A row or column is an outlier when its L2 norm exceeds the
corresponding mean plus one standard deviation (`gamma = 1`). The score is

```text
d(M) = (row outlier mass - column outlier mass)
       / (row outlier mass + column outlier mass).
```

Positive values indicate row dominance, negative values indicate column
dominance, and zero indicates balanced outlier mass (or no detected outliers).

At width 128, the common diagnostic, native forward target accuracy, overall
`WQK` symmetry, and overall `WQK` directionality are evaluated at
initialization and every 50 optimizer steps. Each checkpoint reuses the same
held-out samples to reduce visual noise. Final metrics use 64 validation
batches; curves use 16 batches per checkpoint. Plot lines are five-seed means
and translucent bands show plus or minus one sample standard deviation.

## Running

From this directory:

```bash
python3 -m pip install -r requirements.txt
python3 run_experiments.py
```

### No-warm-up attention-plus-MLP ablation

The architecture ablation uses the completed constant-learning-rate,
attention-only sweep as its exactly paired baseline. The new condition adds a
second pre-layer normalization followed by a width-`4d` GELU feed-forward block
and residual connection after self-attention. It uses the same 220 conditions,
seeds, source streams, selection masks, optimizer settings, and 1,000-step
constant learning rate of `0.001`; there is no warm-up or decay in either arm.

```bash
python3 run_experiments.py \
  --architecture attention_mlp \
  --learning-rate-schedule constant \
  --output-dir results_architecture_ablation/attention_mlp
python3 analyze_architecture_ablation.py
```

The paired analysis is written to `results_architecture_ablation/analysis.md`,
with run-level deltas and grouped summaries in adjacent CSV files.

### Standard multi-head attention plus MLP

The fully standard one-layer condition uses factorized `WQ` and `WK`, learned
`WV` and `WO`, per-head softmax, and the same width-`4d` GELU MLP. It retains
the 11-width adaptive head schedule and is exactly seed-paired with the
standard multi-head no-MLP sweep.

```bash
python3 run_experiments.py \
  --architecture standard_multihead_mlp \
  --learning-rate-schedule constant \
  --warmup-steps 0 \
  --output-dir results_lr_schedule_ablation/standard_multihead_mlp_constant_lr
```

### Two-layer standard multi-head attention plus MLPs

The depth extension stacks two copies of the standard attention-plus-MLP
block. Layer 1 and every shared parameter remain bit-identical to the one-layer
condition; layer-2 parameters are appended. Primary WQK geometry and lambda are
energy-weighted over all heads in both layers.

```bash
python3 run_experiments.py \
  --architecture standard_multihead_2layer_mlp \
  --learning-rate-schedule constant \
  --warmup-steps 0 \
  --output-dir results_lr_schedule_ablation/standard_multihead_2layer_mlp_constant_lr
```

The runner writes every completed model to disk immediately and resumes missing
conditions if restarted. Use `--no-resume` to deliberately replace an existing
run. To regenerate figures without training:

```bash
python3 plot_results.py
```

For a fast end-to-end smoke test in a separate directory:

```bash
python3 run_experiments.py \
  --dimensions 8 128 --steps 2 --repeats 1 \
  --validation-batches 1 --curve-validation-batches 1 --curve-every 1 \
  --output-dir /tmp/matched-objective-smoke
```

## Outputs

The default 220-model run has been completed in `results/` with master seed
`20260804`. Its realized mean supervised-token counts were 2.39998 per sequence
for uniform MLM and 2.40094 for target-only autoregressive training.

- `metrics.csv`: one row per trained model.
- `summary.csv`: mean and sample standard deviation across repeats.
- `history_d128.csv`: width-128 checkpoint metrics.
- `run_config.json`: exact arguments for the completed run.
- `figure_1_accuracy_vs_dimension.{png,pdf}`: three accuracy diagnostics by
  width, with one column per objective.
- `figure_2_symmetry_vs_dimension.{png,pdf}`: update, WQK, WQ, and WK symmetry
  plus relative update energy. The figure retains the requested 3×2 outer
  layout; the first two rows contain nested matrix-specific panels.
- `figure_3_training_curves_d128.{png,pdf}`: diagnostic accuracy, forward
  target accuracy, overall WQK symmetry, and overall WQK directionality over
  training at width 128.
- `figure_4_directionality_vs_dimension.{png,pdf}`: final overall WQK
  directionality versus embedding dimension, with one column per objective and
  one line per dataset.
