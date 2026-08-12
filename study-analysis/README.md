# Symmetry-score controls

This folder contains a reproducible control for Definition 3.1 of *The
underlying structures of self-attention: symmetry, directionality, and
emergent dynamics in Transformer training*.

Run:

```bash
python3 -m pip install -r requirements.txt
python3 symmetry_score_control.py
```

The default experiment:

- evaluates every square size from 32 to 4992 in increments of 8;
- uses 512 exact Monte Carlo samples per size for Xavier-normal initialization;
- instantiates literal dense Xavier matrices at representative sizes through
  4992 to validate the exact distributional sweep;
- starts a literal 1024 x 1024 Xavier-normal matrix;
- applies 1000 dense random updates, each constructed to have symmetry score
  0.30, and scales each update by a learning rate of 0.01;
- repeats the 1000-step training control for every size from 32 to 4992 by
  exactly tracking the random-walk radii in the symmetric and skew-symmetric
  subspaces, using 64 trajectories per size;
- saves plots and raw CSV data under `results/`.

## Normalization note

Equation (22) in the supplied PDF visibly contains a leading factor of 2, but
that would give a perfectly symmetric matrix a score of 2. The implementation
uses the bounded form without that factor, consistent with the paper's stated
range of [-1, 1], Proposition S1.15, and the requested plot limits.

For an i.i.d. zero-mean Gaussian matrix of size `n`, the exact expected bounded
score is `1/n`. The positive finite-size bias comes entirely from the diagonal,
which belongs to the symmetric subspace. The bias therefore vanishes as the
matrix grows.

## One-layer masked-language-model experiment

`one_layer_mlm_symmetry_experiment.py` trains a minimal, one-head Transformer
with no MLP on a synthetic bidirectional masked-token task. It varies only the
embedding/WQK dimension and performs an exact decomposition of the learned
matrix into its initialization and cumulative update. By default it runs five
independent training seeds per dimension. Run it with:

```bash
python3 one_layer_mlm_symmetry_experiment.py
```

`pair_classification_width_experiment.py` uses a harder, capacity-sensitive
bidirectional token-pair relation task. The relation comes from a fixed rank-32
teacher, while the student's effective attention relation has rank at most its
embedding dimension. This makes classification performance improve as width
increases:

```bash
python3 pair_classification_width_experiment.py
```

### Controlled MLM width sweep

The controlled comparison that keeps the original MLM architecture and
objective unchanged uses a 256-token Zipf-distributed palindrome dataset. The
exact command is:

```bash
python3 one_layer_mlm_symmetry_experiment.py \
  --dimensions 8 12 16 20 24 32 48 64 128 256 \
  --vocabulary-size 256 \
  --token-zipf-exponent 1.0 \
  --steps 1000 \
  --repeats 5 \
  --validation-batches 64 \
  --output-dir results/controlled_mlm_width
```

### Harder fixed-codebook MLM width sweep

The harder control keeps the same minimal self-attention architecture and 15%
masked-token objective, but draws sequences from a fixed bank of 128 random
16-token codewords over a 256-token vocabulary. Validation uses new masks on
the same codeword bank. This makes the task capacity-sensitive while holding
the data distribution, optimizer, learning rate, and number of updates fixed
across widths:

```bash
python3 one_layer_mlm_symmetry_experiment.py \
  --dataset codebook \
  --codebook-size 128 \
  --dimensions 8 12 16 24 32 48 64 96 128 192 256 \
  --vocabulary-size 256 \
  --steps 1000 \
  --batch-size 32 \
  --repeats 5 \
  --validation-batches 64 \
  --output-dir results/harder_mlm_width
```

The four requested standalone plots are written to that directory. The sweep
contains five training seeds at each of 11 widths, for 55 trained models in
total. The relative-update-energy and normalized-cross-term plots deliberately
share the same y-axis limits.

## Matched reciprocity control

`matched_reciprocity_control.py` compares two paired MLM datasets constructed
from the same latent codeword bank. Partner positions, vocabulary, entropy,
masks, model initializations, and optimizer settings are identical. The only
difference is the token relation between partners: a fixed-point-free
involution for the reciprocal condition and disjoint four-cycles for the
directed condition.

```bash
python3 matched_reciprocity_control.py
```

The default sweep trains five paired seeds at 11 embedding dimensions, for 110
trained models. Outputs are written to `results/matched_reciprocity_control/`.

## Directionality factorial

`directionality_factorial_experiment.py` separates reciprocity in the data from
reciprocity in masked-token gradient exposure. It crosses reciprocal,
directed-invertible, and irreversible left-to-right data with either uniform
15% masking or a right-target-only loss with the same expected number of masks.

```bash
python3 directionality_factorial_experiment.py
```

The default run trains five paired seeds at 11 widths for all six conditions,
for 330 trained models. Outputs are written to
`results/directionality_factorial/`.
