# Matched reciprocity control

## Controlled factors

Both conditions use the same:

- 128 latent codewords;
- sequence length 16 and vocabulary size 256;
- eight uniformly sampled latent tokens per codeword;
- mirrored partner positions;
- 15% independently sampled masks;
- model initializations, batch indices, masks, and validation masks for each
  paired seed;
- one-layer, one-head, no-MLP bidirectional MLM architecture;
- AdamW schedule, batch size 32, and 1,000 optimizer steps.

The reciprocal condition maps each latent token to its partner using a random
fixed-point-free involution, so `P == inverse(P)`. The directed condition uses
random disjoint four-cycles, so `P != inverse(P)`. Both transformations are
bijective and preserve the uniform token distribution and partner mutual
information.

## Sweep

- Dimensions: 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, and 256.
- Repeats: five paired seeds per condition and width.
- Total trainings: 110.
- Validation: 64 batches with fresh masks on the same latent codeword bank.

The conditions are distributionally matched, but they are not empirically
accuracy-matched at small widths: the directed four-cycle relation converges
more slowly. Comparisons at small widths therefore mix reciprocity with unequal
task performance. At widths 64--128, update energies are nearly equal and the
accuracy gap is substantially smaller, making those widths the most decisive
part of the control.
