# Harder MLM width control

This experiment uses the same one-layer, one-head, bidirectional self-attention
masked-language model as the earlier control: token and positional embeddings,
pre-layer normalization, Q/K/V projections, softmax attention, residual
connection, and vocabulary output. There is no MLP. Training uses AdamW and a
15% masked-token objective for 1,000 optimizer steps.

## Dataset

- A fixed bank of 128 random codewords.
- Each codeword contains 16 tokens sampled uniformly from a vocabulary of 256.
- Training batches sample codewords with replacement and apply fresh masks.
- Validation samples from the same codeword bank but applies independent fresh
  masks over 64 batches.
- Consequently, validation measures generalization to unseen masking patterns,
  not to held-out codewords.

## Width sweep

- Embedding/WQK dimensions: 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, and 256.
- Five independent model/training seeds per width.
- Total trained models: 55.
- Batch size: 32.
- Learning rate: 0.001 with 50 warmup steps.
- All other settings are held fixed across widths.

## Command

```bash
python3 one_layer_mlm_symmetry_experiment.py \
  --dataset codebook --codebook-size 128 \
  --dimensions 8 12 16 24 32 48 64 96 128 192 256 \
  --vocabulary-size 256 --steps 1000 --batch-size 32 \
  --repeats 5 --validation-batches 64 \
  --output-dir results/harder_mlm_width
```

The lambda and normalized-cross-term figures use identical y-axis limits. The
reported comparison does not use the lambda=1 counterfactual.
