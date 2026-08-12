# Width sweep through 1024

This bundle contains 340 completed runs: 17 embedding widths, two objectives,
two datasets, and five paired seeds per condition. Every run uses the same
one-layer attention-only model, 1,000 training steps, batch size 32, and peak
learning rate `1e-3`.

The completed constant-learning-rate sweep is used at widths 8 through 512 and
at width 768. The unstable points requested for retraining are replaced by full
five-seed warm-up sweeps:

- width 640: 50-step linear warm-up followed by linear decay;
- width 1024: 400-step linear warm-up followed by linear decay.

Width 768 remains the completed no-warm-up result and therefore still displays
its observed optimization instability. The exact schedule used at every width
is recorded in `run_config.json`.

Every plotted point is the median across five seeds, and every error bar spans
the interquartile range.
