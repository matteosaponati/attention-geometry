# Figure sources and identifiability note

## Direct-WQK training curve

`direct_wqk_symmetry_over_training_d32_median_iqr.png` uses
`direct_wqk_constant_lr/history_d32.csv`. This is the single-head direct-WQK
model with attention softmax, identity value path, no attention-output
projection, and no MLP. The width-32 history was regenerated from the recorded
seeds and configuration, with each final symmetry checked against the original
sweep. Lines show medians across five seeds and error bars show interquartile
ranges.

## WQ and WK width references

The direct-WQK model has no trained `WQ` or `WK`: it directly optimizes one
matrix `WQK`, and a decomposition of its final value is non-unique. Therefore
the two separate-matrix plots cannot be computed from the direct-model runs.

`factorized_reference_wq_symmetry_by_embedding_median_iqr.png` and
`factorized_reference_wk_symmetry_by_embedding_median_iqr.png` instead use the
exactly seed-paired `constant_lr_matrix_symmetries/metrics.csv` experiment.
That reference is the one-head factorized softmax model with trainable `WQ`,
`WK`, and `WV`, no attention-output projection, and no MLP. These figures are
provided as references and must not be described as decompositions of the
trained direct `WQK` matrices.
