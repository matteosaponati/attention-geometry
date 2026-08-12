# Masked-key versus visible-key WQK gradient decomposition

Each one-layer reciprocal-MLM run uses the minimal directly optimized 
`WQK` architecture. Every exact training gradient is decomposed into 
selected masked queries attending to masked keys and to visible keys. 
The cumulative quantities sum the raw gradients seen during training; 
the reported parameter update is the actual AdamW update.

The symmetric-energy shares use an additive two-component attribution: 
each component receives its own symmetric energy plus half of the 
masked/visible cross-term. The two shares therefore sum to one.

| Positions | Attention | Actual update symmetry | Cumulative gradient symmetry | Masked-key symmetry | Visible-key symmetry | Masked-key share of symmetric energy | Visible-key share of symmetric energy | Update cosine: masked | Update cosine: visible |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| learned | softmax | 0.842 | 0.898 | 0.961 | 0.912 | -0.037 | 1.037 | -0.078 | 0.878 |
| learned | raw | 0.327 | 0.307 | 0.931 | 0.592 | -0.134 | 1.134 | -0.100 | 0.732 |
| none | softmax | 0.075 | 0.020 | 1.000 | 0.898 | 0.306 | 0.694 | 0.054 | 0.097 |
| none | raw | 0.045 | 0.061 | 1.000 | 0.449 | 0.205 | 0.795 | 0.029 | 0.352 |

`Masked-key symmetry` is literal `[MASK][MASK]^T` only in the 
no-position condition. In the learned-position condition, masked 
states are `LN(mask_embedding + position_embedding)` and are not 
identical.

## Interpretation

At the first step with learned positions and softmax, masked-key 
terms account for 76.524% of the full gradient's symmetric energy. Thus the initial 
symmetry bias is mostly seeded by masked-key interactions.

Across training, the attribution reverses. At the final step, the 
cumulative visible-key gradient has symmetry 0.912 and its cosine with the actual AdamW update is 0.878. The corresponding masked-key cosine is -0.078. The final learned symmetry is therefore not explained only by 
masked-key terms; the visible-context component becomes the dominant 
aligned direction.

In the no-position softmax control, masked-key gradients are exactly 
symmetric, but final prediction accuracy is only 0.129 and actual update symmetry is 0.075. Literal `[MASK][MASK]^T` terms are therefore not sufficient for 
the strong trained symmetry seen in the position-aware model.
