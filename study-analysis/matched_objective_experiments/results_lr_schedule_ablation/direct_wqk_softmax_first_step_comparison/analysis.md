# First-step WQK softmax comparison

## Method

This control reconstructs all 220 conditions in the matched 11-width sweep.
For each condition, the softmax and no-softmax direct-WQK models use exactly
the same model initialization, source minibatch, token-selection mask, and
targets. No training has occurred when the measurements are made.

The control records the symmetry of the first minibatch gradient with respect
to `WQK` and the symmetry of the exact first AdamW update at learning rate
`1e-3`. The AdamW update includes the original weight decay. Because both
models have identical initial parameters, any paired difference is caused by
the presence or absence of the attention softmax.

## Results

Each row below pools 11 widths and five paired seeds per width (`n=55`). Values
are medians across those 55 paired conditions. The positive fraction is the
fraction of pairs in which the softmax value exceeds the no-softmax value.

| Objective / data | Gradient symmetry: softmax | Gradient symmetry: no softmax | Paired difference | Positive fraction | First-update symmetry: softmax | First-update symmetry: no softmax | Update positive fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLM / reciprocal | 0.726 | 0.539 | +0.185 | 0.782 | 0.417 | 0.270 | 0.800 |
| MLM / irreversible | 0.730 | 0.469 | +0.178 | 0.782 | 0.405 | 0.296 | 0.745 |
| AR / reciprocal | 0.386 | 0.192 | +0.179 | 0.891 | 0.211 | 0.111 | 0.818 |
| AR / irreversible | 0.423 | 0.206 | +0.161 | 1.000 | 0.196 | 0.113 | 0.873 |

Across all 220 paired conditions, the median softmax-minus-no-softmax gradient
symmetry is `+0.172` (interquartile range `+0.083` to `+0.291`), and softmax
has the more symmetric gradient in 190 of 220 conditions. The exact first
AdamW update retains the effect: its median paired difference is `+0.082`, and
softmax has the more symmetric update in 178 of 220 conditions.

The softmax gradient is much smaller in magnitude: its median Frobenius norm is
only `0.042` times the no-softmax gradient norm. This magnitude difference does
not explain the symmetry result because the symmetry score is scale-invariant,
and AdamW largely normalizes elementwise gradient magnitude on its first step.

## Interpretation

The symmetry separation begins immediately. Softmax changes the local WQK
gradient geometry before the two optimization trajectories have had time to
diverge. It is therefore not merely a consequence of the softmax model moving
farther from initialization later in training.

The first-step effect is present for both MLM and AR. MLM nevertheless starts
with substantially more symmetric gradients in absolute terms, and the full
training runs show that MLM sustains and amplifies this bias while the AR
trajectory mostly loses it. The final result is best understood as two effects:
an immediate symmetry bias introduced by the softmax Jacobian, followed by
objective-dependent accumulation that is much stronger for bidirectional MLM.
