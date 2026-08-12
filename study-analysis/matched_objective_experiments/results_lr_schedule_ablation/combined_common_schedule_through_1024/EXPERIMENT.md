# Combined width sweep through 1024

This bundle combines the original completed results through width 384 with the
new stable common-schedule sweep at widths 512, 640, 768, and 1024. It contains
340 runs in total: 17 widths, two objectives, two datasets, and five paired
seeds per condition.

- widths 8–384: constant peak learning rate `1e-3`, no warm-up;
- widths 512–1024: peak learning rate `5e-4`, 400-step linear warm-up, then
  linear decay.

The large-width points replace the earlier unstable runs. Because the optimizer
configuration changes between widths 384 and 512, changes across that boundary
should not be interpreted as a pure effect of width. Comparisons among widths
512, 640, 768, and 1024 are internally controlled.

Every point is the median across five paired seeds and every error bar spans the
interquartile range. The PNG files have transparent backgrounds.
