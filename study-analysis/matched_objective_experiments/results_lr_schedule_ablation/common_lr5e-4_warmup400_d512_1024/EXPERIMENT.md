# Common-schedule large-width sweep

This directory contains the clean large-width comparison requested after the
mixed-schedule sweep. It includes 80 completed runs:

- embedding widths: 512, 640, 768, and 1024;
- objectives: uniform MLM and target-only autoregressive training;
- datasets: reciprocal two-cycle and irreversible;
- five paired seeds per condition.

Every run uses the identical optimizer configuration: peak learning rate
`5e-4`, 400 steps of linear warm-up, linear decay for the remainder of 1,000
training steps, and batch size 32. The architecture and data-generation settings
are unchanged from the preceding attention-only width experiments.

All figures plot the median across five seeds with interquartile-range error
bars on a transparent background.

Under this common stable schedule, native accuracy is essentially flat from
width 512 through 1024. The earlier width-768 collapse and width-1024 rebound
therefore came from optimizer instability and inconsistent schedules, not from
an intrinsic non-monotonic width effect. Final WQK symmetry increases with
width for MLM, while update symmetry remains comparatively flat. Relative
update energy grows with width, especially for reciprocal MLM, but stays far
below the unstable values observed with peak learning rate `1e-3`.
