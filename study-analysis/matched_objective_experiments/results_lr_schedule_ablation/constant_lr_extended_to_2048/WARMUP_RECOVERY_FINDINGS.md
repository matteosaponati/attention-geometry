# Large-width warm-up recovery check

The unchanged constant `1e-3` learning rate is stable through dimension 384,
shows mild seed variability at 512, and first fails systematically at 640.
All comparisons below use repeat 0 from the exact paired-seed grid.

| Width | Schedule | Reciprocal MLM | Irreversible MLM | Reciprocal AR | Irreversible AR |
|---:|---|---:|---:|---:|---:|
| 640 | constant, no warm-up | 0.837 | 0.003 | 0.971 | 0.907 |
| 640 | 50-step warm-up + decay | 0.842 | 0.226 | 1.000 | 0.936 |
| 1024 | constant, no warm-up | 0.026 | 0.014 | 0.908 | 0.468 |
| 1024 | 50-step warm-up + decay | 0.785 | 0.024 | 1.000 | 0.933 |
| 2048 | 400-step warm-up + decay | 0.331 | 0.018 | 1.000 | 0.544 |
| 2048 | 800-step warm-up + decay | 0.268 | 0.019 | 1.000 | 0.179 |

For the width-1024 irreversible MLM pilot, increasing warm-up to 100, 200,
and 400 steps raised accuracy to 0.184, 0.204, and 0.235 respectively. Thus a
400-step warm-up can recover that condition, but warm-up length alone does not
recover width 2048 at the unchanged `1e-3` peak learning rate.

Conclusion: warm-up solves the onset of instability at width 640 and much of
the width-1024 instability. At width 2048, the peak learning rate must also be
reduced or otherwise width-scaled before a stable five-seed extension and its
final figures can be produced.
