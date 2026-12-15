_teacher source: `logs\ladder\teacher\teacher_results.json`_

## Teacher audit (frozen turbo-tsn, no training)

| test | clips | decode | WER | CER | 95% CI |
|---|---|---|---|---|---|
| anchor_greedy_auto | 300 | greedy/auto | 10.55 | 4.50 | 5.35-15.96 |
| anchor_greedy_placeholder | 300 | greedy/swahili | 10.72 | 4.67 | 5.35-16.28 |
| nchlt_greedy_auto | 2889 | greedy/auto | 24.30 | 11.27 | 20.55-29.11 |

### NCHLT by speaker (nchlt_greedy_auto)

| speaker | clips | WER | CER |
|---|---|---|---|
| 500 | 302 | 33.59 | 16.04 |
| 501 | 337 | 17.15 | 4.87 |
| 502 | 326 | 18.43 | 6.03 |
| 503 | 375 | 23.65 | 10.91 |
| 504 | 355 | 23.69 | 9.78 |
| 505 | 387 | 35.91 | 25.10 |
| 506 | 405 | 21.40 | 10.11 |
| 507 | 402 | 21.10 | 6.87 |

## Data ladder and epoch probes (greedy decode; anchor 300 clips, NCHLT 2,889 clips)

| rung | model | clips | hours | speakers | scripted | epochs | anchor WER | CER | anchor 95% CI | NCHLT WER | NCHLT 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7.64 h | whisper-small | 3000 | 7.64 | 29 | 79.0% | 5.33 | 18.86 | 7.33 | 9.74-27.02 | 32.74 | 31.26-34.89 |
| 20 h | whisper-small | 7715 | 20.00 | 76 | 76.3% | 2.07 | 14.79 | 7.86 | 7.14-21.07 | 33.35 | 29.61-38.75 |
| 40 h | whisper-small | 15434 | 40.00 | 149 | 77.5% | 1.04 | 14.94 | 9.86 | 6.76-21.34 | 30.16 | 25.28-36.01 |
| 40 h base | whisper-base | 15434 | 40.00 | 149 | 77.5% | 1.04 | 18.11 | 9.73 | 9.74-25.42 | 56.16 | 47.57-65.29 |
| 40 h base 2 ep | whisper-base | 15434 | 40.00 | 149 | 77.5% | 2.07 | 13.43 | 7.12 | 6.22-20.88 | 47.34 | 40.11-55.43 |
| 40 h base 4 ep | whisper-base | 15434 | 40.00 | 149 | 77.5% | 4.15 | 12.62 | 5.87 | 5.22-19.64 | 34.25 | 30.12-39.48 |
| 20 h medium | whisper-medium | 7715 | 20.00 | 76 | 76.3% | 1.87 | 14.43 | 7.13 | 6.42-24.37 | 32.91 | 29.52-36.07 |

## Paired rung deltas (same clips, same order, 2,000 resamples)

| A vs B | test | delta WER (A - B) | 95% CI | reading |
|---|---|---|---|---|
| h7 vs h20 | anchor | +4.07 | +2.55 to +5.61 | clear |
| h7 vs h20 | nchlt | -0.61 | -4.21 to +2.67 | not distinguishable |
| h20 vs h40 | anchor | -0.15 | -4.29 to +2.71 | not distinguishable |
| h20 vs h40 | nchlt | +3.19 | +0.40 to +5.13 | clear |
| h7 vs h40 | anchor | +3.93 | -0.71 to +7.30 | not distinguishable |
| h7 vs h40 | nchlt | +2.58 | -2.11 to +6.86 | not distinguishable |
| h40 vs h40-base | anchor | -3.18 | -10.94 to +3.18 | not distinguishable |
| h40 vs h40-base | nchlt | -26.00 | -34.83 to -16.26 | clear |
| h40 vs b40-e2 | anchor | +1.50 | -1.59 to +6.08 | not distinguishable |
| h40 vs b40-e2 | nchlt | -17.19 | -25.60 to -7.79 | clear |
| h40 vs b40-e4 | anchor | +2.32 | -0.84 to +6.86 | not distinguishable |
| h40 vs b40-e4 | nchlt | -4.10 | -10.99 to +2.50 | not distinguishable |
| h40-base vs b40-e2 | anchor | +4.68 | +0.91 to +11.30 | clear |
| h40-base vs b40-e2 | nchlt | +8.81 | +0.45 to +17.46 | clear |
| h40-base vs b40-e4 | anchor | +5.49 | +1.70 to +12.13 | clear |
| h40-base vs b40-e4 | nchlt | +21.90 | +15.77 to +27.93 | clear |
| b40-e2 vs b40-e4 | anchor | +0.81 | -0.04 to +1.64 | not distinguishable |
| b40-e2 vs b40-e4 | nchlt | +13.09 | +4.60 to +20.83 | clear |
| h20 vs m20 | anchor | +0.36 | -2.60 to +2.64 | not distinguishable |
| h20 vs m20 | nchlt | +0.44 | -3.01 to +4.45 | not distinguishable |
| h40 vs m20 | anchor | +0.50 | -3.67 to +5.52 | not distinguishable |
| h40 vs m20 | nchlt | -2.75 | -6.93 to +2.23 | not distinguishable |

