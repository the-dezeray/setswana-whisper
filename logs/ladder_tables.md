_teacher source: logs\ladder\teacher\teacher_results.json_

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

## Data ladder (whisper-small, 1,000 steps, effective batch 16)

| rung | clips | hours | speakers | scripted | epochs | anchor WER | CER | anchor 95% CI | NCHLT WER | NCHLT 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| h7 | 3000 | 7.64 | 29 | 79.0% | 5.33 | 18.86 | 7.33 | 9.74-27.02 | 32.74 | 31.26-34.89 |
| h20 | 7715 | 20.00 | 76 | 76.3% | 2.07 | 14.79 | 7.86 | 7.14-21.07 | 33.35 | 29.61-38.75 |

## Paired rung deltas (same clips, same order)

| comparison | test | delta WER (A - B) | 95% CI | reading |
|---|---|---|---|---|
| h7 vs h20 | anchor | +4.07 | +2.46 to +5.61 | clear |
| h7 vs h20 | nchlt | -0.61 | -4.27 to +2.80 | not distinguishable |

