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

_No ladder results yet._
