Hardware: Intel(R) Xeon(R) CPU @ 2.20GHz (12 threads), GPU NVIDIA L4. 200 snapshots of 2023, median 520 stocks each. Budget 1 s per bar (bar = 300 s).

- pure_all | CPU, drawing on 1 core (776,450 weights): median 10088 ms, p99 10297 ms = 1029.7% of the 1 s budget, 3.43% of the bar -> over 1 s
- pure_all | CPU, drawing on 12 processes (776,450 weights): median 9540 ms, p99 9748 ms = 974.8% of the 1 s budget, 3.25% of the bar -> over 1 s
- pure_all | GPU fp32 (776,450 weights): median 652 ms, p99 662 ms = 66.2% of the 1 s budget, 0.22% of the bar -> fits
- pure_all | GPU bf16 (776,450 weights): median 524 ms, p99 532 ms = 53.2% of the 1 s budget, 0.18% of the bar -> fits
- small_kd | CPU, drawing on 1 core (78,914 weights): median 2690 ms, p99 3015 ms = 301.5% of the 1 s budget, 1.00% of the bar -> over 1 s
- small_kd | CPU, drawing on 12 processes (78,914 weights): median 2140 ms, p99 2460 ms = 246.0% of the 1 s budget, 0.82% of the bar -> over 1 s
- small_kd | GPU fp32 (78,914 weights): median 424 ms, p99 432 ms = 43.2% of the 1 s budget, 0.14% of the bar -> fits
- small_kd | GPU bf16 (78,914 weights): median 397 ms, p99 405 ms = 40.5% of the 1 s budget, 0.13% of the bar -> fits
- small_half_kd | CPU, drawing on 1 core (78,914 weights): median 1867 ms, p99 2042 ms = 204.2% of the 1 s budget, 0.68% of the bar -> over 1 s
- small_half_kd | CPU, drawing on 12 processes (78,914 weights): median 1316 ms, p99 1484 ms = 148.4% of the 1 s budget, 0.49% of the bar -> over 1 s
- small_half_kd | GPU fp32 (78,914 weights): median 395 ms, p99 402 ms = 40.2% of the 1 s budget, 0.13% of the bar -> fits
- small_half_kd | GPU bf16 (78,914 weights): median 381 ms, p99 389 ms = 38.9% of the 1 s budget, 0.13% of the bar -> fits
- hgb43 | CPU (18,300 tree nodes): median 22 ms, p99 23 ms = 2.3% of the 1 s budget, 0.01% of the bar -> fits
- mlp_kd | CPU (7,106 weights): median 14 ms, p99 53 ms = 5.3% of the 1 s budget, 0.02% of the bar -> fits

Stages (median): numbers 13 ms, drawing on 1 core 848 ms, drawing on 12 processes 298 ms.
One-off before the open: RV table 1 s (all 10 years at once; one new session a day in live use).
