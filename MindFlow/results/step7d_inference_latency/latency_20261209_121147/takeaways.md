Hardware: Apple M6 (12 threads), GPU Apple GPU (MPS). 200 snapshots of 2023, median 520 stocks each. Budget 1 s per bar (bar = 300 s).

- pure_all | CPU, drawing on 1 core (776,450 weights): median 5988 ms, p99 6149 ms = 614.9% of the 1 s budget, 2.05% of the bar -> over 1 s
- pure_all | CPU, drawing on 12 processes (776,450 weights): median 5924 ms, p99 6748 ms = 674.8% of the 1 s budget, 2.25% of the bar -> over 1 s
- pure_all | GPU fp32 (776,450 weights): median 989 ms, p99 1944 ms = 194.4% of the 1 s budget, 0.65% of the bar -> over 1 s
- small_kd | CPU, drawing on 1 core (78,914 weights): median 814 ms, p99 833 ms = 83.3% of the 1 s budget, 0.28% of the bar -> fits
- small_kd | CPU, drawing on 12 processes (78,914 weights): median 741 ms, p99 1694 ms = 169.4% of the 1 s budget, 0.56% of the bar -> over 1 s
- small_kd | GPU fp32 (78,914 weights): median 205 ms, p99 1159 ms = 115.9% of the 1 s budget, 0.39% of the bar -> over 1 s
- small_half_kd | CPU, drawing on 1 core (78,914 weights): median 517 ms, p99 535 ms = 53.5% of the 1 s budget, 0.18% of the bar -> fits
- small_half_kd | CPU, drawing on 12 processes (78,914 weights): median 445 ms, p99 1402 ms = 140.2% of the 1 s budget, 0.47% of the bar -> over 1 s
- hgb43 | CPU (18,300 tree nodes): median 8 ms, p99 15 ms = 1.5% of the 1 s budget, 0.01% of the bar -> fits
- mlp_kd | CPU (7,106 weights): median 3 ms, p99 5 ms = 0.5% of the 1 s budget, 0.00% of the bar -> fits

Stages (median): numbers 3 ms, drawing on 1 core 133 ms, drawing on 12 processes 61 ms.
One-off before the open: RV table 0 s (all 10 years at once; one new session a day in live use).
