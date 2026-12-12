# Linux, Intel Core Ultra 9 185H (powersave governor), RTX 5080; warp 1.20.0, quadprog 0.1.14, piqp 0.8.1; devices ['cpu', 'cuda:0'] (NVIDIA GeForce RTX 5080)

## random n=10 m=20 (2 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 15.4 | 11.3 | 1.00x | 2e-09 |
| quadprog_warp CPU solve_qp | 52.3 | 51.6 | 0.29x | 2e-09 |
| quadprog_warp CPU kernel, batch 1 | 15.3 | 14.7 | 1.01x | 2e-09 |
| quadprog_warp CPU kernel, batch 1024 | 8.8 | 8.8 | 1.76x | 2e-09 |
| quadprog_warp CUDA kernel, batch 1 | 506.1 | 498.4 | 0.03x | 2e-09 |
| quadprog_warp CUDA kernel, batch 1024 | 2.4 | 2.4 | 6.49x | 2e-09 |
| quadprog_warp CUDA kernel, batch 16384 | 0.2 | 0.2 | 95.91x | 2e-09 |
| quadprog_warp CUDA kernel, batch 65536 | 0.2 | 0.2 | 95.01x | 2e-09 |
| PIQP cold (setup + solve) | 28.9 | 28.5 | 0.53x | 3e-09 |
| PIQP warm (update + solve) | 25.3 | 24.5 | 0.61x | 3e-09 |

## random n=30 m=60 (6 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 85.1 | 85.4 | 1.00x | 6e-10 |
| quadprog_warp CPU solve_qp | 190.0 | 188.3 | 0.45x | 6e-10 |
| quadprog_warp CPU kernel, batch 1 | 151.3 | 149.9 | 0.56x | 6e-10 |
| quadprog_warp CPU kernel, batch 1024 | 149.3 | 150.2 | 0.57x | 6e-10 |
| quadprog_warp CUDA kernel, batch 1 | 7351.4 | 7289.6 | 0.01x | 6e-10 |
| quadprog_warp CUDA kernel, batch 1024 | 46.7 | 46.7 | 1.82x | 6e-10 |
| quadprog_warp CUDA kernel, batch 16384 | 5.2 | 5.2 | 16.43x | 6e-10 |
| quadprog_warp CUDA kernel, batch 65536 | 5.5 | 5.6 | 15.34x | 6e-10 |
| PIQP cold (setup + solve) | 101.8 | 101.9 | 0.84x | 2e-09 |
| PIQP warm (update + solve) | 100.1 | 99.9 | 0.85x | 2e-09 |

## random n=60 m=120 (12 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 546.0 | 537.6 | 1.00x | 1e-13 |
| quadprog_warp CPU solve_qp | 1026.4 | 1018.3 | 0.53x | 9e-14 |
| quadprog_warp CPU kernel, batch 1 | 979.4 | 972.5 | 0.56x | 9e-14 |
| quadprog_warp CPU kernel, batch 1024 | 984.8 | 989.9 | 0.55x | 9e-14 |
| quadprog_warp CUDA kernel, batch 1 | 48246.0 | 48131.7 | 0.01x | 9e-14 |
| quadprog_warp CUDA kernel, batch 1024 | 393.0 | 393.6 | 1.39x | 9e-14 |
| quadprog_warp CUDA kernel, batch 16384 | 43.3 | 43.3 | 12.62x | 9e-14 |
| quadprog_warp CUDA kernel, batch 65536 | 45.4 | 45.4 | 12.02x | 9e-14 |
| PIQP cold (setup + solve) | 364.7 | 369.1 | 1.50x | 1e-09 |
| PIQP warm (update + solve) | 368.1 | 366.8 | 1.48x | 1e-09 |

## MPC-like n=64 m=144 (4 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 98.2 | 91.2 | 1.00x | 8e-16 |
| quadprog_warp CPU solve_qp | 320.5 | 306.5 | 0.31x | 3e-15 |
| quadprog_warp CPU kernel, batch 1 | 277.6 | 265.8 | 0.35x | 3e-15 |
| quadprog_warp CPU kernel, batch 1024 | 272.7 | 274.3 | 0.36x | 3e-15 |
| quadprog_warp CUDA kernel, batch 1 | 12346.1 | 11628.9 | 0.01x | 3e-15 |
| quadprog_warp CUDA kernel, batch 1024 | 102.4 | 102.6 | 0.96x | 3e-15 |
| quadprog_warp CUDA kernel, batch 16384 | 10.3 | 10.3 | 9.57x | 3e-15 |
| quadprog_warp CUDA kernel, batch 65536 | 11.0 | 11.1 | 8.90x | 3e-15 |
| PIQP cold (setup + solve) | 369.4 | 359.1 | 0.27x | 1e-09 |
| PIQP warm (update + solve) | 378.1 | 366.7 | 0.26x | 1e-09 |

## soft constraints n=28 m=44 (1e7 slacks)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 59.5 | 58.1 | 1.00x | 2e-09 |
| quadprog_warp CPU solve_qp | 156.4 | 154.6 | 0.38x | 2e-09 |
| quadprog_warp CPU kernel, batch 1 | 119.9 | 117.4 | 0.50x | 2e-09 |
| quadprog_warp CPU kernel, batch 1024 | 116.9 | 117.1 | 0.51x | 2e-09 |
| quadprog_warp CUDA kernel, batch 1 | 5612.6 | 5530.7 | 0.01x | 2e-09 |
| quadprog_warp CUDA kernel, batch 1024 | 44.6 | 44.6 | 1.33x | 2e-09 |
| quadprog_warp CUDA kernel, batch 16384 | 4.0 | 4.0 | 14.94x | 2e-09 |
| quadprog_warp CUDA kernel, batch 65536 | 4.2 | 4.2 | 14.04x | 2e-09 |
| PIQP cold (setup + solve) | 101.5 | 87.5 | 0.59x | 1e-09 |
| PIQP warm (update + solve) | 97.3 | 83.5 | 0.61x | 1e-09 |
