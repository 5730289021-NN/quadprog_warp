# Darwin arm (Apple silicon); warp 1.20.0, quadprog 0.1.14, piqp 0.8.1; devices ['cpu']

## random n=10 m=20 (2 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 6.7 | 6.5 | 1.00x | 2e-09 |
| quadprog_warp CPU solve_qp | 30.3 | 29.1 | 0.22x | 2e-09 |
| quadprog_warp CPU kernel, batch 1 | 8.3 | 7.9 | 0.80x | 2e-09 |
| quadprog_warp CPU kernel, batch 1024 | 4.2 | 4.2 | 1.59x | 2e-09 |
| PIQP cold (setup + solve) | 18.9 | 18.7 | 0.35x | 3e-09 |
| PIQP warm (update + solve) | 17.0 | 16.5 | 0.39x | 3e-09 |

## random n=30 m=60 (6 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 49.6 | 49.0 | 1.00x | 6e-10 |
| quadprog_warp CPU solve_qp | 99.8 | 99.8 | 0.50x | 6e-10 |
| quadprog_warp CPU kernel, batch 1 | 81.4 | 81.3 | 0.61x | 6e-10 |
| quadprog_warp CPU kernel, batch 1024 | 73.9 | 74.9 | 0.67x | 6e-10 |
| PIQP cold (setup + solve) | 85.7 | 84.7 | 0.58x | 2e-09 |
| PIQP warm (update + solve) | 84.3 | 84.1 | 0.59x | 2e-09 |

## random n=60 m=120 (12 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 327.0 | 321.6 | 1.00x | 6e-14 |
| quadprog_warp CPU solve_qp | 574.6 | 572.8 | 0.57x | 7e-14 |
| quadprog_warp CPU kernel, batch 1 | 543.7 | 539.2 | 0.60x | 7e-14 |
| quadprog_warp CPU kernel, batch 1024 | 530.3 | 530.9 | 0.62x | 7e-14 |
| PIQP cold (setup + solve) | 362.6 | 363.1 | 0.90x | 1e-09 |
| PIQP warm (update + solve) | 359.4 | 360.5 | 0.91x | 1e-09 |

## MPC-like n=64 m=144 (4 eq)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 60.7 | 57.3 | 1.00x | 5e-15 |
| quadprog_warp CPU solve_qp | 177.5 | 170.0 | 0.34x | 6e-16 |
| quadprog_warp CPU kernel, batch 1 | 151.8 | 145.7 | 0.40x | 6e-16 |
| quadprog_warp CPU kernel, batch 1024 | 149.0 | 150.6 | 0.41x | 6e-16 |
| PIQP cold (setup + solve) | 378.9 | 374.6 | 0.16x | 1e-09 |
| PIQP warm (update + solve) | 375.6 | 371.2 | 0.16x | 1e-09 |

## soft constraints n=28 m=44 (1e7 slacks)

| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |
| --- | --- | --- | --- | --- |
| quadprog | 32.4 | 31.4 | 1.00x | 2e-09 |
| quadprog_warp CPU solve_qp | 86.2 | 85.8 | 0.38x | 2e-09 |
| quadprog_warp CPU kernel, batch 1 | 63.5 | 63.4 | 0.51x | 2e-09 |
| quadprog_warp CPU kernel, batch 1024 | 55.1 | 55.5 | 0.59x | 2e-09 |
| PIQP cold (setup + solve) | 86.7 | 74.7 | 0.37x | 1e-09 |
| PIQP warm (update + solve) | 85.2 | 72.6 | 0.38x | 1e-09 |
