# quadprog_warp

Batched dense, strictly convex quadratic programs solved by the Goldfarb–Idnani dual active-set method, written in
[NVIDIA Warp](https://github.com/NVIDIA/warp). It runs on CPU or CUDA, one thread per problem.

```
minimize    ½ xᵀ G x + cᵀ x
subject to  A[:meq] x  = b[:meq]
            A[meq:] x >= b[meq:]          (G symmetric positive definite)
```

It started as a translation of [quadprog](https://github.com/quadprog/quadprog) (Turlach's Fortran, GPL-2.0), but no code
is copied from it. The structure follows QuadProg++ (L. Di Gaspero, MIT). On top of the textbook method it adds:

- **Batching.** `BatchedQP` solves thousands of problems in one kernel launch. Each problem has its own sizes, padded
  to a common capacity. The arrays live on the device, so other Warp kernels can fill them and read the results, and on
  CUDA a graph can capture the launch.
- **Active-set refinement.** When the dual iterations stop, x and the multipliers get two steps of iterative refinement
  on the final active set's KKT system, using the factors already at hand. Then any inequality whose multiplier went
  negative is dropped, and the dual iterations resume if a constraint is still violated. This fixes the case where
  quadprog stops early on ill-conditioned problems (see Accuracy).
- **Exact objective.** The objective is computed from the final x, not accumulated step by step.
- **Scale-invariant dependence test.** A new constraint counts as linearly dependent on the active ones only when its
  part outside their span is rounding noise relative to the constraint itself. quadprog compares the squared step
  direction with an absolute eps, so on a variable weighted 1e7 (|z|² ~ 1e-17) it finds no step and reports a feasible
  problem infeasible.
- **Redundant equalities.** A consistent duplicate equality is skipped; a contradicting one is reported.

## Install

```bash
pip install git+https://github.com/5730289021-NN/quadprog_warp
```

It needs Python ≥ 3.10, `warp-lang >= 1.9` and NumPy.

## Use

A drop-in for `quadprog.solve_qp`, with the same arguments, the same return tuple, and the same errors as `ValueError`:

```python
import numpy as np
from quadprog_warp import solve_qp

G = np.array([[4.0, 1.0], [1.0, 2.0]])
a = np.array([1.0, 1.0])
C = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]).T    # constraints Cᵀ x >= b, the first meq are equalities
b = np.array([1.0, 0.0, 0.0])
x, f, xu, iterations, lagrangian, iact = solve_qp(G, a, C, b, meq=1)        # device="cuda:0" also works
```

Batched, with the arrays kept on the device:

```python
import quadprog_warp as qw

qp = qw.BatchedQP(nbatch=4096, n=64, m=144, device="cuda:0")
qp.set(G, c, A, b, meq)          # G (B,n,n), c (B,n), A (B,m,n), b (B,m); meq/nv/nc scalar or per problem
qp.launch()                      # or write into qp.G / qp.c / qp.A / qp.b from your own kernels first
x, status = qp.x.numpy(), qp.status.numpy()      # also qp.lam, qp.obj, qp.active, qp.nact, qp.iters
```

`status` is `SOLVED`, `INFEASIBLE`, `EQ_INCONSISTENT`, `NOT_POSITIVE_DEFINITE` or `MAX_ITER`.

## Accuracy

The test suite (`uv run pytest`, 86 tests, CPU and CUDA when available) checks the following:

- Agreement with quadprog on random problems: x, the objective and the multipliers when they are unique.
- KKT conditions.
- Infeasible, non-positive-definite and redundant-equality cases.
- A batch of 64 problems of mixed sizes.
- Ill-conditioned soft-constraint problems, checked against [PIQP](https://github.com/PREDICT-EPFL/piqp)'s optimum.
- Nine feasible step-timing QPs from a walking controller (slacks weighted 1e7, `tests/data/`) that quadprog_warp
  used to report infeasible (quadprog does too on six of them), checked against PIQP's optimum.

A stress run on the Mac, measuring how far each solver's objective is above PIQP's optimum at eps 1e-12, relative:

| Problems | quadprog: worse than 1e-9 or infeasible | quadprog_warp: worse than 1e-9 or infeasible | worst gap, quadprog / quadprog_warp |
| --- | --- | --- | --- |
| 1000 random (n ≤ 80, m ≤ 160) | 0 | 0 | 6e-13 / 6e-13 |
| 400 soft constraints (slacks weighted 1e7) | 32 | 0 | 1e-3 / 5e-10 |
| 300 MPC-like (n 64, m 144) | 0 | 0 | 2e-16 / 2e-16 |

On ill-conditioned problems quadprog sometimes stops with constraints still active that should have been dropped.
The refinement step catches these.

## Speed on CPU

From `uv run python bench/bench.py` on an Apple-silicon Mac (macOS, Warp 1.20, quadprog 0.1.14, PIQP 0.8.1), in µs per
problem. The numbers are means over 200 problems of each family. "Kernel" means the data is already in the solver's
arrays. Batch 1024 is one launch divided by 1024; CPU kernels in Warp run one thread at a time, so this measures
per-problem cost without launch overhead. Full tables are in [bench/results_mac.md](bench/results_mac.md).

| Family | quadprog | quadprog_warp `solve_qp` | kernel, batch 1 | kernel, batch 1024 | PIQP cold | PIQP warm |
| --- | --- | --- | --- | --- | --- | --- |
| random n 10, m 20 | 6.7 | 30.3 | 8.3 | 4.2 | 18.9 | 17.0 |
| random n 30, m 60 | 49.6 | 99.8 | 81.4 | 73.9 | 85.7 | 84.3 |
| random n 60, m 120 | 327 | 575 | 544 | 530 | 363 | 359 |
| MPC-like n 64, m 144 | 60.7 | 178 | 152 | 149 | 379 | 376 |
| soft constraints n 28, m 44 | 32.4 | 86.2 | 63.5 | 55.1 | 86.7 | 85.2 |

PIQP is its dense interior-point solver at default tolerances (1e-8): "cold" is setup plus solve, "warm" is update
plus solve on a solver already set up.

What the numbers say:

- On one CPU core quadprog's Fortran is 1.6–2.5× faster than this kernel on mid-size problems. It does the same number
  of iterations; each iteration costs more here because Warp's generated array code doesn't vectorize as well as
  BLAS-style Fortran loops.
- On small problems (n ≈ 10) the kernel, with no Python overhead, matches or beats quadprog.
- The `solve_qp` wrapper adds about 20–25 µs of Python and copying per call. For many small problems, use
  `BatchedQP` instead.
- Against PIQP, the active-set method wins wherever few constraints end up active (MPC-like: 2.5× faster than PIQP).
  PIQP is faster on random problems with n = 60.
- These are single-thread numbers. On CUDA, a batch of problems runs in parallel, one problem per thread (next
  section).

## Speed on CUDA

The same benchmark on Linux with an RTX 5080 and an Intel Core Ultra 9 185H (powersave governor, so its CPU numbers are
slower than the Mac's), in µs per problem. Batch rows are one launch divided by the batch size. Full tables are in
[bench/results_linux_rtx5080.md](bench/results_linux_rtx5080.md).

| Family | quadprog (1 core) | PIQP warm | CUDA, batch 1 | CUDA, batch 1024 | CUDA, batch 16384 | CUDA, batch 65536 |
| --- | --- | --- | --- | --- | --- | --- |
| random n 10, m 20 | 15.4 | 25.3 | 506 | 2.4 | 0.16 | 0.16 |
| random n 30, m 60 | 85.1 | 100 | 7351 | 46.7 | 5.2 | 5.5 |
| random n 60, m 120 | 546 | 368 | 48246 | 393 | 43.3 | 45.4 |
| MPC-like n 64, m 144 | 98.2 | 378 | 12346 | 102 | 10.3 | 11.0 |
| soft constraints n 28, m 44 | 59.5 | 97.3 | 5613 | 44.6 | 4.0 | 4.2 |

What the numbers say:

- **Throughput.** From about 16k problems up, the GPU saturates. It then solves problems 9–96× faster per problem than
  quadprog on one core: about 100,000 MPC-sized QPs per second, or 6 million of the n = 10 ones. Against quadprog
  spread over all 16 CPU cores (not measured; ideal scaling assumed), the GPU stays well ahead on small problems
  (n = 10: about 6×). It roughly ties at n = 30 to 60, and loses on the MPC-like family (about 6 µs vs 10 µs). The
  GPU wins most clearly when the QPs are already on the GPU, because the data never has to be copied to the host.
- **One problem is slow.** A single GPU thread is 40–50× slower than a CPU core: about 12 ms for one MPC-sized QP. One
  thread per problem only pays off with many problems. For a single robot, solve on the CPU.
- **Small batches use every SM.** One thread per problem is latency bound, and a block's problems share one SM. So
  `BatchedQP` picks the block size (`block_dim`) to give every SM about two blocks: one problem per block up to a few
  hundred problems, full warps from tens of thousands. On the RTX 5080, 256 mixed MPC-like problems went from 104 ms
  (256-thread blocks, all on one SM) to 25 ms; 1024 from 104 to 33 ms; 4096 from 107 to 56 ms; 16384 unchanged. The
  results are bit-identical.
- **fp64.** Everything is double precision, and GeForce cards run fp64 at 1/64 of the fp32 rate, so a data-center GPU
  with full-rate fp64 should do much better.
- **Accuracy is unchanged.** Every CUDA result matches the CPU kernel's objective, and the 86 tests pass on both
  devices.

## Layout

- `src/quadprog_warp/_kernel.py`: the solver kernel (Cholesky, J = L⁻ᵀ kept transposed, Givens updates, the dual
  iterations, refinement).
- `src/quadprog_warp/__init__.py`: `BatchedQP` and `solve_qp`.
- `tests/`: the tests and the synthetic problem generators.
- `bench/bench.py`: the benchmark.

## License

MIT. quadprog (GPL-2.0) and PIQP (BSD-2-Clause) are used only as test and benchmark references, and are not
dependencies.
