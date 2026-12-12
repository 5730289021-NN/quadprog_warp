"""Time per problem: quadprog_warp (CPU, and CUDA when available) against quadprog and PIQP (dense, CPU).

    uv run python bench/bench.py [--problems 200] [--batch 1024 [16384 ...]]

Each family is a set of problems of the same sizes (so PIQP can update one solver). Timed per problem:

- quadprog: ``quadprog.solve_qp`` (Turlach's Fortran through Cython), the Python call included.
- quadprog_warp solve_qp: the quadprog-compatible call, data copies and launch included.
- quadprog_warp kernel, batch 1: one problem per launch, the data already in the solver's arrays.
- quadprog_warp kernel, batch B: B problems in one launch, divided by B (every ``--batch`` size on CUDA, the first on
  CPU, where kernels run one thread at a time).
- PIQP cold: ``DenseSolver`` setup + solve; PIQP warm: update + solve on a solver set up for the family (default
  tolerances, eps_abs 1e-8).

It also reports how far each solution's objective is above the best one found (the accuracy the times buy).
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import piqp
import quadprog
import warp as wp
from importlib.metadata import version

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import quadprog_warp as qw  # noqa: E402
from problems import mpc_like_qp, random_qp, slack_qp  # noqa: E402

wp.config.quiet = True


def families(rng):
  return {
    "random n=10 m=20 (2 eq)": lambda: random_qp(rng, n=10, m=20, meq=2),
    "random n=30 m=60 (6 eq)": lambda: random_qp(rng, n=30, m=60, meq=6),
    "random n=60 m=120 (12 eq)": lambda: random_qp(rng, n=60, m=120, meq=12),
    "MPC-like n=64 m=144 (4 eq)": lambda: mpc_like_qp(rng),
    "soft constraints n=28 m=44 (1e7 slacks)": lambda: slack_qp(rng, 24, 4, 40),
  }


def objective(G, a, x):
  return 0.5 * x @ G @ x - a @ x


def piqp_args(G, a, C, b, meq):
  m = C.shape[1]
  A = C[:, :meq].T if meq else None
  return (G, -a, A, b[:meq] if meq else None, C[:, meq:].T, b[meq:], np.full(m - meq, np.inf))


def per_problem(fn, probs):
  ts, xs = [], []
  for p in probs:
    t0 = time.perf_counter_ns()
    x = fn(p)
    ts.append(time.perf_counter_ns() - t0)
    xs.append(x)
  return np.array(ts) / 1e3, xs


def run_batch(rows, sols, probs, n, m, dev, tag, B):
  """B problems (the family repeated) in one launch: best and median of 5 launches, divided by B."""
  nprob = len(probs)
  idx = np.arange(B) % nprob
  qpB = qw.BatchedQP(B, n, m, dev)
  qpB.set(np.stack([probs[i][0] for i in idx]), -np.stack([probs[i][1] for i in idx]),
          np.stack([probs[i][2].T for i in idx]), np.stack([probs[i][3] for i in idx]),
          np.array([probs[i][4] for i in idx]))
  qpB.launch(); wp.synchronize_device(dev)
  reps = []
  for _ in range(5):
    t0 = time.perf_counter_ns()
    qpB.launch()
    wp.synchronize_device(dev)
    reps.append((time.perf_counter_ns() - t0) / B / 1e3)
  rows.append((f"quadprog_warp {tag} kernel, batch {B}", float(np.min(reps)), float(np.median(reps))))
  sols[f"quadprog_warp {tag} kernel, batch {B}"] = [qpB.x.numpy()[i] for i in range(nprob)]


def run_family(name, gen, nprob, batches, devices):
  probs = [gen() for _ in range(nprob)]
  n, m = probs[0][0].shape[0], probs[0][2].shape[1]
  rows, sols = [], {}

  def record(label, ts, xs):
    rows.append((label, ts.mean(), np.median(ts)))
    sols[label] = xs

  # quadprog
  quadprog.solve_qp(*probs[0])
  record("quadprog", *per_problem(lambda p: quadprog.solve_qp(*p)[0], probs))

  for dev in devices:
    tag = "CPU" if dev == "cpu" else "CUDA"
    qw.solve_qp(*probs[0], device=dev)  # compile / warm up
    if dev == "cpu":
      record(f"quadprog_warp {tag} solve_qp", *per_problem(lambda p: qw.solve_qp(*p, device=dev)[0], probs))
    # kernel, batch 1
    qp1 = qw.BatchedQP(1, n, m, dev)
    ts, xs = [], []
    for G, a, C, b, meq in probs:
      qp1.set(G[None], -a[None], C.T[None], b[None], meq)
      wp.synchronize_device(dev)
      t0 = time.perf_counter_ns()
      qp1.launch()
      wp.synchronize_device(dev)
      ts.append(time.perf_counter_ns() - t0)
      xs.append(qp1.x.numpy()[0].copy())
    record(f"quadprog_warp {tag} kernel, batch 1", np.array(ts) / 1e3, xs)
    for B in (batches[:1] if dev == "cpu" else batches):  # CPU kernels run serially: one batch size is enough
      run_batch(rows, sols, probs, n, m, dev, tag, B)

  # PIQP
  def piqp_cold(p):
    s = piqp.DenseSolver()
    s.setup(*piqp_args(*p))
    s.solve()
    return s.result.x.copy()

  piqp_cold(probs[0])
  record("PIQP cold (setup + solve)", *per_problem(piqp_cold, probs))
  warm = piqp.DenseSolver()
  warm.setup(*piqp_args(*probs[0]))
  warm.solve()

  def piqp_warm(p):
    warm.update(*piqp_args(*p))
    warm.solve()
    return warm.result.x.copy()

  record("PIQP warm (update + solve)", *per_problem(piqp_warm, probs))

  # accuracy: objective above the best found, relative
  gaps = {}
  for label, xs in sols.items():
    g = []
    for k, p in enumerate(probs):
      best = min(objective(p[0], p[1], sols[l][k]) for l in sols
                 if np.all(p[2].T @ sols[l][k] - p[3] >= -1e-8 * (1 + np.abs(p[3]))))
      g.append((objective(p[0], p[1], xs[k]) - best) / (1 + abs(best)))
    gaps[label] = max(g)
  return rows, gaps


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--problems", type=int, default=200)
  ap.add_argument("--batch", type=int, nargs="+", default=[1024])
  args = ap.parse_args()
  devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
  cpu = platform.processor() or platform.machine()
  print(f"# {platform.system()} {cpu}; warp {wp.__version__}, quadprog {version('quadprog')}, piqp {piqp.__version__}; devices {devices}"
        + (f" ({wp.get_device('cuda:0').name})" if len(devices) > 1 else ""))
  rng = np.random.default_rng(0)
  for name, gen in families(rng).items():
    rows, gaps = run_family(name, gen, args.problems, args.batch, devices)
    base = rows[0][1]
    print(f"\n## {name}\n")
    print("| Solver | µs per problem (mean) | median | vs quadprog | worst objective gap |")
    print("| --- | --- | --- | --- | --- |")
    for label, mean, med in rows:
      print(f"| {label} | {mean:.1f} | {med:.1f} | {base / mean:.2f}x | {gaps.get(label, float('nan')):.0e} |")


if __name__ == "__main__":
  main()
