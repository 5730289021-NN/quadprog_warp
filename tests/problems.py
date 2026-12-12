"""Problem generators shared by the tests and the benchmarks, in quadprog's form:
minimize 1/2 x'Gx - a'x  subject to  C'x >= b, the first ``meq`` columns of C equalities."""

from __future__ import annotations

import numpy as np


def random_qp(rng, nmax: int = 40, mmax: int = 80, n: int | None = None, m: int | None = None,
              meq: int | None = None):
  """A random feasible problem: G positive definite with a spread of eigenvalues (condition number up to 1e4), the
  equalities through a known point x0 that strictly satisfies the inequalities."""
  n = n if n is not None else int(rng.integers(1, nmax + 1))
  m = m if m is not None else int(rng.integers(0, mmax + 1))
  if meq is None:
    meq = int(rng.integers(0, min(n, m) // 2 + 1)) if m else 0
  Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
  G = Q @ np.diag(10.0 ** rng.uniform(-2, 2, n)) @ Q.T
  G = 0.5 * (G + G.T)
  a = rng.normal(size=n) * 3
  C = rng.normal(size=(n, m))
  x0 = rng.normal(size=n)
  b = C.T @ x0
  b[meq:] -= rng.uniform(0.05, 1, m - meq)  # strictly feasible at x0: the active set comes from the cost
  return G, a, C, b, meq


def slack_qp(rng, n: int = 24, k: int = 4, m: int = 40):
  """Soft constraints: n decision variables with costs of order one and k slacks weighted 1e7, constraints
  D x + E s >= e and s >= 0 (the structure of a walking MPC's stability constraints)."""
  B = rng.normal(size=(n, n)) * 0.3 + np.eye(n)
  H = B.T @ B + 1e-3 * np.eye(n)
  G = np.zeros((n + k, n + k))
  G[:n, :n] = H
  G[n:, n:] = 1e7 * np.eye(k)
  a = np.r_[rng.normal(size=n), np.zeros(k)]
  D = rng.normal(size=(m, n))
  E = np.zeros((m, k))
  E[np.arange(m), rng.integers(0, k, m)] = 1.0
  e = D @ rng.normal(size=n) * 1.5 + rng.uniform(0, 2, m)  # some need slack
  C = np.r_[np.c_[D, E], np.c_[np.zeros((k, n)), np.eye(k)]].T  # (n + k, m + k): D x + E s >= e, s >= 0
  b = np.r_[e, np.zeros(k)]
  return G, a, C, b, 0


def mpc_like_qp(rng, steps: int = 30, nfoot: int = 2):
  """A problem with an IS-MPC's sizes and structure: ZMP velocities over a horizon in x and y (2*steps) plus
  footstep positions (2*nfoot), 4 equalities (stability/boundary), box constraints on the ZMP (cumulative sums of the
  velocities, around footsteps) and on the velocities, and footstep kinematic boxes. 64 variables and about 140
  constraints for the defaults, like the controller's."""
  N = steps
  nv = 2 * N + 2 * nfoot
  dt = 0.05
  S = np.tril(np.ones((N, N))) * dt  # ZMP = z0 + S u
  G = np.zeros((nv, nv))
  for ax in range(2):
    sl = slice(ax * N, (ax + 1) * N)
    Dm = np.eye(N) - np.eye(N, k=-1)
    G[sl, sl] = np.eye(N) * 1.0 + 10.0 * Dm.T @ Dm
  G[2 * N:, 2 * N:] = 1e3 * np.eye(2 * nfoot)
  G += 1e-6 * np.eye(nv)
  ref = np.cumsum(rng.uniform(0.1, 0.3, nfoot))
  a = np.zeros(nv)
  a[2 * N:2 * N + nfoot] = 1e3 * ref
  a[2 * N + nfoot:] = 1e3 * np.array([0.1 * (-1) ** i for i in range(nfoot)])
  rows, lo = [], []
  z0 = rng.normal(0, 0.01, 2)
  # 4 equalities: final ZMP sums (stability-like conditions)
  for ax in range(2):
    r = np.zeros(nv); r[ax * N:(ax + 1) * N] = np.exp(-np.arange(N) * dt * 3.2) * dt
    rows.append(r); lo.append(rng.normal(0, 0.02))
    r = np.zeros(nv); r[ax * N:(ax + 1) * N] = dt
    rows.append(r); lo.append(rng.normal(0, 0.05) + (0.2 if ax == 0 else 0.0))
  # ZMP boxes, every other sample, around the support foot (switching to the planned footsteps)
  half = np.array([0.1, 0.05])
  for kk in range(0, N, 2):
    foot = min(kk * nfoot // N, nfoot - 1)
    for ax in range(2):
      r = np.zeros(nv); r[ax * N:(ax + 1) * N] = S[kk]
      if kk >= N // nfoot:
        r[2 * N + ax * nfoot + foot] = -1.0
      rows.append(r); lo.append(-half[ax] - z0[ax])
      rows.append(-r); lo.append(-half[ax] + z0[ax])
  # ZMP velocity boxes on the first samples
  for kk in range(0, 10):
    for ax in range(2):
      r = np.zeros(nv); r[ax * N + kk] = 1.0
      rows.append(r); lo.append(-2.0)
      rows.append(-r); lo.append(-2.0)
  # footstep kinematic boxes
  for f in range(nfoot):
    for ax in range(2):
      r = np.zeros(nv); r[2 * N + ax * nfoot + f] = 1.0
      c0 = ref[f] if ax == 0 else 0.1 * (-1) ** f
      rows.append(r); lo.append(c0 - 0.15)
      rows.append(-r); lo.append(-c0 - 0.15)
  C = np.array(rows).T
  return G, a, C, np.array(lo), 4
