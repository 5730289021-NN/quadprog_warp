"""quadprog_warp against quadprog (the same method, Turlach's implementation) on random and edge-case problems."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import quadprog
import warp as wp

import quadprog_warp as qw
from problems import random_qp, slack_qp

wp.config.quiet = True
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


def ref(G, a, C, b, meq):
  """quadprog.solve_qp (which fails on a constraint matrix with no columns)."""
  if C.shape[1] == 0:
    return quadprog.solve_qp(G, a)
  return quadprog.solve_qp(G, a, C, b, meq)


def check_kkt(G, a, C, b, meq, x, lam, tol=1e-7):
  """Stationarity G x - a = C lam, primal and dual feasibility, complementarity."""
  scale = 1 + np.abs(G).max() * (1 + np.abs(x).max()) + np.abs(a).max()
  np.testing.assert_allclose(G @ x - a, C @ lam, atol=tol * scale)
  s = C.T @ x - b
  assert np.all(np.abs(s[:meq]) <= tol * (1 + np.abs(b[:meq])))
  assert np.all(s[meq:] >= -tol * (1 + np.abs(b[meq:])))
  assert np.all(lam[meq:] >= -tol * scale)
  assert np.all(np.abs(lam[meq:] * s[meq:]) <= tol * scale * (1 + np.abs(b[meq:])))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(40))
def test_random_matches_quadprog(device, seed):
  G, a, C, b, meq = random_qp(np.random.default_rng(seed))
  x0, f0, xu0, it0, lam0, _ = ref(G, a, C, b, meq)
  x, f, xu, it, lam, iact = qw.solve_qp(G, a, C, b, meq, device=device)
  np.testing.assert_allclose(x, x0, atol=1e-9 * (1 + np.abs(x0).max()))
  np.testing.assert_allclose(f, f0, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(xu, xu0, atol=1e-9 * (1 + np.abs(xu0).max()))
  check_kkt(G, a, C, b, meq, x, lam)
  tight = np.flatnonzero(np.abs(C.T @ x0 - b) <= 1e-9 * (1 + np.abs(b)))
  if C.shape[1] and (tight.size == 0 or np.linalg.matrix_rank(C[:, tight]) == tight.size):  # unique multipliers
    np.testing.assert_allclose(lam, lam0, atol=1e-8 * (1 + np.abs(lam0).max()))
  assert sorted(iact) == sorted(np.flatnonzero(lam != 0) + 1)


@pytest.mark.parametrize("device", DEVICES)
def test_unconstrained(device):
  rng = np.random.default_rng(1)
  M = rng.normal(size=(7, 7)); G = M @ M.T + np.eye(7); a = rng.normal(size=7)
  x, f, xu, it, lam, iact = qw.solve_qp(G, a, device=device)
  np.testing.assert_allclose(x, np.linalg.solve(G, a), atol=1e-12)
  np.testing.assert_allclose(x, xu)
  assert lam.size == 0 and iact.size == 0


@pytest.mark.parametrize("device", DEVICES)
def test_infeasible(device):
  G, a = np.eye(2), np.zeros(2)
  C = np.array([[1.0, -1.0], [0.0, 0.0]])  # x0 >= 1 and -x0 >= 0
  with pytest.raises(ValueError, match="inconsistent"):
    qw.solve_qp(G, a, C, np.array([1.0, 0.0]), 0, device=device)
  with pytest.raises(ValueError, match="inconsistent"):
    quadprog.solve_qp(G, a, C, np.array([1.0, 0.0]), 0)


@pytest.mark.parametrize("device", DEVICES)
def test_not_positive_definite(device):
  with pytest.raises(ValueError, match="positive definite"):
    qw.solve_qp(np.diag([1.0, -1.0]), np.zeros(2), device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_redundant_equality(device):
  """A repeated equality that holds is skipped (quadprog: no solution); a contradicting one is reported."""
  G, a = np.eye(3), np.array([1.0, 2.0, 3.0])
  C = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]).T
  x, *_ = qw.solve_qp(G, a, C, np.array([1.0, 1.0]), meq=2, device=device)
  np.testing.assert_allclose(x.sum(), 1.0, atol=1e-12)
  np.testing.assert_allclose(x, quadprog.solve_qp(G, a, C[:, :1], np.array([1.0]), 1)[0], atol=1e-12)
  with pytest.raises(ValueError, match="inconsistent"):
    qw.solve_qp(G, a, C, np.array([1.0, 2.0]), meq=2, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_batch_of_mixed_sizes(device):
  """One launch, problems of different sizes padded into the same arrays."""
  rng = np.random.default_rng(7)
  probs = [random_qp(rng, nmax=20, mmax=30) for _ in range(64)]
  N = max(p[0].shape[0] for p in probs)
  M = max(p[2].shape[1] for p in probs)
  Gb, cb, Ab, bb = np.zeros((64, N, N)), np.zeros((64, N)), np.zeros((64, M, N)), np.zeros((64, M))
  nv, nc, ne = [], [], []
  for k, (G, a, C, b, meq) in enumerate(probs):
    n, m = G.shape[0], C.shape[1]
    Gb[k, :n, :n], cb[k, :n], Ab[k, :m, :n], bb[k, :m] = G, -a, C.T, b
    nv.append(n); nc.append(m); ne.append(meq)
  qp = qw.BatchedQP(64, N, M, device)
  x, status = qp.solve(Gb, cb, Ab, bb, meq=ne, nv=nv, nc=nc)
  assert np.all(status == qw.SOLVED)
  for k, (G, a, C, b, meq) in enumerate(probs):
    x0 = ref(G, a, C, b, meq)[0]
    np.testing.assert_allclose(x[k, :G.shape[0]], x0, atol=1e-9 * (1 + np.abs(x0).max()))


def piqp_optimum(G, a, C, b, meq):
  """A tight-tolerance interior-point solution (PIQP), the reference where active-set solvers can stop early."""
  import piqp

  sol = piqp.DenseSolver()
  sol.settings.eps_abs = sol.settings.eps_rel = 1e-12
  sol.settings.max_iter = 500
  A = C[:, :meq].T if meq else None
  sol.setup(G, -a, A, b[:meq] if meq else None, C[:, meq:].T, b[meq:], np.full(C.shape[1] - meq, np.inf))
  assert sol.solve() == piqp.PIQP_SOLVED
  return sol.result.x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(40))
def test_ill_conditioned_slacks(device, seed):
  """Unit costs next to 1e7 slack weights, as in walking MPCs with soft constraints. quadprog itself stops short of
  the optimum on some of these (about one in eight, objective 0.01-0.1 % too high); the reference is PIQP."""
  rng = np.random.default_rng(1000 + seed)
  G, a, C, b, meq = slack_qp(rng, int(rng.integers(5, 40)), int(rng.integers(1, 8)), int(rng.integers(5, 80)))
  xs = piqp_optimum(G, a, C, b, meq)
  x, f, xu, it, lam, iact = qw.solve_qp(G, a, C, b, meq, device=device)
  fs = 0.5 * xs @ G @ xs - a @ xs
  np.testing.assert_allclose(f, fs, rtol=1e-9)
  np.testing.assert_allclose(x, xs, atol=1e-6 * (1 + np.abs(xs).max()))
  s = C.T @ x - b
  assert np.all(s >= -1e-9 * (1 + np.abs(b)))


SLACK_FIXTURE = pathlib.Path(__file__).parent / "data" / "slack_weighted_feasible.npz"


@pytest.mark.parametrize("device", DEVICES)
def test_slack_weighted_feasible(device):
  """Step-timing QPs of a walking controller (ismpc_warp, HRP-5P): n = 44, 1 equality, 103 inequalities, slack weights
  1e7. All are feasible, but the step direction toward a constraint on a slack has |z|^2 ~ 1e-17, below the absolute
  eps quadprog compares it with, so the constraint was read as dependent on the active ones and the problem reported
  infeasible. quadprog has the same flaw on the last six (``quadprog_solves`` False). ``obj_piqp`` is PIQP's optimum at
  eps 1e-12; ``A x = b`` for the first ``meq`` rows, ``A x >= b`` for the rest; ``index`` is the captured QP's index."""
  d = np.load(SLACK_FIXTURE)
  G, c, A, b, meq, fr = d["G"], d["c"], d["A"], d["b"], int(d["meq"]), d["obj_piqp"]
  B, m, n = A.shape
  qp = qw.BatchedQP(B, n, m, device)
  x, status = qp.solve(G, c, A, b, meq=meq)
  assert np.all(status == qw.SOLVED), dict(zip(d["index"].tolist(), status.tolist()))
  lam = qp.lam.numpy()
  for k in range(B):
    f = 0.5 * x[k] @ G[k] @ x[k] + c[k] @ x[k]
    assert abs(f - fr[k]) <= 1e-9 * max(1.0, abs(fr[k])), (d["index"][k], f, fr[k])
    s = A[k] @ x[k] - b[k]
    assert np.all(np.abs(s[:meq]) <= 1e-9 * (1 + np.abs(b[k, :meq])))
    assert np.all(s[meq:] >= -1e-9 * (1 + np.abs(b[k, meq:])))
    assert np.all(lam[k, meq:] >= 0)
    np.testing.assert_allclose(G[k] @ x[k] + c[k], A[k].T @ lam[k], atol=1e-14 * np.abs(G[k]).max())
