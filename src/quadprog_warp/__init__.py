"""quadprog_warp: batched dense strictly convex QPs by the Goldfarb-Idnani dual active-set method, on Warp (CPU or
CUDA), one thread per problem (spread over every SM: see ``BatchedQP``'s ``block_dim``).

- :class:`BatchedQP`: many problems of up to ``n`` variables and ``m`` constraints, each with its own sizes, solved by
  one kernel launch; its arrays live on the device, so other kernels can fill them and read the results (and a CUDA
  graph can record :meth:`BatchedQP.launch`).
- :func:`solve_qp`: one problem with the interface of the ``quadprog`` package.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ._kernel import EQ_INCONSISTENT, INFEASIBLE, MAX_ITER, NOT_POSITIVE_DEFINITE, SOLVED, solve_kernel

__all__ = ["BatchedQP", "solve_qp", "SOLVED", "INFEASIBLE", "EQ_INCONSISTENT", "NOT_POSITIVE_DEFINITE", "MAX_ITER"]
__version__ = "0.1.0"

STATUS_NAMES = {SOLVED: "solved", INFEASIBLE: "infeasible", EQ_INCONSISTENT: "inconsistent equality constraints",
                NOT_POSITIVE_DEFINITE: "G is not positive definite", MAX_ITER: "maximum iterations reached"}


def default_block_dim(nbatch: int, device) -> int:
  """The largest power of two up to 256 giving at least two blocks per SM (one thread per problem is latency bound:
  a block's problems share one SM's float64 units and L1, so a small batch should be spread over every SM)."""
  sms = getattr(device, "sm_count", 0) if device.is_cuda else 0
  if not sms:
    return 256
  bd = 256
  while bd > 1 and -(-nbatch // bd) < 2 * sms:
    bd //= 2
  return bd


class BatchedQP:
  """``nbatch`` problems  min 1/2 x'Gx + c'x  s.t.  A[:meq] x = b[:meq],  A[meq:m] x >= b[meq:m]  with up to ``n``
  variables and ``m`` constraints each.

  Inputs (device arrays, float64): ``G`` (nbatch, n, n), ``c`` (nbatch, n), ``A`` (nbatch, m, n), ``b`` (nbatch, m);
  sizes (int32, per problem): ``nv`` (variables), ``nc`` (constraints), ``ne`` (equalities, the first rows of A).
  Outputs: ``x``, ``xu`` (the unconstrained minimum), ``lam`` (the multipliers, zero for inactive constraints), ``obj``,
  ``status`` (``SOLVED`` ...), ``iters`` (nbatch, 2: iterations counted as quadprog does, constraints dropped),
  ``active`` (nbatch, n: the active constraints' indices in the order they became active, -1 after ``nact``).

  ``block_dim``: CUDA threads per block (problems per block). By default, the largest power of two up to 256 that
  still gives every SM about two blocks: a small batch spread over all SMs instead of a few (256 problems in one
  256-thread block run on one SM; one problem per block is 4x faster on an RTX 5080), a large one in full warps.
  """

  def __init__(self, nbatch: int, n: int, m: int, device: Any = None, tol: float = 1e-12, max_iter: int | None = None,
               block_dim: int | None = None):
    self.device = wp.get_device(device)
    self.nbatch, self.n, self.m = nbatch, n, m
    self.block_dim = block_dim if block_dim is not None else default_block_dim(nbatch, self.device)
    self.tol = tol
    self.max_iter = max_iter if max_iter is not None else max(50, 10 * (n + m))
    z = lambda *s, dt=wp.float64: wp.zeros(s, dtype=dt, device=self.device)  # noqa: E731
    self.G, self.c, self.A, self.b = z(nbatch, n, n), z(nbatch, n), z(nbatch, max(m, 1), n), z(nbatch, max(m, 1))
    self.nv = wp.full(nbatch, n, dtype=wp.int32, device=self.device)
    self.nc = wp.full(nbatch, m, dtype=wp.int32, device=self.device)
    self.ne = z(nbatch, dt=wp.int32)
    self._J, self._R = z(nbatch, n, n), z(nbatch, n, n)
    self._d, self._z, self._r, self._u = z(nbatch, n), z(nbatch, n), z(nbatch, n), z(nbatch, n)
    self._t = z(nbatch, n)
    self._act, self._isact = z(nbatch, n, dt=wp.int32), z(nbatch, max(m, 1), dt=wp.int32)
    self.x, self.xu, self.lam = z(nbatch, n), z(nbatch, n), z(nbatch, max(m, 1))
    self.obj = z(nbatch)
    self.status = z(nbatch, dt=wp.int32)
    self.iters = z(nbatch, 2, dt=wp.int32)
    self.nact = z(nbatch, dt=wp.int32)
    self.active = self._act
    self._cmd = None

  def set(self, G, c, A=None, b=None, meq=0, nv=None, nc=None) -> None:
    """Copy host data in. Arrays may be smaller than the capacity in their last dimensions (the rest is not read);
    ``meq``, ``nv``, ``nc`` are scalars or per-problem arrays (default: the given arrays' sizes)."""
    B = self.nbatch
    G, c = np.asarray(G, np.float64), np.asarray(c, np.float64)
    gn = G.shape[-1]
    mm = 0 if A is None or np.size(A) == 0 else np.shape(A)[-2]
    fields = [(self.G, G, (slice(None), slice(0, gn), slice(0, gn))), (self.c, c, (slice(None), slice(0, gn)))]
    if mm:
      fields += [(self.A, np.asarray(A, np.float64), (slice(None), slice(0, mm), slice(0, np.shape(A)[-1]))),
                 (self.b, np.asarray(b, np.float64), (slice(None), slice(0, mm)))]
    for arr, val, sl in fields:
      if self.device.is_cpu:
        arr.numpy()[sl] = val  # a view of the array's memory: no staging copy
      else:
        full = np.zeros(arr.shape)
        full[sl] = val
        arr.assign(full)
    sizes = ((self.nv, gn if nv is None else nv), (self.nc, mm if nc is None else nc), (self.ne, meq))
    for arr, val in sizes:
      v = np.broadcast_to(np.asarray(val, np.int32), (B,))
      if self.device.is_cpu:
        arr.numpy()[:] = v
      else:
        arr.assign(v.copy())

  def launch(self) -> None:
    """Solve every problem with the arrays' current contents (asynchronous on a CUDA device)."""
    if self._cmd is None:
      self._cmd = wp.launch(
        solve_kernel, dim=self.nbatch,
        inputs=[self.G, self.c, self.A, self.b, self.nv, self.nc, self.ne, wp.float64(self.tol), self.max_iter,
                self._J, self._R, self._d, self._z, self._r, self._t, self._u, self._act, self._isact],
        outputs=[self.x, self.xu, self.lam, self.obj, self.status, self.iters, self.nact],
        device=self.device, block_dim=self.block_dim, record_cmd=True)
    self._cmd.launch()

  def solve(self, G, c, A=None, b=None, meq=0, nv=None, nc=None):
    """``set`` + ``launch``; returns ``(x, status)`` as numpy arrays."""
    self.set(G, c, A, b, meq, nv, nc)
    self.launch()
    return self.x.numpy(), self.status.numpy()


_SINGLE: dict = {}


def solve_qp(G, a, C=None, b=None, meq: int = 0, factorized: bool = False, device: Any = "cpu"):
  """The ``quadprog`` package's interface:  minimize 1/2 x'Gx - a'x  subject to  C'x >= b, the first ``meq``
  constraints equalities. Returns ``(x, f, xu, iterations, lagrangian, iact)`` as quadprog does (``iact`` 1-based) and
  raises ``ValueError`` with quadprog's messages when the problem has no solution."""
  if factorized:
    raise NotImplementedError("factorized=True is not supported")
  G = np.asarray(G, np.float64)
  n = G.shape[0]
  if C is None or np.size(C) == 0:
    A, bb, m = np.zeros((0, n)), np.zeros(0), 0
  else:
    A, bb = np.asarray(C, np.float64).T, np.asarray(b, np.float64)
    m = A.shape[0]
  key = (n, m, str(device))
  qp = _SINGLE.get(key)
  if qp is None:
    qp = _SINGLE[key] = BatchedQP(1, n, m, device)
  qp.set(G[None], -np.asarray(a, np.float64)[None], A[None] if m else None, bb[None] if m else None, meq)
  qp.launch()
  st = int(qp.status.numpy()[0])
  if st == NOT_POSITIVE_DEFINITE:
    raise ValueError("matrix G is not positive definite")
  if st in (INFEASIBLE, EQ_INCONSISTENT):
    raise ValueError("constraints are inconsistent, no solution")
  if st == MAX_ITER:
    raise ValueError("maximum iterations reached")
  lam = qp.lam.numpy()[0, :m].copy()
  iact = qp.active.numpy()[0, :int(qp.nact.numpy()[0])] + 1
  return (qp.x.numpy()[0, :n].copy(), float(qp.obj.numpy()[0]), qp.xu.numpy()[0, :n].copy(),
          qp.iters.numpy()[0].copy(), lam, iact)
