"""The Goldfarb-Idnani dual active-set method as one Warp thread per problem.

Problem of world ``w`` (its own sizes ``n = nv[w]``, ``m = nc[w]``, ``meq = ne[w]``; the arrays are padded to the
batch's largest sizes and the padding is never read)::

    minimize    1/2 x' G x + c' x
    subject to  A[i] x  = b[i]   for i < meq
                A[i] x >= b[i]   for meq <= i < m

G must be symmetric positive definite. The method (D. Goldfarb and A. Idnani, "A numerically stable dual method for
solving strictly convex quadratic programs", Mathematical Programming 27, 1983) starts from the unconstrained minimum
and adds violated constraints one at a time, dropping active ones whose multiplier would become negative. It keeps
``J = L^-T Q`` and the upper triangular ``R`` of the QR factorization of ``L^-1 N`` (``G = L L'``, ``N`` the active
constraint normals), updated by Givens rotations when a constraint is added or dropped. The structure follows
QuadProg++ (L. Di Gaspero, MIT license). J is stored transposed (``Jt[j, i] = J[i, j]``): every hot loop (J' a,
the rotations of J's columns, J d) then runs over contiguous memory.
"""

from __future__ import annotations

import warp as wp

F64 = wp.float64
SOLVED = 0
INFEASIBLE = 1  # the inequality constraints are inconsistent
EQ_INCONSISTENT = 2  # an equality constraint is linearly dependent on the others and contradicts them
NOT_POSITIVE_DEFINITE = 3  # G
MAX_ITER = 4

_EPS = 2.220446049250313e-16
_INF = 1.0e300

A3 = wp.array3d(dtype=F64)
A2 = wp.array2d(dtype=F64)
I2 = wp.array2d(dtype=wp.int32)
A1 = wp.array1d(dtype=F64)
I1 = wp.array1d(dtype=wp.int32)


@wp.func
def _hypot(a: F64, b: F64) -> F64:
  aa = wp.abs(a)
  bb = wp.abs(b)
  if aa > bb:
    t = bb / aa
    return aa * wp.sqrt(F64(1.0) + t * t)
  if bb > F64(0.0):
    t = aa / bb
    return bb * wp.sqrt(F64(1.0) + t * t)
  return F64(0.0)


# Dot products with four accumulators: a single running sum is a chain of dependent additions (one every ~4 cycles)
# that the compiler may not reorder; four independent chains keep the floating-point units busy.
@wp.func
def _dot_row(A: A3, w: int, p: int, x: A2, n: int) -> F64:
  """A[w, p, :n] . x[w, :n]"""
  s0 = F64(0.0)
  s1 = F64(0.0)
  s2 = F64(0.0)
  s3 = F64(0.0)
  i = int(0)
  while i + 3 < n:
    s0 += A[w, p, i] * x[w, i]
    s1 += A[w, p, i + 1] * x[w, i + 1]
    s2 += A[w, p, i + 2] * x[w, i + 2]
    s3 += A[w, p, i + 3] * x[w, i + 3]
    i += 4
  while i < n:
    s0 += A[w, p, i] * x[w, i]
    i += 1
  return (s0 + s1) + (s2 + s3)


@wp.func
def _dot_rows(M: A3, w: int, j: int, N: A3, p: int, n: int) -> F64:
  """M[w, j, :n] . N[w, p, :n]"""
  s0 = F64(0.0)
  s1 = F64(0.0)
  s2 = F64(0.0)
  s3 = F64(0.0)
  i = int(0)
  while i + 3 < n:
    s0 += M[w, j, i] * N[w, p, i]
    s1 += M[w, j, i + 1] * N[w, p, i + 1]
    s2 += M[w, j, i + 2] * N[w, p, i + 2]
    s3 += M[w, j, i + 3] * N[w, p, i + 3]
    i += 4
  while i < n:
    s0 += M[w, j, i] * N[w, p, i]
    i += 1
  return (s0 + s1) + (s2 + s3)


@wp.func
def _compute_dzr(A: A3, J: A3, R: A3, d: A2, z: A2, r: A2, w: int, p: int, n: int, q: int):
  """d = J' a_p; z = J2 d2 (the primal step direction); r = R^-1 d1 (minus the dual step direction)."""
  for j in range(n):
    d[w, j] = _dot_rows(J, w, j, A, p, n)
  for i in range(n):
    z[w, i] = F64(0.0)
  for j in range(q, n):
    dj = d[w, j]
    for i in range(n):
      z[w, i] = z[w, i] + J[w, j, i] * dj
  for ii in range(q):
    i = q - 1 - ii
    s = d[w, i]
    for j in range(i + 1, q):
      s -= R[w, i, j] * r[w, j]
    r[w, i] = s / R[w, i, i]


@wp.func
def _dependent(d2: F64, dn: F64, r_norm: F64) -> bool:
  """Whether a constraint is linearly dependent on the active ones: the part of L^-1 a outside their span (norm d2)
  is rounding noise next to L^-1 a itself (norm dn) or to R. Both comparisons are relative, so scaling G (a slack
  weighted 1e7 shrinks the step direction by 1e-7) does not change the verdict. (QuadProg++ compares with eps * |R|
  only, which a repeated constraint can pass; quadprog tests |z|^2 against an absolute eps, which reads a constraint
  on a heavily weighted variable as dependent.)"""
  return d2 <= F64(_EPS) * r_norm or d2 <= F64(100.0 * _EPS) * dn


@wp.func
def _step_dependent(d: A2, w: int, n: int, q: int, r_norm: F64) -> bool:
  """_dependent for d = J' a before _add_constraint rotates it: the norm of d[q:] is the norm |d[q]| will have."""
  d2 = F64(0.0)
  d1 = F64(0.0)
  for j in range(q):
    d1 += d[w, j] * d[w, j]
  for j in range(q, n):
    d2 += d[w, j] * d[w, j]
  return _dependent(wp.sqrt(d2), wp.sqrt(d1 + d2), r_norm)


@wp.func
def _add_constraint(J: A3, R: A3, d: A2, w: int, n: int, q: int, r_norm: F64) -> F64:
  """Rotate d[q+1:] into d[q] (the same rotations on J's columns) and append d[:q+1] to R as column q. Returns the
  new norm estimate of R, or a negative number when the constraint is linearly dependent on the active ones."""
  for jj in range(n - 1 - q):
    j = n - 1 - jj  # n-1 down to q+1
    cc = d[w, j - 1]
    ss = d[w, j]
    h = _hypot(cc, ss)
    if h == F64(0.0):
      continue
    d[w, j] = F64(0.0)
    ss = ss / h
    cc = cc / h
    if cc < F64(0.0):
      cc = -cc
      ss = -ss
      d[w, j - 1] = -h
    else:
      d[w, j - 1] = h
    xny = ss / (F64(1.0) + cc)
    for k in range(n):
      t1 = J[w, j - 1, k]
      t2 = J[w, j, k]
      J[w, j - 1, k] = t1 * cc + t2 * ss
      J[w, j, k] = xny * (t1 + J[w, j - 1, k]) - t2
  dnorm = F64(0.0)
  for i in range(q + 1):
    R[w, i, q] = d[w, i]
    dnorm += d[w, i] * d[w, i]
  dq = wp.abs(d[w, q])
  if _dependent(dq, wp.sqrt(dnorm), r_norm):
    return F64(-1.0)
  return wp.max(r_norm, dq)


@wp.func
def _delete_constraint(J: A3, R: A3, u: A2, act: I2, w: int, n: int, q: int, l: int):
  """Remove active constraint l (0 <= l < q): shift R's columns, then restore R to upper triangular form with Givens
  rotations (the same on J's columns)."""
  for i in range(l, q - 1):
    act[w, i] = act[w, i + 1]
    u[w, i] = u[w, i + 1]
    for k in range(n):
      R[w, k, i] = R[w, k, i + 1]
  act[w, q - 1] = -1
  u[w, q - 1] = F64(0.0)
  for k in range(n):
    R[w, k, q - 1] = F64(0.0)
  qn = q - 1
  for j in range(l, qn):
    cc = R[w, j, j]
    ss = R[w, j + 1, j]
    h = _hypot(cc, ss)
    if h == F64(0.0):
      continue
    cc = cc / h
    ss = ss / h
    R[w, j + 1, j] = F64(0.0)
    if cc < F64(0.0):
      R[w, j, j] = -h
      cc = -cc
      ss = -ss
    else:
      R[w, j, j] = h
    xny = ss / (F64(1.0) + cc)
    for k in range(j + 1, qn):
      t1 = R[w, j, k]
      t2 = R[w, j + 1, k]
      R[w, j, k] = t1 * cc + t2 * ss
      R[w, j + 1, k] = xny * (t1 + R[w, j, k]) - t2
    for k in range(n):
      t1 = J[w, j, k]
      t2 = J[w, j + 1, k]
      J[w, j, k] = t1 * cc + t2 * ss
      J[w, j + 1, k] = xny * (J[w, j, k] + t1) - t2


@wp.func
def _refine(G: A3, c: A2, A: A3, b: A2, J: A3, R: A3, d: A2, z: A2, r: A2, t: A2, x: A2, u: A2, act: I2, w: int,
            n: int, q: int):
  """One step of iterative refinement of the KKT system of the active set,  G x + c = N u,  N' x = b_N, with the
  current factors (J' G J = I, J' N = [R; 0]): with the residuals rd = G x + c - N u and rp = b_N - N' x,
  dx = J1 R^-T rp - J2 J2' rd and du = R^-1 (R^-T rp + J1' rd). Removes the drift of the incremental updates."""
  for i in range(n):
    z[w, i] = c[w, i] + _dot_row(G, w, i, x, n)  # rd = G x + c - N u
  for k in range(q):
    uk = u[w, k]
    ak = act[w, k]
    for i in range(n):
      z[w, i] = z[w, i] - A[w, ak, i] * uk
  for k in range(q):
    r[w, k] = b[w, act[w, k]] - _dot_row(A, w, act[w, k], x, n)  # rp
  for k in range(q):  # y1 = R^-T rp (forward substitution with R')
    s = r[w, k]
    for j in range(k):
      s -= R[w, j, k] * d[w, j]
    d[w, k] = s / R[w, k, k]
  for j in range(q, n):  # y2 = -J2' rd
    d[w, j] = -_dot_row(J, w, j, z, n)
  for i in range(n):  # dx = J y
    t[w, i] = F64(0.0)
  for j in range(n):
    dj = d[w, j]
    for i in range(n):
      t[w, i] = t[w, i] + J[w, j, i] * dj
  for k in range(q):  # R du = y1 + J1' rd
    r[w, k] = d[w, k] + _dot_row(J, w, k, z, n)
  for kk in range(q):
    k = q - 1 - kk
    s = r[w, k]
    for j in range(k + 1, q):
      s -= R[w, k, j] * r[w, j]
    r[w, k] = s / R[w, k, k]
  for i in range(n):
    x[w, i] = x[w, i] + t[w, i]
  for k in range(q):
    u[w, k] = u[w, k] + r[w, k]


@wp.func
def _most_violated(A: A3, b: A2, x: A2, isact: I2, w: int, n: int, me: int, m: int, tol: F64):
  p = int(-1)
  smin = F64(0.0)
  for i in range(me, m):
    if isact[w, i] == 0:
      s = _dot_row(A, w, i, x, n) - b[w, i]
      if s < -tol * (F64(1.0) + wp.abs(b[w, i])) and s < smin:
        smin = s
        p = i
  return p, smin


@wp.kernel
def solve_kernel(
  G: A3, c: A2, A: A3, b: A2, nv: I1, nc: I1, ne: I1, tol: F64, max_iter: int,
  # workspace
  J: A3, R: A3, d: A2, z: A2, r: A2, tv: A2, u: A2, act: I2, isact: I2,
  # outputs
  x: A2, xu: A2, lam: A2, obj: A1, status: I1, iters: I2, nact: I1,
):
  w = wp.tid()
  n = nv[w]
  m = nc[w]
  me = ne[w]
  for i in range(m):
    isact[w, i] = 0
    lam[w, i] = F64(0.0)
  for i in range(n):
    act[w, i] = -1
    u[w, i] = F64(0.0)
    for j in range(n):
      R[w, i, j] = F64(0.0)
      J[w, i, j] = F64(0.0)

  # G = U' U, right-looking (row axpys, which vectorize), U in R's upper triangle for now
  for i in range(n):
    for j in range(i, n):
      R[w, i, j] = G[w, i, j]
  for j in range(n):
    piv = R[w, j, j]
    if piv <= F64(0.0):
      status[w] = NOT_POSITIVE_DEFINITE
      return
    ujj = wp.sqrt(piv)
    inv = F64(1.0) / ujj
    for i in range(j, n):
      R[w, j, i] = R[w, j, i] * inv
    for k in range(j + 1, n):
      fk = R[w, j, k]
      for i in range(k, n):
        R[w, k, i] = R[w, k, i] - fk * R[w, j, i]
  # J = L^-T = U^-1, stored transposed: Jt = L^-1 = U^-T, row i = (e_i - sum_{j<i} U[j, i] Jt[j]) / U[i, i]
  for i in range(n):
    for k in range(i + 1):
      J[w, i, k] = F64(0.0)
    J[w, i, i] = F64(1.0)
    for j in range(i):
      fj = R[w, j, i]
      for k in range(j + 1):
        J[w, i, k] = J[w, i, k] - fj * J[w, j, k]
    inv = F64(1.0) / R[w, i, i]
    for k in range(i + 1):
      J[w, i, k] = J[w, i, k] * inv
  for i in range(n):
    for j in range(n):
      R[w, i, j] = F64(0.0)

  # unconstrained minimum x = -G^-1 c = -J J' c
  for j in range(n):
    d[w, j] = _dot_row(J, w, j, c, n)
  for i in range(n):
    x[w, i] = F64(0.0)
  for j in range(n):
    dj = d[w, j]
    for i in range(j + 1):
      x[w, i] = x[w, i] - J[w, j, i] * dj
  f = F64(0.0)
  for i in range(n):
    xu[w, i] = x[w, i]
    f += F64(0.5) * c[w, i] * x[w, i]

  q = int(0)
  neq_added = int(0)
  r_norm = F64(1.0)
  it = int(0)
  drops = int(0)

  # equality constraints: full steps
  for p in range(me):
    _compute_dzr(A, J, R, d, z, r, w, p, n, q)
    zn = F64(0.0)
    for i in range(n):
      zn += z[w, i] * A[w, p, i]
    viol = b[w, p] - _dot_row(A, w, p, x, n)
    t2 = F64(0.0)
    if not _step_dependent(d, w, n, q, r_norm):
      t2 = viol / zn
    for i in range(n):
      x[w, i] = x[w, i] + t2 * z[w, i]
    for k in range(q):
      u[w, k] = u[w, k] - t2 * r[w, k]
    f += F64(0.5) * t2 * t2 * zn
    rn = _add_constraint(J, R, d, w, n, q, r_norm)
    if rn < F64(0.0):
      # dependent on the active equalities: redundant when it holds, otherwise inconsistent
      if wp.abs(viol) > tol * (F64(1.0) + wp.abs(b[w, p])):
        status[w] = EQ_INCONSISTENT
        return
      for i in range(q + 1):
        R[w, i, q] = F64(0.0)
      continue
    r_norm = rn
    u[w, q] = t2
    act[w, q] = p
    isact[w, p] = 1
    q += 1
    neq_added += 1

  # inequality constraints
  stat = int(SOLVED)
  for rpass in range(4):
    while True:
      # the most violated inactive inequality
      p, smin = _most_violated(A, b, x, isact, w, n, me, m, tol)
      if p < 0:
        break
      if it >= max_iter:
        stat = MAX_ITER
        break
      it += 1
      up = F64(0.0)
      sp = smin
      added = int(0)
      while added == 0:
        _compute_dzr(A, J, R, d, z, r, w, p, n, q)
        # partial step: the largest step keeping the active inequalities' multipliers non-negative
        t1 = F64(_INF)
        l = int(-1)
        for k in range(q):
          if act[w, k] >= me and r[w, k] > F64(0.0):
            ratio = u[w, k] / r[w, k]
            if ratio < t1:
              t1 = ratio
              l = k
        zn = F64(0.0)
        for i in range(n):
          zn += z[w, i] * A[w, p, i]
        # full step: the step making constraint p active (none when p depends on the active constraints: z = 0)
        t2 = F64(_INF)
        if not _step_dependent(d, w, n, q, r_norm):
          t2 = -sp / zn
        t = wp.min(t1, t2)
        if t >= F64(_INF):
          stat = INFEASIBLE
          added = 2
          continue
        if t2 >= F64(_INF):
          # no primal step: change the multipliers and drop constraint l
          for k in range(q):
            u[w, k] = u[w, k] - t * r[w, k]
          up += t
          isact[w, act[w, l]] = 0
          _delete_constraint(J, R, u, act, w, n, q, l)
          q -= 1
          drops += 1
          continue
        for i in range(n):
          x[w, i] = x[w, i] + t * z[w, i]
        f += t * zn * (F64(0.5) * t + up)
        for k in range(q):
          u[w, k] = u[w, k] - t * r[w, k]
        up += t
        if t == t2:
          # full step: add constraint p
          rn = _add_constraint(J, R, d, w, n, q, r_norm)
          if rn < F64(0.0):
            stat = INFEASIBLE
            added = 2
            continue
          r_norm = rn
          u[w, q] = up
          act[w, q] = p
          isact[w, p] = 1
          q += 1
          added = 1
        else:
          # partial step: drop constraint l, then try p again
          isact[w, act[w, l]] = 0
          _delete_constraint(J, R, u, act, w, n, q, l)
          q -= 1
          drops += 1
          sp = _dot_row(A, w, p, x, n) - b[w, p]
      if added == 2:
        break


    if stat != SOLVED:
      break
    # refine x and the multipliers on the active set, drop active inequalities whose multiplier is negative, and
    # resume the dual iterations if a constraint is still violated
    _refine(G, c, A, b, J, R, d, z, r, tv, x, u, act, w, n, q)
    _refine(G, c, A, b, J, R, d, z, r, tv, x, u, act, w, n, q)
    for kd in range(n):
      umax = F64(0.0)
      for k in range(q):
        umax = wp.max(umax, wp.abs(u[w, k]))
      l = int(-1)
      umin = -F64(1e-12) * (F64(1.0) + umax)
      for k in range(q):
        if act[w, k] >= me and u[w, k] < umin:
          umin = u[w, k]
          l = k
      if l < 0:
        break
      isact[w, act[w, l]] = 0
      _delete_constraint(J, R, u, act, w, n, q, l)
      q -= 1
      drops += 1
      _refine(G, c, A, b, J, R, d, z, r, tv, x, u, act, w, n, q)
      _refine(G, c, A, b, J, R, d, z, r, tv, x, u, act, w, n, q)
    pv, sv = _most_violated(A, b, x, isact, w, n, me, m, tol)
    if pv < 0:
      break

  for k in range(q):
    lam[w, act[w, k]] = u[w, k]
  # the objective from x (the incremental value drifts on ill-conditioned problems)
  f = F64(0.0)
  for i in range(n):
    f += x[w, i] * (F64(0.5) * _dot_row(G, w, i, x, n) + c[w, i])
  obj[w] = f
  status[w] = stat
  nact[w] = q
  iters[w, 0] = neq_added + it + 1  # as quadprog counts: each equality, each inequality pass, the final check
  iters[w, 1] = drops
