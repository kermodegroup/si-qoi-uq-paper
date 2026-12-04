"""Linear algebra of the reweighted fit: QR of the fixed rows, re-solves with the variable rows, and exact
leave-cluster-out refits.

Normal equations of a weighted ridge fit: A theta = b, A = R^T R from the QR of [sqrt(Lambda); W X]. The benchmark's
ARD prior spans ~1e-8 to 1e16, so cond(R) reaches ~1e10 and anything that forms or subtracts Gram matrices (A - X_c^T X_c)
loses most of its digits (it did: o3d12 Cholesky failure, 2026-11-24, and 3-70 % errors on the local d6 model,
2026-12-02). Two routes that never subtract a Gram matrix:
  qr        large clusters: R_(-c) of the fixed rows of every other cluster, from prefix/suffix QRs of the clusters'
            own R factors (complement_r), then the variable rows re-solved on top: an explicit refit, done cheaply.
  woodbury  small clusters (k update rows <= p): with Z = R^-T U^T (triangular solve), S = diag(s), s = +-1,
            theta' = R^-1 (y - Z M^-1 Z^T y),  M = S + Z^T Z,  y = R theta + Z S t
            for A' = A + U^T S U, b' = b + U^T S t (rows removed: s = -1, added: s = +1).
Both are checked against explicit refits in tests/test_defect_irls.py.
"""
import numpy as np
import scipy.linalg as sla


def qr_r(blocks, p, chunk=40000, R=None):
    """Upper-triangular R (p+1, p+1) of the stacked weighted system [X*w | y*w] over blocks of (X, y, w) or
    (X, y, w, idx) (only rows idx of X, y, w; no copy of the whole block), by a QR updated chunk by chunk (memory: one
    chunk). R: an R to extend (e.g. a cached one); blocks may also hold bare (p+1, p+1) R factors to merge."""
    for b in blocks:
        if isinstance(b, np.ndarray):
            R = b.copy() if R is None else merge_r(R, b)
            continue
        X, y, w = b[:3]
        idx = b[3] if len(b) > 3 else None
        n = len(y) if idx is None else len(idx)
        for i in range(0, n, chunk):
            s = slice(i, i + chunk) if idx is None else idx[i:i + chunk]
            blk = np.empty((min(chunk, n - i) + (0 if R is None else p + 1), p + 1), order="F")
            n0 = 0
            if R is not None:
                blk[:p + 1] = R
                n0 = p + 1
            blk[n0:, :p] = X[s] * w[s, None]
            blk[n0:, p] = y[s] * w[s]
            (_, _), Rr = sla.qr(blk, mode="raw", overwrite_a=True, check_finite=False)
            R = np.triu(Rr[:p + 1])
            if R.shape[0] < p + 1:                      # fewer rows than columns so far: pad
                R = np.vstack([R, np.zeros((p + 1 - R.shape[0], p + 1))])
    return R


def merge_r(*Rs):
    """R of the stacked rows of several R factors (each (p+1, p+1))."""
    (_, _), Rr = sla.qr(np.asfortranarray(np.vstack(Rs)), mode="raw", overwrite_a=True, check_finite=False)
    return np.triu(Rr[:Rs[0].shape[0]])


def complement_r(base, leaves):
    """[R of base + every leaf except leaf i, for each i]: prefix/suffix merges, 3n QRs of (2p x p)."""
    n = len(leaves)
    pre = [base]
    for L in leaves[:-1]:
        pre.append(merge_r(pre[-1], L))
    out = [None] * n
    suf = None
    for i in range(n - 1, -1, -1):
        out[i] = pre[i] if suf is None else merge_r(pre[i], suf)
        suf = leaves[i] if suf is None else merge_r(leaves[i], suf)
        pre[i] = None
    return out, (suf if base is None else merge_r(base, suf))


def solve_r(R0, U=None, t=None, p=None):
    """(theta, R) of the system R0 (p+1, p+1) plus extra weighted rows [U | t] (triangular solve, no explicit inverse)."""
    p = R0.shape[0] - 1 if p is None else p
    if U is not None and len(t):
        X = np.vstack([R0, np.hstack([U, np.asarray(t)[:, None]])])
        (_, _), Rr = sla.qr(np.asfortranarray(X), mode="raw", overwrite_a=True, check_finite=False)
    else:
        Rr = R0
    R = np.triu(Rr[:p, :p])
    return sla.solve_triangular(R, Rr[:p, p], check_finite=False), R


def woodbury(theta, R, U, t, s):
    """theta' of A' = A + U^T S U, b' = A theta + U^T S t (module docstring), k = len(t) update rows."""
    Z = sla.solve_triangular(R, U.T, trans="T", check_finite=False)
    y = R @ theta + Z @ (s * t)
    M = np.diag(np.asarray(s, float)) + Z.T @ Z
    return sla.solve_triangular(R, y - Z @ sla.solve(M, Z.T @ y, assume_a="sym", check_finite=False), check_finite=False)


def intercept_weights(x):
    """c with c @ r = the OLS intercept of r regressed on [1, x] (x: thermal regressor, e.g. F_rms^2)."""
    A = np.stack([np.ones_like(x), x], 1)
    return np.linalg.solve(A.T @ A, A.T)[0]


def intercept_se(x, r, cl):
    """Cluster-robust (CR1) standard error of the OLS intercept of r on [1, x], clusters cl (MD runs): frames of one
    run are correlated, so the naive SE is too small."""
    A = np.stack([np.ones_like(x), x], 1)
    Bi = np.linalg.inv(A.T @ A)
    e = r - A @ (Bi @ (A.T @ r))
    u = np.unique(cl)
    if len(u) < 2:
        return float("nan")
    meat = sum(np.outer(A[cl == c].T @ e[cl == c], A[cl == c].T @ e[cl == c]) for c in u)
    V = Bi @ meat @ Bi * len(u) / (len(u) - 1) * (len(r) - 1) / max(len(r) - 2, 1)
    return float(np.sqrt(V[0, 0]))
