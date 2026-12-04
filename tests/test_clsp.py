"""
Regression and acceptance tests for pyclsp 5.1.0.

The references are computed with numpy, scipy and cvxpy only. Runs under
pytest or as a plain script: `python tests/test_clsp.py`. With the
environment variable CLSP_TEST_INSTALLED=1, the installed package is tested
instead of the repo copy.
"""
import io
import os
import sys
import contextlib
import copy
import datetime
import itertools
import pickle
import threading
import traceback
import warnings
from fractions import Fraction
from pathlib import Path
import numpy as np
import cvxpy as cp
from scipy.optimize import lsq_linear

ROOT      = Path(__file__).resolve().parents[1]
INSTALLED = os.environ.get("CLSP_TEST_INSTALLED") == "1"
if not INSTALLED:                                      # test the repo copy
    sys.path.insert(0, str(ROOT))
import clsp                                            # noqa: E402
import clsp.solver                                     # noqa: E402
from clsp import CLSP                                  # noqa: E402
from clsp.errors import CLSPError                      # noqa: E402

EPS      = np.finfo(float).eps
TOL      = 1e-8                                        # numerical tolerance
X_AP     = np.array([[.50, .25, .25],                  # known AP case
                     [.25, 4.75, 5.0],
                     [.25, 5.0, 4.75]])
B_AP     = np.r_[X_AP.sum(1), X_AP.sum(0)]             # [1,10,10,1,10,10]
X_AP_NN  = np.array([[0.0, .50, .50],                  # min-norm, x ≥ 0
                     [.50, 4.75, 4.75],
                     [.50, 4.75, 4.75]])
CLARABEL = dict(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12,
                tol_feas=1e-12, tol_ktratio=1e-10, max_iter=500)

# Ancillary functions (independent references)
def _ap_matrix(m, p):
    """Row sums, then column sums of an m×p matrix (row-major vec)."""
    return np.vstack([np.kron(np.eye(m), np.ones((1, p))),
                      np.kron(np.ones((1, m)), np.eye(p))])

def _min_norm(A, b):
    """Moore–Penrose minimum-norm least-squares solution."""
    return np.linalg.lstsq(A, b, rcond=None)[0]

def _tsvd(A, b, cutoff):
    """Truncated-SVD solution, s ≤ cutoff·s_max discarded."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k        = s > cutoff * s[0]
    return Vt[k].T @ ((U[:, k].T @ b) / s[k])

def _svd_matrix(rng, n_row, n_col, s):
    """Random matrix with prescribed singular values s."""
    U = np.linalg.qr(rng.standard_normal((n_row, n_row)))[0]
    V = np.linalg.qr(rng.standard_normal((n_col, n_col)))[0]
    return U[:, :len(s)] @ np.diag(s) @ V[:, :len(s)].T

def _bounded_ls(A, b, lb, ub):
    """Bounded least squares (BVLS): z and the residual norm ‖b - Az‖."""
    eq     = lb == ub                                  # BVLS needs lb < ub
    z      = np.where(eq, lb, 0.0)
    res    = lsq_linear(A[:, ~eq], b - A[:, eq] @ lb[eq],
                        bounds=(lb[~eq], ub[~eq]), method="bvls",
                        tol=1e-14, max_iter=10_000)
    z[~eq] = res.x
    return z, np.linalg.norm(b - A @ z)

def _cvx_closest(z0, A, w, lb, ub, l2=False):
    """argmin ‖z - z0‖² (‖z - z0‖₂ if l2) s.t. Az = w,
    lb ≤ z ≤ ub (CLARABEL, tight)."""
    z   = cp.Variable(A.shape[1])
    con = [A @ z == w]
    con += [z[i] >= lb[i] for i in np.flatnonzero(np.isfinite(lb))]
    con += [z[i] <= ub[i] for i in np.flatnonzero(np.isfinite(ub))]
    f   = cp.norm(z - z0, 2) if l2 else cp.sum_squares(z - z0)
    with warnings.catch_warnings():                    # status not needed
        warnings.simplefilter("ignore", UserWarning)
        cp.Problem(cp.Minimize(f), con).solve(**CLARABEL)
    return z.value

def _ap(**kw):
    """Known AP case, m = p = 3."""
    kw = dict(problem="ap", m=3, p=3, b=B_AP, final=False) | kw
    return CLSP().solve(**kw)

def _close(a, b, tol=TOL):
    return np.allclose(np.ravel(a), np.ravel(b), rtol=0.0, atol=tol)

# 0. Package under test
def test_imports_package_under_test():
    path = Path(clsp.__file__).resolve().parent
    assert (path != ROOT / "clsp") if INSTALLED else (path == ROOT / "clsp")
    assert clsp.__version__ == "5.1.0"

# 1. Canonical form
def test_canonical_form_general():
    rng   = np.random.default_rng(1)
    C, M  = rng.standard_normal((2, 4)), rng.standard_normal((3, 4))
    S     = np.array([[1.0], [-1.0]])
    b     = rng.standard_normal(5)
    c     = CLSP().solve(C=C, S=S, M=M, b=b, final=False)
    # Q empty for r = 1
    A_ref = np.block([[C, S], [M, np.zeros((3, 1))]])
    assert c.A.shape == (5, 5) and _close(c.A, A_ref, 0.0)
    assert tuple(c.C_idx) == (2, 4) and tuple(c.S_idx) == (4, 5)
    assert _close(c.b, b, 0.0)
    assert _close(c.x, c.z[:4], 0.0) and _close(c.y, c.z[4:], 0.0)

def test_canonical_form_ap():
    m, p = 2, 3
    X    = np.arange(1.0, 7.0).reshape(m, p)
    b    = np.concatenate([X.sum(1), X.sum(0)])
    c    = CLSP().solve(problem="ap", m=m, p=p, b=b, final=False)
    assert c.A.shape == (m + p, m * p)
    assert _close(c.A, _ap_matrix(m, p), 0.0)
    assert _close(c.A @ X.reshape(-1), b, 1e-12)       # row-major vec
    assert c.x.shape == (m, p)
    assert _close(c.x, c.z[:m * p].reshape(m, p), 0.0)

# 2. Step 1 without bounds: zhat = (A·Z)⁺ b
def test_step1_full_row_rank():
    rng = np.random.default_rng(2)
    C   = rng.standard_normal((2, 6))
    M   = rng.standard_normal((2, 6))
    b   = rng.standard_normal(4)
    c   = CLSP().solve(C=C, M=M, b=b, final=False)
    assert _close(c.zhat, _min_norm(np.vstack([C, M]), b))
    assert _close(c.A @ c.zhat, b)                     # consistent

def test_step1_rank_deficient_consistent():
    c = _ap()                                          # rank 5 of 6 rows
    A = _ap_matrix(3, 3)
    assert np.linalg.matrix_rank(A) == 5
    assert _close(c.zhat, _min_norm(A, B_AP))
    assert _close(c.A @ c.zhat, B_AP)
    assert abs(c.x[0, 0] + 5 / 3) < TOL

def test_step1_diagonal_Z_matches_old_formula():
    rng = np.random.default_rng(3)
    A   = rng.standard_normal((3, 6))
    b   = rng.standard_normal(3)
    Z   = np.diag([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    old = np.linalg.pinv(Z @ A.T @ A @ Z) @ Z @ A.T @ b
    c   = CLSP().solve(C=A, b=b, Z=Z, final=False)
    assert _close(c.zhat, old)                         # 4.0.1 formula
    assert _close(c.zhat[[2, 5]], 0.0)                 # outside range(Z)

def test_step1_projector_Z():
    rng = np.random.default_rng(4)
    A   = rng.standard_normal((3, 6))
    b   = rng.standard_normal(3)
    U   = np.linalg.qr(rng.standard_normal((6, 4)))[0]
    Z   = U @ U.T                                      # non-diagonal projector
    c   = CLSP().solve(C=A, b=b, Z=Z, final=False)
    assert _close(c.zhat, _min_norm(A @ Z, b))
    assert _close(Z @ c.zhat, c.zhat)                  # zhat ∈ range(Z)

# 3. rcond
def test_rcond_default_cutoff():
    rng    = np.random.default_rng(5)
    A      = _svd_matrix(rng, 4, 6, [1.0, 1e-3, 1e-9])
    b      = rng.standard_normal(4)
    cutoff = np.sqrt(6 * EPS)
    assert 1e-9 < cutoff < 1e-3
    c = CLSP().solve(C=A, b=b, final=False)
    assert _close(c.zhat, _tsvd(A, b, cutoff))
    assert np.linalg.norm(c.zhat) < 1e4                # 1/1e-9 not inverted

def test_rcond_float_truncates():
    rng = np.random.default_rng(6)
    A   = _svd_matrix(rng, 4, 6, [1.0, 0.6, 0.3, 0.1])
    b   = rng.standard_normal(4)
    c   = CLSP().solve(C=A, b=b, rcond=0.5, final=False)
    ref = _tsvd(A, b, 0.5)                             # keeps 1.0 and 0.6
    assert _close(c.zhat, ref)
    assert not _close(ref, _min_norm(A, b), 1e-3)      # truncation matters

# 4. Residual-sign iteration (r > 1)
def _consistent_general(seed, k=2, l=3, n=7):
    rng = np.random.default_rng(seed)
    C   = rng.standard_normal((k, n))
    M   = rng.standard_normal((l, n))
    x0  = rng.standard_normal(n)
    return C, M, np.concatenate([C @ x0, M @ x0])

def _sign_free_reference(C, M, b):
    """x = argmin ‖x‖² + ‖b_M - Mx‖² s.t. Cx = b_C (KKT system)."""
    k, n = C.shape
    K    = np.block([[np.eye(n) + M.T @ M, C.T], [C, np.zeros((k, k))]])
    rhs  = np.concatenate([M.T @ b[k:], b[:k]])
    return np.linalg.solve(K, rhs)[:n]

def test_r_consistent_equals_r1():
    C, M, b = _consistent_general(7)
    x1      = CLSP().solve(C=C, M=M, b=b, r=1, final=False).x
    for r in (2, 3, 5):
        c = CLSP().solve(C=C, M=M, b=b, r=r, final=False)
        assert _close(c.x, x1), f"r = {r}"
        assert _close(c.A[:, :7] @ c.x.ravel(), b)
    xb = CLSP().solve(problem="ap", m=3, p=3, M=np.eye(9)[[0]],
                      b=np.append(B_AP, 0.5), r=4, final=False).x
    assert _close(xb, CLSP().solve(problem="ap", m=3, p=3, M=np.eye(9)[[0]],
                                   b=np.append(B_AP, 0.5), final=False).x)

def test_r_signs_do_not_change_x():
    rng  = np.random.default_rng(8)
    C, M = rng.standard_normal((2, 5)), rng.standard_normal((4, 5))
    b    = rng.standard_normal(6)                      # inconsistent M rows
    ref  = _sign_free_reference(C, M, b)
    for s in ([1, 1, 1, 1], [-1, -1, -1, -1], [1, -1, 1, -1], [-1, 1, 1, 1]):
        c = CLSP()
        c.canonize("", C, None, M, np.diag(np.array(s, float)), b)
        c.solve(final=False)
        assert _close(c.x, ref), f"signs {s}"

def test_r_inconsistent_iterates_to_sign_free_x():
    rng  = np.random.default_rng(9)
    C, M = rng.standard_normal((2, 5)), rng.standard_normal((4, 5))
    b    = rng.standard_normal(6)
    c    = CLSP().solve(C=C, M=M, b=b, r=3, final=False)
    assert _close(c.x, _sign_free_reference(C, M, b))

# 5. Bounds
def test_bounds_invalid_raise():
    bad = [(1.0, 0.0), [(0, 1)] * 2, (np.nan, 1.0), (0.0, np.nan), "ab",
           "abc", [(0, 1, 2)], ("a", 1)]
    for bounds in bad:
        try:
            _ap(bounds=bounds)
        except CLSPError:
            continue
        raise AssertionError(f"no CLSPError for bounds={bounds!r}")

def test_bounds_non_diagonal_Z_raise():
    rng = np.random.default_rng(10)
    U   = np.linalg.qr(rng.standard_normal((9, 6)))[0]
    try:
        _ap(Z=U @ U.T, bounds=(0, None))
    except CLSPError:
        return
    raise AssertionError("no CLSPError for bounds with non-diagonal Z")

def test_bounds_ap_unbounded_reference():
    c = _ap()
    assert abs(c.x[0, 0] + 5 / 3) < TOL
    assert not c.fixed.any() and not c.fixed_at.any()

def test_bounds_ap_nonnegative():
    c   = _ap(bounds=(0, None))
    A   = _ap_matrix(3, 3)
    ref = _cvx_closest(np.zeros(9), A, B_AP, np.zeros(9), np.full(9, np.inf))
    assert _close(c.x, X_AP_NN)
    assert _close(ref, X_AP_NN, 1e-6)                  # min-norm, z ≥ 0
    assert _close(c.A @ c.z, B_AP)
    assert c.fixed.dtype == bool and c.fixed.shape == (c.A.shape[1],)
    assert np.issubdtype(c.fixed_at.dtype, np.integer)
    assert c.fixed[0] and c.fixed_at[0] >= 1
    assert np.all(c.fixed_at[~c.fixed] == 0)
    assert np.all(c.fixed_at[c.fixed] > 0)
    assert _close(c.x_lb, 0.0, 0.0) and np.all(np.isinf(c.x_ub))

def test_bounds_ap_list_forms():
    x_pair = _ap(bounds=(0, None)).x
    for bounds in ([(0, None)], [(0, None)] * 9, [(0.0, np.inf)] * 9):
        assert _close(_ap(bounds=bounds).x, x_pair), f"bounds={bounds!r}"

def test_bounds_ap_single_variable():
    bounds = [(0, None)] + [(None, None)] * 8          # only x[0,0] ≥ 0
    c      = _ap(bounds=bounds)
    lb     = np.r_[0.0, np.full(8, -np.inf)]
    ref    = _cvx_closest(np.zeros(9), _ap_matrix(3, 3), B_AP, lb,
                          np.full(9, np.inf))
    assert c.x[0, 0] >= -TOL and c.fixed[0] and c.fixed.sum() == 1
    assert _close(c.x, ref, 1e-6)

def test_bounds_ap_upper():
    x_free = _ap().x
    c      = _ap(bounds=(None, 4.5))                   # inactive (max 13/3)
    assert np.max(c.x) <= 4.5 + TOL and _close(c.x, x_free)
    assert _close(c.A @ c.z, B_AP)
    c = _ap(bounds=(None, 4.0))                        # active on x[1:,1:]
    assert np.max(c.x) <= 4.0 + TOL
    assert _close(c.A @ c.z, B_AP)                     # feasibility kept
    assert _close(c.x, [[-3, 2, 2], [2, 4, 4], [2, 4, 4]])
    assert c.fixed[:9].sum() == 4

# 6. Signed S-block slacks
def _slack_problem(seed):
    rng = np.random.default_rng(seed)
    C   = rng.standard_normal((3, 5))
    S   = np.diag([1.0, -1.0, 1.0])
    M   = rng.standard_normal((4, 5))
    b   = rng.standard_normal(7)
    return C, S, M, b

def test_slack_sign_step1_and_step2():
    # x1 + x2 ≤ 3, x = (2, 2)
    cases = [(np.array([[1.0, 1.0]]), np.array([[1.0]]), np.eye(2),
              np.array([3.0, 2.0, 2.0]))]
    cases += [_slack_problem(s) for s in (11, 12)]
    for C, S, M, b in cases:
        n, k   = C.shape[1], S.shape[1]
        A      = np.block([[C, S], [M, np.zeros((M.shape[0], k))]])
        lb     = np.r_[np.full(n, -np.inf), np.zeros(k)]
        _, opt = _bounded_ls(A, b, lb, np.full(n + k, np.inf))
        free   = CLSP().solve(C=C, S=S, M=M, b=b, final=False)
        c      = CLSP().solve(C=C, S=S, M=M, b=b, final=False, slack_sign=True)
        assert np.all(c.z[n:n + k] >= -TOL)
        if np.any(free.z[n:n + k] < -1e-6):            # sign was binding
            assert c.fixed[n:n + k].any()
        for alpha in (0.0, 0.5, 1.0):
            c = CLSP().solve(C=C, S=S, M=M, b=b, alpha=alpha,
                             slack_sign=True)
            y = c.z[c.S_idx[0]:c.S_idx[1]]
            assert np.all(y >= -TOL), f"alpha = {alpha}"
            assert np.linalg.norm(b - c.A @ c.z.ravel()) <= opt + 1e-7

# 7. Step 2
def test_step2_consistent_unbounded():
    C, M, b = _consistent_general(13)
    for alpha in (0.0, 0.5, 1.0):
        c = CLSP().solve(C=C, M=M, b=b, alpha=alpha)
        assert _close(c.z, c.zhat, 1e-6), f"alpha = {alpha}"
        assert _close(c.A @ c.z, b, 1e-6)
        assert c.rho < 1e-8
    c = _ap(final=True, alpha=1.0)
    assert _close(c.z, c.zhat, 1e-6) and _close(c.A @ c.z, B_AP, 1e-6)

def test_step2_inconsistent_unbounded():
    rng  = np.random.default_rng(14)
    C, M = rng.standard_normal((2, 4)), rng.standard_normal((4, 4))
    b    = rng.standard_normal(6)
    A    = np.vstack([C, M])
    rmin = np.linalg.norm(b - A @ np.linalg.pinv(A) @ b)
    assert rmin > 1e-3                                 # truly inconsistent
    for alpha in (0.0, 0.5, 1.0):
        c = CLSP().solve(C=C, M=M, b=b, alpha=alpha)
        r = np.linalg.norm(b - c.A @ c.z.ravel())
        assert abs(r - rmin) < TOL, f"alpha = {alpha}: {r} vs {rmin}"
        assert _close(c.z, c.zhat, 1e-6)
        assert abs(c.rho - rmin) < TOL
    assert CLSP().solve(C=C, M=M, b=b, final=False).rho is None

def _bounded_cases():
    """(kwargs, A, b, lb, ub) for inconsistent bounded problems."""
    # row and column totals differ
    b_ap = np.array([1.0, 10.0, 10.0, 1.0, 10.0, 11.0])
    yield (dict(problem="ap", m=3, p=3, b=b_ap, bounds=(0, None)),
           _ap_matrix(3, 3), b_ap, np.zeros(9), np.full(9, np.inf))
    rng    = np.random.default_rng(15)
    C, M   = rng.standard_normal((3, 6)), rng.standard_normal((5, 6))
    b      = 3.0 * rng.standard_normal(8)
    bounds = [(-0.2, 0.3), (None, 0.1), (0.0, None), (-1, 1),
              (None, None), (0.05, 0.05)]
    lb     = np.array([-np.inf if lo is None else lo for lo, _ in bounds])
    ub     = np.array([np.inf if hi is None else hi for _, hi in bounds])
    yield (dict(C=C, M=M, b=b, bounds=bounds), np.vstack([C, M]), b, lb, ub)

def test_step2_bounded_residual_and_bounds():
    for kw, A, b, lb, ub in _bounded_cases():
        _, opt = _bounded_ls(A, b, lb, ub)
        for alpha in (0.0, 0.5, 1.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                c = CLSP().solve(alpha=alpha, **kw)
            x = c.z[:A.shape[1], 0]
            assert np.all(x >= lb - TOL) and np.all(x <= ub + TOL)
            r = np.linalg.norm(b - c.A @ c.z.ravel())
            assert r <= opt + 1e-7, f"alpha = {alpha}: {r} > {opt}"
            assert abs(c.rho - opt) < 1e-7, f"rho {c.rho} vs {opt}"

def test_step2_ridge_is_projection():
    for kw, A, b, lb, ub in _bounded_cases():
        z_ls, _ = _bounded_ls(A, b, lb, ub)
        w       = A @ z_ls                             # unique fitted vector
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = CLSP().solve(alpha=1.0, **kw)
        ref   = _cvx_closest(c.zhat0.ravel(), A, w, lb, ub)
        err   = np.max(np.abs(c.z.ravel() - ref))
        assert err <= 1e-6, f"max |z - proj| = {err:.3e}"

# 8. Regression vs 4.0.1 without bounds: x = minimum-norm solution
def test_regression_min_norm_random():
    for seed in (101, 202, 303):
        C, M, b = _consistent_general(seed, k=3, l=2, n=8)
        A       = np.vstack([C, M])
        assert np.linalg.matrix_rank(M) == 2 and np.linalg.matrix_rank(A) == 5
        ref = _min_norm(A, b)
        x0  = CLSP().solve(C=C, M=M, b=b, final=False).x
        x1  = CLSP().solve(C=C, M=M, b=b, alpha=1.0).x
        assert _close(x0, ref), f"seed {seed}, final=False"
        assert _close(x1, ref, 1e-6), f"seed {seed}, final=True"

# 9. Diagnostics on a bounded AP problem
def test_diagnostics_bounded_ap():
    c   = CLSP().solve(problem="ap", m=3, p=3, b=B_AP, bounds=(0, None),
                       alpha=1.0)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        c.summary(display=True)
    assert "Bounds (x)" in out.getvalue()
    assert isinstance(c.summary(), dict)
    corr = c.corr()
    assert len(corr["rmsa_i"]) == c.C_idx[0]
    t = c.ttest(sample_size=10)
    assert {"p_one_left", "p_one_right", "p_two_sided"} <= set(t)

# 10. Audit regressions (one test per counterexample)
A_KKT = np.array([[1.0, -2.0], [0.0, 1.0]])            # x ≥ 0: x = [1, 0]
B_KKT = np.array([1.0, -1.0])

def _warns(func):
    """Result of func() and the messages of the RuntimeWarnings issued."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = func()
    return out, [str(v.message) for v in w
                 if issubclass(v.category, RuntimeWarning)]

def test_audit_fallback_warning_and_residual():
    c, msg = _warns(lambda: CLSP().solve(C=A_KKT, b=B_KKT, bounds=(0, None),
                                         alpha=1.0, solver="NOT_INSTALLED"))
    assert any("falling back" in m for m in msg)
    assert c.status["final"].startswith("fallback:")
    assert c.status["solver"] == "NOT_INSTALLED"
    assert _close(c.z, c.zhat, 0.0)
    assert abs(c.residual - np.linalg.norm(B_KKT - A_KKT @ c.z.ravel())) < TOL
    assert abs(c.residual - 1.0) < TOL and abs(c.rho - 1.0) < 1e-7
    c, msg = _warns(lambda: CLSP().solve(C=A_KKT, b=B_KKT, bounds=(0, None),
                                         alpha=1.0))
    assert not msg and c.status["final"] in {"optimal", "optimal_inaccurate"}
    assert c.status["rho"] == "bvls" and c.status["step1"] == "converged"
    assert c.status["eq_error"] <= c.status["tol_v"]
    assert abs(c.residual - c.rho) < 1e-7              # no fallback
    c = CLSP().solve(C=A_KKT, b=B_KKT, final=False)
    assert c.rho is None and c.status["final"] == "skipped"

def test_audit_b_replacement():
    c = CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]), final=False,
                     rcond=0.5)
    c.solve(b=np.array([3.0, 4.0]))                    # final, rcond kept
    assert _close(c.b, [3.0, 4.0], 0.0) and _close(c.x, [3.0, 4.0])
    assert c.final is False and c.rcond == 0.5 and c.rho is None
    try:
        c.solve(b=np.array([1.0, 2.0, 3.0]))
    except CLSPError:
        assert _close(c.b, [3.0, 4.0], 0.0)            # b left unchanged
        return
    raise AssertionError("no CLSPError for a non-conformable b")

def test_audit_ttest_cache_key():
    c = CLSP().solve(C=np.array([[1.0], [2.0], [3.0]]),
                     b=np.array([1.0, 4.0, 2.0]), final=False)
    c.ttest(sample_size=20, seed=123)
    s1 = list(c.nrmse_ttest)
    c.ttest(sample_size=20, seed=123)
    assert c.nrmse_ttest == s1                         # same key: cached
    c.ttest(sample_size=20, seed=999, simulate=True, distribution="uniform")
    assert c.nrmse_ttest != s1
    assert c.nrmse_ttest_key == (20, 999, "uniform", False, True)
    c.solve()                                          # invalidated by solve
    assert c.nrmse_ttest == [] and c.nrmse_ttest_key is None

def test_audit_corr_reset_after_refit():
    c = CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]), alpha=1.0)
    c.corr()
    assert abs(c.rmsa) < TOL
    c.solve(C=np.array([[1.0, 0.0], [1.0, 1.0]]), b=np.array([1.0, 2.0]),
            alpha=1.0)
    assert c.rmsa is None and c.rmsa_i == []           # invalidated by solve
    c.corr()
    assert abs(c.rmsa - np.sqrt(0.5)) < TOL

def test_audit_partial_bootstrap_model_residual():
    c, _ = _warns(lambda: CLSP().solve(C=np.array([[1.0]]),
                                       M=np.array([[1.0], [1.0]]),
                                       b=np.array([0.0, 1.0, 2.0]), r=3,
                                       final=False))
    e_M  = np.array([1.0, 2.0]) - c.x.ravel()          # b_M - M·x
    assert abs(c.nrmse_partial - np.linalg.norm(e_M) / np.sqrt(2) /
               np.std([1.0, 2.0])) < TOL
    t, msg = _warns(lambda: c.ttest(sample_size=30, seed=123, partial=True))
    assert not msg and t["std_null"] > 0 and t["mean_null"] > 1.0
    assert np.isfinite(t["p_two_sided"])
    # zero residual
    c      = CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]), final=False)
    t, msg = _warns(lambda: c.ttest(sample_size=10, seed=1))
    assert any("zero variance" in m for m in msg)
    assert np.isnan(t["p_two_sided"]) and np.isnan(t["p_one_left"])
    for n in (1, 0, 2.5):
        try:
            c.ttest(sample_size=n)
        except CLSPError:
            continue
        raise AssertionError(f"no CLSPError for sample_size={n!r}")

def test_audit_band_ordering():
    c = CLSP().solve(C=np.array([[1.0], [1.0]]), b=np.array([-1.0, -3.0]),
                     final=False)
    assert abs(c.x[0, 0] + 2.0) < TOL
    assert np.all(c.z_lower <= c.z) and np.all(c.z <= c.z_upper)
    assert _close(c.z_upper - c.z, c.z - c.z_lower)

def test_audit_Z_bounds_conflict():
    kw = dict(C=np.eye(2), b=np.array([1.0, 2.0]), Z=np.diag([1.0, 0.0]),
              final=False)
    for bounds in ([(None, None), (1.0, None)], [(None, None), (None, -1.0)]):
        try:
            CLSP().solve(bounds=bounds, **kw)
        except CLSPError:
            continue
        raise AssertionError(f"no CLSPError for bounds={bounds!r}")
    c = CLSP().solve(bounds=[(None, None), (-1.0, 1.0)], **kw)
    assert _close(c.x, [1.0, 0.0])                     # Z-excluded = 0

def test_audit_kkt_release_2x2():
    c, msg = _warns(lambda: CLSP().solve(C=A_KKT, b=B_KKT, bounds=(0, None),
                                         final=False))
    assert not msg
    assert _close(c.x, [1.0, 0.0]) and abs(c.residual - 1.0) < TOL
    assert list(c.fixed) == [False, True]              # x[0] released
    assert c.fixed_at[0] == 0 and c.fixed_at[1] > 0

def test_audit_bvls_random_100():
    for seed in range(100):
        rng    = np.random.default_rng(seed)
        D, y   = rng.normal(size=(4, 3)), rng.normal(size=4)
        _, opt = _bounded_ls(D, y, np.zeros(3), np.full(3, np.inf))
        c, msg = _warns(lambda: CLSP().solve(C=D, b=y, bounds=(0, None),
                                             final=False))
        gap    = np.linalg.norm(y - D @ c.x.ravel()) - opt
        assert not msg and np.all(c.x >= 0.0), f"seed {seed}"
        assert gap <= 1e-8, f"seed {seed}: residual gap {gap:.3e}"

def test_audit_min_norm_anchor():
    rng = np.random.default_rng(1)                     # audit follow-up case
    A   = rng.normal(size=(2, 4))
    b   = rng.normal(size=2)
    c   = CLSP().solve(C=A, b=b, bounds=(0, None), alpha=1.0)
    _, opt = _bounded_ls(A, b, np.zeros(4), np.full(4, np.inf))
    assert abs(c.residual - opt) < 1e-7
    ref = _cvx_closest(np.zeros(4), A, A @ c.z.ravel(), np.zeros(4),
                       np.full(4, np.inf))             # min ‖z‖², Az = w*
    assert _close(c.z, ref, 1e-6)
    assert _close(c.zhat0, _min_norm(A, b))            # unbounded anchor

def test_audit_alpha_inputs():
    kw = dict(C=A_KKT, b=B_KKT, bounds=(0, None))      # zhat0 infeasible
    c  = CLSP().solve(**kw)                            # None: α = 1 (Ridge)
    assert c.alpha == 1.0 and c.status["solver"] == str(cp.OSQP)
    for alpha in ((0.0, 1.0), np.array([0.0, 1.0]), [0.0, 0.5, 1.0], [0.5]):
        try:
            CLSP().solve(alpha=alpha, **kw)
        except CLSPError as e:
            assert "use cv_alpha()" in str(e)          # no NRMSE selection
            continue
        raise AssertionError(f"no CLSPError for alpha={alpha!r}")
    for alpha in (np.nan, np.inf, "0.5", -0.1, 1.5, [0.0, np.nan], ("a",),
                  True, False, np.bool_(True)):        # booleans: as rclsp
        try:
            CLSP().solve(alpha=alpha, **kw)
        except CLSPError:
            continue
        raise AssertionError(f"no CLSPError for alpha={alpha!r}")
    c = CLSP().solve(alpha=1e-9, **kw)                 # exact endpoints
    assert c.status["solver"] == str(cp.CLARABEL)      # Elastic Net, not L1

# 11. One numerical-rank policy: A_k in Step 1, w*, Step 2 and the KKT check
def test_rank_policy_unbounded_pairs():
    rng   = np.random.default_rng(16)
    cases = [(np.diag([1.0, 0.1]), np.array([1.0, 1.0]), dict(rcond=0.5)),
             (np.diag([1.0, 1e-9]), np.array([1.0, 2.0]), dict()),
             (_svd_matrix(rng, 4, 6, [1.0, 0.6, 1e-10]),
              rng.standard_normal(4), dict())]
    for A, b, kw in cases:                             # identical results
        for final in (False, True):
            c = CLSP().solve(C=A, b=b, alpha=1.0, final=final, **kw)
            for bounds in ((None, None), [(None, None)] * A.shape[1]):
                d = CLSP().solve(C=A, b=b, alpha=1.0, final=final,
                                 bounds=bounds, **kw)
                assert np.array_equal(c.z, d.z) and c.rho == d.rho
                assert c.residual == d.residual and c.status == d.status
    for bounds in (None, (None, None)):                # audit cases
        c = CLSP().solve(C=np.diag([1.0, 0.1]), b=np.array([1.0, 1.0]),
                         rcond=0.5, alpha=1.0, bounds=bounds)
        assert _close(c.x, [1.0, 0.0]) and abs(c.rho - 1.0) < TOL
        assert c.rank == 1 and _close(c.sv_discarded, [0.1], 0.0)
        c = CLSP().solve(C=np.diag([1.0, 1e-9]), b=np.array([1.0, 2.0]),
                         alpha=1.0, bounds=bounds)
        assert _close(c.x, [1.0, 0.0]) and abs(c.rho - 2.0) < TOL
        assert abs(c.residual - 2.0) < TOL             # with the original A
        assert c.rank == 1 and _close(c.sv_discarded, [1e-9], 0.0)
    c = _ap()
    assert c.rank == 5 and c.sv_discarded.shape == (1,)
    assert CLSP().solve(C=np.eye(2), b=np.ones(2)).sv_discarded.size == 0

def test_rank_policy_bounded_kkt():
    c, msg = _warns(lambda: CLSP().solve(C=np.diag([1.0, 0.1]),
                                         b=np.array([1.0, 1.0]), rcond=0.5,
                                         bounds=(0, None), alpha=1.0))
    A_k    = np.diag([1.0, 0.0])                       # σ = 0.1 discarded
    g      = A_k.T @ (A_k @ c.z.ravel() - c.b.ravel())
    assert not msg and _close(c.x, [1.0, 0.0]) and _close(g, 0.0)
    assert c.status["step1"] == "converged" and abs(c.rho - 1.0) < TOL

# 12. Step 1: bounded-variable least squares
def _bvls_case(kind, seed):
    """Audit regimes: A, b and the box (lo, hi)."""
    rng    = np.random.default_rng(seed)
    A      = (rng.normal(size=(6, 4)) if kind == "over_box" else
              rng.normal(size=(3, 6)) if kind.startswith("under") else
              rng.normal(size=(5, 3)) @ rng.normal(size=(3, 5)))
    b      = rng.normal(size=A.shape[0])
    lo, hi = (0.0, np.inf) if kind == "under_nonnegative" else (-0.3, 0.7)
    return A, b, lo, hi

def _bvls_gap(kind, seed):
    """Residual gap to BVLS, bound violation, fit and warnings."""
    A, b, lo, hi = _bvls_case(kind, seed)
    n            = A.shape[1]
    _, opt       = _bounded_ls(A, b, np.full(n, lo), np.full(n, hi))
    c, msg       = _warns(lambda: CLSP().solve(C=A, b=b, bounds=(lo, hi),
                                               final=False))
    z            = c.z.ravel()
    viol         = max(0.0, np.max(lo - z), np.max(z - hi))
    return np.linalg.norm(b - A @ z) - opt, viol, c, msg

def test_bvls_audit_cycles():
    for kind, seed in (("under_box", 1166), ("rank_deficient_box", 1122),
                       ("rank_deficient_box", 1171)):
        gap, viol, c, msg = _bvls_gap(kind, seed)
        assert not msg and c.status["step1"] == "converged", f"seed {seed}"
        assert gap <= 1e-8 and viol <= 1e-9, f"seed {seed}: gap {gap:.3e}"
        assert c.status["bound_error"] == 0.0

def test_bvls_benchmark_50():
    for kind in ("over_box", "under_nonnegative", "under_box",
                 "rank_deficient_box"):
        for seed in range(1000, 1050):
            gap, viol, c, msg = _bvls_gap(kind, seed)
            assert not msg, f"{kind}, seed {seed}: {msg}"
            assert gap <= 1e-8 and viol <= 1e-9, f"{kind}, seed {seed}"

def test_bvls_iteration_limit_feasible():
    kw     = dict(C=A_KKT, b=B_KKT, bounds=(0, None), iteration_limit=1,
                  final=False)
    c, msg = _warns(lambda: CLSP().solve(**kw))        # release needs pass 2
    assert c.status["step1"] == "bvls fallback"
    assert any("scipy BVLS" in m for m in msg) and _close(c.x, [1.0, 0.0])
    lsq = clsp.solver.lsq_linear                       # fallback unavailable
    clsp.solver.lsq_linear = lambda *a, **k: (_ for _ in ()).throw(
                             ValueError("disabled"))
    try:
        c, msg = _warns(lambda: CLSP().solve(**kw))
    finally:
        clsp.solver.lsq_linear = lsq
    assert c.status["step1"].startswith("not converged")
    assert any("last feasible" in m for m in msg)
    assert np.all(c.x >= 0.0) and c.status["bound_error"] == 0.0
    c = CLSP().solve(C=np.eye(2), b=np.array([-1.0, 2.0]), bounds=(0, None),
                     iteration_limit=1, final=False)
    assert c.status["step1"] == "converged" and _close(c.x, [0.0, 2.0])

# 13. Repeated fits
def test_refit_r3_then_r1():
    C, M, b = np.array([[1.0]]), np.array([[1.0], [1.0]]), np.array([0., 1, 2])
    c       = CLSP().solve(C=C, M=M, b=b, r=3, final=False)
    assert c.A.shape == (3, 3)                         # with Q
    c.solve(b=b, r=1)
    d = CLSP().solve(C=C, M=M, b=b, r=1, final=False)
    assert c.A.shape == d.A.shape == (3, 1)
    assert _close(c.x, d.x, 0.0) and _close(c.x, [1.0])
    c.solve(r=3)
    assert _close(c.x, CLSP().solve(C=C, M=M, b=b, r=3, final=False).x, 0.0)

def test_refit_ap_shape():
    c = CLSP().solve(problem="ap", m=2, p=3, b=np.array([3.0, 6, 3, 3, 3]),
                     final=False)
    b = np.array([6.0, 12, 6, 6, 6])
    c.solve(b=b)
    d = CLSP().solve(problem="ap", m=2, p=3, b=b, final=False)
    assert c.x.shape == c.x_lower.shape == (2, 3) and _close(c.x, d.x, 0.0)

def test_refit_without_M_rows():
    c = CLSP().solve(C=np.ones((1, 1)), M=np.ones((2, 1)),
                     b=np.array([0.0, 1.0, 2.0]), final=False)
    assert np.isfinite(c.nrmse_partial) and np.isfinite(c.r2_partial)
    c.solve(C=np.eye(2), b=np.array([1.0, 2.0]), Z=np.eye(2))
    assert np.isnan(c.nrmse_partial) and np.isnan(c.r2_partial)
    assert c.A.shape == (2, 2) and c.spec["M"] is None

def test_refit_diagnostics_use_base():
    C, M, b = _consistent_general(17)
    b       = b + np.r_[0.0, 0.0, 0.3, -0.2, 0.1]      # inconsistent M rows
    c       = CLSP().solve(C=C, M=M, b=b, r=3, final=False)
    d       = CLSP().solve(C=C[1:], M=M, b=b[1:], r=3, final=False)
    assert abs(c.corr()["rmsa_dnrmse"][0] - (d.nrmse - c.nrmse)) < TOL
    c.ttest(sample_size=5, seed=1, simulate=True)      # refits with r = 3
    assert len(c.nrmse_ttest) == 5 and c.A.shape == (5, 10)

# 14. cv_alpha()
def _cv_ap(seed):
    """AP 4×4, x ≥ 0, with 8 known cells observed with noise (M rows)."""
    rng = np.random.default_rng(seed)
    X   = rng.uniform(0.0, 3.0, size=(4, 4))
    X[rng.random((4, 4)) < 0.3] = 0.0
    cells = rng.choice(16, size=8, replace=False)
    b     = np.r_[X.sum(1), X.sum(0),
                  X.ravel()[cells] + 0.3 * rng.normal(size=8)]
    return CLSP().solve(problem="ap", m=4, p=4, M=np.eye(16)[cells], b=b,
                        bounds=(0, None))

def test_cv_alpha_uninformative():
    C, M, b = _consistent_general(18, k=2, l=6, n=7)
    cases   = [(CLSP().solve(C=C, M=M, b=b), "no bounds"),
               (CLSP().solve(C=C, b=b[:2], bounds=(0, None)), "no M rows"),
               (CLSP().solve(C=C, M=M[:3], b=b[:5], bounds=(0, None)),
                "fewer M rows"),
               (CLSP().solve(C=C, M=M, b=b, bounds=(-9, 9), final=False),
                "final is False")]
    for c, reason in cases:
        z      = c.z.copy()
        r, msg = _warns(lambda: c.cv_alpha(seed=1, refit=True))
        assert not r["informative"] and r["best"] == 1.0
        assert r["reason"].startswith(reason) and msg
        assert np.all(np.isnan(r["cv_rmse_mean"]))     # no refits
        assert np.array_equal(c.z, z) and c.cv_alpha_result is r
    c = _cv_ap(0)
    c.solve(bounds=(-100, 100))                        # inactive bounds
    r, _ = _warns(lambda: c.cv_alpha(alphas=(0, 1), folds=4, seed=1))
    assert not r["informative"] and r["best"] == 1.0
    assert r["reason"] == "all α give the same predictions"
    for kw in (dict(alphas=[0.5, 2.0]), dict(alphas=[]), dict(folds=1),
               dict(alphas=np.array(0.5)),             # not a sequence
               dict(alphas=[[0, 0.25], [0.5, 1]]),     # nested, was flattened
               dict(alphas=np.array([[0, 1]])),        # 2D, as an R matrix
               dict(alphas=[True, 0.5]),               # booleans, as in R
               dict(alphas=[np.True_, 0.5])):
        try:
            c.cv_alpha(**kw)
        except CLSPError:
            continue
        raise AssertionError(f"no CLSPError for {kw!r}")
    for a in ((np.float64(0), 1), [np.int64(0), 1], np.array([0.0, 1.0])):
        r, _ = _warns(lambda: c.cv_alpha(alphas=a, folds=4, seed=1))
        assert r["alpha"] == [0.0, 1.0]                # flat sequences

def test_cv_alpha_informative():
    c, msg = _warns(lambda: _cv_ap(0))
    r      = c.cv_alpha(folds=4, seed=1)
    assert not msg and r["informative"] and r["alpha"] == [0, .25, .5, .75, 1]
    assert np.ptp(r["cv_rmse_mean"]) > 1e-3            # α changes predictions
    assert r["best"] == r["alpha"][int(np.argmin(r["cv_rmse_mean"]))]
    assert c.cv_alpha(folds=4, seed=1) == r            # deterministic (seed)
    c.cv_alpha(folds=4, seed=1, refit=True)
    assert c.alpha == r["best"] and c.cv_alpha_result == r
    c.solve()                                          # invalidated by solve
    assert c.cv_alpha_result is None and c.alpha == 1.0

# 15. Reduced free-column problems, KKT verification, Step 2 accuracy and
#     failure reporting of the diagnostic refits
A_RED = np.array([[1.0, 1e-8], [0.0, 0.0]])            # σ = 1e-8 after fixing
B_RED = np.array([1.0, 0.0])

def _inject(fail):
    """Patch cvxpy's Problem.solve to raise SolverError where fail(...)."""
    solve = cp.Problem.solve
    def patched(self, *args, **kwargs):
        if fail(self, kwargs.get("solver")):
            raise cp.SolverError("injected failure")
        return solve(self, *args, **kwargs)
    return patched

def _patched(obj, name, value, func):
    """func() with obj.name temporarily replaced by value."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        return func()
    finally:
        setattr(obj, name, old)

def _in_y(kw, u):
    """u in the units of the Step 2 variable y = (u - u_hat) / s_d (u_hat:
    the bounded Step 1 fit, s_d = min(‖u_hat - zhat0‖∞, ‖u_hat‖∞)), for a
    fit with Z = I and without `scale`."""
    m   = CLSP().solve(**kw, final=False)
    u_h = m.zhat.ravel()
    s_d = min(np.max(np.abs(u_h - m.zhat0.ravel())), np.max(np.abs(u_h)))
    return (np.asarray(u, dtype=np.float64) - u_h) / s_d

def test_bvls_reduced_columns_keep_A_k():
    kw     = dict(C=A_RED, b=B_RED, bounds=[(0, 0), (0, None)])
    c, msg = _warns(lambda: CLSP().solve(tolerance=1e-12, final=False, **kw))
    assert not msg and c.status["step1"] == "converged"
    assert _close(c.x.ravel() / [1.0, 1e8], [0.0, 1.0])
    assert c.residual < TOL and c.status["kkt_error"] <= 1e-12
    for eps in (1e-6, 1e-8, 1e-9):                     # default tolerance
        c = CLSP().solve(C=np.array([[1.0, eps]]), b=np.array([1.0]),
                         bounds=[(0, 0), (0, None)], final=False)
        assert c.status["step1"] == "converged" and c.residual < TOL
        assert abs(c.x[1, 0] * eps - 1.0) < TOL
    c, msg = _warns(lambda: CLSP().solve(tolerance=1e-12, final=True, **kw))
    assert c.rho < TOL and c.residual < TOL            # target: exact fit
    if c.status["final"].startswith("fallback"):
        assert msg and _close(c.z, c.zhat, 0.0)        # explicit fallback
    else:
        assert c.status["final"] in {"optimal", "optimal_inaccurate"}

def test_bvls_kkt_verification_fallback():
    kw     = dict(C=A_KKT, b=B_KKT, bounds=(0, None), final=False)
    zeros  = lambda a, **k: np.zeros(a.shape[::-1])    # wrong reduced solves
    c, msg = _patched(clsp.solver.la, "pinv", zeros,
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert c.status["step1"] == "bvls fallback" and _close(c.x, [1.0, 0.0])
    assert any("KKT error" in m and "scipy BVLS" in m for m in msg)
    assert c.status["kkt_error"] <= c.tolerance
    off    = lambda *a, **k: (_ for _ in ()).throw(ValueError("disabled"))
    c, msg = _patched(clsp.solver, "lsq_linear", off,
                      lambda: _patched(clsp.solver.la, "pinv", zeros,
                      lambda: _warns(lambda: CLSP().solve(**kw))))
    assert c.status["step1"].startswith("not converged: KKT error")
    assert any("last feasible" in m for m in msg)
    assert c.status["kkt_error"] > c.tolerance and np.all(c.x >= 0.0)
    c = CLSP().solve(C=A_KKT, b=B_KKT, final=False)    # unbounded: recorded
    assert c.status["kkt_error"] < TOL

def test_step2_ridge_accuracy_and_retry():
    for kind, seed in (("under_nonnegative", 1021), ("under_nonnegative",
                       1027), ("under_box", 1100), ("under_box", 1180),
                       ("rank_deficient_box", 1129)):
        A, b, lo, hi = _bvls_case(kind, seed)          # former gaps, fallbacks
        _, opt       = _bounded_ls(A, b, np.full(A.shape[1], lo),
                                   np.full(A.shape[1], hi))
        c, msg       = _warns(lambda: CLSP().solve(C=A, b=b, bounds=(lo, hi),
                                                   alpha=1.0))
        gap          = np.linalg.norm(b - A @ c.z.ravel()) - opt
        assert not msg and c.status["final"] == "optimal", f"seed {seed}"
        assert gap <= 1e-8, f"{kind}, seed {seed}: gap {gap:.3e}"
        assert c.status["solver"] in {"OSQP", "CLARABEL"}
    kw = dict(C=A_KKT, b=B_KKT, bounds=(0, None), alpha=1.0)
    c  = CLSP().solve(**kw)
    assert c.status["solver"] == "OSQP" and c.status["retry"] is None
    c, msg = _patched(cp.Problem, "solve",
                      _inject(lambda p, s: s == cp.OSQP),
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert not msg and c.status["final"] == "optimal"
    assert c.status["solver"] == "CLARABEL"
    assert c.status["retry"].startswith("OSQP: SolverError")
    assert abs(c.residual - 1.0) < TOL and _close(c.x, [1.0, 0.0], 1e-7)
    c, msg = _patched(cp.Problem, "solve", _inject(lambda p, s: True),
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert msg and c.status["final"].startswith("fallback")
    assert c.status["solver"] == "CLARABEL" and c.status["retry"]
    c, _ = _warns(lambda: CLSP().solve(solver="NOT_INSTALLED", **kw))
    assert c.status["retry"] is None                   # user solver: no retry

def test_cv_alpha_failed_candidate():
    ref = _cv_ap(0).cv_alpha(folds=4, seed=1)
    assert all(ref["valid"]) and ref["failures"] == []
    l1     = _inject(lambda p, s: isinstance(p.objective.expr, cp.norm1))
    r, msg = _patched(cp.Problem, "solve", l1,
                      lambda: _warns(lambda: _cv_ap(0).cv_alpha(folds=4,
                                                                seed=1)))
    assert r["valid"] == [False, True, True, True, True]
    assert [(v["alpha"], v["fold"]) for v in r["failures"]] == [
           (0.0, f) for f in range(4)]
    assert all(v["reason"].startswith("final: fallback") for v in
               r["failures"])
    assert any("α = [0.0] invalid" in m for m in msg)
    assert np.isnan(r["cv_rmse_mean"][0]) and np.isnan(r["cv_rmse_sd"][0])
    assert (r["cv_rmse_mean"][1:] ==                   # no contamination
            ref["cv_rmse_mean"][1:])
    assert r["informative"] and r["best"] == ref["best"]
    osqp   = _inject(lambda p, s: s == cp.OSQP)        # retried with CLARABEL
    r, msg = _patched(cp.Problem, "solve", osqp,
                      lambda: _warns(lambda: _cv_ap(0).cv_alpha(folds=4,
                                                                seed=1)))
    assert all(r["valid"]) and not r["failures"] and not msg
    c      = _cv_ap(0)
    r, msg = _patched(cp.Problem, "solve", l1,
                      lambda: _warns(lambda: c.cv_alpha(alphas=(0, 1),
                                                        folds=4, seed=1)))
    assert not r["informative"] and r["reason"] == "one valid α"
    assert r["best"] == 1.0 and len(msg) == 2
    r, msg = _patched(cp.Problem, "solve", _inject(lambda p, s: True),
                      lambda: _warns(lambda: c.cv_alpha(folds=4, seed=1,
                                                        refit=True)))
    assert not any(r["valid"]) and len(r["failures"]) == 20
    assert not r["informative"] and r["reason"] == "no valid α"
    assert np.isnan(r["best"]) and np.all(np.isnan(r["cv_rmse_mean"]))
    assert any("not informative" in m for m in msg) and c.alpha == 1.0

def test_corr_ttest_failure_summary():
    C, M, b = _consistent_general(19, k=3, l=4, n=5)
    # zhat0 infeasible: Step 2 is solved
    c       = CLSP().solve(C=C, M=M, b=b,
                           bounds=(-0.25, 0.25))
    _, msg  = _warns(lambda: (c.corr(), c.ttest(sample_size=5, seed=1,
                                                simulate=True)))
    assert not msg and c.rmsa_failures == 0 and c.nrmse_ttest_failures == 0
    fail    = _inject(lambda p, s: True)
    corr, m = _patched(cp.Problem, "solve", fail,
                       lambda: _warns(lambda: c.corr(reset=True)))
    assert len(m) == 1 and m[0].startswith("corr(): 3 of 3 refits failed")
    assert c.rmsa_failures == 3 and len(corr["rmsa_i"]) == 3
    t, m = _patched(cp.Problem, "solve", fail,
                    lambda: _warns(lambda: c.ttest(sample_size=5, seed=1,
                                                   simulate=True,
                                                   reset=True)))
    assert len(m) == 1 and m[0].startswith("ttest(): 5 of 5 refits failed")
    assert t["failures"] == 5 and c.nrmse_ttest_failures == 5
    assert c.ttest(sample_size=5, seed=1, simulate=True)["failures"] == 5
    t = c.ttest(sample_size=5, seed=1)                 # bootstrap
    assert t["failures"] == 0
    c.solve()
    assert c.rmsa_failures == 0 and c.nrmse_ttest_failures == 0

# 16. Column scaling, retry notes and the cv_alpha() solver log
def test_scale_reduced_columns():
    kw     = dict(C=A_RED, b=B_RED, bounds=[(0, 0), (0, None)])
    # σ = 1e-8: Step 2 in v = u / s_u (5.0.0)
    c, msg = _warns(lambda: CLSP().solve(**kw))
    assert c.status["scale"] is False and not c.scale
    if not c.status["final"].startswith("fallback"):
        assert _close(c.x.ravel() / [1.0, 1e8], [0.0, 1.0])
    c, msg = _warns(lambda: CLSP().solve(scale=True, **kw))
    assert not msg and c.status["final"] in {"optimal", "optimal_inaccurate"}
    assert c.status["scale"] is True and c.rank == 1
    assert _close(c.x.ravel() / [1.0, 1e8], [0.0, 1.0])
    assert c.residual < TOL and c.rho < TOL
    c.solve(b=B_RED)                                   # stored setting
    assert c.scale and c.status["scale"]
    c, msg = _warns(lambda: c.solve(scale=False))
    assert c.status["scale"] is False
    rng = np.random.default_rng(10)
    U   = np.linalg.qr(rng.standard_normal((9, 6)))[0]
    try:
        _ap(Z=U @ U.T, scale=True)
    except CLSPError:
        return
    raise AssertionError("no CLSPError for scale with non-diagonal Z")

def test_scale_bounded_ap():
    for kw, A, b, lb, ub in _bounded_cases():
        c0, _  = _warns(lambda: CLSP().solve(**kw))
        c1, m1 = _warns(lambda: CLSP().solve(scale=True, **kw))
        x      = c1.z[:A.shape[1], 0]
        assert not m1 and abs(c1.residual - c0.residual) <= 1e-8
        assert np.all(x >= lb) and np.all(x <= ub)
        assert c1.kappaA == c0.kappaA                  # original A
    c0 = CLSP().solve(problem="ap", m=3, p=3, b=B_AP, bounds=(0, None))
    c1 = CLSP().solve(problem="ap", m=3, p=3, b=B_AP, bounds=(0, None),
                      scale=True)                      # equal column norms
    assert _close(c1.x, c0.x, 1e-7) and np.all(c1.x >= 0.0)
    assert _close(c1.zhat0, c0.zhat0) and c1.rank == c0.rank

def test_step2_retry_note():
    kw     = dict(C=A_KKT, b=B_KKT, bounds=(0, None), alpha=1.0)
    c, msg = _patched(cp.Problem, "solve",
                      _inject(lambda p, s: s == cp.OSQP),
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert not msg and c.status["final"] == "optimal"
    assert c.status["retry"].startswith("OSQP: SolverError")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        c.summary(display=True)
    assert "Step 2 retry" in out.getvalue()
    assert "OSQP: SolverError" in out.getvalue()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        CLSP().solve(**kw).summary(display=True)
    assert "Step 2 retry" not in out.getvalue()
    solve = cp.Problem.solve
    # OSQP inaccurate, CLARABEL fails
    def inaccurate(self, *args, **kwargs):
        if kwargs.get("solver") == cp.CLARABEL:
            raise cp.SolverError("injected failure")
        out          = solve(self, *args, **kwargs)
        self._status = cp.OPTIMAL_INACCURATE
        return out
    c, msg = _patched(cp.Problem, "solve", inaccurate,
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert not msg and c.status["final"] == "optimal_inaccurate"
    assert c.status["solver"] == "OSQP"
    # OSQP's verified point is kept (both CLARABEL tries failed)
    assert c.status["retry"] == ("OSQP: status optimal_inaccurate; "
                                 "CLARABEL: SolverError: injected failure")
    assert _close(c.x, [1.0, 0.0], 1e-7)

def test_cv_alpha_fits_log():
    ref  = _cv_ap(0).cv_alpha(folds=4, seed=1)
    fits = ref["fits"]
    assert len(fits) == len(ref["alpha"]) * 4
    assert [(v["alpha"], v["fold"]) for v in fits] == [
           (a, f) for f in range(4) for a in ref["alpha"]]
    assert all(v["solver"] in {"OSQP", "CLARABEL"} and v["valid"]
               for v in fits)
    assert {v["solver"] for v in fits if v["alpha"] == 0} == {"CLARABEL"}
    assert {v["solver"] for v in fits if v["alpha"] == 1} == {"OSQP"}
    osqp   = _inject(lambda p, s: s == cp.OSQP)        # rescued by CLARABEL
    r, msg = _patched(cp.Problem, "solve", osqp,
                      lambda: _warns(lambda: _cv_ap(0).cv_alpha(folds=4,
                                                                seed=1)))
    assert not msg and all(r["valid"]) and len(r["fits"]) == len(fits)
    for v, w in zip(r["fits"], fits):
        if v["alpha"] == 1:
            assert v["solver"] == "CLARABEL" and v["valid"]
            assert v["retry"].startswith("OSQP: ")     # retried in Step 2
        else:
            assert v == w
    c = _cv_ap(0)
    assert c.cv_alpha(folds=4, seed=1)["fits"] == fits
    c.solve(final=False)
    r, msg = _warns(lambda: c.cv_alpha(folds=4, seed=1))
    assert msg and r["fits"] == []                     # no refits

# 17. Constant b in the refinement, non-finite inputs and CVXPY's
#     inaccuracy warning
INACCURATE = "Solution may be inaccurate"              # CVXPY UserWarning

def _warns_all(func):
    """Result of func() and (category, message) of all warnings issued."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = func()
    return out, [(v.category, str(v.message)) for v in w]

def _osqp_inaccurate(func):
    """func() with every OSQP solution reported as optimal_inaccurate."""
    from cvxpy.reductions.solvers.qp_solvers.osqp_qpif import OSQP
    invert = OSQP.invert
    def patched(self, solution, inverse_data):
        out        = invert(self, solution, inverse_data)
        out.status = cp.OPTIMAL_INACCURATE             # CVXPY warns
        return out
    return _patched(OSQP, "invert", patched, func)

def test_refinement_constant_b():
    kw     = dict(C=np.ones((1, 2)), M=np.eye(2),
                  b=np.ones(3))                        # sd(b) = 0
    c, msg = _warns(lambda: CLSP().solve(r=5, **kw))
    assert not msg, msg                                # no numpy warnings
    assert c.r == 2 and c.r_max == 5 and np.isinf(c.nrmse)
    assert np.isnan(c.r2_partial) and np.all(np.isfinite(c.x))
    assert c.status["final"] in {"optimal", "optimal_inaccurate"}
    c, msg = _warns(lambda: CLSP().solve(r=1, **kw))
    assert not msg and c.r == 1 and np.isinf(c.nrmse)
    c, msg = _warns(lambda: CLSP().solve(r=5, C=np.ones((1, 2)),
                                         M=np.eye(2),
                                         b=np.array([1.0, 1.0, 2.0])))
    assert not msg and c.r == 3                        # sd > 0
    assert np.isfinite(c.nrmse)

def test_nonfinite_inputs_raise():
    C, S, M = np.eye(2), np.array([[1.0], [-1.0]]), np.eye(2)
    base    = dict(C=C, S=S, M=M, b=np.ones(4), final=False)
    bad     = lambda a, i, v: np.where(np.arange(a.size).reshape(a.shape) ==
                                       i, v, a)
    cases   = [dict(C=bad(C, 0, np.nan)), dict(S=bad(S, 1, np.inf)),
               dict(M=bad(M, 3, -np.inf)), dict(b=bad(np.ones(4), 2, np.nan)),
               dict(Z=bad(np.eye(3), 8, np.nan))]
    for kw in cases:
        try:
            CLSP().solve(**(base | kw))
        except CLSPError as e:
            assert "must be finite" in str(e), str(e)
            continue
        raise AssertionError(f"no CLSPError for {sorted(kw)}")
    c = CLSP().solve(**base)
    try:
        c.solve(b=np.array([1.0, np.inf, 1.0, 1.0]))   # stored A, new b
    except CLSPError as e:
        assert "must be finite" in str(e), str(e)
        return
    raise AssertionError("no CLSPError for a non-finite stored-A b")

def test_step2_inaccurate_no_user_warning():
    kw     = dict(C=A_KKT, b=B_KKT, bounds=(0, None), alpha=1.0)
    x      = cp.Variable(2)                            # the patch warns
    _, msg = _osqp_inaccurate(lambda: _warns_all(lambda: cp.Problem(
                              cp.Minimize(cp.sum_squares(x - 1)),
                              [x >= 0]).solve(solver=cp.OSQP)))
    assert any(k is UserWarning and INACCURATE in m for k, m in msg)
    c, msg = _osqp_inaccurate(lambda: _warns_all(lambda: CLSP().solve(**kw)))
    assert not msg, msg                                # retried: CLARABEL
    assert c.status["final"] == "optimal" and c.status["solver"] == "CLARABEL"
    assert c.status["retry"] == "OSQP: status optimal_inaccurate"
    assert _close(c.x, [1.0, 0.0], 1e-7)
    c, msg = _patched(cp.Problem, "solve",
                      _inject(lambda p, s: s == cp.CLARABEL),
                      lambda: _osqp_inaccurate(
                      lambda: _warns_all(lambda: CLSP().solve(**kw))))
    assert not msg, msg                                # kept: verified OSQP
    assert c.status["final"] == "optimal_inaccurate"
    assert c.status["solver"] == "OSQP" and _close(c.x, [1.0, 0.0], 1e-7)
    c, msg = _patched(cp.Problem, "solve", _inject(lambda p, s: True),
                      lambda: _warns_all(lambda: CLSP().solve(**kw)))
    assert [k for k, _ in msg] == [RuntimeWarning]     # genuine fallback
    assert c.status["final"].startswith("fallback")

# 18. Step 2 anchor shortcut: a feasible zhat0 is returned without a solver
ANCHOR = "none (anchor feasible)"                      # status["solver"]

def test_step2_anchor_feasible_exact():
    kw   = dict(C=np.array([[1.0, 2.0]]), b=np.array([5.0]),
                bounds=[(0, 1), (0, None)])            # zhat0 = (1, 2)
    fail = _inject(lambda p, s: True)                  # no solver is called
    for alpha in (0.0, 0.5, 1.0):
        c, msg = _patched(cp.Problem, "solve", fail,
                          lambda: _warns(lambda: CLSP().solve(alpha=alpha,
                                                              **kw)))
        assert not msg and _close(c.x, [1.0, 2.0], 1e-9), f"alpha = {alpha}"
        assert c.status["final"] == "optimal" and c.status["retry"] is None
        assert c.status["solver"] == ANCHOR and c.status["eq_error"] < TOL
    C, M, b = _consistent_general(13)                  # unbounded: exact no-op
    rng     = np.random.default_rng(14)
    for kw in (dict(C=C, M=M, b=b), dict(C=rng.standard_normal((2, 4)),
               M=rng.standard_normal((4, 4)), b=rng.standard_normal(6))):
        for alpha in (0.0, 0.5, 1.0):
            c = CLSP().solve(alpha=alpha, **kw)
            assert np.array_equal(c.z, c.zhat) and c.status["solver"] == ANCHOR
    c = CLSP().solve(C=np.array([[1.0, 2.0]]), b=np.array([3.0]),
                     bounds=(0, None),
                     scale=True)                       # zhat0 in u
    assert np.array_equal(c.z, c.zhat0) and c.status["solver"] == ANCHOR

def test_step2_anchor_infeasible_reference():
    C, b   = np.array([[1.0, 2.0]]), np.array([5.0])
    kw     = dict(C=C, b=b, bounds=[(0, 0.5), (0, None)], alpha=1.0)
    lb, ub = np.zeros(2), np.array([0.5, np.inf])      # z* = (0.5, 2.25)
    ref    = _cvx_closest(np.array([1.0, 2.0]), C, b, lb, ub, l2=True)
    assert _close(ref, [0.5, 2.25], 1e-7)
    c, msg = _warns(lambda: CLSP().solve(**kw))        # OSQP
    assert not msg and c.status["solver"] == "OSQP"
    assert _close(c.x, ref, 1e-7)
    c, msg = _osqp_inaccurate(lambda: _warns(lambda: CLSP().solve(**kw)))
    assert not msg                                     # retry
    assert c.status["solver"] == "CLARABEL"
    assert c.status["retry"] == "OSQP: status optimal_inaccurate"
    assert _close(c.x, ref, 1e-7)
    for kw, A, b, lb, ub in _bounded_cases():
        z_ls, _ = _bounded_ls(A, b, lb, ub)
        for s in ({}, {"solver": "CLARABEL"}):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                c = CLSP().solve(alpha=1.0, **kw, **s)
            ref = _cvx_closest(c.zhat0.ravel(), A, A @ z_ls, lb, ub, l2=True)
            err = np.max(np.abs(c.z.ravel() - ref))
            assert c.status["solver"] != ANCHOR
            assert err <= 1e-7, f"{s}: max |z - ref| = {err:.3e}"

# 19. Step 2 polish (α = 1) on the active set and ttest() with sd(b) = 0
def _exact_projection(A, w, z0, lb, ub):
    """argmin ‖z - z0‖₂ s.t. Az = w, lb ≤ z ≤ ub (active sets)."""
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    U       = U[:, s > 1e-12 * s[0]]
    best    = (np.inf, None)
    states  = [[0] + [1] * int(lo > -np.inf) + [2] * int(hi < np.inf)
               for lo, hi in zip(lb, ub)]              # free, at lb, at ub
    for st in map(np.array, itertools.product(*states)):
        F = st == 0
        z = np.where(st == 1, lb, np.where(st == 2, ub, 0.0))
        if F.any():
            P    = U.T @ A[:, F]
            z[F] = z0[F] + np.linalg.pinv(P) @ (U.T @ (w - A[:, ~F] @ z[~F]) -
                                                P @ z0[F])
        if (np.linalg.norm(A @ z - w) <= 1e-10 * max(1.0, np.linalg.norm(w))
            and np.all(z >= lb - 1e-12) and np.all(z <= ub + 1e-12)
            and np.sum((z - z0) ** 2) < best[0]):
            best = (np.sum((z - z0) ** 2), z)
    return best[1]

def test_step2_polish_exact():
    kw = dict(C=np.array([[1.0, 2.0]]), b=np.array([5.0]),
              bounds=[(0, 0.5), (0, None)], alpha=1.0)
    for s in ({}, {"solver": "CLARABEL"}):             # z* = (0.5, 2.25)
        c, msg = _warns(lambda: CLSP().solve(**kw, **s))
        assert not msg and c.status["polish"] is True
        assert _close(c.x, [0.5, 2.25], 1e-13) and c.status["eq_error"] < 1e-13
    # x2 free, near its bound
    c = CLSP().solve(C=np.ones((1, 3)), b=np.array([3.0]),
                     bounds=[(None, 0.5), (None, 1.25 + 1e-6),
                             (None, None)])
    assert c.status["polish"] is True
    assert _close(c.x, [0.5, 1.25, 1.25], 1e-13)
    for kind in ("over_box", "under_nonnegative", "under_box",
                 "rank_deficient_box"):
        for seed in range(1000, 1010):
            A, b, lo, hi = _bvls_case(kind, seed)
            n            = A.shape[1]
            c            = CLSP().solve(C=A, b=b, bounds=(lo, hi), alpha=1.0)
            ref          = _exact_projection(A, A @ c.zhat.ravel(),
                                             c.zhat0.ravel(),
                                             np.full(n, lo), np.full(n, hi))
            err          = np.max(np.abs(c.z.ravel() - ref))
            assert c.status["polish"] is (c.status["solver"] != ANCHOR)
            assert err <= 1e-12, f"{kind}, seed {seed}: {err:.3e}"
    c = CLSP().solve(**kw | {"alpha": 0.5})            # exact for α < 1 too
    assert c.status["polish"] is True
    assert _close(c.x, [0.5, 2.25], 1e-13)
    c = CLSP().solve(**kw | {"bounds": [(0, 1), (0, None)]})
    assert c.status["solver"] == ANCHOR and c.status["polish"] is False
    c = CLSP().solve(**kw | {"final": False})
    assert c.status["polish"] is None

def test_step2_en_mixed_scale():
    # two independent blocks, 3 next to 2e8: the solver meets the KKT
    # conditions relative to the large terms, and the small block was off
    # by 0.67 at α = 0.35 ('optimal', no warning); the exact polish (α < 1)
    # and the α = 1 polish return the block's own optimum, (1.5, 1.5)
    A  = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    kw = dict(C=A, b=np.array([3.0, 2e8]),
              bounds=[(0, 2), (0, None), (0, 0), (0, 3e8)])
    for s in ({}, {"solver": "CLARABEL"}, {"solver": "SCS"}):
        for alpha in (0.0, 0.1, 0.35, 0.5, 0.9, 1.0):
            c, msg = _warns(lambda: CLSP().solve(**kw, alpha=alpha, **s))
            assert not msg and c.status["final"] == "optimal", (s, alpha)
            assert _close(c.x[:2], [1.5, 1.5], 1e-12), (s, alpha, c.x)
            assert c.status["polish"] is True, (s, alpha)
    # 2e14 with x ≤ 1 (z* = (1, 2)): tolerances in the scale of the large
    # terms (10·n·eps·s_u = 1.8 for a cell, 30·eps·‖b‖ = 1.3 for a row)
    # put y on its anchor 1.5 and missed x + y = 3 by 0.5; every row,
    # cell and condition is now held to its own terms, also next to 1000
    # columns fixed at 0 (n = 1004) at 2e12
    kw = dict(C=A, b=np.array([3.0, 2e14]),
              bounds=[(0, 1), (0, None), (0, 0), (0, 3e14)])
    for alpha in (0.0, 0.35, 0.5, 0.9):
        c, msg = _warns(lambda: CLSP().solve(**kw, alpha=alpha))
        assert not msg and c.status["polish"] is True, (alpha, c.status)
        assert _close(c.x[:2], [1.0, 2.0], 1e-12), (alpha, c.x)
    kw = dict(C=np.hstack([A, np.zeros((2, 1000))]),
              b=np.array([3.0, 2e12]),
              bounds=[(0, 1), (0, None), (0, 0), (0, 3e12)] + [(0, 0)] * 1000)
    for alpha in (0.0, 0.5):
        c, msg = _warns(lambda: CLSP().solve(**kw, alpha=alpha))
        assert not msg and c.status["polish"] is True, (alpha, c.status)
        assert _close(c.x[:2], [1.0, 2.0], 1e-12), (alpha, c.x)
    # a zero column sum of a 2 × 3 table at α = 0 (A_k a truncated SVD of
    # rank 4): the simplex-like step was refused for noise of 1.7e-16 in
    # the row of the two cells fixed at 0, and the solver's 9.3e-13 off a
    # bound was kept; z* = (0, 2, 6, 0, 0, 2), unique
    c, msg = _warns(lambda: CLSP().solve(problem="ap", m=2, p=3,
                                         b=np.array([8.0, 2, 0, 2, 8]),
                                         bounds=(0, None), alpha=0.0))
    assert not msg and c.status["polish"] is True, c.status
    assert _close(c.x, [0, 2, 6, 0, 0, 2], 1e-12), c.x
    # a tiny α: the step's part (1 - α)/(2·α)·s, of 5e11 at α = 1e-12,
    # cancelled against the anchor (x3, x4 split by 1.8e-4); the tie of
    # the equal columns x3, x4 is now exact (z* = (7.5, 4, 3.75, 3.75))
    kw = dict(C=np.array([[1.0, 2, 1, 1, 0, 0, 0], [0, 2, 2, 2, 0, 0, 0],
                          [0, 0, 0, 0, 1, 2, 2]]),
              b=np.array([23.0, 23, 8246328410]),
              bounds=[(None, None), (0, 4)] + [(0, None)] * 5)
    for s in ({}, {"solver": "SCS"}):
        for alpha in (1e-12, 1e-8, 1e-6):
            c, msg = _warns(lambda: CLSP().solve(**kw, alpha=alpha, **s))
            assert not msg and c.status["polish"] is True, (s, alpha)
            assert _close(c.x[:4], [7.5, 4, 3.75, 3.75], 1e-12), (s, c.x)
    # 8.2e15: the clipped anchor missed both rows of 23 by 5.8 and was
    # returned as 'none (anchor feasible)', since every row was held only
    # to the floor 30·eps·‖b‖₂ = 55 (which also counted the row
    # 2·(x₂ + x₃ + x₄) = 23 as held at 0); every row is now held to its
    # own terms, and the least-squares solves of Step 1 are refined in the
    # rows (with OpenBLAS, zhat met the rows of 23 only to eps·L); z* is
    # (7.5, 4, 3.75, 3.75) for every α > 0 and every L
    kw["b"] = np.array([23.0, 23, 8246328410e6])
    for alpha in (0.35, 1.0):
        c, msg = _warns(lambda: CLSP().solve(**kw, alpha=alpha))
        assert not msg and c.status["final"] == "optimal", (alpha, c.status)
        assert c.status["solver"] != "none (anchor feasible)", alpha
        assert _close(c.x[:4], [7.5, 4, 3.75, 3.75], 1e-12), (alpha, c.x)
        assert _close(kw["C"][:2] @ c.zhat, [23.0, 23.0], 1e-12), c.zhat
    # from a verified point that is not optimal (as in the next test, at
    # α = 0.5), the polish reaches z* = (0.5, 2.25)
    kw     = dict(C=np.array([[1.0, 2.0]]), b=np.array([5.0]),
                  bounds=[(0, 0.5), (0, None)], alpha=0.5)
    y      = _in_y(kw, [0.0, 2.5])
    solve  = cp.Problem.solve
    def wrong(self, *args, **kwargs):                  # verified, not optimal
        out                       = solve(self, *args, **kwargs)
        self.variables()[0].value = y
        return out
    c, msg = _patched(cp.Problem, "solve", wrong,
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert not msg and c.status["polish"] is True
    assert _close(c.x, [0.5, 2.25], 1e-13)

def test_step2_polish_rejected():
    kw     = dict(C=np.array([[1.0, 2.0]]), b=np.array([5.0]),
                  bounds=[(0, 0.5), (0, None)], alpha=1.0)
    y      = _in_y(kw, [0.0, 2.5])
    solve  = cp.Problem.solve
    def wrong(self, *args, **kwargs):                  # verified, not optimal
        out                       = solve(self, *args, **kwargs)
        self.variables()[0].value = y
        return out
    c, msg = _patched(cp.Problem, "solve", wrong,
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert not msg and c.status["final"] == "optimal"
    # active-set polish: KKT signs fail; the exact polish then repairs it
    assert c.status["polish"] is True and _close(c.x, [0.5, 2.25], 1e-13)

def test_ttest_constant_b():
    c = CLSP().solve(C=np.ones((1, 2)), M=np.eye(2), b=np.ones(3))
    for kw in ({}, {"partial": True}, {"simulate": True},
               {"simulate": True, "partial": True}):
        t, w = _warns_all(lambda: c.ttest(sample_size=5, seed=1, **kw))
        assert len(w) == 1 and w[0][0] is RuntimeWarning, f"{kw}: {w}"
        assert "not finite" in w[0][1]                 # no numpy warnings
        assert all(np.isnan(t[k]) for k in ("p_one_left", "p_one_right",
                                            "p_two_sided")), f"{kw}"
        assert np.isinf(t["nrmse"])

def test_ttest_right_tail():
    # p_one_right was 1 − p_one_left, which is 0.0 for a large t (here
    # t = 12.9 and P(T ≥ t) = 5.6e-37; found in an external review)
    c = CLSP().solve(C=[[1, 1, 1], [.2, -.1, -.1]], b=[3, .6],
                     bounds=(0, 4), rcond=.2)
    t = c.ttest(sample_size=2000, seed=8)
    assert 0.0 < t["p_one_right"] < 1e-30
    assert np.isclose(t["p_two_sided"], 2 * t["p_one_right"], rtol=1e-9)
    assert np.isclose(t["p_one_left"], 1.0)

# 20. Verification of the clipped anchor and soft zero-diagonal rows
def test_step2_clipped_anchor_verified():
    # zhat0 ≈ (1/c0, ·) is within tol of the bound x1 = 0, but clipping
    # it to 0 costs c0 · 1/c0 = 1 in the fit: the shortcut must not apply
    for c0 in (1e8, 1e9, 1e12):
        kw = dict(C=np.array([[c0, 1.0]]), b=np.array([1.0]),
                  bounds=[(0.0, 0.0), (None, None)])
        for alpha in (0.0, 0.5, 1.0):
            c, w = _warns_all(lambda: CLSP().solve(alpha=alpha, **kw))
            s    = c.status
            assert s["solver"] != ANCHOR, f"{c0}, {alpha}"
            assert s["eq_error"] <= s["tol_v"] and c.residual <= s["tol_v"]
            assert s["final"].startswith("fallback") == bool(w), f"{s}, {w}"
            assert _close(c.x, [0.0, 1.0], 2e-4)       # zhat = (0, 1)

def test_zero_diagonal_rows_kept():
    # x11 = 3 (M) and x11 = 0 (zero diagonal) are both least-squares rows
    b = np.array([2.0, 2.0, 2.0, 2.0, 3.0])
    c = CLSP().solve(problem="ap", b=b, M=np.eye(4)[[0]], m=2, p=2,
                     zero_diagonal=True)
    assert c.A.shape[0] == 4 + 1 + 2
    # ‖r‖² = 5.4
    assert _close(c.x, [[1.2, 1.1], [1.1, 0.6]], 1e-9)
    c = CLSP().solve(problem="ap", b=np.r_[b, 1.0], M=np.eye(4)[[0, 0]],
                     m=2, p=2)                         # repeated rows kept
    d = CLSP().solve(problem="ap", b=np.r_[b[:4], 2.0 * np.sqrt(2)],
                     M=np.sqrt(2) * np.eye(4)[[0]], m=2, p=2)
    assert c.A.shape[0] == 6 and _close(c.x, d.x, 1e-9)

def test_dimensions_whole_numbers():
    # m, p, i and j must be positive whole numbers (as in rclsp 3.0.0)
    for kw in (dict(m=2.9), dict(p=2.5), dict(i=1.9), dict(j=0),
               dict(m=-2), dict(m=np.nan), dict(p=np.inf), dict(m=True),
               dict(m="2"), dict(m=[2])):
        try:
            CLSP().solve(**({"problem": "ap", "b": np.full(4, 2.0),
                             "m": 2, "p": 2} | kw))
        except CLSPError as e:
            assert "must be a positive whole number" in str(e), f"{kw}"
        else:
            raise AssertionError(f"no CLSPError for {kw}")
    for m, p in ((2, 2), (np.int64(2), 2.0)):          # whole floats accepted
        c = CLSP().solve(problem="ap", b=np.full(4, 2.0), m=m, p=p)
        assert c.x.shape == (2, 2) and isinstance(c.spec["p"], int)

def test_unit_rescaling():
    # rescaling C and b by a common factor leaves the problem unchanged:
    # the bounded estimate must not stop at a bound because the gradient
    # is small in absolute terms (min_{0 ≤ x ≤ 2} (1e-4·x - 1e-4)²: x = 1)
    for s in (1e-2, 1e-4, 1e-6, 1e-8):
        c = CLSP().solve(C=np.array([[s]]), b=np.array([s]), bounds=(0, 2))
        assert _close(c.x, [[1.0]], 1e-9), f"s = {s}: x = {c.x.ravel()}"
        assert c.status["step1"] == "converged"
    rng = np.random.default_rng(7)
    for k in range(3):                                 # unique: BVLS reference
        C   = rng.normal(size=(8, 4))
        b   = C @ rng.normal(size=4) + 0.1 * rng.normal(size=8)
        ref = lsq_linear(C, b, bounds=(0, 1), method="bvls", tol=1e-14).x
        for s, a in itertools.product((1e-4, 1e-6), (0.0, 0.5, 1.0)):
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                c = CLSP().solve(C=s * C, b=s * b, bounds=(0, 1), alpha=a)
            assert _close(c.zhat, ref.reshape(-1, 1), 1e-6), f"{k} {s} {a}"
            assert _close(c.x, ref.reshape(-1, 1), 1e-6), f"{k} {s} {a}"
    rng = np.random.default_rng(11)
    for k in range(3):                                 # non-unique: Step 2
        C = rng.normal(size=(4, 7))
        b = C @ rng.normal(size=7) + 0.2 * rng.normal(size=4)
        for a in (0.0, 0.5, 1.0):
            ref = CLSP().solve(C=C, b=b, bounds=(-0.5, 0.5), alpha=a).x
            for s in (1e-4, 1e-6):
                c = CLSP().solve(C=s * C, b=s * b, bounds=(-0.5, 0.5),
                                 alpha=a)
                assert _close(c.x, ref, 1e-5), f"{k} {a} {s}"

def test_unit_rescaling_zero_rhs():
    # homogeneous system with b = 0: min (s·(x1 - x2))², 1 ≤ x1 ≤ 2,
    # 0 ≤ x2 ≤ 2 has the Step 2 solution (1, 1) for every α and s ≠ 0
    # (Step 2 returned (1, 0) as 'optimal' for small s)
    for s, a in itertools.product((1.0, 1e-4, 1e-8, 1e-10, 1e-12, 1e-14),
                                  (0.0, 0.5, 1.0)):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            c = CLSP().solve(C=np.array([[s, -s]]), b=np.array([0.0]),
                             bounds=[(1, 2), (0, 2)], alpha=a)
        assert _close(c.zhat, [[1.0], [1.0]], 1e-6), f"{s} {a}"
        assert _close(c.x, [[1.0], [1.0]], 1e-6), f"{s} {a}"

def test_rcond_tolerance_validation():
    # a NaN cutoff discarded every singular value (x = 0, 'optimal')
    for v in (np.nan, np.inf, -1e-3, 1.0, 2.0, "1e-4", [1e-4]):
        try:
            CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]), rcond=v)
        except CLSPError as e:
            assert "rcond must be" in str(e), f"{v!r}"
        else:
            raise AssertionError(f"no CLSPError for rcond={v!r}")
    for v in (np.nan, np.inf, 0.0, -1e-8, True, "1e-8"):
        try:
            CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]), tolerance=v)
        except CLSPError as e:
            assert "tolerance must be" in str(e), f"{v!r}"
        else:
            raise AssertionError(f"no CLSPError for tolerance={v!r}")
    for v in (True, False, np.False_, 0.0, 1e-4):
        c = CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]), rcond=v)
        assert _close(c.x, [[1.0], [2.0]], 1e-9), f"{v!r}"
    # a Fraction
    c = CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]),
                     tolerance=Fraction(1, 10 ** 12),  # tolerance gave
                     rcond=Fraction(1, 10 ** 6))       # a TypeError
    assert type(c.tolerance) is float and type(c.rcond) is float
    assert _close(c.x, [[1.0], [2.0]], 1e-9)

def _rescaled_cases():
    rng   = np.random.default_rng(3)
    cases = []
    for k in range(4):
        p = 2 + k % 3
        cases.append((rng.normal(size=(2, p)), np.array([[1.0], [0.0]]),
                      rng.normal(size=(4, p)), 2 * rng.normal(size=6)))
    return cases

def test_unit_rescaling_signed_slacks():
    # a common factor s on C, S, M and b leaves x unchanged: the bound
    # tolerances of Step 1 and Step 2, the Step 2 variables and the
    # residual-sign cutoff of r > 1 follow the scale of the problem (with
    # absolute floors, x changed by up to 0.95 at s = 1e-9 and Step 1 did
    # not converge with scale=True); r > 1 is unit-invariant with
    # scale=True only, since Q = diag(-sign(e)) has unit entries
    for k, (C, S, M, b) in enumerate(_rescaled_cases()):
        for r, sc in ((1, False), (1, True), (2, True)):
            for alpha in (0.0, 1.0):
                kw  = dict(problem="cmls", r=r, scale=sc, alpha=alpha,
                           slack_sign=True, bounds=(0, None))
                ref = _warns(lambda: CLSP().solve(C=C, S=S, M=M, b=b,
                                                  **kw))[0]
                for s in (1e-12, 1e-6, 1e4):
                    c, msg = _warns(lambda: CLSP().solve(
                                        C=s * C, S=s * S, M=s * M, b=s * b,
                                        **kw))
                    tag = f"case {k}, r={r}, scale={sc}, α={alpha}, s={s}"
                    assert not msg, f"{tag}: {msg}"
                    assert c.status["step1"] == "converged", tag
                    assert _close(c.x, ref.x,
                                  1e-6 * max(1.0, np.max(np.abs(ref.x)))), tag

def test_input_types_and_errors():
    # lists and tuples are accepted as arrays; malformed inputs raise a
    # CLSPError instead of an AttributeError, ValueError or TypeError
    ref = CLSP().solve(C=np.eye(2), b=np.array([1.0, 2.0]))
    for C, b in (([[1, 0], [0, 1]], [1, 2]), (np.eye(2), (1.0, 2.0)),
                 (np.eye(2), np.array([[1.0], [2.0]]))):
        assert _close(CLSP().solve(C=C, b=b).x, ref.x, 1e-12)
    # 1 × 1
    assert _close(CLSP().solve(C=2.0, b=1.0).x, [[0.5]], 1e-12)
    bad = [(dict(C="ab", b=[1, 2]), "C must be a numeric"),
           (dict(C=[1.0, 2.0], b=[1.0]), "C must be a 2-D array"),
           (dict(C=np.eye(2), S=[1.0, 0.0], b=[1, 2]),
                                                    "S must be a 2-D array"),
           (dict(C=[[1, 2], [3]], b=[1, 2]), "C must be a numeric"),
           (dict(C=np.ones((2, 2, 2)), b=[1, 2]), "C must have at most 2"),
           (dict(C=np.eye(2), b="xy"), "b must be a numeric"),
           (dict(C=np.eye(2), b=np.ones((2, 2))), "b must have at most 1"),
           (dict(C=np.eye(2), b=[1, 2], r="a"), "refinement iterations"),
           (dict(C=np.eye(2), b=[1, 2], r=1.5), "refinement iterations"),
           (dict(C=np.eye(2), b=[1, 2], Z="a"), "Z must be a numeric"),
           (dict(C=np.eye(2), b=[1, 2], iteration_limit=0),
                                                    "iteration_limit must"),
           (dict(C=np.eye(2), b=[1, 2], iteration_limit="a"),
                                                    "iteration_limit must")]
    for kw, text in bad:
        try:
            CLSP().solve(**kw)
        except CLSPError as e:
            assert text in str(e), f"{kw}: {e}"
        else:
            raise AssertionError(f"no CLSPError for {kw}")
    for f, text in ((lambda: CLSP().corr(), "corr() requires a fitted"),
                    (lambda: CLSP().ttest(), "ttest() requires a fitted")):
        try:
            f()
        except CLSPError as e:
            assert text in str(e), str(e)
        else:
            raise AssertionError(f"no CLSPError: {text}")

A_LOOSE = np.array([[3.0, 2.0, 2.0, -2.0], [-3.0, 3.0, -3.0, 2.0]])
B_LOOSE = np.array([2.0, -1.0])

def _step2_reference(A, b, u0, lo, hi, alpha):
    """Optimal objective of the Step 2 program, solved directly (for a
    consistent system of full row rank, w* = b)."""
    z = cp.Variable(A.shape[1])
    d = z - u0
    p = cp.Problem(cp.Minimize((1 - alpha) * cp.norm1(d) +
                               alpha * cp.sum_squares(d)),
                   [A @ z == b, z >= lo, z <= hi])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        p.solve(solver=cp.CLARABEL)
    return p.value

def test_step2_loose_bounds_optimal():
    # a loose bound (1e12) entered the scale s_u of the Step 2 variables:
    # the solution (of order 0.4) became 1e-13 in v = u / s_u, and an
    # objective of 1403.8 instead of 0.1762 was returned as 'optimal'
    for hi in (1e12, 2.0):
        for alpha in (0.0, 0.5, 1.0):
            c, msg = _warns(lambda: CLSP().solve(C=A_LOOSE, b=B_LOOSE,
                                                 bounds=(0, hi), alpha=alpha))
            d   = c.x.ravel() - c.zhat0.ravel()
            obj = (1 - alpha) * np.abs(d).sum() + alpha * (d ** 2).sum()
            ref = _step2_reference(A_LOOSE, B_LOOSE, c.zhat0.ravel(), 0.0,
                                   2.0, alpha)         # x < 0.4: hi inactive
            tag = f"hi={hi:g}, α={alpha}: {obj} vs {ref}"
            assert (not msg and
                    not c.status["final"].startswith("fallback")), tag
            assert abs(obj - ref) <= 1e-5 * max(1.0, ref), tag
            assert np.min(c.x) >= 0.0
            # within tol_v of A z = b: the rows passed to the solver are
            # divided by f = ‖b‖₂ = 2.24 (Lasso: 1.1e-9, before 9.4e-10)
            assert _close(A_LOOSE @ c.x, B_LOOSE, 1e-5 if hi > 2 else 5e-9)

def test_step2_objective_not_worse_than_zhat():
    # zhat is feasible for the Step 2 program, so a solver result with a
    # larger objective is rejected (retry, then fallback with a warning)
    kw     = dict(C=np.ones((1, 3)), b=np.array([1.0]),
                  bounds=[(0, None), (0, None), (0.5, None)], alpha=1.0)
    y      = _in_y(kw, [0.5, 0.0, 0.5])
    solve  = cp.Problem.solve
    def worse(self, *args, **kwargs):                  # feasible, not minimal
        out                       = solve(self, *args, **kwargs)
        self.variables()[0].value = y
        return out
    c, msg = _patched(cp.Problem, "solve", worse,
                      lambda: _warns(lambda: CLSP().solve(**kw)))
    assert c.status["final"].startswith("fallback: objective"), c.status
    assert any("exceeds that of zhat" in m for m in msg), msg
    assert _close(c.x, [0.25, 0.25, 0.5], 1e-8)        # zhat
    c = CLSP().solve(**kw)                             # unpatched: optimal
    assert c.status["final"] == "optimal" and _close(c.x, [0.25, 0.25, 0.5],
                                                    1e-6)

def test_bvls_short_column():
    # C = [1, -1e-9], b = -1, 0 <= x <= 1e12: the raw gradient of x2 at
    # (0, 0) is only 1e-9 (below tol_g), yet x2 = 1e9 fits b exactly; the
    # column-weighted KKT check releases x2 (found in an external review)
    C = np.array([[1.0, -1e-9]])
    ref = lsq_linear(C, np.array([-1.0]), bounds=(0, 1e12), method="bvls",
                     tol=1e-13).x
    assert _close(ref, [0.0, 1e9], 1e-3)
    for s in (1.0, 1e-6, 1e4):
        for sc in (False, True):
            c, msg = _warns(lambda: CLSP().solve(C=s * C, b=np.array([-s]),
                                                 bounds=(0, 1e12), scale=sc,
                                                 final=False))
            tag = f"s={s}, scale={sc}"
            assert not msg and c.status["step1"] == "converged", tag
            assert _close(c.zhat.ravel() / [1.0, 1e9], [0.0, 1.0], 1e-9), tag
            assert c.residual <= 1e-12 * s, tag
    c = CLSP().solve(C=C, b=np.array([-1.0]), bounds=(0, 1e12), alpha=1.0)
    assert c.status["final"] == "optimal" and c.residual < 1e-12

def test_control_validation():
    # malformed options raised NumPy's ValueError or AttributeError, or
    # were accepted (cond_tolerance = NaN gave kappaA = NaN)
    bad = [(dict(cond_tolerance="bad"), "cond_tolerance must be"),
           (dict(cond_tolerance=np.nan), "cond_tolerance must be"),
           (dict(cond_tolerance=1.5), "cond_tolerance must be"),
           (dict(scale=np.zeros((2, 2))), "scale must be None, True"),
           (dict(final=np.zeros(2)), "final must be None, True"),
           (dict(slack_sign="yes"), "slack_sign must be None"),
           (dict(zero_diagonal=2), "zero_diagonal must be"),
           (dict(problem=[]), "problem must be a string"),
           (dict(r=1j), "refinement iterations")]
    for kw, text in bad:
        try:
            CLSP().solve(C=[[1.0, 1.0]], b=[1.0], **kw)
        except CLSPError as e:
            assert text in str(e), f"{kw}: {e}"
        else:
            raise AssertionError(f"no CLSPError for {kw}")
    c = CLSP().solve(C=[[1.0, 1.0]], b=[1.0], cond_tolerance=1e-10,
                     scale=np.True_, final=1)
    assert np.isfinite(c.kappaA)
    # ValueError, and "no" printed
    for d in (np.array([True, False]), np.array([]),
              np.nan, "no", None, 2, 1.0):
        try:
            c.summary(display=d)
        except CLSPError as e:
            assert "display must be True or False" in str(e)
        else:
            raise AssertionError(f"no CLSPError for display={d!r}")
    assert isinstance(c.summarize(display=np.False_), dict)

def test_complex_empty_and_malformed_inputs():
    # complex data were made real (with a ComplexWarning), empty bounds
    # meant "no bounds", and other inputs leaked NumPy exceptions (found in
    # an external review)
    I2  = np.eye(2)
    fit = lambda: CLSP().solve(C=I2, b=[1.0, 2.0])
    cvm = lambda: CLSP().solve(C=I2, M=np.tile(I2, (3, 1)), b=[1.0, 2.0] * 4)
    # 0-D: TypeError from len()
    bad = [(lambda: CLSP().solve(C=I2, b=np.array([1 + 2j, 3 + 4j])),
            "b must be real, not complex"),
           (lambda: CLSP().solve(C=[[1j, 0], [0, 1]], b=[1, 2]),
            "C must be real, not complex"),
           (lambda: CLSP().solve(C=I2, b=[1, 2], bounds=np.array([0j, 1])),
            "bounds must be real"),
           (lambda: CLSP().solve(C=I2, b=[-1, 2], bounds=[]),
            "non-empty sequence"),
           (lambda: CLSP().solve(C=I2, b=[1, 2], bounds=np.zeros((2, 2, 2))),
            "1 or 2 dimensions"),
           (lambda: CLSP().solve(C=I2, b=[1, 2], bounds=np.array(1.0)),
            "1 or 2 dimensions"),
           (lambda: CLSP().solve(C=I2, b=[1, 2], bounds=np.array(1j)),
            "1 or 2 dimensions"),
           (lambda: CLSP().solve(C=I2, b=[10 ** 400, 2]),
            "b must be a numeric array"),
           # cast with a ComplexWarning; OverflowError; zhat failed
           (lambda: CLSP().solve(C=I2, b=[1, 2],
                                 bounds=[(0, np.complex128(2 + 7j))]),
            "bounds must be real"),
           (lambda: CLSP().solve(C=I2, b=[1, 2], bounds=[(0, 10 ** 400)]),
            "within the float range"),
           (lambda: CLSP().solve(C=I2, b=[1, 2], bounds=(np.inf, None)),
            "lo ≤ hi"),
           (lambda: fit().solve(b="bad"), "b must be a numeric"),
           (lambda: fit().solve(b=[1j, 1]), "b must be real"),
           (lambda: fit().ttest(seed="bad"), "seed must be None"),
           (lambda: fit().ttest(seed=True), "seed must be None"),
           (lambda: fit().ttest(distribution=42), "Unsupported distrib"),
           (lambda: fit().ttest(simulate="no"), "simulate must be True"),
           (lambda: fit().corr(reset="no"), "reset must be True"),
           (lambda: cvm().cv_alpha(folds=2, seed="bad"), "seed must be None"),
           (lambda: cvm().cv_alpha(folds=2, refit="no"), "refit must be True")]
    for f, text in bad:
        try:
            _warns(f)
        except CLSPError as e:
            assert text in str(e), f"{text}: {e}"
        else:
            raise AssertionError(f"no CLSPError: {text}")

A_NEARSING = np.array([                                # σ_min = 8.8e-8
    [ 0.61935309407138261, -1.2167924083453727, -1.5246362518247628e-07],
    [-0.82568769889839921,  0.91973652525788208, -1.149183801246941e-07],
    [-0.87276404813213915,  0.6583360870885584, -9.6840414280791149e-08]])
B_NEARSING = np.array([-0.7626075298656968, 0.49589843989378335,
                        0.67571592094344679])

def test_step2_error_in_solution_units():
    # the unique solution is (0, 0.66266, 0); Step 2 moved x3 to 1.98
    # (α = 0) along the singular value 8.8e-8, which changes A_k·z by only
    # 1.7e-7, and returned 'optimal'; the equality error is now also
    # checked in the units of z, ‖A_k⁺(A_k·z − w*)‖₂ ≤ tol_v (found in an
    # external review)
    for alpha in (0.0, 0.5, 1.0):
        c, msg = _warns(lambda: CLSP().solve(C=A_NEARSING, b=B_NEARSING,
                                             bounds=(0, 2), alpha=alpha))
        assert _close(c.x, [0.0, 0.66265959, 0.0], 1e-6), f"α={alpha}"
        assert (c.status["final"].startswith("fallback")) == bool(msg)
    c = CLSP().solve(C=A_NEARSING, b=B_NEARSING, bounds=(0, 2), alpha=1.0)
    assert c.status["final"] == "optimal"

# columns 1 and 6 of A_TWIN are identical; x1 = 0.25 and x6 <= 1e12
A_TWIN = np.array([[-1.319748979271921,  -1.0201641566085806,
                    -0.2866763834297786, -0.8988931919207235,
                    -1.2593320600379818, -1.319748979271921],
                   [ 1.9816536866094352,  0.3499935699115354,
                    -1.3834283906635385,  0.5995160208189638,
                    -0.4197290389705015,  1.9816536866094352],
                   [-1.2494959662117544,  1.1949151241897005,
                     0.0837769092022445, -0.33798540282345535,
                     1.1426740595568101, -1.2494959662117544],
                   [ 1.6895758580800802,  1.5622088249539394,
                    -0.6978104151834387, -0.9850255183975165,
                     0.6202994301282763,  1.6895758580800802]])
B_TWIN = np.array([-0.8172310412556023,  0.7223854800001627,
                   -0.8807337799501674, -0.03245072305144848])
# the last column of A_WEAK is of order 1e-6; the feasible set is a point
A_WEAK = np.array([[-0.41811439069407585, 1.7445990244100706,
                    -1.497580312956893,   1.2399499671335357,
                    -0.21777532141133146, 7.411881327721536e-07],
                   [ 1.92272520175798,   -0.23071664171379133,
                    -2.0135264796754604, -0.19168459898029142,
                    -1.0581011421657343,  1.1918381848341519e-06],
                   [ 1.1934827444383267, -0.8990241536514977,
                     0.9000114591501888,  0.7136959510878421,
                    -1.3521806353176822, -1.0959295289641297e-06],
                   [ 0.9680897109976186,  0.6499385373146537,
                    -0.13851095400147087, 0.7754552756968945,
                     0.7863263777577351, -1.6773274780700297e-06]])
B_WEAK = np.array([-0.15742872678687195, 1.1226438151998286,
                    0.6266721454332336, -1.1153888047900817])

def test_step2_loose_bound_and_weak_column():
    # an upper bound of 1e12, inactive at every minimizer, degraded
    # CLARABEL: objective 0.0344529 instead of 0.0343947 (α = 0.2),
    # reported as 'optimal'; ECOS (the Lasso solver before) returned
    # x6 = 1.99833 instead of 2 on a column of order 1e-6 (found in an
    # external stress test)
    bounds = [(0.25, 0.25)] + [(-0.5, 2.0)] * 4
    c      = CLSP().solve(C=A_TWIN, b=B_TWIN, alpha=0.2,
                          bounds=bounds + [(-0.5, 1e12)])
    a      = c.zhat0.ravel()                           # the anchor
    ref    = a.copy()
    ref[0], ref[5] = 0.25, a[5] - (0.25 - a[0])        # feasible: equal cols
    f = lambda z: 0.8 * np.sum(np.abs(z - a)) + 0.2 * np.sum((z - a)**2)
    assert c.status["final"] == "optimal"
    assert f(c.x.ravel()) <= f(ref) + 1e-9 and _close(c.x, ref, 1e-6)
    c = CLSP().solve(C=A_WEAK, b=B_WEAK, alpha=0.0,
                     bounds=bounds + [(-0.5, 2.0)])
    assert c.status["final"] == "optimal" and c.status["solver"] == "CLARABEL"
    assert abs(c.x[5, 0] - 2.0) < 1e-6 and _close(c.x, c.zhat, 1e-6)

def test_elastic_net_units_documented():
    # the README (Limitations) states that 0 < α < 1 depends on the units of
    # x, while α = 0 and α = 1 do not: x1 / s for b and the bounds times s
    x1 = lambda alpha, s: CLSP().solve(C=A_LOOSE, b=s * B_LOOSE,
                                       bounds=(0, 2 * s),
                                       alpha=alpha).x[0, 0] / s
    for alpha, ref in ((0.0, 0.3956), (1.0, 0.3492)):
        assert all(abs(x1(alpha, s) - ref) < 1e-4 for s in (0.01, 1, 100))
    assert abs(x1(0.5, 1) - 0.3956) < 1e-4             # the Lasso estimate
    assert abs(x1(0.5, 100) - 0.3502) < 1e-4           # close to Ridge

def test_huge_and_ragged_controls():
    # integers too large for a float, ragged candidates and a non-string
    # problem passed to canonize() leaked NumPy or Python exceptions
    base = lambda: CLSP().solve(C=np.eye(2), M=np.tile(np.eye(2), (3, 1)),
                                b=[1.0, 2.0] * 4, bounds=(0, 3))
    bad  = [(lambda: base().canonize(C=np.eye(2), b=[1, 2], problem=[]),
             "problem must be a string"),
            (lambda: base().cv_alpha(alphas=[[0], [0.5, 1]]),
             "alphas must be a sequence"),
            (lambda: base().cv_alpha(folds=10 ** 400), "folds must be"),
            (lambda: base().ttest(sample_size=10 ** 400),
             "sample_size must be"),
            (lambda: CLSP().solve(C=np.eye(2), b=[1, 2], rcond=10 ** 400),
             "rcond must be"),
            (lambda: CLSP().solve(C=np.eye(2), b=[1, 2],
                                  tolerance=10 ** 400), "tolerance must be"),
            (lambda: CLSP().solve(C=np.eye(2), b=[1, 2], r=10 ** 400),
             "refinement iterations")]
    for f, text in bad:
        try:
            _warns(f)
        except CLSPError as e:
            assert text in str(e), f"{text}: {e}"
        else:
            raise AssertionError(f"no CLSPError: {text}")
    # folds > M rows
    r, _ = _warns(lambda: base().cv_alpha(folds=10 ** 6))
    assert not r["informative"] and "fewer M rows" in r["reason"]

def test_cv_alpha_rounding_ties():
    # M = W·C: every α predicts the held-out rows exactly, and the mean
    # RMSEs differ only by rounding (1e-16 to 1e-9); with a tie threshold
    # relative to an RMSE of ~0, this was reported as informative
    rng = np.random.default_rng(5)
    C   = rng.normal(size=(2, 4))
    W   = rng.normal(size=(6, 2))
    b_C = C @ np.array([1.0, 0.5, 0.0, 2.0])
    c   = CLSP().solve(C=C, M=W @ C, b=np.r_[b_C, W @ b_C], bounds=(0, None))
    r, msg = _warns(lambda: c.cv_alpha(folds=2, seed=71))
    assert np.nanmax(r["cv_rmse_mean"]) < 1e-6
    assert not r["informative"] and r["best"] == 1.0
    assert any("same predictions" in m for m in msg)

def _raises(func, text):
    """Assert that func() raises a CLSPError whose message contains text."""
    try:
        func()
    except CLSPError as e:
        assert text in str(e), f"{text!r} not in {e}"
    else:
        raise AssertionError(f"no CLSPError ({text!r})")

A_UNIT = np.array([[-0.741969662134379,   -2.869942022614988,
                     0.37524254100552845, -0.7750566908269465,
                     1.4153575632783801,  -0.7419696621488822],
                   [ 1.174423909942914,    1.2880655000223125,
                    -0.5835881146409665,   0.66906665378994,
                    -1.8059453661398224,   1.1744239099314642],
                   [-1.1129796973984531,  -0.2218444242755765,
                    -1.74251333984986,     1.0456019131155418,
                     1.465581463816146,   -1.112979697400477],
                   [-0.6029957115375566,   0.6966606286022076,
                     1.035658814097594,    0.8544780184133662,
                     0.9157246626129039,  -0.6029957115441571],
                   [-0.14354514753494238, -0.4146175619282584,
                    -1.1293449670256432,  -2.22130300070139,
                     0.847034249411099,   -0.14354514754175707]])
B_UNIT = np.array([0.04003122216483584, -0.2634391995388381,
                   0.5092753047914088,   0.8258035897713099,
                  -0.20300842542200964])

def test_large_units_step1():
    # C and b in units of 1e9: the bound tolerance tolerance·max|b| was
    # 44.7 for a box of width 1.2, the violations were not detected, and
    # Step 1 returned (-0.3, -0.3, 0.9) with a squared residual of 9.25
    # instead of (-0.3, -0.3, -0.3), 4.21 (found in an external review)
    A = np.array([[2.0, 2.0, 1.0], [-1.0, -1.0, 0.0]])
    b = np.array([-3.0, 2.0])
    for s in (1.0, 1e6, 1e9, 1e12):
        c, msg = _warns(lambda: CLSP().solve(C=s * A, b=s * b,
                                             bounds=(-0.3, 0.9),
                                             rcond=1e-8, alpha=1))
        assert not msg and c.status["step1"] == "converged", (s, msg)
        assert _close(c.zhat, [-0.3, -0.3, -0.3], 1e-12), (s, c.zhat)

def test_large_units_step2():
    # C and b in units of 1e6: the equality rows of Step 2 were rescaled
    # only if small, and the solver returned 'optimal_inaccurate' with the
    # Ridge objective 0.5574 instead of 0.0936 (Lasso: 1.2212 instead of
    # 0.5739), which passed the verification (found in an external review)
    for alpha in (0.0, 0.5, 1.0):
        obj = []
        for s in (1.0, 1e3, 1e6, 1e9):
            c, msg = _warns(lambda: CLSP().solve(C=s * A_UNIT, b=s * B_UNIT,
                                                 bounds=(-0.3, 0.9),
                                                 rcond=1e-8, alpha=alpha))
            d   = c.z.ravel() - c.zhat0.ravel()
            obj += [(1 - alpha) * np.abs(d).sum() + alpha * (d ** 2).sum()]
            assert not msg and c.status["final"] == "optimal", (s, msg)
        assert np.ptp(obj) <= 1e-6, (alpha, obj)       # as for s = 1
    assert abs(obj[0] - 0.0935942435) <= 1e-8          # CVXPY, the same fiber

def test_general_dimensions_and_Q():
    # m, p of a general problem only shape x and were used unchecked (a
    # TypeError for "bad", a reshape ValueError for m = 3, 2 variables); a
    # Q without matching M rows raised numpy's concatenation ValueError
    kw = dict(C=np.eye(2), b=[1, 2])
    for bad, text in (({"m": "bad"}, "m must be a positive"),
                      ({"p": "bad"}, "p must be a positive"),
                      ({"m": 2.5}, "m must be a positive"),
                      ({"m": True}, "m must be a positive"),
                      ({"m": 3}, "do not match the 2 columns"),
                      ({"m": 2, "p": 2}, "do not match the 2 columns")):
        _raises(lambda: CLSP().solve(**kw, **bad), text)
    assert CLSP().solve(**kw, m=1, p=2).x.shape == (1, 2)
    assert CLSP().solve(**kw, m=2.0).x.shape == (2, 1)
    assert CLSP().solve(**kw, p=2).x.shape == (1, 2)
    _raises(lambda: CLSP().canonize(C=np.eye(2), b=[1, 2],
                                    Q=np.ones((2, 1))),
            "M and Q must have the same number of rows: 0 vs 2")

def test_corr_threshold_and_zero_b_bands():
    # a NaN threshold returned an empty correlogram, a string raised a
    # UFuncTypeError and a complex one was accepted; b = 0 gave NaN bands
    # (0·inf) with a RuntimeWarning
    c = CLSP().solve(C=np.eye(2), M=np.tile(np.eye(2), (3, 1)),
                     b=[1, 2] * 4, bounds=(0, 3))
    for bad in ("bad", np.nan, np.inf, 1 + 2j, [0.1], True, None):
        _raises(lambda: c.corr(threshold=bad),
                "threshold must be a finite number")
    assert len(c.corr(threshold=Fraction(0, 1))["constraint"]) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c = CLSP().solve(C=np.eye(2), b=[0, 0])
    assert np.all(c.z_lower == -np.inf) and np.all(c.z_upper == np.inf)
    assert np.all(c.x_lower == -np.inf) and np.all(c.x_upper == np.inf)

def test_Z_subspace_step2():
    # Z = diag(1, 0) with C, b in units of 1e12 and `scale`: the excluded
    # coordinate (a zero column of A·Z, d = 1) was free in Step 2, and the
    # solver noise in v = u / s_u, s_u = 5e11, gave x = (0.5, 0.3026) and
    # a residual of 1.97e11 instead of 5e11, reported as 'optimal' (found
    # in an external review); at unit 1, x_2 was 9.8e-10
    for s in (1.0, 1e6, 1e12):
        for alpha in (0.0, 0.5, 1.0):
            for scale in (False, True):
                c, msg = _warns(lambda: CLSP().solve(
                    C=s * np.array([[1.0, 1.0]]), b=[s], Z=np.diag([1, 0]),
                    bounds=[(0, 0.5), (0, 1)], scale=scale, alpha=alpha))
                assert not msg and c.status["final"] == "optimal", msg
                assert c.x[1, 0] == 0.0 and _close(c.x[0], [0.5], 1e-12)
                assert abs(c.residual - c.rho) <= 1e-12 * s, (s, alpha)
                assert c.zhat[1, 0] == 0.0 and c.zhat0[1, 0] == 0.0
    Z = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    c = CLSP().solve(C=[[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]], b=[1, 2], Z=Z,
                     alpha=0)                          # not diagonal: Z·z = z
    assert np.linalg.norm(Z @ c.z - c.z) <= 1e-14

def test_solver_masked_dates_and_canonize():
    # a list or an array of solvers raised numpy's or R's "truth value is
    # ambiguous"; a masked b used its hidden value (x = (99, 2)); dates were
    # used as days or seconds since 1970; canonize() accepted NaN and a b
    # with fewer rows than A (found in an external review)
    kw = dict(C=np.eye(2), b=[1, 2])
    for bad in (np.array(["OSQP", "CLARABEL"]), ["OSQP"], 5):
        _raises(lambda: CLSP().solve(**kw, solver=bad),
                "solver must be None or the name of a CVXPY solver")
    assert _close(CLSP().solve(**kw, solver=None).x, [[1], [2]], 1e-12)
    c = CLSP().solve(C=[[1.0, 1.0]], b=[1], bounds=[(0, 0.2), (0, None)],
                     alpha=1, solver="clarabel")       # as cp.CLARABEL
    assert c.status["solver"] == "CLARABEL" and c.status["final"] == "optimal"
    _raises(lambda: CLSP().solve(C=np.eye(2), b=np.ma.array([99.0, 2.0],
                                                            mask=[1, 0])),
            "b must not contain masked (missing) values")
    assert _close(CLSP().solve(C=np.eye(2), b=np.ma.array([1.0, 2.0])).x,
                  [[1], [2]], 1e-12)                   # no masked entry
    d = np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]")
    for b in (d, d.astype("datetime64[s]"), d - d[0]):
        _raises(lambda: CLSP().solve(C=np.eye(2), b=b),
                "b must be numeric, not a date or time")
    _raises(lambda: CLSP().solve(C=[d], b=[1]),
            "C must be numeric, not a date or time")
    _raises(lambda: CLSP().canonize(C=np.eye(2), b=[np.nan, 1]),
            "C, S, M, Q and b must be finite")
    _raises(lambda: CLSP().canonize(C=np.eye(2), b=[1]),
            "A has 2, but b has 1")

def test_nested_masks_dates_and_conversion():
    # a masked array or dates inside a list or an object array bypassed the
    # check of the outer object (x = (99, 2), (20454, 20455)), and a
    # failing __array__ raised its RuntimeError (found in an external
    # review)
    m = np.ma.array([99.0, 2.0], mask=[1, 0])
    o = np.empty(1, dtype=object)                      # an object array
    o[0] = m                                           # holding m
    for b in ([m], [np.ma.masked, 2.0], o):
        _raises(lambda: CLSP().solve(C=np.eye(2), b=b),
                "b must not contain masked (missing) values")
    _raises(lambda: CLSP().solve(C=[m, [0.0, 1.0]], b=[1, 2]),
            "C must not contain masked (missing) values")
    d = np.datetime64("2026-01-01")
    for b in (np.array([d, d], dtype=object), [d, 2], [[d], [2]],
              [datetime.date(2026, 1, 1), 2], [datetime.timedelta(1), 2],
              (datetime.datetime(2026, 1, 1), 2)):
        _raises(lambda: CLSP().solve(C=np.eye(2), b=b),
                "b must be numeric, not a date or time")
    class Broken:
        def __array__(self, *args, **kwargs):
            raise RuntimeError("array conversion failed")
    try:
        CLSP().solve(C=np.eye(2), b=Broken())
    except CLSPError as e:
        assert "could not be converted" in str(e)
        assert isinstance(e.__cause__, RuntimeError)   # the original cause
    else:
        raise AssertionError("no CLSPError")
    assert _close(CLSP().solve(C=[[np.float64(1), 0], [0, 1]],
                               b=(1, np.int64(2))).x, [[1], [2]], 1e-12)

def test_cyclic_inputs():
    # a list or object array that contains itself was walked forever by the
    # check of masks and dates (found in an external review); a list
    # repeated without a cycle is still accepted
    bad = []
    bad.append(bad)
    o = np.empty(1, dtype=object)
    o[0] = o
    t = [1.0]
    t.append([t])                                      # deeper cycle
    for b in (bad, o, t, [[1.0], bad]):
        _raises(lambda: CLSP().solve(C=np.eye(2), b=b),
                "b must not contain itself (a cyclic list or array)")
    _raises(lambda: CLSP().solve(C=[[1.0, 0.0], bad], b=[1, 2]),
            "C must not contain itself")
    a = [1.0, 0.0]
    assert _close(CLSP().solve(C=[a, [0.0, 1.0]], b=[a[0], a[0]]).x,
                  [[1], [1]], 1e-12)
    r = [1.0]
    assert _close(CLSP().solve(C=np.eye(2), b=[r, r]).x, [[1], [1]], 1e-12)

def test_polish_objective_and_empty_matrices():
    # the polish fixed u_3 and solved the free pair exactly, although its
    # columns differ by 1e-6: an error of 1.5e-7 in w (within tol_eq)
    # moved u_F by 0.3 along the near-null direction, and the worse point
    # (objective 0.36 instead of 0.27) passed the checks; with Accelerate,
    # a Ridge objective of 0.0936 became 0.557, reported as "optimal"
    from clsp.solver import _polish
    A  = np.array([[1.0, 1.0, 0.5], [1.0, 1.0 + 1e-6, 0.2]])
    u  = np.array([[0.1], [0.1], [0.5]])
    u0 = np.zeros((3, 1))
    sv = np.linalg.svd(A[:, :2])
    w  = A @ u + 1.5e-7 * sv[0][:, [1]]                # near-null direction
    lb, ub = np.array([-1, -1, 0.5]), np.array([1, 1, 0.5])
    z, polished = _polish(A, np.eye(2), w, u0, u, lb, ub, 1e-6, 1e-6, 1e-6,
                          1e-9)
    assert not polished and np.array_equal(z, u)
    z, polished = _polish(A, np.eye(2), A @ u, u0, u, lb, ub, 1e-6, 1e-6,
                          1e-6, 1e-9)                  # an exact w: accepted
    assert polished and _close(z, u, 1e-9)
    # the reported case: near-equal columns 1 and 6, x_5 at its bound
    C = np.array([[-0.741969662134379, -2.869942022614988,
                   0.37524254100552845, -0.7750566908269465,
                   1.4153575632783801, -0.7419696621488822],
                  [1.174423909942914, 1.2880655000223125,
                   -0.5835881146409665, 0.66906665378994,
                   -1.8059453661398224, 1.1744239099314642],
                  [-1.1129796973984531, -0.2218444242755765,
                   -1.74251333984986, 1.0456019131155418,
                   1.465581463816146, -1.112979697400477],
                  [-0.6029957115375566, 0.6966606286022076,
                   1.035658814097594, 0.8544780184133662,
                   0.9157246626129039, -0.6029957115441571],
                  [-0.14354514753494238, -0.4146175619282584,
                   -1.1293449670256432, -2.22130300070139,
                   0.847034249411099, -0.14354514754175707]])
    b = np.array([0.04003122216483584, -0.2634391995388381,
                  0.5092753047914088, 0.8258035897713099,
                  -0.20300842542200964])
    for k in (1.0, 1e3, 1e6):
        m = CLSP().solve(C=k * C, b=k * b, bounds=(-0.3, 0.9), alpha=1,
                         rcond=1e-8)
        f = float(np.sum((m.z - m.zhat0) ** 2))
        # CLARABEL value
        assert f <= 0.0935942435168 * (1 + 1e-6), (k, f)
        assert m.status["final"] == "optimal"
    # SciPy 1.13 (LAPACK) fails on empty matrices: emulated here
    la_real = clsp.solver.la
    class _LA:
        def __getattr__(self, name):
            f = getattr(la_real, name)
            if name not in ("svd", "pinv", "null_space"):
                return f
            def g(x, *args, **kwargs):
                if np.asarray(x).size == 0:
                    raise ValueError("Internal work array size computation "
                                     "failed: -10")
                return f(x, *args, **kwargs)
            return g
    clsp.solver.la = _LA()
    try:
        m = CLSP().solve(C=np.eye(2), b=[1, 2], bounds=(0, 0))
        assert np.array_equal(m.x, np.zeros((2, 1)))   # every bound active
        assert m.status["final"] == "optimal"
        m = CLSP().solve(C=np.eye(2), b=[1, 2], bounds=[(0, 0), (0, 3)])
        assert _close(m.x, [[0], [2]], 1e-8)
        m = CLSP().solve(M=np.eye(2), b=[1.0, 2.0])    # no C rows: kappaB
        assert _close(m.x, [[1], [2]], 1e-10)
    finally:
        clsp.solver.la = la_real

def test_empty_design_without_lapack_or_solver():
    # an empty canonical system (no rows or no columns) reaches neither
    # LAPACK (SciPy 1.13 failed in DGESDD) nor CVXPY (CVXPY 1.8.1 rejects an
    # empty Variable), both emulated here; Step 2 returns the anchor clipped
    # to the bounds, the exact minimizer of a separable objective (rclsp)
    la_real, var_real = clsp.solver.la, cp.Variable
    class _LA:
        def __getattr__(self, name):
            f = getattr(la_real, name)
            def g(x, *args, **kwargs):
                if np.asarray(x).size == 0:
                    raise ValueError("Internal work array size computation "
                                     "failed: -10")
                return f(x, *args, **kwargs)
            return g if callable(f) else f
    def var(shape=(), *args, **kwargs):
        if 0 in np.atleast_1d(shape):
            raise ValueError(f"Invalid dimensions {shape}.")
        return var_real(shape, *args, **kwargs)
    clsp.solver.la, cp.Variable = _LA(), var
    try:
        E = np.empty((0, 2))
        for a in (0.0, 0.5, 1.0):
            m, msg = _warns_all(lambda: CLSP().solve(
                C=E, b=[], alpha=a, bounds=[(1, 2), (-1, 0.5)]))
            assert not msg and m.status["final"] == "optimal"
            assert m.status["solver"] == "none (no equality rows)"
            # the anchor 0, clipped to the bounds
            assert np.array_equal(m.x.ravel(), [1.0, 0.0])
        for C, b in ((E, []), (np.empty((0, 0)), []),
                     (np.empty((2, 0)), [1.0, 2.0])):
            for final in (False, True):
                m, msg = _warns_all(lambda: CLSP().solve(C=C, b=b,
                                                         final=final))
                assert not msg and m.rank == 0 and np.all(m.z == 0)
                # sd(b) = 0
                assert np.isinf(m.nrmse) or C.shape[0] > 0
        _, msg = _warns_all(lambda: CLSP().solve(C=E, b=[]).summary())
        assert not msg                                 # ±inf bands: sd NaN
    finally:
        clsp.solver.la, cp.Variable = la_real, var_real
    m, msg = _warns_all(lambda: CLSP().solve(C=[[1.0, 2.0]], b=[5.0]))
    _, msg = _warns_all(lambda: (m.corr(), m.summary()))
    assert not msg and np.isnan(m.rmsa)                # one row: no pair

# 5.0.1: a failed refit, the cutoff of corr(), a surplus RHS entry, units
def test_failed_refit_keeps_model():
    m = CLSP().solve(C=[[1.0]], b=[2.0])
    before = {k: v for k, v in m.__dict__.items() if not callable(v)}
    _raises(lambda: m.solve(C=[[1.0]], b=[99.0], Z=[[2.0]]), "Z")
    assert np.array_equal(m.b, [[2.0]]) and np.allclose(m.z, [[2.0]])
    assert m.residual == 0.0 and m.status["final"] == before["status"]["final"]
    assert set(k for k, v in m.__dict__.items()
               if not callable(v)) == set(before)
    assert np.allclose(m.solve(b=[3.0]).z, [[3.0]])    # still usable

def test_corr_keeps_cond_tolerance():
    C = np.diag([1.0, 1e-8, 1e-10])
    m = CLSP().solve(C=C, b=np.ones(3), cond_tolerance=1e-6)
    assert m.cond_tolerance == 1e-6
    ref = [CLSP().solve(C=np.delete(C, i, 0), b=np.ones(2),
                        cond_tolerance=1e-6).kappaA - m.kappaA
           for i in range(3)]
    assert np.allclose(m.corr()["rmsa_dkappaA"], ref)
    assert CLSP().solve(C=C, b=np.ones(3)).cond_tolerance is None

def test_zero_diagonal_rhs_length():
    _raises(lambda: CLSP().solve(problem="ap", m=2, p=2,
                                 b=[1, 1, 1, 1, 999], zero_diagonal=True),
            "b must have 4 rows")
    m = CLSP().solve(problem="ap", m=2, p=2, b=[1, 1, 1, 1],
                     zero_diagonal=True)
    assert m.b.shape == (6, 1) and np.all(m.b[4:] == 0)

def test_bounded_fit_unit_invariant():
    rng = np.random.default_rng(5)
    C   = rng.random((4, 6))
    b   = C @ rng.random(6)
    ref = CLSP().solve(C=C, b=b, bounds=(0, None))
    for s in (1e-9, 1e9):
        m = CLSP().solve(C=C, b=b * s, bounds=(0, None))
        assert np.allclose(m.x / s, ref.x, atol=1e-8), s

def test_projector_absolute_tolerance():
    # |Z·Z − Z| ≈ 5e-6 > tolerance: rejected (numpy's rtol=1e-5 accepted it)
    try:
        CLSP().solve(C=[[1.0]], b=[1.0], Z=[[0.999995]], tolerance=1e-12)
    except CLSPError as e:
        assert "not symmetric and idempotent" in str(e)
    else:
        raise AssertionError("a non-idempotent Z was accepted")
    # a computed projector passes with the default tolerance
    P = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 2.0]])
    Z = P @ np.linalg.pinv(P)
    m = CLSP().solve(C=np.eye(3), b=[1.0, 2.0, 3.0], Z=Z)
    assert np.allclose(m.z.ravel(), Z @ [1.0, 2.0, 3.0])

# 5.1.0: small components next to large ones (componentwise KKT
# tolerances of the bounded Step 1, row check of the polish) and the
# settings of the diagnostic refits
def _rel_err(x, ref):
    """Largest error relative to each component (absolute for zeros)."""
    x, ref = np.ravel(x), np.ravel(ref)
    return float(np.max(np.abs(x - ref) / np.maximum(np.abs(ref), 1.0)))

def _cv_data():
    """README Example 5 data (replication 3): cv_alpha() is informative."""
    rng   = np.random.default_rng(7)
    X     = rng.uniform(0, 3, size=(4, 4))
    X[rng.random((4, 4)) < 0.3] = 0.0
    cells = rng.choice(16, size=8, replace=False)
    for _ in range(4):
        b = np.r_[X.sum(1), X.sum(0),
                  X.ravel()[cells] + 0.3 * rng.standard_normal(8)]
    return dict(problem="ap", m=4, p=4, M=np.eye(16)[cells], b=b,
                bounds=(0, None))

def test_redundant_bound_keeps_unique_table():
    # row totals = column totals = known diagonal = (S, 1, 1, 1): x ≥ 0
    # forces the off-diagonal cells to 0, so diag(d) is the only solution;
    # an upper bound of 2S excludes no feasible table (5.0.1: with (0, 2S)
    # the unit cells were 0, rho 3, 'converged'/'optimal')
    for S in (1e4, 1e8, 1e9):
        d = np.array([S, 1.0, 1.0, 1.0])
        A = np.vstack([_ap_matrix(4, 4), np.eye(16)[[0, 5, 10, 15]]])
        b = np.r_[d, d, d]
        z_ref, rho_ref = _bounded_ls(A, b, np.zeros(16), np.full(16, 2 * S))
        assert _rel_err(z_ref, np.diag(d)) < 1e-6 and rho_ref < 1e-6 * S
        t = max(1e-6, 1e-14 * S)                       # rounding of S
        for bounds in ((0, None), (0, 2 * S), (0, 1e3 * S)):
            m = CLSP().solve(problem="ap", m=4, p=4, M=np.eye(16)[[0, 5, 10,
                             15]], b=b, bounds=bounds)
            assert m.status["step1"] == "converged", (S, bounds)
            assert _rel_err(m.zhat, np.diag(d)) < t, (S, bounds)
            assert _rel_err(m.x, np.diag(d)) < t, (S, bounds)
            assert m.rho < 1e-6 * max(1.0, S * 1e-8), (S, bounds, m.rho)

def test_bvls_release_small_component():
    # C = I₂, b = (1e8, 1), 0 ≤ x ≤ 2e8: x₂ = 1 starts fixed at 0 with a
    # KKT violation of 1, below 5.0.1's tol_g = 1.49 (zhat (1e8, 0), rho 1)
    m = CLSP().solve(C=np.eye(2), b=[1e8, 1.0], bounds=(0, 2e8),
                     final=False)
    assert _rel_err(m.zhat, [1e8, 1.0]) < 1e-12
    assert _rel_err(m.x, [1e8, 1.0]) < 1e-12
    # a common rescaling of C and b leaves the estimate unchanged (5.0.1:
    # (6e7, 1) at c = 1, (6e7, 0) at c = 1e-6)
    for c in (1.0, 1e-6, 1e6):
        m = CLSP().solve(C=c * np.eye(2), b=c * np.array([6e7, 1.0]),
                         bounds=(0, 1.2e8), final=False)
        assert _rel_err(m.zhat, [6e7, 1.0]) < 1e-9, c

def test_bvls_clipped_component_fixed():
    # rows x₁ = -1, x₂ = 1, x₁ + x₂ = 0, x₃ = S, x ≥ 0: the least-squares
    # step gives x₁ = -1, within 5.0.1's tol_b at S ≥ 1e8; x₁ was clipped
    # but kept free, so x₂ stayed at 1 instead of 0.5 (rho 1.414 instead
    # of sqrt(1.5))
    C = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1.0]])
    for S in (1e6, 1e8, 1e9):
        b            = np.array([-1.0, 1.0, 0.0, S])
        z_ref, r_ref = _bounded_ls(C, b, np.zeros(3), np.full(3, np.inf))
        assert _rel_err(z_ref, [0.0, 0.5, S]) < 1e-9
        m = CLSP().solve(C=C, b=b, bounds=(0, None), final=False)
        assert m.status["step1"] == "converged", S
        assert _rel_err(m.zhat, [0.0, 0.5, S]) < 1e-9, (S, m.zhat.ravel())
        r = np.linalg.norm(b - C @ m.zhat.ravel())     # rho of Step 1
        assert abs(r - np.sqrt(1.5)) < 1e-9 and abs(r_ref - r) < 1e-9

def test_bvls_rounding_level_of_the_terms():
    # the rounding level of the gradient follows the terms of A·z - b,
    # ‖|A|·|z|‖₂ + ‖b‖₂: a large z₂ on a short column (x₁ - e·x₂ = -1
    # needs x₂ = 1/e) must not hide x₃ = β (‖A‖_F·‖z‖₂ would give 0)
    for e, beta in ((1e-9, 1e-6), (1e-12, 1e-3)):
        m = CLSP().solve(C=[[1.0, -e, 0.0], [0.0, 0.0, 1.0]],
                         b=[-1.0, beta], final=False,
                         bounds=[(0, 1e15), (0, 1e15), (0, 1)])
        assert m.status["step1"] == "converged", e
        assert abs(m.zhat[2, 0] - beta) < 1e-6 * beta, (e, m.zhat.ravel())
    # ... nor the fix of a clipped component: rows x₁ = -d, x₂ = d,
    # x₁ + x₂ = 0, x₃ = 1e8 and x₄ - 1e-12·x₅ = -1, x₄ ≤ 1 (x₂ = d / 2),
    # its three blocks split (by default) and solved whole (_SPLIT = inf)
    C = np.zeros((5, 5))
    C[[0, 1, 2, 2, 3, 4, 4], [0, 1, 0, 1, 2, 3, 4]] = [1, 1, 1, 1, 1, 1,
                                                       -1e-12]
    for split in (clsp.solver._SPLIT, np.inf):
        m = _patched(clsp.solver, "_SPLIT", split, lambda: CLSP().solve(
                     C=C, b=[-1e-3, 1e-3, 0.0, 1e8, -1.0], final=False,
                     bounds=[(0, None)] * 3 + [(0, 1), (0, None)]))
        assert m.status["step1"] == "converged", split
        assert abs(m.zhat[1, 0] - 5e-4) < 1e-9, (split, m.zhat.ravel())
    # no overflow of ‖b‖₂ above ~1e154 (f_j = tol_j = inf would accept
    # the start point as 'converged')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = CLSP().solve(C=np.eye(2), b=[1e155, 2e155], bounds=(0, 3e155),
                         final=False)
    assert _rel_err(m.zhat.ravel() / 1e155, [1.0, 2.0]) < 1e-12
    # rounding noise at the exact zeros of a table is clipped, not fixed
    # and solved again (one extra solve per zero cell would be 7–14×
    # slower)
    rng     = np.random.default_rng(20)
    X       = rng.integers(1, 50, (20, 20)).astype(float)
    X[rng.random((20, 20)) < 0.5] = 0.0
    n_ls, f = [0], clsp.solver._pinv
    def _count(x):
        n_ls[0] += 1
        return f(x)
    try:
        clsp.solver._pinv = _count
        m = CLSP().solve(problem="ap", m=20, p=20, M=np.eye(400), final=False,
                         b=np.r_[X.sum(1), X.sum(0), X.ravel()],
                         bounds=(0, None))
    finally:
        clsp.solver._pinv = f
    assert m.status["step1"] == "converged" and n_ls[0] <= 3, n_ls
    assert _rel_err(m.zhat, X) < 1e-9

def test_step2_polish_row_check():
    # 2×2 table, row totals (1e8 + 1, 1e7), column totals (1, 1.1e8),
    # x ≥ 0: the solver solution is accurate, but 5.0.1's polish fixed
    # x₁₁ ≈ 1 at 0 (within tol_v = 1.2e4 of the bound) and accepted the
    # result normwise, so that the column total 1 was fitted as 0
    # the small cells come from the polish (the unknowns of the unmet rows
    # are released), not from the accuracy of the solver
    for kw in ({}, {"polishing": False}, {"solver": "CLARABEL"}):
        b = np.array([1e8 + 1, 1e7, 1.0, 1.1e8])
        m = CLSP().solve(problem="ap", m=2, p=2, b=b, bounds=(0, None),
                         **kw)
        X = m.x.reshape(2, 2)
        assert m.status["final"] == "optimal" and m.status["polish"], kw
        assert _rel_err(np.r_[X.sum(1), X.sum(0)], b) < 1e-6, (kw, X)
    # totals (S, 1, 1, 1), x ≥ 0: every small total was fitted as 0
    for S in (1e9, 1e10):
        d = np.array([S, 1.0, 1.0, 1.0])
        m = CLSP().solve(problem="ap", m=4, p=4, b=np.r_[d, d],
                         bounds=(0, None))
        X = m.x.reshape(4, 4)
        assert m.status["final"] == "optimal" and m.status["polish"], S
        assert _rel_err(np.r_[X.sum(1), X.sum(0)], np.r_[d, d]) < 1e-4, S
    # S = 5e13: a small total of 1 is fitted, each row held to its own
    # terms (a floor of 100·eps·f, f ≈ ‖b‖: 0); its rows differ in scale
    # by 5e13 > 1e12, and a RuntimeWarning says so
    d      = np.array([5e13, 1.0, 1.0, 1.0])
    m, msg = _warns(lambda: CLSP().solve(problem="ap", m=4, p=4,
                                         b=np.r_[d, d], bounds=(0, None)))
    assert any("differ in scale" in t for t in msg), msg
    X = m.x.reshape(4, 4)
    fit = np.r_[X.sum(1)[1:], X.sum(0)[1:]]
    assert m.status["polish"] and np.all(np.abs(fit - 1.0) < 0.1), fit
    # known x₁₁ = 1e8 and x₂₂ = 1 with totals (62499999.875, 1): the
    # unique minimizer has x₂₂ = 1 (5.0.1: 0, 'optimal', polish True)
    b = np.array([62499999.875, 1.0, 62499999.875, 1.0, 1e8, 1.0])
    m = CLSP().solve(problem="ap", m=2, p=2, M=np.eye(4)[[0, 3]], b=b,
                     bounds=(0, None))
    assert abs(np.ravel(m.x)[3] - 1.0) < 1e-6, m.x.ravel()
    # a spanning tree, the other cells fixed by bounds (0, 0), with a
    # unique solution: only the unknowns that the polish fixed are
    # released, not those fixed by their bounds (5.0.1 and before: the
    # cells 13.13 and 8.79 at 0, 'optimal', polish True)
    X = np.array([[1900021.43, 0, 0, 0], [13.13, 0, 6255483502.37, 3698.63],
                  [0, 0, 0, 197.25], [0, 8.79, 4135641885.97, 0]])
    m = CLSP().solve(problem="ap", m=4, p=4, b=np.r_[X.sum(1), X.sum(0)],
                     bounds=[(0, 0) if v == 0 else (0, None)
                             for v in X.ravel()])
    assert m.status["polish"] and _rel_err(m.x, X) < 1e-5, m.x
    # a zero row total, whose w* from Step 1 is rounding noise (covered
    # by the floor of its row, the rounding of its unknowns): the polished
    # zeros are kept
    m = CLSP().solve(problem="ap", m=2, p=2, b=[45, 0, 0, 45],
                     bounds=(0, None))
    assert m.status["polish"] and np.all(m.x[1] == 0.0), m.x
    # the check of each row in _polish itself: fixing the small unknown
    # leaves row 2 unmet by 100 %, which the normwise check accepts; the
    # unknown is then released
    A = np.eye(2)
    w = np.array([1e8, 1.0])
    u = w.reshape(-1, 1)
    lb, ub = np.zeros(2), np.full(2, np.inf)
    for kw, x2 in (({}, 0.0),
                   ({"tol_row": 1.49e-8, "floor_row": 1e-7}, 1.0)):
        out, ok = clsp.solver._polish(A, np.eye(2), w, u, u, lb, ub,
                                      1.49, 1.2e4, 1.49, 1e3, **kw)
        assert ok and out[1, 0] == x2, (kw, out)
    # row 2 has only an unknown fixed by lb = ub, which is never
    # released, so that no candidate meets it: the first candidate is
    # closer to the rows than u and is returned, not as polished (u has
    # a larger error in row 1)
    lb, ub = np.array([-np.inf, 0.9]), np.array([np.inf, 0.9])
    u      = np.array([[1.5], [0.9]])
    out, ok = clsp.solver._polish(A, np.eye(2), np.ones(2), np.zeros(2),
                                  u, lb, ub, 1.49, 1.2e4, 1.0, 0.0,
                                  1.49e-8, 1e-7)
    assert not ok and np.allclose(out.ravel(), [1.0, 0.9]), out

def test_step2_polish_release_certified():
    # the small row x₅ = 3 is unmet by the first polished point; after
    # x₅ is released, x₂ ∈ [−20, 70] (optimum 27, only in rows with large
    # terms) crosses its bound and is fixed at −20 with a wrong-sign
    # multiplier (−141) that the tolerance of the large terms (149) would
    # accept: a point reached by a release is checked at the rounding level
    S = 1e10
    C = np.array([[1.0, 1, 0, 1, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 1]])
    b = C @ np.array([S, 27.0, 27.0 - S, 0.0, 3.0])
    bounds = [(None, None), (-20, 70), (None, None), (None, 0), (0, None)]
    for kw in ({}, {"solver": "CLARABEL"}):
        z = CLSP().solve(C=C, b=b, bounds=bounds, **kw).z.ravel()
        assert abs(z[1] - 27.0) < 1e-4 and abs(z[4] - 3.0) < 1e-4, (kw, z)

def test_step2_polish_release_rows_certified():
    # the slack z₆ = 12.39 of row 1 (terms of 1.1·10¹⁰): a point reached
    # by a release that fixes it at 0 misses row 1 by 12.39, within
    # `tolerance` of its terms but not at the rounding level, and is not
    # kept (a check of those rows at `tolerance`: z₆ = 0, polish True)
    C = np.array([[0.0, 0, 0, -3, 3], [-1, -3, 0, 0, -4], [0, 0, 0, 0, 4],
                  [0, 4, 1, 0, 0]])
    b = np.array([-5.5995032398274508e+09, -1.8540681154570638e+02,
                  -3.7451429365102172e+01, 2.6045755513467827e+09])
    bounds = [(10.161720725113561, None), (19.071975030033748, None),
              (None, None), (1866501084.0716588, 1866501084.0716588),
              (0, None)]
    for kw in ({}, {"solver": "CLARABEL"}):
        m = CLSP().solve(C=C, S=np.diag([1.0, 1, -1, -1]), b=b,
                         bounds=bounds, slack_sign=True,
                         Z=np.diag([1.0, 1, 1, 1, 0, 1, 1, 1, 1]), **kw)
        z = m.z.ravel()
        assert m.status["polish"], kw
        assert abs(z[5] - 12.387525796890259) < 1e-4, (kw, z)

def test_step2_polish_middle_threshold():
    # SCS (α = 1, x ≥ 0) left the cell of 0 of this 2×2 table at 0.025,
    # twice `tolerance`·s_u = 0.013, and the cell of 51 is within
    # tol_v = 108 of 0: the active set within tol_v fixes both and raises
    # the objective, the one within 0.013 fixes neither and crosses the
    # bound; the one within their geometric mean (1.2) is the exact table
    # (before, the solver point was returned with polish False); the
    # anchor differs from X along (1, -1, -1, 1), which x₃ ≥ 0 stops at X
    from clsp.solver import _polish
    X   = np.array([51.0, 888345.0, 0.0, 233.0])
    A   = np.array([[1.0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0],
                    [0, 1, 0, 1]])
    U   = np.linalg.svd(A)[0][:, :3]                   # range of A
    w   = A @ X
    u0  = X + 222015.25 * np.array([1.0, -1, -1, 1])   # anchor (pinv)
    u   = np.array([50.9749484, 888345.025, 0.0250333223, 232.974952])
    tol = np.sqrt(np.finfo(float).eps)                 # default
    f_b = np.linalg.norm(w)
    z, polished = _polish(A, U, w, u0, u, np.zeros(4), np.full(4, np.inf),
                          tol * X.max(), np.sqrt(tol) * X.max(), tol * f_b,
                          np.sqrt(tol) * np.sum((X - u0) ** 2), tol,
                          30 * np.finfo(float).eps * f_b)
    assert polished and np.allclose(z.ravel(), X, rtol=0,       # rounding
                                    atol=1e-14 * X.max()), z.ravel() - X

def test_step2_every_row_checked():
    # x + y = 0, y + z = 1 next to t = 1e8, x ≥ 0 (zhat = (0, 0, 1, 1e8)):
    # the clipped anchor (0, 1/3, 2/3, 1e8) misses row 1 by 100 %, but by
    # only 1/3 ≤ tol_ae = 1.5 normwise, and was returned as 'optimal' by
    # the shortcut that calls no solver; it is now refused
    C = np.array([[1.0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
    b = np.array([0.0, 1, 1e8])
    m = CLSP().solve(C=C, b=b, bounds=(0, None))
    assert m.status["solver"] != "none (anchor feasible)", m.status
    assert m.status["final"] == "optimal" and m.status["polish"], m.status
    assert np.allclose(m.x.ravel(), [0, 0, 1, 1e8], atol=1e-6), m.x
    # the solvers: the program is solved in the correction from zhat,
    # every row scaled to its own terms (in v = u/s_u with one row scale,
    # CLARABEL missed row 1 by 0.23 at α = 0 and 0.245 at α = 0.35, and by
    # about 0.2 at α = 0, 0.35 and 1 with tolerance = 1e-12, 'optimal')
    for tol, alpha in itertools.product((None, 1e-12), (0.0, 0.35, 1.0)):
        kw     = {} if tol is None else {"tolerance": tol}
        m, msg = _warns(lambda: CLSP().solve(C=C, b=b, bounds=(0, None),
                                             alpha=alpha, **kw))
        x = m.x.ravel()
        assert np.allclose(x, [0, 0, 1, 1e8], atol=1e-6), (tol, alpha, x)
        assert m.status["final"] == "optimal" and not msg, (tol, alpha, msg)
    # the check of every row of a solver point (sqrt(tolerance) of its
    # terms plus its floor, the rounding of its unknowns): a point that
    # misses row 1 by 1/3 passes every normwise check (tol_v = 1.2e4 at the
    # default tolerance, 1e2 at 1e-12), and with a floor of tolerance·f
    # (1.5 at the default tolerance) also the row check; it is refused (for
    # α = 1 after the polish; both polishes, which repair it, are left out
    # here) and the solvers are retried, then zhat (which meets every row)
    # is returned with a warning (5.0.1 and a11092c: 'optimal'); the model
    # is solved whole (_SPLIT = inf; split, the block of 1e8 calls no
    # solver, and the one of 1 has 3 variables)
    whole = lambda f: _patched(clsp.solver, "_SPLIT", np.inf, f)
    for (alpha, start), tol in itertools.product(
            ((0.5, "CLARABEL: verification failed: a row"),
             (1.0, "OSQP: verification failed: a row")), (None, 1e-12)):
        kw     = dict(C=C, b=b, bounds=(0, None), alpha=alpha,
                      **({} if tol is None else {"tolerance": tol}))
        y      = whole(lambda: _in_y(kw, [0.0, 1 / 3, 2 / 3, 1e8]))
        solve  = cp.Problem.solve
        def miss(self, *args, **kwargs):               # misses row 1
            out                       = solve(self, *args, **kwargs)
            self.variables()[0].value = y
            return out
        m, msg = whole(lambda: _patched(clsp.solver, "_polish",
                                        lambda *a: (a[4], False),
                       lambda: _patched(clsp.solver, "_polish_en",
                                        lambda *a: (None, None),
                       lambda: _patched(cp.Problem, "solve", miss,
                       lambda: _warns(lambda: CLSP().solve(**kw))))))
        assert m.status["final"].startswith("fallback: verification "
                                            "failed: a row"), m.status
        assert m.status["retry"].startswith(start), m.status
        assert m.status["retry"].count("CLARABEL: verification") == 1, m.status
        assert any("falling back" in t for t in msg)
        assert np.allclose(m.x.ravel(), [0, 0, 1, 1e8], atol=1e-6), m.x

def test_step2_small_correction():
    # x + y = a, y + z = 1, t = T, x ≥ 0, a = 0.5 - 1.5e-6: the anchor
    # misses row 1 by 1e-6 and is refused; the correction from zhat =
    # (0, a, 1 - a, T) (the minimizer for every α) is ~1e-6, and with the
    # rows divided by their terms (~1), OSQP saw coefficients of 1e-6 and
    # reported 'infeasible'; a row is now divided by at most s_d times its
    # largest coefficient (for T ≥ 1e4, a11092c returned the anchor, off
    # by 1e-6; for T = 1 and α = 0.5, zhat with a warning)
    C = np.array([[1.0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
    a = 0.5 - 1.5e-6
    for T, alpha in itertools.product((1.0, 1e4, 1e8), (0.0, 0.5, 1.0)):
        m, msg = _warns(lambda: CLSP().solve(C=C, b=np.array([a, 1.0, T]),
                                             bounds=(0, None), alpha=alpha))
        assert m.status["final"] == "optimal" and not msg, (T, m.status)
        assert alpha < 1 or (m.status["solver"] == "OSQP" and
                             m.status["retry"] is None), (T, m.status)
        assert np.allclose(m.x.ravel(), [0, a, 1 - a, T], rtol=1e-12,
                           atol=1e-12), (T, alpha, m.x)

def test_step2_clarabel_retry():
    # a table whose row and column of 10 lie next to 1e9: the first
    # CLARABEL try meets them (in a11092c, with v = u/s_u and one row
    # scale, x = (698, 999985767, 8487, 698) was 'optimal_inaccurate')
    X      = np.array([[3.0, 1e9], [7.0, 3.0]])
    kw     = dict(problem="ap", m=2, p=2, b=np.r_[X.sum(1), X.sum(0)],
                  bounds=(0, None), alpha=0.5)
    m, msg = _warns(lambda: CLSP().solve(**kw))
    assert m.status["final"] == "optimal" and not msg, m.status
    assert m.status["retry"] is None, m.status
    assert np.allclose(m.x.ravel(), [10, 1e9 - 7, 0, 10], atol=1e-3), m.x
    # the order of the solvers (a failure is injected), for α < 1 and 1:
    # CLARABEL is retried with static_regularization_constant = 1e-12
    # (default 1e-8), also if `solver` names it, unless CLARABEL is given
    # that option (at α = 1 without `solver`, it goes to OSQP); the retry
    # keeps the other CLARABEL options (here max_iter); a given SCS is
    # retried once (with its bounds scaled, see the test below)
    C, b   = [[1.0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]], [0.0, 1, 1e8]
    solve  = cp.Problem.solve
    for alpha, n_fail, opts, order in (
            (0.35, 1, {}, ["CLARABEL", "CLARABEL 1e-12"]),
            (1.0, 2, {}, ["OSQP 100000", "CLARABEL", "CLARABEL 1e-12"]),
            (0.35, 1, {"solver": "CLARABEL", "max_iter": 400},
             ["CLARABEL 400", "CLARABEL 1e-12 400"]),
            (0.35, 1, {"solver": "SCS"}, ["SCS", "SCS"]),
            (0.35, 9, {"static_regularization_constant": 1e-10},
             ["CLARABEL 1e-10"]),
            (1.0, 2, {"static_regularization_constant": 1e-10},
             ["OSQP 1e-10 100000", "CLARABEL", "CLARABEL 1e-12"])):
        calls = []
        def fail(self, *args, **kwargs):               # the first n_fail
            calls.append(" ".join([kwargs["solver"]] + [
                str(kwargs[k]) for k in ("static_regularization_constant",
                                         "max_iter") if k in kwargs]))
            if len(calls) <= n_fail:
                raise cp.SolverError("injected")
            return solve(self, *args, **kwargs)
        m, msg = _patched(cp.Problem, "solve", fail, lambda: _warns(
                          lambda: CLSP().solve(C=C, b=b, bounds=(0, None),
                                               alpha=alpha, **opts)))
        assert calls == order, (alpha, opts, calls)
        assert (m.status["final"] == "optimal") == (n_fail < 9), m.status
        assert n_fail == 9 or m.status["retry"] == "; ".join(
               f"{s.split()[0]}: SolverError: injected" for s in order[:-1]
               ), m.status

def test_step2_scaled_bounds_and_objective():
    # a 2×2 table with a row and a column of 0 (x ≥ 0): with the bounds
    # in units of s_d, not of each cell's own size, CLARABEL ended a zero
    # cell 6e-13·s_d below 0 and its row partner as far above, and the
    # clipped point missed that row by 17 times its floor (30·eps·f);
    # zhat was returned with a warning (a11092c: 'optimal', zero cells 8e-10)
    for alpha in (0.0, 0.5):
        m, msg = _warns(lambda: CLSP().solve(problem="ap", m=2, p=2,
                                             b=[0.0, 5.5, 0.0, 5.5],
                                             bounds=(0, None), alpha=alpha))
        assert m.status["final"] == "optimal" and not msg, (alpha, m.status)
        assert np.allclose(m.x.ravel(), [0, 0, 0, 5.5], rtol=1e-12,
                           atol=1e-12), (alpha, m.x)
    # a 3×4 table with one cell 1e8 times the others, in units of 1 and
    # 1e9 (α = 0.5): the objective (1 - α)·‖d‖₁ + α·s_d·‖d‖² is divided
    # by the sum of its weights; in units of 1e9 (s_d = 5e16), CLARABEL
    # missed the rows by 1e3 times their tolerance (zhat with a warning)
    # (a11092c, in units of 1: totals off by up to 46 times their size,
    # 'optimal_inaccurate')
    X = np.array([[0.4010147407541093, 0.0, 0.41347028623409166,
                   1.2084651202294487],
                  [0.6480351211435011, 0.0, 0.4245704472779477,
                   0.011482869598983063],
                  [1.9515246582506236, 0.6280881052146166,
                   0.3929545738085161, 1e8]])
    for unit in (1.0, 1e9):
        b      = np.r_[X.sum(1), X.sum(0)] * unit
        m, msg = _warns(lambda: CLSP().solve(problem="ap", m=3, p=4, b=b,
                                             bounds=(0, None), alpha=0.5))
        assert m.status["final"] == "optimal" and not msg, (unit, m.status)
        x = m.x
        assert np.min(x) >= 0.0 and np.allclose(
               np.r_[x.sum(1), x.sum(0)], b, rtol=1e-6, atol=0.0), (unit, x)
        assert np.max(np.abs(m.z - m.zhat)) <= 1e-6 * unit, (unit, x)

def test_step2_variables_held_by_rows():
    # a trade table with its diagonal fixed at 0 (lo = hi = 0) and a zero
    # row: every cell of that row must be 0, but CLARABEL leaves them at
    # its own resolution, ±1e-12·s_d (here -8e-10 on the diagonal cell),
    # and the clipped point missed the zero row by 16 times its floor;
    # such variables (a row whose fitted value is its smallest over the
    # bounds) are now set to their bounds (before, zhat with a warning)
    X      = np.array([[0.0, 0, 0, 0, 0], [5460, 0, 0, 0, 0],
                       [7, 4, 0, 796, 3], [86, 742, 0, 0, 4],
                       [0, 0, 2, 3, 0]])
    bounds = [(0.0, 0.0) if i == j else (0.0, None) for i in range(5)
              for j in range(5)]
    for alpha in (0.3, 0.5, 0.9):
        m, msg = _warns(lambda: CLSP().solve(problem="ap", m=5, p=5,
                                             b=np.r_[X.sum(1), X.sum(0)],
                                             bounds=bounds, alpha=alpha))
        assert m.status["final"] == "optimal" and not msg, (alpha, m.status)
        assert np.all(m.x[0] == 0.0) and np.all(np.diag(m.x) == 0.0), m.x
        assert m.status["eq_error"] < 1e-6, m.status
    # with M rows, A_k = U_k·S_k·V_kᵀ carries rounding noise off the cells
    # of a row: -1e-15 on a cell ≥ 0 makes the smallest value of its zero
    # row -inf, and 1e-15 on a cell held by no row must not fix it, so
    # coefficients below sqrt(eps) of a row's largest count as 0 (this
    # 4×4 table with negative totals, a refit of ttest(simulate=True),
    # fell back at α = 0; in the 3×3 table, fixing 3 cells did)
    b      = np.array([-0.41055318279754366, 0.04390609017505714,
                       1.1141909591155932, 0.20996179223238148,
                       0.7588971098965069, 1.6408925947945887,
                       -0.17049344487430462, 1.4647843304979893,
                       -0.7697527377693207, -1.2222069888717841,
                       -0.28039156766294643, -0.3624018850543156,
                       0.9945020960115352, 0.11473708183843634])
    m, msg = _warns(lambda: CLSP().solve(problem="ap", m=4, p=4, b=b,
                                         M=np.eye(16)[[0, 5, 10, 2, 4, 8]],
                                         bounds=(0, None), alpha=0.0))
    assert m.status["final"] == "optimal" and not msg, m.status
    rng    = np.random.default_rng(1179)
    assert rng.integers(2, 6, 2).tolist() == [3, 3]    # the table's shape
    X      = rng.uniform(0.0, 3.0, (3, 3))
    X[rng.random((3, 3)) < 0.4] = 0.0
    cells  = rng.choice(9, int(rng.integers(1, 9)), replace=False)
    b      = np.r_[X.sum(1), X.sum(0), X.ravel()[cells] + 0.3 *
                   rng.standard_normal(cells.size)]
    for alpha in (0.0, 0.5, 1.0):
        m, msg = _warns(lambda: CLSP().solve(problem="ap", m=3, p=3, b=b,
                                             M=np.eye(9)[cells],
                                             bounds=(0, None), alpha=alpha))
        assert m.status["final"] == "optimal" and not msg, (alpha, m.status)
    # SCS is tried first with its bounds unscaled, as OSQP: with each
    # bound scaled to its variable's size (coefficients up to
    # 1/tolerance), it stopped at an objective 62 % above the minimum,
    # x₄ = 2e-4 instead of 1.875, reported as 'optimal' (the default
    # solver finds the minimum)
    kw     = dict(problem="cmls", r=2, bounds=(0, 118.15312543420214),
                  alpha=1e-6, C=[[0.0, 1218.2419520820908, 18478.57151854489,
                                  3900.38608842684, -6036.736984474197]],
                  M=[[0.2628671172577439, 0, 0, 0, 0], [0.0] * 5],
                  b=[189662.86664787677, 0.5083386965072214, 0.0])
    ref    = CLSP().solve(**kw)
    m, msg = _warns(lambda: CLSP().solve(**kw, solver="SCS"))
    assert m.status["final"] == "optimal" and not msg, m.status
    assert np.allclose(m.x, ref.x, rtol=1e-3, atol=1e-3), (m.x, ref.x)
    # and is retried with them scaled: on this table, unscaled, it missed
    # a row by 3e3 times its tolerance (on 300 such tables with cells of
    # 1e6 to 1e11 next to cells of 0 to 10, 69 fell back to zhat); for
    # α < 1, its point is now polished on the first try
    X      = np.array([[0.0, 1], [0, 0], [9, 8459006115]])
    kw     = dict(problem="ap", m=3, p=2, b=np.r_[X.sum(1), X.sum(0)],
                  bounds=(0, None), alpha=0.5)
    ref    = CLSP().solve(**kw)
    m, msg = _warns(lambda: CLSP().solve(**kw, solver="SCS"))
    assert m.status["final"] == "optimal" and not msg, m.status
    assert m.status["retry"] is None and m.status["polish"] is True
    assert np.allclose(m.x, ref.x, rtol=1e-6, atol=1e-4), (m.x, ref.x)
    # without the polish, the retry with scaled bounds meets the rows
    run    = lambda: _warns(lambda: CLSP().solve(**kw, solver="SCS"))
    m, msg = _patched(clsp.solver, "_polish_en",
                      lambda *a, **k: (None, "off"), run)
    assert m.status["final"] == "optimal" and not msg, m.status
    assert m.status["retry"].startswith("SCS: verification failed: a row")
    assert m.status["polish"] is False
    assert np.allclose(m.x, ref.x, rtol=1e-6, atol=1e-4), (m.x, ref.x)

def test_cv_alpha_refit_keeps_settings():
    # cv_alpha(refit=True) refits with the cond_tolerance of the fit
    # (5.0.1: reset to None, κ(A) 4.417 → 8.342) and with its CVXPY solver
    kw = _cv_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m   = CLSP().solve(**kw, cond_tolerance=0.2)
        res = m.cv_alpha(folds=4, seed=3, refit=True)
        ref = CLSP().solve(**kw, cond_tolerance=0.2, alpha=res["best"])
    assert res["informative"] and m.cond_tolerance == 0.2
    assert np.isclose(m.kappaA, ref.kappaA) and _close(m.x, ref.x, 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m   = CLSP().solve(**kw, alpha=0, solver="ECOS")
        res = m.cv_alpha(folds=4, seed=3, refit=True)
        m.corr()
    assert m.solver_kwargs == {"solver": "ECOS"}
    assert {f["solver"] for f in res["fits"]} == {"ECOS"}
    assert res["informative"] and m.status["solver"] == "ECOS"

def test_solver_options_not_reused_across_solvers():
    # OSQP options without a solver name (α = 1) are not passed to the
    # α < 1 fits, whose default solver (CLARABEL) rejects them
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m   = CLSP().solve(**_cv_data(), eps_abs=1e-9, max_iter=200_000)
        res = m.cv_alpha(folds=4, seed=3)
    assert m.solver_kwargs == {"eps_abs": 1e-9, "max_iter": 200_000}
    assert res["informative"] and all(res["valid"])
    assert {(f["alpha"] == 1, f["solver"]) for f in res["fits"]} == {
           (False, "CLARABEL"), (True, "OSQP")}
    assert clsp.utils._solver_kw(m, 0.5) == {}
    assert clsp.utils._solver_kw(m, 1.0) == m.solver_kwargs

def test_refits_tolerate_solver_options():
    # options that no solver checked at the fit (anchor feasible) or that
    # cannot be copied or pickled do not abort the refits of the
    # diagnostics: the refits drop them and keep `solver`
    rng   = np.random.default_rng(1)
    X     = rng.uniform(0.0, 3.0, (3, 3))
    cells = rng.choice(9, 3, replace=False)
    b     = np.r_[X.sum(1), X.sum(0),
                  X.ravel()[cells] + 0.3 * rng.standard_normal(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = CLSP().solve(problem="ap", m=3, p=3, M=np.eye(9)[cells], b=b,
                         bounds=(0, None), alpha=0.5, eps_abs=1e-9)
        assert m.status["solver"] == "none (anchor feasible)"
        m.ttest(sample_size=10, seed=1, simulate=True)  # CLARABEL: no eps_abs
        m.cv_alpha(folds=2, seed=1)
        m = CLSP().solve(problem="ap", m=3, p=3, M=np.eye(9)[[0, 4]],
                         b=[1, 10, 10, 1, 10, 10, 0.5, 4.75],
                         bounds=(0, None), solver="CLARABEL",
                         handle=threading.Lock())
        lock = m.solver_kwargs["handle"]               # shared, not copied
        assert copy.deepcopy(m).solver_kwargs["handle"] is lock
        assert pickle.loads(pickle.dumps(m.solver_kwargs)) == {
               "solver": "CLARABEL"}                   # the lock left out
        # copies of a subclass keep its slots (the model has no copy
        # methods of its own)
        Slotted = type("Slotted", (CLSP,), {"__slots__": ("tag",)})
        s       = Slotted()
        s.tag   = "T"
        assert copy.copy(s).tag == copy.deepcopy(s).tag == "T"
        m.corr()
        m.ttest(sample_size=3, seed=1, simulate=True)
        res = m.cv_alpha(folds=2, seed=1)
        assert "CLARABEL" in {f["solver"] for f in res["fits"]}
        assert {f["solver"] for f in res["fits"]} <= {
               "CLARABEL", "none (anchor feasible)"}
        # OSQP rejects a setting (here a misspelt max_iter) with a
        # SolverError, not a TypeError
        m = CLSP().solve(problem="ap", m=3, p=3, M=np.eye(9)[[0, 4]],
                         b=[1, 10, 10, 1, 10, 10, 0.5, 4.75],
                         bounds=(0, None), solver="OSQP", max_iters=10**6)
        m.ttest(sample_size=6, seed=1, simulate=True)
        assert m.nrmse_ttest_failures == 0
        # cv_alpha(refit=True): its final refit keeps `solver` as well
        rng   = np.random.default_rng(0)
        X     = rng.uniform(0.0, 3.0, (4, 4))
        cells = rng.choice(16, 8, replace=False)
        b     = np.r_[X.sum(1), X.sum(0),
                      X.ravel()[cells] + 0.3 * rng.standard_normal(8)]
        m = CLSP().solve(problem="ap", m=4, p=4, M=np.eye(16)[cells], b=b,
                         bounds=(0, None), solver="OSQP", max_iters=10**6)
        res = m.cv_alpha(folds=2, seed=1, alphas=[0.0, 0.5, 1.0],
                         refit=True)
        assert res["informative"] and m.solver_kwargs == {"solver": "OSQP"}
        assert m.status["final"] == "optimal" and m.status["polish"]
        m.solve(alpha=0.5)
    assert m.solver_kwargs == {} and m.status["final"] == "optimal"

# Connected blocks, exact zero rows and the supported range of row scales
def test_blocks_found():
    # the blocks of A·Z by its exact nonzeros: split if their scales
    # (|b_i| + (|A|·|c|)_i, c = clip(0, lb, ub)) differ by more than 1e6;
    # a zero row or column is in no block; a non-diagonal Z: not split
    # (each block: the index arrays of its rows and its columns)
    f, I, inf = clsp.solver._blocks, np.eye(2), np.full(2, np.inf)
    assert f(I, I, np.array([[1.0], [1e5]]), -inf, inf) is None
    blk = f(I, I, np.array([[1.0], [1e7]]), -inf, inf)
    assert [(r.tolist(), c.tolist()) for r, c in blk] == [([0], [0]),
                                                          ([1], [1])]
    assert f(I, I, np.array([[1.0], [1.0]]), np.array([0.0, 1e7]),
             inf) is not None                          # c = (0, 1e7)
    assert f(I, np.full((2, 2), 0.5), np.array([[1.0], [1e7]]), -inf,
             inf) is None
    A   = np.array([[1.0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    blk = f(A, np.eye(4), np.array([[3.0], [2], [1e9]]), -np.ones(4),
            np.ones(4))
    assert [(r.tolist(), c.tolist()) for r, c in blk] == [([0], [0, 1]),
                                                          ([2], [2])]

def test_blocks_small_next_to_large():
    # x = 1, y = 1e15, 0 ≤ x ≤ 2: the release threshold of Step 1 in the
    # scale of ‖b‖ (10·eps·(‖|A|·|z|‖₂ + ‖b‖₂) = 4.4 > 1) left x at 0, and
    # (0, 1e15) was returned as 'optimal'; split, and solved whole
    # (_SPLIT = inf), every component of _bvls is released in its own terms
    kw = dict(C=np.eye(2), b=np.array([1.0, 1e15]),
              bounds=[(0, 2), (None, None)])
    for split, alpha in itertools.product((clsp.solver._SPLIT, np.inf),
                                          (0.0, 0.35, 1.0)):
        m, msg = _patched(clsp.solver, "_SPLIT", split, lambda: _warns(
                          lambda: CLSP().solve(**kw, alpha=alpha)))
        tag    = (split, alpha, m.status)
        assert not msg and m.status["final"] == "optimal", tag
        assert m.status["step1"] == "converged", tag
        assert abs(m.zhat[0, 0] - 1.0) < 1e-12, (tag, m.zhat.ravel())
        assert np.allclose(m.x.ravel(), [1.0, 1e15], rtol=1e-12,
                           atol=1e-12), (tag, m.x.ravel())

def test_blocks_zero_row_left_out():
    # the 7-unknown model at 8.2e15 with a zero row (b_i = 0) appended:
    # the zero row made the rows of A_k dependent, which switched on a
    # floor of 30·eps·‖b‖ ≈ 55 in every row, and the rows of 23 were met
    # as (4.6, 0, 0, 0) at α = 0.35 and 1 ('optimal'); exact zero rows
    # are now left out of A_k, split or solved whole
    C  = np.array([[1.0, 2, 1, 1, 0, 0, 0], [0, 2, 2, 2, 0, 0, 0],
                   [0, 0, 0, 0, 1, 2, 2], [0, 0, 0, 0, 0, 0, 0]])
    kw = dict(C=C, b=np.array([23.0, 23, 8246328410e6, 0]),
              bounds=[(None, None), (0, 4)] + [(0, None)] * 5)
    for split, alpha in itertools.product((clsp.solver._SPLIT, np.inf),
                                          (0.35, 1.0)):
        m, msg = _patched(clsp.solver, "_SPLIT", split, lambda: _warns(
                          lambda: CLSP().solve(**kw, alpha=alpha)))
        tag    = (split, alpha, m.status)
        assert not msg and m.status["final"] == "optimal", tag
        assert _close(m.x[:4], [7.5, 4, 3.75, 3.75], 1e-12), (tag, m.x)
        assert _close(C[:2] @ m.zhat, [23.0, 23.0], 1e-12), m.zhat
        assert np.ravel(m.sv_discarded).tolist() == [0.0], m.sv_discarded
    # a zero row with b_i = 2 and a zero column (x₄): the zero row adds 2
    # to rho and the residual, the zero column keeps its anchor 0, and the
    # zero singular value is reported; the blocks (3, 1e9) are split
    kw = dict(C=np.array([[1.0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]),
              b=np.array([3.0, 2, 1e9]), bounds=(0, None))
    for split in (clsp.solver._SPLIT, np.inf):
        m, msg = _patched(clsp.solver, "_SPLIT", split, lambda: _warns(
                          lambda: CLSP().solve(**kw)))
        assert not msg and m.status["final"] == "optimal", (split, m.status)
        assert _rel_err(m.x, [1.5, 1.5, 1e9, 0.0]) < 1e-12, (split, m.x)
        assert abs(m.rho - 2.0) < 1e-12 and abs(m.residual - 2.0) < 1e-12
        assert m.rank == 2, (split, m.rank)
        assert np.ravel(m.sv_discarded).tolist() == [0.0], split
        assert m.status["bound_error"] == 0.0, split

def test_range_warning():
    # a connected block whose rows differ in scale by more than 1e12
    # (x + 1e13·y = 1e13 + 1, x + y = 2): its row of 2 is met only to the
    # rounding of the row of 2e13 (about 2e-3); a RuntimeWarning says so,
    # not at 1e11, nor for a zero total of cells at 0 next to 1e15 (no
    # small row)
    for big, warned in ((1e13, True), (1e11, False)):
        C      = np.array([[1.0, big], [1.0, 1.0]])
        m, msg = _warns(lambda: CLSP().solve(C=C, b=C @ np.ones(2)))
        found  = any("differ in scale" in t for t in msg)
        assert found == warned, (big, msg)
    m, msg = _warns(lambda: CLSP().solve(problem="ap", m=2, p=2,
                                         b=[1e15, 0, 0, 1e15],
                                         bounds=(0, None)))
    assert not any("differ in scale" in t for t in msg), msg
    assert _rel_err(m.x, [0.0, 1e15, 0.0, 0.0]) < 1e-9, m.x

def test_bvls_zero_total_converged():
    # a 2×2 table with the totals (0, 5.5) by row and by column, x ≥ 0:
    # the cells of the zero total lie in rows whose terms are 0, and the
    # noise of the truncated A_k (rank 3 of 4) gave a gradient of 1.1e-15,
    # above their tolerance of 0 (Step 1 'not converged', and the wrappers
    # replaced every cell); the rounding level of each row now covers the
    # rounding of its unknowns and the noise of A_k, as in Step 2
    for alpha in (0.0, 0.35, 1.0):
        m, msg = _warns(lambda: CLSP().solve(problem="ap", m=2, p=2,
                                             b=[0.0, 5.5, 0.0, 5.5],
                                             bounds=(0, None), alpha=alpha))
        assert not msg and m.status["step1"] == "converged", m.status
        assert m.status["final"] == "optimal", (alpha, m.status)
        assert _close(m.x, [0.0, 0.0, 0.0, 5.5], 1e-12), (alpha, m.x)

def test_blocks_one_cutoff():
    # A = diag(1, 1e-9), b = (1e6, 1): the cutoff sqrt(2·eps)·σ_max =
    # 2.1e-8 discards 1e-9 (x₂ = 0); with the cutoff of each block, the
    # split kept it (x₂ = 1e9), and one ulp of b₁ switched between the
    # split and the whole solve (_SPLIT = 1e6); every block now has the
    # cutoff of the whole model
    C = np.diag([1.0, 1e-9])
    for b1, split in itertools.product((1e6, np.nextafter(1e6, 2e6)),
                                       (clsp.solver._SPLIT, 1.0, np.inf)):
        m = _patched(clsp.solver, "_SPLIT", split, lambda: CLSP().solve(
                     C=C, b=np.array([b1, 1.0])))
        tag = (b1, split, m.x.ravel())
        assert m.rank == 1 and abs(m.x[1, 0]) < 1.0, tag
        assert abs(m.x[0, 0] - b1) <= 1e-9 * b1, tag
        assert abs(m.rho - 1.0) < 1e-9, (tag, m.rho)
        assert _close(m.sv_discarded, [1e-9], 1e-18), m.sv_discarded

def test_zero_row_keeps_the_cutoff():
    # A = diag(1, 2.3e-8), b = (1, 1): 2.3e-8 is above the default cutoff
    # sqrt(2·eps) = 2.1e-8 and kept (x₂ = 1/2.3e-8); a zero row 0 = 0
    # appended raised it to sqrt(3·eps) = 2.6e-8 (x₂ = 0); the default
    # cutoff counts only the rows that are not exactly zero
    A = np.diag([1.0, 2.3e-8])
    for C, b in ((A, [1.0, 1.0]), (np.r_[A, np.zeros((1, 2))],
                                   [1.0, 1.0, 0.0])):
        m = CLSP().solve(C=C, b=b)
        assert m.rank == 2, (C.shape, m.rank)
        assert _rel_err(m.x, [1.0, 1 / 2.3e-8]) < 1e-9, m.x.ravel()

def test_norms_range_safe():
    # rho, residual, eq_error, the NRMSE, R² and the sensitivity band
    # without overflow or underflow (np.linalg.norm and np.std square the
    # entries): C = [[1], [0]], b = (s, s) gave x = s, but rho = residual
    # = 0 at s = 1e-170 and inf at s = 1e155 (exact: |s|) and an unbounded
    # band (external review); with a split model (blocks of s and 1e-7·s
    # and a zero row) and a 2×2 table with two noisy known cells, every
    # value is that at s = 1 times s (R² and the NRMSE unchanged)
    def fits(s):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return [CLSP().solve(C=np.array([[1.0], [0.0]]),
                                 b=np.array([s, s])),
                    CLSP().solve(C=np.r_[np.eye(2), np.zeros((1, 2))],
                                 b=np.array([s, 1e-7 * s, s])),
                    CLSP().solve(problem="ap", m=2, p=2,
                                 M=np.eye(4)[[0, 3]],
                                 b=s * np.array([3.0, 7.0, 4.0, 6.0,
                                                 1.5, 4.0]))]
    ref = fits(1.0)
    assert abs(ref[0].rho - 1.0) < 1e-12 and ref[2].r2_partial < 1.0
    for s in (1e-170, 1e155):
        for k, (m, r) in enumerate(zip(fits(s), ref)):
            assert _rel_err(m.x / s, r.x) < 1e-12, (s, k, m.x.ravel())
            for a in ("rho", "residual"):
                assert abs(getattr(m, a) / s / getattr(r, a) - 1) < 1e-12, (
                    s, k, a, getattr(m, a))
            assert m.status["eq_error"] <= 1e-12 * s, (s, k, m.status)
            assert _close(m.z_lower / s, r.z_lower, 1e-12), (s, k)
            assert _close(m.z_upper / s, r.z_upper, 1e-12), (s, k)
            assert (m.nrmse == r.nrmse or
                    abs(m.nrmse / r.nrmse - 1) < 1e-12), (s, k, m.nrmse)
        m, r = fits(s)[2], ref[2]
        assert abs(m.r2_partial - r.r2_partial) < 1e-12, (s, m.r2_partial)
        assert abs(m.nrmse_partial / r.nrmse_partial - 1) < 1e-12, s

def test_constant_b_sd_zero():
    # sd(b) = 0 for exactly equal entries: b = (0.1, 0.1, 0.1), whose
    # np.std is 1.4e-17 (the mean rounds), gave NRMSE 5.9e15, r2_partial
    # -3.5e31 and finite t-test p-values without a warning (external
    # review); three entries of 1.0 were already right
    for v in (0.1, 1.0):
        m = CLSP().solve(problem="", M=np.array([[1.0], [0.0], [0.0]]),
                         b=np.full(3, v))
        assert m.nrmse == np.inf and m.nrmse_partial == np.inf, (v, m.nrmse)
        assert np.isnan(m.r2_partial), (v, m.r2_partial)
        t, msg = _warns(lambda: m.ttest(sample_size=10, seed=1))
        assert all(np.isnan(t[k]) for k in ("p_one_left", "p_one_right",
                                            "p_two_sided")), (v, t)
        assert any("not finite" in s for s in msg), (v, msg)

def test_scale_range_safe():
    # scale=True with range-safe column lengths: C = [[s, 2s]], b = s has
    # the scaled minimum-norm solution u = (s/2, s/2), x = (0.5, 0.25), at
    # every s > 0; at s = 1e-170 it gave (0.2, 0.4) ('optimal'), at 1e155
    # (0, 0) with rank 0 and overflow warnings, or a CLSPError with x ≥ 0
    # (external review); unscaled, x = (0.2, 0.4), and the bounded first
    # step converges (its column weights overflowed: 'bvls fallback')
    for s in (1.0, 1e-170, 1e155):
        for bounds in (None, (0, None)):
            kw     = dict(C=np.array([[s, 2.0 * s]]), b=np.array([s]),
                          bounds=bounds)
            m, msg = _warns(lambda: CLSP().solve(scale=True, **kw))
            assert _rel_err(m.x, [0.5, 0.25]) < 1e-12 and m.rank == 1, (
                s, bounds, m.x.ravel(), m.rank)
            # (at 1e155, the Step 2 objective, a sum of squares of unknowns
            # of 5e154, and its tolerance still overflow: a known limit)
            assert not msg or (s > 1e100 and
                               all("overflow" in v for v in msg)), (
                s, bounds, msg)
            m      = CLSP().solve(scale=False, **kw)
            assert _rel_err(m.x, [0.2, 0.4]) < 1e-12, (s, bounds, m.x)
            assert m.status["step1"] == "converged", (s, bounds, m.status)

def test_r2_partial_range_safe():
    # R² of the M rows without overflow through the mean of b_M: M = [[1],
    # [0], [0]], b = s·(0.75, 0.6, 0.5) gave r2_partial = -18.26 at s = 1
    # and 1e307 but NaN at 1e308, whose sum 1.85e308 overflowed (external
    # review); the rows of M and b in two orders (the same model, with
    # the same R² and partial NRMSE)
    M, b = np.array([[1.0], [0.0], [0.0]]), np.array([0.75, 0.60, 0.50])
    for order in ([0, 1, 2], [2, 0, 1]):
        for s in (1.0, 1e307, 1e308):
            m, _ = _warns(lambda: CLSP().solve(problem="", M=M[order],
                                               b=s * b[order]))
            assert abs(m.r2_partial + 18.263157894736842) < 1e-9, (
                order, s, m.r2_partial)
            assert abs(m.nrmse_partial / 4.388981418818818 - 1) < 1e-9, (
                order, s, m.nrmse_partial)

# Plain-script runner
if __name__ == "__main__":
    tests  = [(k, f) for k, f in list(globals().items())
              if k.startswith("test_") and callable(f)]
    failed = []
    for name, func in tests:
        try:
            func()
            print(f"PASS  {name}")
        except Exception as e:
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=-2)
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
