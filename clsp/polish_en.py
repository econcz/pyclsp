"""
Exact polish of a Step 2 point for 0 ≤ α ≤ 1 (α = 0: a linear program).

Step 2 minimizes f(u) = (1 - α)·‖u - u0‖₁ + α·‖u - u0‖₂² subject to
B·u = w (B = A_k, w = w*) and lb ≤ u ≤ ub. With d = u - u0, a multiplier
λ and ξ_j ∈ ∂|d_j|, its KKT conditions read

    2·α·d_j + (1 - α)·ξ_j + (Bᵀ·λ)_j = μ_j,

μ_j = 0 for a free u_j, μ_j ≥ 0 at a lower and ≤ 0 at an upper bound. An
interior-point solver meets them relative to its largest terms, so a
small u_j next to large ones can be far from its optimum while f is
within the solver's tolerance. _polish_en solves them by an active-set
method from the solver's point, with every tolerance in the terms of its
own row, cell or condition, none in the scale of the largest ones.
"""
import numpy as np
from scipy.optimize import linprog

_EPS = np.finfo(float).eps


def _row_tol(B_abs, w, u, nnz, floor_row):
    """
    Rounding level of each row of B·u = w at u, 10·eps·(n_i + 1)·(|B|·|u|
    + |w|)_i + `floor_row` (n_i: the entries of row i above the noise;
    `floor_row` a scalar, one value per row or a function of u).
    """
    fl = floor_row(u) if callable(floor_row) else floor_row
    return (10.0 * _EPS * (nnz + 1.0) * (B_abs @ np.abs(u) + np.abs(w)) +
            fl)


def _row_ratio(A, w, u, floor_row=0.0):
    """
    Largest ratio of the error of a row of A·u = w to its rounding level
    (see _row_tol; ≤ 1: every row met in its own terms).
    """
    A_abs = np.abs(A)
    u, w  = np.ravel(u), np.ravel(w)
    nnz   = np.sum(A_abs > max(A.shape) * _EPS *
                   np.max(A_abs, initial=0.0), axis=1)
    return float(np.max(np.abs(A @ u - w) / np.maximum(
                 _row_tol(A_abs, w, u, nnz, floor_row),
                 np.finfo(float).tiny), initial=0.0))


def _sets(u, u0, lb, ub, t_b, t_k):
    """
    Fixed (lb = ub), lower, upper, kink (d_j = 0) and free sets of u, a
    u_j within t_b of a bound (the nearer one) or t_k of u0_j counting as
    on it.
    """
    fix   = lb >= ub
    # the nearer bound: a cell at its upper bound 7 (lb = 0) within t_j
    # of both was taken at 0, whose sign condition then failed
    at_lb = ~fix & np.isfinite(lb) & (u - lb <= t_b) & (u - lb <= ub - u)
    at_ub = ~fix & np.isfinite(ub) & (ub - u <= t_b) & ~at_lb
    kink  = ~(fix | at_lb | at_ub) & (np.abs(u - u0) <= t_k)
    free  = ~(fix | at_lb | at_ub | kink)
    return fix, at_lb, at_ub, kink, free


def _viol_abs(v, d, alpha, sets, s, t_j):
    """
    Violation of each KKT condition in absolute (gradient) units, for
    v = Bᵀ·λ; at a bound within t_j of the anchor, ξ_j is free in [-1, 1]
    and the most favourable value is taken.
    """
    fix, at_lb, at_ub, kink, free = sets
    c, a = 1.0 - alpha, alpha
    e    = np.zeros(d.size)
    e[free] = np.abs(c * s + 2.0 * a * d + v)[free]
    e[kink] = np.maximum(np.abs(v + 2.0 * a * d) - c, 0.0)[kink]
    xi_l = np.where(d < -t_j, -1.0, 1.0)
    xi_h = np.where(d > t_j, 1.0, -1.0)
    e[at_lb] = np.maximum(-(2.0 * a * d + c * xi_l + v), 0.0)[at_lb]
    e[at_ub] = np.maximum(2.0 * a * d + c * xi_h + v, 0.0)[at_ub]
    return e


def _lp_abs(B, N, v, d, alpha, sets, t_j):
    """
    Shift λ by N·t (N spans the null space of B_Fᵀ, which leaves the free
    conditions unchanged) to minimize the sum of the violations of the
    kink and bound conditions. The large part of t is removed first by
    least squares on the centres of the conditions, so that HiGHS works
    on O(1) quantities, and the conditions that HiGHS leaves active
    (within its tolerance of 1e-10) are then met by least squares to the
    rounding level. Returns N·t or None.
    """
    fix, at_lb, at_ub, kink, free = sets
    c, a = 1.0 - alpha, alpha
    G    = B.T @ N
    h    = v + 2.0 * a * d
    xi_l = np.where(d < -t_j, -1.0, 1.0)
    xi_h = np.where(d > t_j, 1.0, -1.0)
    nf   = kink | at_lb | at_ub
    if not nf.any():
        return None
    # centres: 0 for a kink, a multiplier of ±(1 - α) at a bound
    tgt  = np.where(kink, 0.0, np.where(at_lb, c - c * xi_l,
                                        -c - c * xi_h))
    t0   = np.linalg.lstsq(G[nf], tgt[nf] - h[nf], rcond=None)[0]
    r    = h + G @ t0
    rows = [(G[kink], (c - r)[kink]), (-G[kink], (c + r)[kink]),
            (-G[at_lb], (r + c * xi_l)[at_lb]),
            (G[at_ub], -(r + c * xi_h)[at_ub])]
    Gm   = np.vstack([q[0] for q in rows])
    rhs  = np.concatenate([q[1] for q in rows])
    # the sum of the violations, not their largest: a minimax λ shares an
    # unavoidable violation (a kink whose row multiplier is set by a free
    # cell) with conditions that could be met, and the release then
    # picked one of those (a cycle)
    k    = rhs.size
    res  = linprog(np.r_[np.zeros(N.shape[1]), np.ones(k)],
                   A_ub=np.c_[Gm, -np.eye(k)], b_ub=rhs,
                   bounds=[(None, None)] * N.shape[1] + [(0.0, None)] * k,
                   method="highs",
                   options={"primal_feasibility_tolerance": 1e-10,
                            "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        return N @ t0
    t    = res.x[:N.shape[1]]
    vio  = lambda t: np.maximum(Gm @ t - rhs, 0.0)
    # the conditions at their limit (within the tolerance of HiGHS)
    act  = np.abs(Gm @ t - rhs) <= 1e-9 * (np.abs(Gm) @ np.abs(t) +
                                           np.abs(rhs) + c)
    if act.any():
        t_r = t + np.linalg.lstsq(Gm[act], rhs[act] - Gm[act] @ t,
                                  rcond=None)[0]
        if np.sum(vio(t_r)) <= np.sum(vio(t)):
            t = t_r
    return N @ (t0 + t)


def _ratio_test(u, p, u0, lb, ub, s, free, lim, thr):
    """
    Largest step τ ≤ lim along p (on the free set) before a free u_j
    reaches a bound or its kink; the blocking index and its kind (the
    first index, then a bound before the kink). A component |p_j| ≤ thr_j
    (rounding level of the step) does not block: noise of 1e-11 on a cell
    of 6e4 sitting on its bound stopped every step at τ = 0 and the
    release then cycled.
    """
    idx = np.flatnonzero(free)
    u_f, l_f, h_f = u[idx], lb[idx], ub[idx]
    ok  = (p != 0.0) & (np.abs(p) > thr[idx])
    with np.errstate(divide="ignore", invalid="ignore"):
        t_l = np.where(ok & (p < 0.0) & np.isfinite(l_f),
                       (l_f - u_f) / p, np.inf)
        t_h = np.where(ok & (p > 0.0) & np.isfinite(h_f),
                       (h_f - u_f) / p, np.inf)
        t_k = np.where(ok & (s[idx] * p < 0.0), (u0[idx] - u_f) / p,
                       np.inf)
    T   = np.maximum(np.vstack([t_l, t_h, t_k]).T.ravel(), 0.0)
    if T.size == 0 or not np.min(T) < lim:
        return lim, -1, None
    i   = int(np.argmin(T))
    return float(T[i]), int(idx[i // 3]), ("lb", "ub", "kink")[i % 3]


def _move(j, kind, u, lb, ub, u0, sets, r):
    """
    Fix the free cell j on its constraint (lb, ub or kink). A kink within
    r of a bound goes on the bound, whose condition at d_j = 0 admits any
    ξ_j in [-1, 1]: an anchor of 6.5e-17 over lb = 0 cycled between the
    kink and the release.
    """
    fix, at_lb, at_ub, kink, free = sets
    free[j] = False
    if kind == "kink" and abs(u0[j] - lb[j]) <= r:
        kind = "lb"
    elif kind == "kink" and abs(ub[j] - u0[j]) <= r:
        kind = "ub"
    if kind == "lb":
        at_lb[j], u[j] = True, lb[j]
    elif kind == "ub":
        at_ub[j], u[j] = True, ub[j]
    else:
        kink[j], u[j] = True, u0[j]


def _polish_en(A, w, u, u0, lb, ub, alpha, floor_row=0.0, it_max=None):
    """
    Exact Step 2 point for 0 ≤ α ≤ 1 by a primal active-set method from
    the verified solver point u.

    Each cell is fixed (on a bound or its kink) or free. On the free set F
    with the signs s of d_F, the equality problem min α·‖d_F‖₂² +
    (1 - α)·s_Fᵀ·d_F s.t. B·u = w is solved for the correction of u: its
    rows by B_F⁺ (singular values of B_F below 10·max(B.shape)·eps·‖B‖₂,
    the noise of a truncated SVD, dropped), its null-space part from d_F
    and N·Nᵀ·s_F (N: null space of B_F) separately, so that the large
    (1 - α)/(2·α)·s_F of a small α does not cancel against u0, then two
    passes of refinement of the rows and of the free conditions, each
    residual exact to its own terms. A step that would change a sign or
    cross a bound stops there and fixes that cell; at a full step, cells
    that end on (or by noise across) their kink or a bound are fixed
    there, and then the most violated kink or bound condition is
    released, one at a time. Rows that the free set cannot meet release
    one fixed cell in them. For α = 0 (a linear program), a minimum-norm
    step restores the rows, f decreases along -N·Nᵀ·s_F until a cell
    blocks, and a released cell moves by a simplex-like step. A repeated
    active set switches the release to Bland's rule.

    Every tolerance is componentwise: a row is met within 10·eps·(n_i +
    1) of its own terms (n_i: its entries) plus `floor_row`; a cell is on
    a bound or its kink within t_j, the rounding level of its own value
    and anchor plus the largest move that keeps each of its rows within
    its tolerance; a step below the rounding level of the cell (t_j, or
    B_F⁺ applied to the tolerances of the rows) does not block; a KKT
    condition holds within the rounding level of its own terms and of λ
    (as propagated from the free conditions), plus 2·α times that of its
    cell.

    Parameters
    ----------
    A : np.ndarray
        A_k (m × n).
    w, u, u0, lb, ub : np.ndarray
        w*, the verified solver point, the anchor and the bounds (units
        of u; -inf/inf if unbounded).
    alpha : float
        α, 0 ≤ α ≤ 1.
    floor_row : float, np.ndarray or callable, default = 0.0
        Absolute floor of the tolerance of each row, a scalar, one value
        per row or a function of u that returns them (the solve: the
        rounding of each row's unknowns, 10·eps·(|A_k|·σ)_i, plus the
        noise of a truncated A_k in the row).
    it_max : int or None, default = None
        Limit of the iterations (4·n + 20 if None).

    Returns
    -------
    tuple
        (u, None): the polished point (1-D, units of u); or (None, reason)
        with reason 'cycle', 'limit', 'overfixed', 'free unmet', 'locked',
        'unbounded' or 'rows'.
    """
    B      = np.asarray(A, dtype=np.float64)
    B_abs  = np.abs(B)
    w      = np.ravel(w).astype(np.float64)
    u0     = np.ravel(u0).astype(np.float64)
    u      = np.ravel(u).astype(np.float64).copy()
    lb, ub = np.ravel(lb), np.ravel(ub)
    n, m   = u.size, w.size
    c, a   = 1.0 - alpha, alpha
    it_max = 4 * n + 20 if it_max is None else it_max
    # entries above the rounding noise of a truncated SVD (as in _polish)
    a_tiny = max(B.shape) * _EPS * np.max(B_abs, initial=0.0)
    big    = B_abs > a_tiny
    nnz_r  = np.sum(big, axis=1)
    nnz_c  = np.sum(big, axis=0)
    B_inv  = np.where(big, 1.0 / np.where(big, B_abs, 1.0), 0.0)
    e_row  = lambda v: _row_tol(B_abs, w, v, nnz_r, floor_row)
    own    = lambda v: 4.0 * _EPS * (np.abs(v) + np.abs(u0))

    def t_cell(v):
        # rounding level of each cell at v on a bound (of its value) and on
        # its kink (also of its anchor: one of 1.3e6 put a cell of 7e-11
        # on its bound 0, a cycle), plus the largest move that keeps each
        # of its rows within its tolerance
        rho = np.min(np.where(big, e_row(v)[:, None] * B_inv, np.inf),
                     axis=0, initial=np.inf)
        rho = np.where(np.isfinite(rho), rho, 0.0)
        return 4.0 * _EPS * np.abs(v) + rho, own(v) + rho

    s_cut  = (10.0 * max(B.shape) * _EPS *
              (np.linalg.norm(B, 2) if B.size else 0.0))
    sets   = _sets(u, u0, lb, ub, *t_cell(u))
    fix, at_lb, at_ub, kink, free = sets
    s      = np.sign(u - u0)
    u      = np.where(fix | at_lb, lb, np.where(at_ub, ub,
                      np.where(kink, u0, u)))
    seen   = set()
    bland  = False                                     # anti-cycling rule
    need   = np.zeros(n, dtype=bool)                   # released for rows
    for _ in range(it_max):
        res   = w - B @ u
        rows  = bool(np.all(np.abs(res) <= e_row(u)))  # rows met at u
        key   = (free.tobytes(), at_lb.tobytes(), at_ub.tobytes(),
                 s[free].tobytes(), rows)
        if key in seen:
            # a degenerate vertex (cells on one common bound): the
            # smallest violated index is released from now on (Bland)
            if bland:
                return None, "cycle"
            bland, seen = True, set()
        seen.add(key)
        B_F   = B[:, free]
        n_F   = B_F.shape[1]
        U_F, s_F, Vt_F = (np.linalg.svd(B_F, full_matrices=False)
                          if n_F and m else
                          (np.zeros((m, 0)), np.zeros(0),
                           np.zeros((0, n_F))))
        # A_k (a truncated SVD) carries noise of eps·‖A_k‖ in each entry:
        # two free columns of 1 and -1 kept a singular value of 3.5e-15,
        # and B_F⁺·r moved both by 1.5e11 (an LP polish 34% worse)
        k_F   = s_F > max(max(B_F.shape) * _EPS *
                          np.max(s_F, initial=0.0), s_cut)
        U_k   = U_F[:, k_F]
        V_k   = Vt_F[k_F].T
        P     = (V_k / s_F[k_F]) @ U_k.T              # B_F⁺
        P_abs = np.abs(P)
        V_abs = np.abs(V_k)
        # terms summed in V_kᵀ·x (nonzeros of each column) and in V_k·y
        n_V   = np.sum(V_k != 0.0, axis=0) + V_k.shape[1]

        def null(x, ex):
            # N·Nᵀ·x = x - V_k·V_kᵀ·x with its entries at the rounding
            # level of their terms (ex: that of x) set to 0, as 1/(2·α)
            # times such noise is not a step (x3 = x4 split by 1.8e-4 at
            # α = 1e-12, identical columns)
            ex  = np.broadcast_to(ex, x.shape)
            q   = x - V_k @ (V_k.T @ x)
            rnd = (ex + V_abs @ (V_abs.T @ ex) + 2.0 * _EPS *
                   (np.abs(x) + V_abs @ (n_V * (V_abs.T @ np.abs(x)))))
            return np.where(np.abs(q) > rnd, q, 0.0)

        s_f   = s[free]
        d_F   = u[free] - u0[free]
        lim   = 1.0
        # the rows: a minimum-norm step, refined twice (each residual is
        # exact to its own terms, while B_F⁺ mixes a row of 9 with rows of
        # 7.6e8)
        p     = P @ res
        for _r in range(2):
            u_r = u.copy()
            u_r[free] += p
            p   = p + P @ (w - B @ u_r)
        # rows that the free set cannot meet in their own terms (without
        # the null-space part: noise of 1e-16 in A_k times its step of 6e5
        # at α = 1e-6 missed a row by 2e-11): one cell fixed in them is
        # released
        u_n = u.copy()
        u_n[free] += p
        r_n = w - B @ u_n
        bad = np.abs(r_n) > e_row(u_n)
        if bad.any():
            # their residual that the free set cannot remove (on the null
            # space of B_Fᵀ) and the rows that share it: a large cell on
            # its kink left a row of 7 unmet by the rounding of a row of
            # 5e7 that both shared with the free cells
            q_r = r_n - U_k @ (U_k.T @ r_n)
            inv = bad | (np.abs(q_r) >= 1e-3 * np.max(np.abs(q_r[bad])))
            # the cell whose move reduces it most and is allowed: a kink
            # in either direction, a bound only inwards (releasing all of
            # them let a cell at its bound 2 run to 9.7)
            g_r = B[inv].T @ q_r[inv]
            ok  = (big[inv].any(axis=0) &
                   (kink | (at_lb & (g_r > 0.0)) | (at_ub & (g_r < 0.0))))
            if not ok.any():
                return None, "overfixed"
            j = int(np.argmax(np.where(ok, np.abs(g_r), -1.0)))
            if kink[j]:
                s[j], kink[j] = np.sign(g_r[j]), False
            elif at_lb[j]:
                s[j], at_lb[j] = np.sign(lb[j] - u0[j]) or 1.0, False
            else:
                s[j], at_ub[j] = np.sign(ub[j] - u0[j]) or -1.0, False
            free[j], need[j] = True, True
            continue
        if a > 0.0:
            # the null-space part: from d_F, and from s_F times its weight;
            # then two passes of refinement of the rows and of the free
            # conditions (by their residual after the fit of λ)
            p = (p - (d_F - V_k @ (V_k.T @ d_F)) -
                 c / (2.0 * a) * null(s_f, 0.0))
            for _r in range(2 if n_F else 0):
                u_r = u.copy()
                u_r[free] += p
                d_r = u_r[free] - u0[free]
                g   = 2.0 * a * d_r + c * s_f
                lam = -P.T @ g
                lam = lam - P.T @ (g + B_F.T @ lam)
                r_d = g + B_F.T @ lam
                ex  = 4.0 * _EPS * (nnz_c[free] + 2.0) * (
                      c + 2.0 * a * np.abs(d_r) +
                      B_abs[:, free].T @ np.abs(lam))
                p   = (p + P @ (w - B @ u_r) -
                       null(r_d, ex) / (2.0 * a))
        elif rows:
            # (α = 0) from a point that meets the rows: descend along
            # -N·Nᵀ·s_F, which keeps them
            p   = -null(s_f, 0.0)
            lim = np.inf
        t_b, t_u = t_cell(u)
        # rounding level of a step on a free cell: t_j, or B_F⁺ applied to
        # the tolerances of the rows (a direction: its noise is set to 0)
        acc = t_u.copy()
        acc[free] = np.maximum(acc[free], own(u)[free] + P_abs @ e_row(u))
        if np.any(p != 0.0):
            thr = acc if np.isfinite(lim) else np.zeros(n)
            tau, j_b, kind = _ratio_test(u, p, u0, lb, ub, s, free, lim,
                                         thr)
            if not np.isfinite(tau):
                return None, "unbounded"               # (LP)
            u_t = u.copy()
            u_t[free] = u[free] + tau * p
            u[free] = np.clip(u_t[free], lb[free], ub[free])
            if j_b >= 0:
                _move(j_b, kind, u, lb, ub, u0, sets, t_u[j_b])
                continue
            # a full step: free cells on (or by noise across) a bound or
            # their kink are fixed there, and the rows are met again; a
            # cell released for the rows only if across (a cell of 5e7 one
            # ulp off its kink met a row of 7 that it shares with the free
            # cells, and on the kink cycled)
            t_b, t_u = t_cell(u)
            t_b, t_k = np.where(need, 0.0, t_b), np.where(need, 0.0, t_u)
            l_lb = free & np.isfinite(lb) & (u_t - lb <= t_b)
            l_ub = free & np.isfinite(ub) & (ub - u_t <= t_b) & ~l_lb
            l_k  = free & ~(l_lb | l_ub) & (s * (u_t - u0) <= t_k)
            if (l_lb | l_ub | l_k).any():
                for j in np.flatnonzero(l_lb | l_ub | l_k):
                    _move(j, "lb" if l_lb[j] else "ub" if l_ub[j] else
                          "kink", u, lb, ub, u0, sets, t_u[j])
                continue
            if a == 0.0:
                continue                               # descend further
            acc = t_u.copy()
            acc[free] = np.maximum(acc[free],
                                   own(u)[free] + P_abs @ e_row(u))
        # multipliers of the free conditions (consistent at a full step)
        d   = u - u0
        g_F = 2.0 * a * d[free] + c * s[free]
        lam = -P.T @ g_F if n_F else np.zeros(m)
        for _r in range(2):                            # refinement, as above
            lam = lam - P.T @ (g_F + B_F.T @ lam) if n_F else lam
        # rounding level of each condition: of its own terms, of λ (B_F⁺ᵀ
        # applied to that of the free conditions) and 2·α·acc_j
        T_F = ((nnz_c[free] + 2.0) * (c + 2.0 * a * np.abs(d[free]) +
                                      B_abs[:, free].T @ np.abs(lam)))
        # ≥ the smallest float (α = 1: 0/0 for a cell in no row, at u0)
        allow = lambda l: np.maximum(4.0 * _EPS * (
                           (nnz_c + 2.0) * (c + 2.0 * a * np.abs(d) +
                                            B_abs.T @ np.abs(l)) +
                           B_abs.T @ (P_abs.T @ T_F)) + 2.0 * a * acc,
                           np.finfo(np.float64).tiny)
        v   = B.T @ lam
        e   = _viol_abs(v, d, alpha, sets, s, t_u) / allow(lam)
        if np.max(e[~free], initial=0.0) > 1.0 and m:
            # λ is not unique: the null space of B_Fᵀ (with the cutoff of
            # B_F⁺: scipy's own kept directions of 1e-16 that a large shift
            # of λ turned into violations of 4 on the free cells)
            N = (np.linalg.qr(U_k, mode="complete")[0][:, U_k.shape[1]:]
                 if n_F else np.eye(m))
            if N.shape[1]:
                dl = _lp_abs(B, N, v, d, alpha, sets, t_u)
                if dl is not None:
                    # the free conditions refitted: rounding of 1e-16 in N
                    # times a shift of 1.7e7 changed the multiplier of a
                    # row of 5 by 1.9e-9
                    l2 = lam + dl
                    l2 = l2 - P.T @ (g_F + B_F.T @ l2) if n_F else l2
                    v2 = B.T @ l2
                    e2 = (_viol_abs(v2, d, alpha, sets, s, t_u) /
                          allow(l2))
                    # by the sum (as the LP): an unavoidable largest
                    # violation leaves the largest one unchanged; the
                    # free conditions must stay met
                    if (np.sum(e2) < np.sum(e) and
                        np.max(e2[free], initial=0.0) <=
                        max(1.0, np.max(e[free], initial=0.0))):
                        v, e = v2, e2
        if np.max(e, initial=0.0) <= 1.0:
            if np.any(np.abs(w - B @ u) > e_row(u)):
                return None, "rows"
            return u, None
        # release the most violated kink or bound condition
        e_nf = np.where(kink | at_lb | at_ub, e, -1.0)
        j    = (int(np.flatnonzero(e_nf > 1.0)[0]) if bland and
                np.any(e_nf > 1.0) else int(np.argmax(e_nf)))
        if e_nf[j] <= 1.0:
            return None, "free unmet"
        # the move of u_j (α = 0): inwards from a bound (its sign of d may
        # differ: a cell at lb = 0 below an anchor of 1.5e10 moves up
        # with d < 0; moving by sign(d) stepped out and cycled)
        if kink[j]:
            s[j] = -np.sign(v[j] + 2.0 * a * d[j])
            kink[j], dir_j = False, s[j]
        elif at_lb[j]:
            # (a bound within t_j of the anchor: d_j follows the move)
            s[j] = (np.sign(lb[j] - u0[j]) if abs(lb[j] - u0[j]) > t_u[j]
                    else 1.0)
            at_lb[j], dir_j = False, 1.0
        else:
            s[j] = (np.sign(ub[j] - u0[j]) if abs(ub[j] - u0[j]) > t_u[j]
                    else -1.0)
            at_ub[j], dir_j = False, -1.0
        free[j] = True
        if a == 0.0:
            # a simplex-like step: u_j moves by s_j, the other free cells
            # keep the rows (if they can), then the ratio test; the entries
            # at the noise a_tiny of A_k add up to a_tiny·(‖p_o‖₁ + 1) to
            # a row (a zero row whose two cells are fixed at 0 was missed
            # by 1.7e-16)
            B_j = B[:, j]
            p_o = -P @ B_j * dir_j
            r_o = B_F @ p_o + B_j * dir_j
            t_o = (1e-9 * (np.abs(B_F) @ np.abs(p_o) + np.abs(B_j)) +
                   a_tiny * (np.sum(np.abs(p_o)) + 1.0))
            if np.any(np.abs(r_o) > t_o):
                return None, "locked"
            p_all = np.zeros(n)
            p_all[free & (np.arange(n) != j)] = p_o
            p_all[j] = dir_j
            # rounding level of p_o: B_F⁺ applied to the column of u_j
            thr = np.zeros(n)
            thr[free & (np.arange(n) != j)] = (
                10.0 * _EPS * (nnz_c[j] + V_k.shape[1] + 1.0) *
                (P_abs @ np.abs(B_j)))
            tau, j_b, kind = _ratio_test(u, p_all[free], u0, lb, ub, s,
                                         free, np.inf, thr)
            if not np.isfinite(tau):
                return None, "unbounded"
            u[free] = np.clip(u[free] + tau * p_all[free], lb[free],
                              ub[free])
            if j_b >= 0:
                _move(j_b, kind, u, lb, ub, u0, sets, t_cell(u)[1][j_b])
    return None, "limit"
