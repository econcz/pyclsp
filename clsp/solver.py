import warnings
warnings.filterwarnings(
    "ignore",
    message=r".*Converting (A|P) to a CSC.*",
    category=UserWarning,
    module=r"scs(\.|$)"
)
import numbers
import copy
from types import MethodType
import numpy as np
import scipy.linalg as la
import cvxpy as cp
from scipy.sparse import csc_matrix
from scipy.optimize import lsq_linear, linprog
from .utils import _numeric, _finite, _Options

def CLSPSolveInstance(
    self,
    problem: str = "",
    C: np.ndarray | None = None,
    S: np.ndarray | None = None,
    M: np.ndarray | None = None,
    b: np.ndarray | None = None,
    m: int | None = None,
    p: int | None = None,
    i: int = 1,
    j: int = 1,
    zero_diagonal: bool = False,
    r: int = 1,
    Z: np.ndarray | None = None,
    rcond: float | bool | None = None,
    tolerance: float | None = None,
    iteration_limit: int | None = None,
    final: bool | None = None,
    alpha: float | None = None,
    cond_tolerance: float | None = None,
    bounds: tuple | list | None = None,
    slack_sign: bool | None = None,
    scale: bool | None = None,
    *args,
    **kwargs,
) -> "CLSP":
    """
    Solve the Convex Least Squares Programming (CLSP) problem.

    This method performs a two-step estimation:
    (1) a pseudoinverse-based solution using either the Moore–Penrose or
        Bott–Duffin inverse, computed by bounded-variable least squares if
        bounds are set and optionally refined (r > 1);
    (2) a convex-programming correction using Lasso, Ridge or Elastic Net
        regularization (if enabled).
    All rows of A (C included) are least-squares rows; only the bounds on
    x and the signs of the S-block slacks are enforced exactly.

    Parameters
    ----------
    problem : str, optional
        Structural template for matrix construction. One of:
        - 'ap'   or 'tm' : allocation or tabular matrix problem.
        - 'cmls' or 'rp' : constrained-model least squares or RP-type.
        - ''     or other: General CLSP problems (user-defined C and/or M).

    C, S, M : array_like or None
        Blocks of the constraint matrix A = [C | S; M | Q] (arrays, lists
        or tuples). If `C` and/or `M` are provided, the matrix A is
        constructed accordingly. If both are None and A is not yet
        defined, an error is raised. The rows of C and M are both fitted
        in the least-squares sense. Rejected with a CLSPError, also in b
        and Z:
        - non-numeric, ragged or > 2-D inputs;
        - masked entries of an np.ma array and dates or times
          (datetime64, timedelta64, datetime), also inside lists, tuples
          and object arrays;
        - an input whose conversion method (e.g. __array__) fails, with
          its exception as the cause.

    b : array_like or None
        Right-hand side vector. Must have as many rows as A. Required. If
        C, M and (m, p) are not provided, the stored specification (A
        without Q) is reused with the new b.

    m, p : int or None
        Dimensions of X ∈ ℝ^{m×p}, relevant for allocation problems ('ap');
        positive whole numbers (whole floats such as 2.0 are accepted). In
        other problems, they only set the shape of x: m·p (or m or p alone,
        a divisor) must match the number of columns of C and M (else a
        CLSPError).

    i, j : int, default = 1
        Grouping sizes for row and column sum constraints in AP problems;
        positive whole numbers that divide m and p.

    zero_diagonal : bool, default = False
        If True, adds soft model rows x_kk = 0 for the diagonal of X in AP
        problems (exact zeros via equal bounds, lo = hi = 0). The rows are
        appended to M without merging: a known diagonal cell in M and its
        row x_kk = 0 are both fitted in least squares.

    r : int, default = 1
        Number of refinement iterations of Step 1, a whole number ≥ 1
        (else a CLSPError). If r > 1 and M rows exist, Step 1 is repeated
        with the slack block Q = diag(-sign(e_M)), e_M = b_M - M·x, which
        moves the misfit of the M rows into the residual slacks. Details:
        - entries |e_i| ≤ tolerance · max(‖b‖₂, ‖M·x‖₂) count as zeros;
        - with scale=False, Q has entries ±1 in any units, so a common
          rescaling of C, S, M and b can change the estimate for r > 1;
          with scale=True, it does not.

    Z : np.ndarray or None
        A symmetric idempotent matrix (projector) defining the subspace for
        Bott–Duffin pseudoinversion. If None, the stored matrix is kept
        (initially the identity, the Moore–Penrose case). zhat0, zhat and
        z lie in the subspace of Z (projected by Z; the coordinates with
        Z_jj = 0 of a diagonal Z are exactly 0, also in Step 2).

    rcond : float, bool or None, default = None
        Relative cutoff on the singular values of A·Z. A_k is A·Z with the
        singular values σ ≤ rcond·σ_max set to zero, used in Step 1
        (zhat0 = A_k⁺·b and the bounded fit), for w* and in Step 2:
        - False: sqrt(max(A.shape) · eps) (initial value)
        - True : `tolerance`
        - float: the given cutoff, finite and in [0, 1)
        - None : the stored value is kept
        Any other value (e.g. NaN, a negative number or a value ≥ 1, which
        would discard every singular value) raises a CLSPError.

    tolerance : float or None, default = None
        Convergence tolerance for the NRMSE change between iterations (the
        iteration also stops if NRMSE = inf in both, i.e. sd(b) = 0); it
        also scales the tolerances of Step 1, Step 2 and the check of Z.
        It must be a finite positive number (else a CLSPError). If None,
        the stored value is kept (initially sqrt(eps)).

    iteration_limit : int or None, default = None
        Maximum number of iterations of the refinement loop and of
        active-set passes in the bounded Step 1. If None, the stored
        value is kept (initially 50).

    final : bool or None, default = None
        If True, Step 2 is solved: `z` minimizes a weighted L1/L2 norm
        around the anchor `zhat0` subject to A_k·z = w*, `bounds` and
        `slack_sign`, where w* = A_k·zhat. For Z = I and α = 1, z is the
        minimum-norm (bounded) least-squares solution. If None, the stored
        value is kept (initially True). Details:
        - without a solver: a feasible zhat0 is returned
          (status["solver"] = "none (anchor feasible)"); otherwise, if A
          has no rows or no columns, zhat0 clipped to the bounds, the
          exact minimizer ("none (no equality rows)");
        - scales: s_u = ‖zhat‖∞ (else ‖zhat0‖∞, else 1; in u = D⁻¹·z),
          f = the scale of the equality rows; the program is solved in
          v = u / s_u with the rows divided by f;
        - verification: z = zhat is returned with a RuntimeWarning if
          1) the solver fails; 2) the bound error of z exceeds
          tol_v = sqrt(tolerance) · s_u; 3) its equality error exceeds
          sqrt(tolerance) · f or, in the units of z,
          ‖A_k⁺·(A_k·z − w*)‖₂ > tol_v (a small singular value can hide
          a large error in z); 4) its objective exceeds that of zhat
          (which is feasible) by more than sqrt(tolerance) ·
          max(f(zhat), tolerance · (s_u + s_u²));
        - retry: the default OSQP is first retried with CLARABEL
          (status["retry"]);
        - loose bounds: bounds that no minimizer can reach (outside
          z_a ± (2·r + tol_v), z_a = the anchor in u,
          r = min(f(zhat) / (1 − α), sqrt(f(zhat) / α))) are not passed
          to the solver, since a loose bound degrades its accuracy;
        - polish: for α = 1, a verified solution is polished on its
          active set (status["polish"]); the polished point is kept only
          if every row is met and its objective is not larger than that
          of the solution (up to the tolerance of the comparison with
          zhat). The variables that it fixed in an unmet row are
          released, and a point so reached must meet the rows and the
          sign conditions of its multipliers at the rounding level. If
          no polished point meets every row, the one closest to the rows
          is kept if it is closer than the solution (status["polish"]
          False).

    alpha : float or None, default = None
        Regularization parameter in [0, 1]:
        - α = 0: Lasso (L1 norm)
        - α = 1: Ridge (L2 norm)
        - 0 < α < 1: Elastic Net (its effect depends on the units of x)
        If None, α = 1. Solved with CLARABEL (α < 1) or OSQP (α = 1,
        with eps_abs = eps_rel = 1e-10 and max_iter = 100000 unless
        given), unless `solver` is passed in kwargs.

    cond_tolerance : float or None, default = None
        Relative singular-value cutoff of the condition numbers, a finite
        number in [0, 1) (stored in self.cond_tolerance). If None, the
        implementation uses an internal relative cutoff of 1e-14.

    bounds : tuple, list or None, default = None
        Bounds on x, enforced in Step 1 by bounded-variable least squares
        on A_k (verified by the KKT conditions, else scipy's BVLS with a
        RuntimeWarning) and imposed as constraints in Step 2. One of:
        - None           : no bounds (a previously set value is kept).
        - (lo, hi)       : the same bounds for all x.
        - [(lo, hi), ...]: one pair per element of x, i.e. per variable
                           (a column shared by C and M), or a single pair.
        None inside a pair denotes an unbounded side. The bounds apply to x
        only; the slacks are restricted by slack_sign. Bounds require a
        diagonal (0/1) Z and must admit 0 where Z_jj = 0.

    slack_sign : bool or None, default = None
        If True, the S-block slacks must be ≥ 0 (S_ii = +1 encodes ≤,
        S_ii = -1 encodes ≥); Q is never constrained. If None, the stored
        value is kept (initially False).

    scale : bool or None, default = None
        If True, the columns of A·Z are equilibrated, A·Z·D with
        D = diag(1/‖(A·Z)_j‖₂) (1 for zero columns), and Steps 1
        and 2 are solved in u = D⁻¹·z (minimum norm in u). Requires a
        diagonal (0/1) Z. If None, the stored value is kept (initially
        False).

    *args, **kwargs : optional
        Additional arguments passed to the CVXPY solver backend. `solver`
        must be None (the default) or one solver name, a string in any
        case (e.g. "clarabel"); a list or an array raises a CLSPError, and
        a name that is not installed falls back to zhat with a
        RuntimeWarning.

    Attributes Set
    ---------------
    self.A : np.ndarray
        Canonical design matrix constructed from (C, S, M, Q).

    self.b : np.ndarray
        Conformable right-hand side vector.

    self.Z : np.ndarray
        Projector matrix used for Bott–Duffin inversion.

    self.r : int
        Number of refinement iterations performed.

    self.r_max : int
        Requested number of refinement iterations (reused by `corr()`,
        `ttest()` and `cv_alpha()`).

    self.zhat : np.ndarray
        Step 1 estimate (zhat0 without bounds, else the BVLS solution).

    self.zhat0 : np.ndarray
        Unbounded Step 1 estimate A_k⁺·b, the anchor of Step 2.

    self.rank, self.sv_discarded : int, np.ndarray
        Effective rank of A·Z (the rank of A_k) and the discarded singular
        values, of A·Z·D if `scale` is True.

    self.x_lb, self.x_ub : np.ndarray
        Lower and upper bounds on x (-inf/inf if unbounded).

    self.fixed, self.fixed_at : np.ndarray
        Components of z fixed at a bound in Step 1 (the final working
        set, not the set of binding bounds) and the pass of fixing
        (0 = not fixed).

    self.alpha : float
        Regularization parameter.

    self.z : np.ndarray
        Final estimate after optional convex refinement.

    self.rho : float or None
        Smallest residual norm ‖b - w*‖₂ of the retained system A_k
        (singular values above the cutoff) under the bounds (None if
        `final` is False).

    self.residual : float
        Residual norm ‖b - A·z‖₂ with the original A; equals rho unless
        singular values were discarded.

    self.status : dict
        Statuses of Step 1 ("step1"), the w* fit ("rho") and Step 2
        ("final"), the Step 2 solver ("solver"), a CLARABEL retry
        ("retry"), the α = 1 polish ("polish"), the verification
        tolerance ("tol_v"), the achieved errors ("kkt_error",
        "bound_error", "eq_error") and the column scaling ("scale").

    self.x, self.y : np.ndarray
        Variable and slack components reshaped from `z`.

    self.nrmse : float
        Normalized root mean squared error over the full system.

    self.r2_partial : float or np.nan
        R² for the M block (nan without M rows), computed from partial
        residuals.

    self.nrmse_partial : float
        NRMSE over the M block (nan without M rows).

    self.kappaA, self.kappaB, self.kappaC : float
        Condition numbers of A, of B = A·C_canon⁺ and of the constraint
        rows C_canon (cutoff `cond_tolerance`, not `rcond`).

    self.z_lower, self.z_upper : np.ndarray
        Condition-weighted sensitivity band for z (heuristic),
        z ∓ |z|·κ(A)·‖b - A·z‖₂ / ‖b‖₂.

    Returns
    -------
    self

    Raises
    ------
    CLSPError
        If the design matrix A or right-hand side b is malformed,
        inconsistent, not finite (NaN or inf in C, S, M, b or Z) or
        incompatible with the structural assumptions of the problem.

    Examples
    --------
    >>> import numpy as np
    >>> from clsp import CLSP
    >>> # AP (TM): known row and column sums of a 3 x 3 matrix, x >= 0
    >>> model = CLSP().solve(problem="ap", b=[1, 10, 10, 1, 10, 10], m=3, p=3,
    ...                      bounds=(0, None))
    >>> print(np.round(model.x, 4))
    [[0.   0.5  0.5 ]
     [0.5  4.75 4.75]
     [0.5  4.75 4.75]]
    >>> st = model.status
    >>> print(st["step1"], st["final"], st["solver"])
    converged optimal OSQP
    """
    # (rmsa), (nrmse_ttest), (cv_alpha_result) Reset previous diagnostics
    self.rmsa, self.rmsa_i                 = None, []
    self.rmsa_dkappaC, self.rmsa_dkappaB   = [], []
    self.rmsa_dkappaA, self.rmsa_dnrmse    = [], []
    self.rmsa_dzhat, self.rmsa_dz          = [], []
    self.rmsa_dx, self.rmsa_failures       = [], 0
    self.nrmse_ttest, self.nrmse_ttest_key = [], None
    self.nrmse_ttest_failures              = 0
    self.cv_alpha_result                   = None

    # (controls) Scalar options, validated before any use
    if not isinstance(problem, str):
        raise self.error("problem must be a string.")
    for name, v in (("final", final), ("slack_sign", slack_sign),
                    ("scale", scale), ("zero_diagonal", zero_diagonal)):
        if not (v is None or isinstance(v, (bool, np.bool_)) or
                (isinstance(v, numbers.Integral) and v in (0, 1))):
            raise self.error(f"{name} must be None, True or False.")
    if (cond_tolerance is not None and
        (isinstance(cond_tolerance, (bool, np.bool_)) or
         not isinstance(cond_tolerance, numbers.Real) or
         not _finite(cond_tolerance) or
         not 0.0 <= cond_tolerance < 1.0)):
        raise self.error("cond_tolerance must be None or a finite number in "
                         "[0, 1).")
    # kept for the refits of corr() (None: the internal cutoff)
    self.cond_tolerance = (float(cond_tolerance) if cond_tolerance is not None
                           else None)
    if kwargs.get("solver", "") is None:               # None: the default
        kwargs.pop("solver")                           # (and the retry)
    # one solver name in any case, not a list or an array (a name that is
    # not installed fails in Step 2 and leads to the fallback to zhat)
    if "solver" in kwargs:
        if not isinstance(kwargs["solver"], str):
            raise self.error("solver must be None or the name of a CVXPY "
                             "solver (a string).")
        kwargs["solver"] = kwargs["solver"].upper()
    # the CVXPY options, reused by the refits of the diagnostics (their
    # values are shared by the copies of the model)
    self.solver_kwargs = _Options({k: v for k, v in kwargs.items()
                                   if k != "rcond"})
    # (A), (b) Construct a conformable canonical form for the CLSP estimator
    if (C is not None or M is not None) or (m is not None and p is not None):
        self.canonize(problem, C, S, M, None, b,
                               m, p, i, j, zero_diagonal)
    elif self.A_base is None:
        raise self.error("At least one of C, M, m, or p must be provided.")
    elif b is not None:                                # stored A, new b
        b = _numeric(b, "b", self.error, 1).reshape(-1, 1)
        if self.A_base.shape[0] != b.shape[0]:
            raise self.error(f"The matrix A and vector b must have the same "
                             f"number of rows: A has {self.A_base.shape[0]}, "
                             f"but b has {b.shape[0]}.")
        self.b = b
    self.A     = self.A_base                           # A without Q
    m, p       = self.spec["m"], self.spec["p"]        # dimensions of X
    if self.A.shape[0] != self.b.shape[0]:
        raise self.error(f"The matrix A and vector b must have the same "
                         f"number of rows: A has {self.A.shape[0]}, but "
                         f"b has {self.b.shape[0]}.")

    # (r), (Z), (rcond), (tolerance), (iteration_limit), (bounds) Options of
    # Step 1, validated before the bounds are built
    if (isinstance(r, (bool, np.bool_)) or not isinstance(r, numbers.Real)
        or not _finite(r) or r != int(r) or r < 1):
        raise self.error("Number of refinement iterations r must be ≥ 1.")
    r = int(r)
    if Z is not None:
        self.Z = _numeric(Z, "Z", self.error)
    elif self.Z is None:
        self.Z = np.eye(self.A.shape[1], dtype=np.float64)
    else:
        self.Z = self.Z[0:self.A.shape[1], 0:self.A.shape[1]]
    if not (np.all(np.isfinite(self.A)) and np.all(np.isfinite(self.b)) and
            np.all(np.isfinite(self.Z))):
        raise self.error("C, S, M, b and Z must be finite (no NaN or inf).")
    if rcond is not None:
        if isinstance(rcond, np.bool_):
            rcond = bool(rcond)
        if (not isinstance(rcond, bool) and
            not (isinstance(rcond, numbers.Real) and _finite(rcond) and
                 0.0 <= rcond < 1.0)):
            raise self.error("rcond must be None, True, False or a finite "
                             "number in [0, 1).")
        self.rcond = (rcond if isinstance(rcond, bool) else
                      float(rcond))                    # e.g. a Fraction
    if tolerance is not None:
        if (isinstance(tolerance, (bool, np.bool_)) or
            not isinstance(tolerance, numbers.Real) or
            not _finite(tolerance) or tolerance <= 0.0):
            raise self.error("tolerance must be a finite positive number.")
        # np.isclose() fails on a Fraction
        self.tolerance = float(tolerance)
    if iteration_limit is not None:
        if (isinstance(iteration_limit, (bool, np.bool_)) or
            not isinstance(iteration_limit, numbers.Real) or
            not _finite(iteration_limit) or iteration_limit < 1 or
            iteration_limit != int(iteration_limit)):
            raise self.error("iteration_limit must be a positive whole "
                             "number.")
        self.iteration_limit = int(iteration_limit)
    if bounds is not None:
        if isinstance(bounds, np.ndarray) and (np.iscomplexobj(bounds) or
                                               not 1 <= bounds.ndim <= 2):
            # 0-D: no len(); a complex scalar in a list fails below
            raise self.error("bounds must be real (not complex) and have "
                             "1 or 2 dimensions.")
        if (isinstance(bounds, str) or not hasattr(bounds, "__len__") or
            len(bounds) == 0):                         # [] is not "None"
            raise self.error("bounds must be None, a (lo, hi) pair, or a "
                             "non-empty sequence of (lo, hi) pairs.")
        self.bounds = bounds
    if slack_sign is not None:
        self.slack_sign = bool(slack_sign)
    if scale is not None:
        self.scale = bool(scale)
    # the shape first (Z @ Z of a non-square Z raises), then the projector
    n_A = self.A.shape[1]
    if self.Z.ndim != 2 or self.Z.shape != (n_A, n_A):
        raise self.error(f"Matrix Z must be symmetric, idempotent and "
                         f"match the number of columns in A: expected "
                         f"({n_A}, {n_A}), got {self.Z.shape}.")
    # an absolute test (rtol=0): the entries of a projector are at most 1
    # in absolute value; numpy's default rtol=1e-5 would accept e.g.
    # Z = 0.999995 for tolerance=1e-12
    if (not np.allclose(self.Z, self.Z.T, rtol=0, atol=self.tolerance)
        or not np.allclose(self.Z @ self.Z, self.Z, rtol=0,
                           atol=self.tolerance)):
        raise self.error(f"Matrix Z must be symmetric, idempotent and "
                         f"match the number of columns in A: Z is "
                         f"({n_A}, {n_A}) but not symmetric and idempotent "
                         f"(within tolerance).")
    # (x_lb), (x_ub) Bounds on x and, if signed, on the S-block slacks
    n_x = self.C_idx[1]
    try:
        pairs = ([] if self.bounds is None else
                 [self.bounds] if len(self.bounds) == 2 and
                                  all(v is None or
                                      isinstance(v, numbers.Real)
                                      for v in self.bounds) else
                 list(self.bounds))
        if pairs and (len(pairs) not in {1, n_x} or
                      any(len(v) != 2 for v in pairs)):
            raise ValueError
        lb, ub = np.array([[-np.inf if v[0] is None else v[0],
                             np.inf if v[1] is None else v[1]]
                           for v in pairs] or [[-np.inf, np.inf]],
                          dtype=np.float64).T
        if np.any(np.isnan(lb)) or np.any(np.isnan(ub)) or np.any(lb > ub):
            raise ValueError
    except (TypeError, ValueError):
        raise self.error(f"bounds must be None, a (lo, hi) pair, or a "
                         f"sequence of {n_x} (or 1) (lo, hi) pairs with "
                         f"lo ≤ hi.")
    self.x_lb  = np.broadcast_to(lb, (n_x,)).copy()
    self.x_ub  = np.broadcast_to(ub, (n_x,)).copy()
    S_idx      = self.S_idx if self.S_idx[0] is not None else (n_x, n_x)
    lb_z       = np.full(self.A.shape[1], -np.inf)     # bounds on z
    ub_z       = np.full(self.A.shape[1],  np.inf)
    lb_z[:n_x] = self.x_lb
    ub_z[:n_x] = self.x_ub
    if self.slack_sign:
        lb_z[S_idx[0]:S_idx[1]] = 0.0
    bounded = bool(np.any(np.isfinite(lb_z)) or np.any(np.isfinite(ub_z)))
    if bounded and not np.allclose(self.Z, np.diag(np.diag(self.Z)),
                                   atol=self.tolerance):
        raise self.error("bounds require a diagonal (0/1) Z.")
    if bounded and np.any((np.diag(self.Z) < 0.5) & ((lb_z > 0) |
                                                    (ub_z < 0))):
        raise self.error("bounds conflict with Z: a coordinate excluded by "
                         "Z (Z_jj = 0) is 0, but its bounds exclude 0.")
    if self.scale and not np.allclose(self.Z, np.diag(np.diag(self.Z)),
                                      atol=self.tolerance):
        raise self.error("scale requires a diagonal (0/1) Z.")

    # (zhat) Bounded least squares on A_k, iterated if r > 1
    eps_cut    = lambda A: np.sqrt(max(A.shape) * np.finfo(float).eps)
    rtol       = lambda A: (eps_cut(A) if self.rcond is False else
                            self.tolerance if self.rcond is True else
                            self.rcond)
    to_z       = lambda u: np.clip(_in_Z(self.Z, d.reshape(-1, 1) * u),
                                   lb_z.reshape(-1, 1), ub_z.reshape(-1, 1))
    self.r_max = r
    r_max      = r if self.A.shape[0] > self.C_idx[0] else 1
    for n_iter in range(1, 1 + r_max):
        # save the NRMSE of the previous step, construct Q and augment Z
        if n_iter > 1:
            nrmse_prev = (lambda residuals, sd:
                          np.linalg.norm(residuals) / np.sqrt(sd.shape[0]) /
                          _sd(sd) if _sd(sd) > 0 else
                          np.inf)(self.b - self.A @ self.zhat, self.b)
            Mx         = (self.A[self.C_idx[0]:, :self.C_idx[1]] @
                          self.zhat[:self.C_idx[1]])
            e          = self.b[self.C_idx[0]:] - Mx   # e_M = b_M - M·x
            # rounding noise, relative to the scale of b, M·x
            e[np.abs(e) <= self.tolerance *
                           max(np.linalg.norm(self.b),
                               np.linalg.norm(Mx))] = 0.0
            Q       = np.diagflat(-np.sign(e))
            self.A  = np.hstack([self.A_base[:, :S_idx[1]],
                                 np.vstack([np.zeros((self.C_idx[0],
                                                      Q.shape[1])), Q])])
            Z_delta = self.A.shape[1] - self.Z.shape[0]
            if Z_delta > 0:                            # augment Z by I
                self.Z = np.block([[self.Z,
                                    np.zeros((self.Z.shape[0], Z_delta))],
                                   [np.zeros((Z_delta, self.Z.shape[1])),
                                    np.eye(Z_delta, dtype=np.float64)]])
                lb_z   = np.r_[lb_z, np.full(Z_delta, -np.inf)]
                ub_z   = np.r_[ub_z, np.full(Z_delta,  np.inf)]
        # (optional) column scaling D = diag(d), u = D⁻¹·z
        d          = ((lambda n: 1.0 / np.where(n > 0, n, 1.0))(
                             np.linalg.norm(self.A @ self.Z, axis=0))
                      if self.scale else np.ones(self.A.shape[1]))
        lb_u, ub_u = lb_z / d, ub_z / d                # bounds on u
        # A_k: A·Z·D with the singular values below the cutoff set to zero
        try:
            # an empty A·Z gives empty factors (as in rclsp)
            U, s, Vt = _svd(self.A @ self.Z * d)
        except (np.linalg.LinAlgError, ValueError):
            raise self.error("Pseudoinverse estimate zhat failed: SVD did "
                             "not converge.")
        keep              = s > rtol(self.A) * np.max(s, initial=0.0)
        A_k               = (self.A @ self.Z * d if np.all(keep) else
                             (U[:, keep] * s[keep]) @ Vt[keep])
        self.rank         = int(np.sum(keep))
        self.sv_discarded = s[~keep]
        u0                = _in_Z(self.Z, Vt[keep].T @ ((U[:, keep].T @
                                  self.b) / s[keep].reshape(-1, 1)))
        self.zhat0        = d.reshape(-1, 1) * u0
        # solve the bounded least-squares problem on A_k (BVLS); the bound
        # tolerance tolerance·max|b| / max|A·Z| is in the units of z (max|b|
        # if A is of 0/1, e.g. a table) and is converted to u; it has no
        # floor of 1, so that it follows a common rescaling of b (a table in
        # units of 1e-9 would otherwise lie within the tolerance of 0)
        a_max             = np.max(np.abs(self.A @ self.Z), initial=0.0)
        # A may carry units: C and b in units of 1e9 leave z as is
        s_z               = np.max(np.abs(self.b), initial=0.0) / (
                                a_max if a_max > 0.0 else 1.0)
        s_z               = s_z if np.isfinite(s_z) and s_z > 0.0 else 1.0
        if bounded:
            (u_hat, fixed,
             fixed_at, s_step1,
             e_step1) = _bvls(A_k, self.b, lb_u, ub_u,
                              np.diag(self.Z) > 0.5,
                              self.tolerance, self.iteration_limit,
                              U[:, keep],
                              tol_b=self.tolerance * s_z / d)
        else:
            u_hat    = u0.copy()
            fixed    = np.zeros(self.A.shape[1], dtype=bool)
            fixed_at = np.zeros(self.A.shape[1], dtype=int)
            s_step1  = "converged"
            e_step1  = float(np.max(np.abs(A_k.T @ (A_k @
                             u_hat - self.b)), initial=0.0))
        self.zhat  = to_z(u_hat)
        self.nrmse = (lambda residuals, sd:
                      np.linalg.norm(residuals) / np.sqrt(sd.shape[0]) /
                      _sd(sd) if _sd(sd) > 0 else
                      np.inf)(self.b - self.A @ self.zhat, self.b)
        # break on convergence (NRMSE = inf in both steps if sd(b) = 0)
        self.r     = n_iter
        if n_iter > 1:
            if (self.nrmse == nrmse_prev or
                abs(self.nrmse - nrmse_prev) < self.tolerance or
                n_iter > self.iteration_limit):
                del nrmse_prev, Q
                break
    self.fixed    = fixed
    self.fixed_at = fixed_at
    if not np.all(np.isfinite(self.zhat)):
        self.zhat = np.full((self.A.shape[1], 1), np.nan, dtype=np.float64)
        raise self.error("Pseudoinverse estimate zhat failed.")

    # (z) Final solution (if available), or set self.z = self.zhat
    if final is not None:
        self.final = bool(final)
    self.alpha = np.float64(1.0 if alpha is None else alpha)
    if self.final:
        # build the convex program (p_cvx), its equality rows (c_cvx) and its
        # solver (s_cvx) around the anchor zhat0
        A_csc = csc_matrix(A_k)
        # no equality rows or no unknowns: no CVXPY objects (CVXPY 1.8
        # rejects an empty Variable)
        no_eq = A_k.shape[0] == 0 or A_k.shape[1] == 0
        # scale s_u of the unknowns u for the Step 2 tolerances and
        # variables: ‖u_hat‖∞ of the bounded Step 1 fit (else ‖u0‖∞, else 1),
        # so that they follow a common rescaling of A and b; not the bounds
        # (a loose bound, e.g. 1e12, says nothing about the solution) and
        # not u0 first (it is huge along a small singular value)
        s_u   = next((v for v in (np.max(np.abs(u_hat), initial=0.0),
                                  np.max(np.abs(u0), initial=0.0))
                      if np.isfinite(v) and v > 0.0), 1.0)
        f_val = lambda u: float(                       # Step 2 objective
                (1 - self.alpha) * np.sum(np.abs(u.ravel() - u0.ravel())) +
                self.alpha * np.sum((u.ravel() - u0.ravel()) ** 2))
        # zhat is feasible for the program, so z must not be worse
        f_hat = f_val(np.clip(u_hat[:, 0], lb_u, ub_u))
        f_tol = np.sqrt(self.tolerance) * max(f_hat,
                    self.tolerance * (s_u + s_u ** 2))
        # v = u / s_u, of order 1 (u = D⁻¹·z)
        z_cvx = (cp.Variable(A_csc.shape[1])
                 if not no_eq else None)
        d_cvx = z_cvx - u0.flatten() / s_u if not no_eq else None
        if self.alpha == 0:                            # Lasso
            f_obj = cp.norm1(d_cvx) if not no_eq else None
            # CLARABEL, not ECOS, which is inaccurate on weak columns (as in
            # rclsp)
            s_cvx = cp.CLARABEL
        elif self.alpha == 1:                          # Ridge
            f_obj = cp.sum_squares(d_cvx) if not no_eq else None
            s_cvx = cp.OSQP
        else:
            # Elastic Net: the objective in u / s_u
            f_obj = (((1 - self.alpha) * cp.norm1(d_cvx) +
                      self.alpha * s_u * cp.sum_squares(d_cvx))
                     if not no_eq else None)
            s_cvx = cp.CLARABEL
        kw    = {k: v for k, v in kwargs.items()
                 if k not in {"rcond"}}
        s_cvx = kw.pop("solver", s_cvx)                # user override
        kw    = ({"eps_abs": 1e-10, "eps_rel": 1e-10,  # tight OSQP
                  "max_iter": 100_000} | kw if s_cvx == cp.OSQP else kw)
        s_all = [s_cvx] + ([cp.CLARABEL] if s_cvx == cp.OSQP and
                                            "solver" not in kwargs
                           else [])                    # retry of OSQP
        # bounds that no minimizer can reach are not passed to the solver:
        # f(u) ≤ f(zhat) gives |u_j - u0_j| ≤ r_u, and a loose bound far
        # outside u0 ± r_u (e.g. 1e12) degrades the solver's accuracy; the
        # verification below checks all bounds
        r_u   = min(f_hat / (1 - self.alpha) if self.alpha < 1 else np.inf,
                    np.sqrt(f_hat / self.alpha) if self.alpha > 0 else np.inf)
        # with a margin
        r_b   = 2 * r_u + np.sqrt(self.tolerance) * s_u
        i_lb  = np.flatnonzero(np.isfinite(lb_u) & (lb_u >= u0[:, 0] - r_b))
        i_ub  = np.flatnonzero(np.isfinite(ub_u) & (ub_u <= u0[:, 0] + r_b))
        # in units of v = u / s_u
        b_cvx = lambda z: (([z[i_lb] >= lb_u[i_lb] / s_u] if i_lb.size
                            else []) +
                           ([z[i_ub] <= ub_u[i_ub] / s_u] if i_ub.size
                            else []))
        # (bounded) least-squares fitted vector (w) and its residual (rho)
        w        = A_k @ u_hat                         # A_k·u0 if unbounded
        s_rho    = "bvls" if bounded else "pinv"
        s_ok     = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} # accepted statuses
        self.rho = np.linalg.norm(self.b - w)
        n_b      = np.linalg.norm(self.b)
        # scale of the terms of the equality rows
        f_eq     = max(n_b, np.linalg.norm(np.abs(A_k) @
                                           np.abs(u_hat)))
        f_b      = (min(max(1.0, n_b), f_eq) if f_eq > 0.0 else
                    max(1.0, n_b))                     # b, A_k·u_hat = 0
        A_v      = A_csc * s_u                         # A_k·u = A_v·v
        # A_k·u = w* (residual = rho), the rows divided by f_b to order 1,
        # whether small or large (in units of 1e6, the solver was inaccurate)
        c_cvx    = ([(A_v / f_b) @ z_cvx == w.flatten() / f_b]
                    if not no_eq else [])
        p_cvx    = (cp.Problem(cp.Minimize(f_obj), c_cvx + b_cvx(z_cvx))
                    if not no_eq else None)
        # tolerances: tol_v, tol_a of the bounds (units of u) and tol_ve,
        # tol_ae of ‖A_k·u - w*‖₂ (units of b); the *_a ones apply to the
        # anchor, which is exact (f_obj = 0) if feasible
        tol_v  = np.sqrt(self.tolerance) * s_u
        tol_a  = self.tolerance * s_u
        tol_ve = np.sqrt(self.tolerance) * f_b
        tol_ae = self.tolerance * f_b
        # the same error in units of u, ‖A_k⁺·(A_k·u - w*)‖₂: along a small
        # singular value, a large error in u changes A_k·u only slightly
        U_k, s_k = U[:, keep], s[keep]
        e_sol = lambda u: float(np.linalg.norm(
                (U_k.T @ (A_k @ u.reshape(-1, 1) - w)).ravel() /
                s_k)) if s_k.size else 0.0
        u_c   = np.clip(u0[:, 0], lb_u, ub_u).reshape(-1, 1)
        e_b   = np.max(np.r_[lb_u - u0[:, 0], u0[:, 0] - ub_u, 0.0])
        e_w   = max(np.linalg.norm(A_k @ u0 - w),      # verify the clipped
                    np.linalg.norm(A_k @ u_c - w))     # anchor, not only u0
        retry = None
        kept  = None                                   # verified solution
        if (e_w <= tol_ae and e_b <= tol_a and         # no solver is called
            e_sol(u_c) <= tol_a):
            kept  = (u_c, cp.OPTIMAL, "none (anchor feasible)")
            s_all = []
        elif no_eq:
            # no rows or no columns: the objective is separable, and the
            # clipped anchor is the exact minimizer
            kept  = (u_c, cp.OPTIMAL, "none (no equality rows)")
            s_all = []
        # solve and verify, else retry with CLARABEL or fall back to zhat
        for n_try, s_cvx in enumerate(s_all):
            try:
                with warnings.catch_warnings():        # status is verified
                    warnings.filterwarnings(
                        "ignore",
                        message=r"Solution may be inaccurate\.",
                        category=UserWarning
                    )
                    p_cvx.solve(*args, solver=s_cvx, verbose=False,
                                **(kw if n_try == 0 else {}))
                if p_cvx.status not in s_ok or z_cvx.value is None:
                    reason = f"status {p_cvx.status}"
                else:
                    # u = s_u·v
                    z_fin  = s_u * np.asarray(z_cvx.value,
                                              dtype=np.float64)
                    e_b    = np.max(np.r_[lb_u - z_fin, z_fin - ub_u, 0.0])
                    # in the subspace of Z: an excluded u_j is free in
                    # A_k·u = w*, and s_u·(solver noise) is not 0
                    z_fin  = _in_Z(self.Z, np.clip(z_fin, lb_u,
                                   ub_u).reshape(-1, 1))
                    e_w    = np.linalg.norm(A_k @ z_fin - w)
                    reason = (None if e_w <= tol_ve and e_b <= tol_v else
                              f"verification failed: ‖A_k·z - w*‖₂ = "
                              f"{e_w:.3e} (tol {tol_ve:.3e}), bound "
                              f"violation = {e_b:.3e}, tol_v = {tol_v:.3e}")
                    e_s    = e_sol(z_fin)              # in units of u
                    if reason is None and e_s > tol_v:
                        reason = (f"verification failed: ‖A_k⁺·(A_k·z - "
                                  f"w*)‖₂ = {e_s:.3e} > tol_v = "
                                  f"{tol_v:.3e}")
                    f_fin = f_val(z_fin)               # not worse than zhat
                    if reason is None and f_fin > f_hat + f_tol:
                        reason = (f"objective {f_fin:.6g} exceeds that of "
                                  f"zhat, {f_hat:.6g}")
            except (cp.SolverError, ValueError) as e:
                reason = f"{type(e).__name__}: {e}"
            if reason is None:
                kept = (z_fin, p_cvx.status, s_cvx)
                if p_cvx.status == cp.OPTIMAL:
                    break
            if n_try < len(s_all) - 1:                 # inaccurate or failed
                retry = f"{s_cvx}: {reason or 'status ' + p_cvx.status}"
        if kept is not None:                           # last verified
            (z_fin, s_fin, s_cvx), reason = kept, None
        polish = False
        if reason is None and s_all and self.alpha == 1:
            # not worse than z_fin; every row within its own scale (with
            # a floor of 30·eps·f, above the rounding noise of w*)
            z_fin, polish = _polish(A_k, U[:, keep], w, u0, z_fin,
                                    lb_u, ub_u, tol_a, tol_v, tol_ae,
                                    f_tol, self.tolerance,
                                    30.0 * np.finfo(float).eps * f_b)
        if reason is None:                             # common final check
            e_b    = np.max(np.r_[lb_u - z_fin[:, 0], z_fin[:, 0] - ub_u,
                                  0.0])
            e_w    = np.linalg.norm(A_k @ z_fin - w)
            e_s    = e_sol(z_fin)
            reason = (None if (e_w <= tol_ve and e_b <= tol_v and
                               e_s <= tol_v) else
                      f"final verification failed: ‖A_k·z - w*‖₂ = "
                      f"{e_w:.3e} (tol {tol_ve:.3e}), "
                      f"‖A_k⁺·(A_k·z - w*)‖₂ = {e_s:.3e}, bound violation = "
                      f"{e_b:.3e}, tol_v = {tol_v:.3e}")
        if reason is None:
            self.z     = to_z(z_fin)
            self.nrmse = (lambda residuals, sd:
                          np.linalg.norm(residuals) / np.sqrt(sd.shape[0]) /
                          _sd(sd) if _sd(sd) > 0 else
                          np.inf)(self.b - self.A @ self.z, self.b)
        else:
            warnings.warn(f"Step 2 failed ({reason}); falling back to zhat",
                          RuntimeWarning)
            self.z = self.zhat.copy()
        self.status = {"step1": s_step1,
                       "rho": s_rho,
                       "final": s_fin if reason is None else
                                f"fallback: {reason}",
                       "solver": str(s_cvx),
                       "retry": retry,
                       "polish": polish,
                       "tol_v": float(tol_v)}
    else:
        self.z      = self.zhat.copy()
        self.rho    = None
        self.status = {"step1": s_step1, "rho": "skipped",
                       "final": "skipped", "solver": None, "retry": None,
                       "polish": None, "tol_v": None}
    self.status["kkt_error"]   = e_step1
    self.status["scale"]       = self.scale
    self.residual              = float(np.linalg.norm(self.b -
                                                      self.A @ self.z))
    self.status["bound_error"] = float(np.max(np.r_[lb_z - self.z[:, 0],
                                                    self.z[:, 0] - ub_z,
                                                    0.0]))
    self.status["eq_error"]    = (float(np.linalg.norm(A_k @ (self.z /
                                  d.reshape(-1, 1)) - w))
                                  if self.final else None)

    # (x), (y) Variable and slack components of z
    self.x = self.z[:self.C_idx[1]].reshape(m if m is not None else -1,
                                            p if p is not None else 1)
    self.y = self.z[self.C_idx[1]:]

    # (kappaC), (kappaB), (kappaA) Condition numbers of A itself (the cutoff
    # cond_tolerance, not rcond)
    self.kappaC = _cond(self.A[:self.C_idx[0], :],
                        "e", cond_tolerance)
    self.kappaB = _cond(self.A @ _pinv(self.A[:self.C_idx[0], :]),
                        "e", cond_tolerance)
    self.kappaA = _cond(self.A, "e", cond_tolerance)

    # (r2_partial), (nrmse_partial) M-block-based statistics
    self.r2_partial    = np.nan                        # no M rows
    self.nrmse_partial = np.nan
    if self.A.shape[0] > self.C_idx[0]:
        M                  = self.A[self.C_idx[0]:, :self.C_idx[1]]
        b_M                = self.b[-M.shape[0]:]
        residuals_M        = b_M - M @ self.x.reshape(-1, 1)
        self.r2_partial    = (lambda residuals, sd:
                              1 - (np.linalg.norm(residuals) ** 2 /
                              np.linalg.norm(sd - np.mean(sd)) ** 2)
                              if _sd(sd) > 0 else
                              np.nan)(residuals_M, b_M)
        self.nrmse_partial = (lambda residuals, sd:
                              np.linalg.norm(residuals) /
                              np.sqrt(sd.shape[0]) / _sd(sd)
                              if _sd(sd) > 0 else
                              np.inf)(residuals_M, b_M)
        del M, b_M, residuals_M

    # (z_lower), (z_upper) Condition-weighted sensitivity band
    dz           = (self.kappaA *
                    np.linalg.norm(self.b - self.A @ self.z) /
                    np.linalg.norm(self.b)
                    if np.linalg.norm(self.b) > 0 else
                    np.inf)
    # b = 0: unbounded, not NaN = 0·inf
    dz_abs       = (np.abs(self.z) * dz if np.isfinite(dz) else
                    np.full(self.z.shape, np.inf))
    self.z_lower = self.z - dz_abs
    self.z_upper = self.z + dz_abs

    # (x_lower), (x_upper), (y_lower), (y_upper)
    self.x_lower = self.z_lower[:self.C_idx[1]].reshape(m if m is not None
                                                          else -1,
                                                        p if p is not None
                                                          else 1)
    self.x_upper = self.z_upper[:self.C_idx[1]].reshape(m if m is not None
                                                          else -1,
                                                        p if p is not None
                                                          else 1)
    self.y_lower = self.z_lower[self.C_idx[1]:]
    self.y_upper = self.z_upper[self.C_idx[1]:]

    return self

def CLSPSolve(
    self,
    tolerance: float | None = None,
    final: bool | None = None,
    alpha: float | None = None,
    bounds: tuple | list | None = None,
    slack_sign: bool | None = None,
    *args,
    **kwargs,
) -> "CLSP":
    """
    Solve the Convex Least Squares Programming (CLSP) problem for a given
    alpha in Step 2.

    This method performs a two-step estimation:
    (1) a pseudoinverse-based solution using either the Moore–Penrose or
        Bott–Duffin inverse, computed by bounded-variable least squares if
        bounds are set and optionally refined (r > 1);
    (2) a convex-programming correction using Lasso, Ridge or Elastic Net
        regularization (if enabled).

    It validates `alpha` and calls `CLSPSolveInstance`, which documents
    all parameters (problem, C, S, M, b, m, p, i, j, zero_diagonal, r, Z,
    rcond, iteration_limit, cond_tolerance, scale and the CVXPY solver
    options, passed as keyword arguments). A failed (re)fit restores every
    attribute of the model.

    Parameters
    ----------
    tolerance : float or None, default = None
        Convergence tolerance for the NRMSE change between iterations; it
        also scales the tolerances of both steps. If None, the stored
        value is kept.

    final : bool or None, default = None
        If True, Step 2 is solved. If None, the stored value is kept
        (initially True).

    alpha : float or None, default = None
        Regularization parameter, a single value in [0, 1]:
        - α = 0: Lasso (L1 norm)
        - α = 1: Ridge (L2 norm)
        - 0 < α < 1: Elastic Net (its effect depends on the units of x)
        If None, α = 1: the Step 2 solution is unique and, for Z = I, the
        minimum-norm (bounded) least-squares solution. A list, tuple or
        np.ndarray, a boolean, a non-finite or an out-of-range value
        raises a CLSPError; see `cv_alpha()` for the selection of α. The
        value used is stored in `self.alpha`.

    bounds : tuple, list or None, default = None
        Bounds on x, a (lo, hi) pair or a sequence of pairs. If None, the
        stored value is kept.

    slack_sign : bool or None, default = None
        If True, the S-block slacks must be ≥ 0. If None, the stored value
        is kept.

    Returns
    -------
    self
    """
    # keywords for CLSPSolveInstance
    kw = {k: v for k, v in kwargs.items()
               if k not in {"tolerance", "final", "alpha"}}

    # alpha: a single value, not a list of candidates
    if isinstance(alpha, (list, tuple, np.ndarray)):
        raise self.error("alpha must be a single value in [0, 1]; selection "
                         "by NRMSE was removed in 5.0.0 — use cv_alpha().")
    # a number in [0, 1], not a bool (as in rclsp)
    if alpha is not None and not (isinstance(alpha, numbers.Real) and
                                  not isinstance(alpha, bool) and
                                  0.0 <= alpha <= 1.0):
        raise self.error(f"alpha must be a single value in [0, 1], got "
                         f"{alpha!r}.")

    # a failed (re)fit leaves the model as it was, not a mix of the new
    # inputs and the old solution
    # (the CVXPY option values are shared: e.g. a solver environment
    # cannot be copied)
    memo  = {id(v): v for v in (getattr(self, "solver_kwargs", None) or
                                {}).values()}
    state = {k: copy.deepcopy(v, memo) for k, v in self.__dict__.items()
                                       if not isinstance(v, MethodType)}
    try:
        return CLSPSolveInstance(self, tolerance=tolerance, final=final,
                                 alpha=alpha, bounds=bounds,
                                 slack_sign=slack_sign,
                                 *args, **kw)
    except BaseException:
        for k in [k for k, v in self.__dict__.items()
                    if k not in state and not isinstance(v, MethodType)]:
            del self.__dict__[k]
        self.__dict__.update(state)
        raise

def _bvls(
    A: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    free: np.ndarray,
    tolerance: float,
    iteration_limit: int = 50,
    U: np.ndarray | None = None,
    tol_b: float | None = None,
) -> tuple:
    """
    Solve min ‖b - A·z‖₂ s.t. lb ≤ z ≤ ub (bounded-variable
    least squares, Lawson–Hanson / Stark–Parker).

    Each pass solves the least-squares problem on the free columns, steps
    toward it up to the first blocking bound and releases the fixed
    component with the largest KKT violation above the rounding level of
    its gradient. The result is verified by the KKT conditions, each
    component against the scale of the terms of its own gradient (also
    at a cycle). A cycle at a point that fails the verification,
    `iteration_limit` passes or a failed verification switch to scipy's
    BVLS with a RuntimeWarning.

    Parameters
    ----------
    A, b : np.ndarray
        Matrix (A_k) and right-hand side.
    lb, ub : np.ndarray
        Bounds on z (-inf/inf if unbounded).
    free : np.ndarray
        Mask of the components of z that are estimated (others are 0).
    tolerance : float
        Scale of the bound and KKT tolerances.
    iteration_limit : int, default = 50
        Maximum number of passes.
    U : np.ndarray or None, default = None
        Orthonormal basis of the range of A (U_k), in which the free-column
        problems are solved.
    tol_b : float, np.ndarray or None, default = None
        Bound tolerance, a scalar or one value per component. The caller
        passes tolerance · max|b| / max|A·Z| (the scale of z; tolerance
        if b = 0) converted to the units of u = D⁻¹·z, i.e. divided by d
        (unchanged without `scale`); if None, tolerance · max(1, max|b|).
        A least-squares step beyond a bound by more than tol_b is
        interpolated to the first blocking bound; within tol_b, the step
        is clipped, and a component whose clip changes A·z by more than
        the rounding level is fixed there and the free set solved again.

    Returns
    -------
    tuple
        (z, fixed, fixed_at, status, kkt_error): the estimate, the
        components at a bound, the pass of fixing (0 = not fixed), the
        status ("converged", "bvls fallback" or "not converged: <reason>")
        and the largest KKT violation of z.
    """
    b        = b.reshape(-1)
    U        = np.eye(A.shape[0]) if U is None else U
    var      = free & (lb < ub)                        # movable components
    F        = var & (np.isinf(lb) | np.isinf(ub) |    # free set
                      ((lb < 0) & (ub > 0)))
    z        = np.where(free, np.clip(0.0, lb, ub), 0.0)
    z        = np.where(var & ~F, np.where(np.abs(lb) <= np.abs(ub), lb, ub),
                        z)                             # feasible start
    fixed_at = np.where(free & ~F, 1, 0)
    tol_b    = (tolerance * max(1.0, np.max(np.abs(b), initial=0.0))
                if tol_b is None else tol_b)           # units of u
    eps      = np.finfo(float).eps
    c_n      = np.linalg.norm(A, axis=0)               # column lengths
    c_w      = np.where(c_n > 0.0, c_n / max(np.max(c_n, initial=0.0),
                                             np.finfo(float).tiny), 1.0)
    # gradient per unit length of column j, w_j = ‖a_j‖₂ / max_k ‖a_k‖₂
    g_w      = lambda z: (A.T @ (A @ z - b)) / c_w
    v_kkt    = lambda z, g: np.where(~var, 0.0,       # KKT violations
                                     np.where(z <= lb, -g,
                                     np.where(z >= ub,  g, np.abs(g))))
    e_kkt    = lambda z, g: float(np.max(v_kkt(z, g), initial=0.0))
    # KKT tolerances per component (units of g_w): a fixed component is
    # released above the rounding level of its gradient, f_j = 10·eps·‖a_j‖₂
    # ·ρ(z) / w_j with ρ(z) = ‖|A|·|z|‖₂ + ‖b‖₂ (the size of the terms of
    # A·z - b; ‖A‖_F·‖z‖₂ is inflated by a large z_k on a short column), and
    # z is accepted if every violation is ≤ tol_j = max(tolerance·(|A|ᵀ(|A|
    # ·|z| + |b|))_j / w_j, f_j), i.e. relative to the terms of g_j; one
    # normwise tolerance (5.0.1: tolerance·‖Aᵀb‖∞) hid the violation of a
    # small component next to large ones: 3 < 4.47 for a cell of 1 in a
    # table with a cell of 1e8; the norms are scaled (no overflow of ‖b‖₂)
    A_abs    = np.abs(A)
    nrm      = lambda v: (lambda s: s * np.linalg.norm(v / s)
                          if 0.0 < s < np.inf else s)(float(np.max(
                          np.abs(v), initial=0.0)))
    n_b      = nrm(b)
    rho_r    = lambda z: nrm(A_abs @ np.abs(z)) + n_b
    f_j      = lambda z: 10.0 * eps * c_n * rho_r(z) / c_w
    tol_j    = lambda z: np.maximum(np.maximum(
                          tolerance * (A_abs.T @ (A_abs @ np.abs(z) +
                                       np.abs(b))) / c_w,
                          f_j(z)), np.finfo(float).tiny)
    r_kkt    = lambda z, g: float(np.max(v_kkt(z, g) / tol_j(z),
                                         initial=0.0)) # ≤ 1: accepted
    visited  = set()
    reason   = "iteration_limit"
    for n_pass in range(1, 1 + max(1, iteration_limit)):
        # least-squares step on F, up to the first blocking bound
        while F.any():
            zs    = z.copy()
            zs[F] = _pinv(U.T @ A[:, F]) @ (U.T @ (b -
                    A[:, ~F] @ z[~F]))
            lo    = F & (zs < lb - tol_b)
            hi    = F & (zs > ub + tol_b)
            if not np.any(lo | hi):
                # within tol_b of a bound: clipped; if the clip changes A·z
                # by more than the rounding level, ‖a_j‖₂·|zs_j - bound| >
                # 10·eps·ρ(zs), also fixed there, and the free set is solved
                # again (5.0.1 left it free, the others off their optimum:
                # rows x₁ = -1, x₂ = 1, x₁ + x₂ = 0, x₃ = 1e8 and x ≥ 0
                # gave x₂ = 1 instead of 0.5)
                d_z  = np.maximum(np.maximum(lb - zs, zs - ub), 0.0)
                out  = F & (c_n * d_z > 10.0 * eps * rho_r(zs))
                z[F] = np.clip(zs[F], lb[F], ub[F])
                if not out.any():
                    break
                F[out], fixed_at[out] = False, n_pass
                continue
            t     = np.full(z.shape, np.inf)
            t[lo] = (lb[lo] - z[lo]) / (zs[lo] - z[lo])
            t[hi] = (ub[hi] - z[hi]) / (zs[hi] - z[hi])
            t_min = max(0.0, np.min(t))
            hit   = t <= t_min + tolerance             # blocking bounds
            z[F]  = np.clip(z[F] + t_min * (zs[F] - z[F]), lb[F], ub[F])
            z[hit & lo], z[hit & hi] = lb[hit & lo], ub[hit & hi]
            F[hit], fixed_at[hit]    = False, n_pass
        # KKT conditions with the column-weighted gradient (a short column
        # with a small raw gradient can still fit b), else release the
        # largest violation above the rounding level
        g   = g_w(z)
        kkt = np.where(var & ~F & (z == lb), -g,
              np.where(var & ~F & (z == ub),  g, -np.inf))
        if not np.any(kkt > f_j(z)):
            e_z = e_kkt(z, g)                          # full KKT check
            r_z = r_kkt(z, g)
            if r_z <= 1.0:
                return z.reshape(-1, 1), free & ~F, fixed_at, "converged", e_z
            reason = (f"KKT error {e_z:.3e}, {r_z:.3g} times its "
                      f"componentwise tolerance")
            break
        k_rel           = int(np.argmax(np.where(kkt > f_j(z), kkt,
                                                 -np.inf)))
        F[k_rel]        = True
        fixed_at[k_rel] = 0
        if (F.tobytes(), np.where(F, 0.0, z).tobytes()) in visited:
            reason = "cycle"
            F[k_rel], fixed_at[k_rel] = False, n_pass  # last feasible point
            if r_kkt(z, g) <= 1.0:                     # accepted as above
                return (z.reshape(-1, 1), free & ~F, fixed_at, "converged",
                        e_kkt(z, g))
            break
        visited.add((F.tobytes(), np.where(F, 0.0, z).tobytes()))
    else:
        F[k_rel], fixed_at[k_rel] = False, n_pass      # last feasible point
    e_z = e_kkt(z, g_w(z))

    # scipy's BVLS on the movable components, else the last feasible point
    # (a tight tol: the default 1e-10 can stop just above tol_j)
    try:
        res = lsq_linear(A[:, var], b - A[:, ~var] @ z[~var],
                         bounds=(lb[var], ub[var]), method="bvls",
                         tol=1e-15)
        if res.status < 1:
            raise ValueError(res.message)
        z_s      = z.copy()
        z_s[var] = np.clip(res.x, lb[var], ub[var])
        e_s      = e_kkt(z_s, g_w(z_s))
        r_s      = r_kkt(z_s, g_w(z_s))
        if r_s > 1.0:
            raise ValueError(f"KKT error {e_s:.3e}, {r_s:.3g} times its "
                             f"componentwise tolerance")
        fixed = free & ~var
        fixed[np.flatnonzero(var)[res.active_mask != 0]] = True
        fixed_at[fixed & (fixed_at == 0)] = n_pass + 1
        fixed_at[~fixed] = 0
        warnings.warn(f"Bounded least-squares active set did not converge "
                      f"({reason}); using scipy BVLS", RuntimeWarning)
        return z_s.reshape(-1, 1), fixed, fixed_at, "bvls fallback", e_s
    except (ValueError, np.linalg.LinAlgError) as e:
        warnings.warn(f"Bounded least-squares active set did not converge "
                      f"({reason}; scipy BVLS: {e}); the last feasible "
                      f"estimate is kept", RuntimeWarning)
        return (z.reshape(-1, 1), free & ~F, fixed_at,
                f"not converged: {reason}", e_z)

def _polish(
    A: np.ndarray,
    U: np.ndarray,
    w: np.ndarray,
    u0: np.ndarray,
    u: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    tolerance: float,
    tol_set: float,
    tol_eq: float | None = None,
    tol_f: float = 0.0,
    tol_row: float = 0.0,
    floor_row: float = 0.0,
) -> tuple:
    """
    Polish a Step 2 solution u (α = 1) on its active set.

    The components within `tol_set` (then `tolerance`) of a finite bound
    are fixed at it, and u0 is projected onto A·u = w on the free set.
    The result is kept if its bound violation and the KKT sign violation
    are ≤ `tolerance`, ‖A·u - w‖₂ ≤ `tol_eq`, every row satisfies
    |A·u - w|_i ≤ `tol_row`·(|A|·|u| + |w|)_i + `floor_row` and its
    objective ‖u - u0‖₂² exceeds that of u by at most `tol_f`. A
    candidate that fails the check of the rows has the components it
    fixed in its unmet rows (not those with lb = ub, nor those whose
    entries there are rounding noise, ≤ n·eps·max|A|, n = max(A.shape))
    released and is projected again; then the components that cross a
    bound by more than `tolerance` are fixed again and those whose
    multipliers have the wrong sign are released, until an active set
    repeats (at most 21 sets of each detection). A candidate reached by a
    release is kept only if it meets the rows and the sign conditions at
    the rounding level (each row within 10·n·eps of its terms plus
    `floor_row`; each multiplier within 100·n·eps of its own terms plus
    the largest ones, its coefficients at the rounding noise ignored),
    since a release can also free a component that the solution keeps at
    its bound. If none is kept, of the first candidates (of `tol_set` and
    `tolerance`) that failed only the rows, the one with the smallest
    largest ratio of a row's error to its tolerance is returned, not as
    polished, if that ratio is smaller than for u (neither meets the rows;
    the one closer to them is kept).

    Parameters
    ----------
    A, U : np.ndarray
        Matrix (A_k) and the orthonormal basis U_k of its range.
    w, u0, u : np.ndarray
        Target w*, anchor and the verified solver solution.
    lb, ub : np.ndarray
        Bounds on u (-inf/inf if unbounded).
    tolerance, tol_set : float
        Tolerance of the checks (tolerance·s_u) and of the first active
        set (tol_v).
    tol_eq : float or None, default = None
        Tolerance of ‖A·u - w‖₂ (`tolerance` if None).
    tol_f : float, default = 0.0
        Allowed increase of the objective over that of u.
    tol_row, floor_row : float, default = 0.0
        Relative tolerance (the user's `tolerance`) and absolute floor
        (rounding level of the rows) of the check of each row; a fixed
        small unknown that a row needs leaves that row unmet by 100 %,
        which ‖A·u - w‖₂ ≤ `tol_eq`, in the scale of the largest rows,
        does not detect. 0 and 0 skip the check.

    Returns
    -------
    tuple
        (u, polished): the polished estimate (else u, or the first
        candidate closest to the rows) and True/False.
    """
    # tolerance of ‖A·u - w‖₂
    tol_eq     = tolerance if tol_eq is None else tol_eq
    u_s, u0, w = u.ravel(), u0.ravel(), w.ravel()
    # not worse than u
    f_max      = float(np.sum((u_s - u0) ** 2)) + tol_f
    # relative rounding level of a candidate after a release: of its
    # multipliers (e_r) and of its rows (e_c)
    e_r        = 100.0 * max(A.shape) * np.finfo(float).eps
    e_c        = 10.0 * max(A.shape) * np.finfo(float).eps
    # ratio of each row's error to its tolerance c·(|A|·|v| + |w|) +
    # floor_row (≤ 1: row met)
    A_abs      = np.abs(A)
    # entries of A_k at the rounding noise (e.g. of a rank-deficient A),
    # which do not tie a component to a row
    a_tiny     = (max(A.shape) * np.finfo(float).eps *
                  np.max(A_abs, initial=0.0))
    r_rows     = lambda v, c: (np.abs(A @ v - w) / np.maximum(
                               c * (A_abs @ np.abs(v) + np.abs(w)) +
                               floor_row, np.finfo(float).tiny)
                               if tol_row > 0.0 or floor_row > 0.0 else
                               np.zeros(w.size))
    u_min, r_min = None, np.inf                        # rows unmet
    B          = U.T @ A                               # A in the U_k basis
    for tol_s in (tol_set, tolerance):
        at_lb = np.isfinite(lb) & (u_s - lb <= tol_s)
        at_ub = np.isfinite(ub) & (ub - u_s <= tol_s) & ~at_lb
        seen  = set()                                  # active sets tried
        while len(seen) <= min(2 * u_s.size, 20):      # ≤ 21 sets
            key = (at_lb.tobytes(), at_ub.tobytes())
            if key in seen:
                break
            seen.add(key)
            rel_c = len(seen) > 1                      # after a release
            # projection on F; a near-null direction of B[:, F] (e.g. two
            # almost equal columns) can move u_F far along it, so the
            # objective is checked as well
            F     = ~(at_lb | at_ub)                   # free set
            I     = ~F & (lb < ub)                     # sign conditions
            u_p   = np.where(at_lb, lb, np.where(at_ub, ub, u_s))
            U_F, s_F, Vt_F = _svd(B[:, F])             # F may be empty
            k_F    = s_F > (max(B[:, F].shape) * np.finfo(float).eps *
                            np.max(s_F, initial=0.0))  # cutoff of la.pinv
            P_inv  = (Vt_F[k_F].T / s_F[k_F]) @ U_F[:, k_F].T
            u_p[F] = u0[F] + P_inv @ (U.T @ (w - A[:, ~F] @ u_p[~F]) -
                                      B[:, F] @ u0[F])
            lo     = F & (u_p < lb - tolerance)        # bound violated
            hi     = F & (u_p > ub + tolerance) & ~lo
            if rel_c and (lo | hi).any():              # fixed again
                at_lb, at_ub = at_lb | lo, at_ub | hi
                continue
            u_c    = np.clip(u_p, lb, ub)              # verify the clipped
            if (lo | hi).any() or np.sum((u_c - u0) ** 2) > f_max:
                break
            e_ok   = np.linalg.norm(A @ u_c - w) <= tol_eq
            # bound multipliers μ = h - G·t ≥ 0 (t: free equality
            # multipliers) within `tolerance`, after a release within the
            # rounding level of their terms |u - u0| + |B|ᵀ·|y|
            y = P_inv.T @ (u_p[F] - u0[F])             # u_F - u0_F = Pᵀ·y
            N = _null_space(U_F[:, k_F].T)             # B_Fᵀ·N = 0
            s = np.where(at_lb, 1.0, -1.0)[I]
            h = s * (u_p - u0 - B.T @ y)[I]
            G = s.reshape(-1, 1) * (B[:, I].T @ N)
            if rel_c:                                  # rounding noise of G
                G = np.where(np.abs(G) <= e_r * (np.abs(B[:, I].T) @
                                                 np.abs(N)), 0.0, G)
            t = np.zeros(N.shape[1])
            d = (np.abs(u_p - u0) + np.abs(B.T) @ np.abs(y))[I]
            d = (e_r * (d + np.max(d, initial=0.0)) if rel_c else
                 np.full(I.sum(), tolerance))
            # min max(-μ / d); a first candidate first unscaled (the
            # tolerances of HiGHS are absolute: either can find a t)
            for c_d in ((d,) if rel_c else (np.ones(I.sum()), d)):
                if not (I.any() and N.shape[1] and np.any(h - G @ t < -d)):
                    break
                res = linprog(np.r_[np.zeros(N.shape[1]), 1.0],
                              A_ub=np.c_[G / c_d.reshape(-1, 1),
                                         -np.ones(I.sum())],
                              b_ub=h / c_d,
                              bounds=[(None, None)] * t.size +
                                     [(0.0, None)],
                              method="highs")
                t   = res.x[:-1] if res.status == 0 else t
            mu = h - G @ t
            if not rel_c and np.any(mu < -d):          # wrong signs
                break
            # rows within tol_row (first candidate) or the rounding level
            r_i = r_rows(u_c, e_c if rel_c else tol_row)
            if e_ok and np.max(r_i, initial=0.0) <= 1.0 and np.all(mu >= -d):
                return u_c.reshape(-1, 1), True
            if not rel_c and e_ok and np.max(r_i) < r_min:
                u_min, r_min = u_c, float(np.max(r_i))
            # a component fixed here, not by lb = ub, that an unmet row
            # needs (e.g. a small cell at 0 next to large ones) is released,
            # after a release also one with a wrong sign
            rel    = (A_abs[r_i > 1.0] > a_tiny).any(axis=0)
            rel[I] = rel[I] | (mu < -d)
            rel    = rel & I
            if not rel.any():
                break
            at_lb, at_ub = at_lb & ~rel, at_ub & ~rel
    # no first candidate meets every row: the one closest to them, if it is
    # closer than u (a rejected polish can still beat a noisy u), not as
    # polished
    if u_min is not None and r_min < np.max(r_rows(u_s, tol_row),
                                            initial=0.0):
        return u_min.reshape(-1, 1), False
    return u, False

def _in_Z(
    Z: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """
    Project u onto the subspace of Z: the coordinates with Z_jj ≤ 0.5 of a
    diagonal (0/1) Z are set to exactly 0 (the mask of Step 1), else Z·u.
    A·Z·(Z·u) = A·Z·u, so the fit is unchanged.

    Returns
    -------
    np.ndarray
        The projected u, of the shape of u.
    """
    if not np.any(Z - np.diag(np.diag(Z))):            # diagonal: a 0/1 mask
        return np.where((np.diag(Z) > 0.5).reshape((-1,) + (1,) *
                                                   (u.ndim - 1)), u, 0.0)
    return Z @ u

def _svd(
    x: np.ndarray,
) -> tuple:
    """
    Thin SVD of `x` (scipy.linalg.svd), also of an empty matrix, for which
    the LAPACK driver of older SciPy versions (e.g. 1.13) fails.

    Returns
    -------
    tuple
        (U, s, Vt) of the shapes (m, k), (k,) and (k, n), k = min(m, n).
    """
    if x.size == 0:                                    # (m, 0) or (0, n)
        return (np.zeros((x.shape[0], 0)), np.zeros(0),
                np.zeros((0, x.shape[1])))
    return la.svd(x, full_matrices=False)

def _sd(
    x: np.ndarray,
) -> float:
    """
    Population standard deviation of `x` (np.std), 0 for an empty `x`, for
    which np.std returns NaN with RuntimeWarnings (an empty design: NRMSE
    = inf, R² = NaN, as in rclsp).

    Returns
    -------
    float
        The standard deviation.
    """
    return float(np.std(x)) if np.size(x) else 0.0

def _pinv(
    x: np.ndarray,
) -> np.ndarray:
    """
    Moore–Penrose pseudoinverse of `x` with the cutoff of scipy.linalg.pinv,
    also of an empty matrix (see `_svd`).

    Returns
    -------
    np.ndarray
        The pseudoinverse, of the shape of `x` transposed.
    """
    return la.pinv(x) if x.size else np.zeros(x.shape[::-1])

def _null_space(
    x: np.ndarray,
) -> np.ndarray:
    """
    Orthonormal basis of the null space of `x` (scipy.linalg.null_space),
    also of an empty matrix (see `_svd`): the identity for a (0, n) `x`.

    Returns
    -------
    np.ndarray
        The basis, n rows.
    """
    return la.null_space(x) if x.size else np.eye(x.shape[1])

def _cond(
    x: np.ndarray = np.empty((0, 0), dtype=np.float64),
    norm: str = "e",
    tolerance: float | None = None,
) -> float:
    """
    Compute a custom condition number using the singular values of `x`.

    Parameters
    ----------
    x : np.ndarray, default = np.empty((0, 0), dtype=np.float64)
        Input matrix whose condition number is to be computed.
    norm : str, default = "e"
        Norm used to define the condition number. Only the first non-space
        character is used after lowercasing. Supported values are "e" and "f".
    tolerance : float or None, default = None
        Relative singular-value cutoff (1e-14 if None). Only singular
        values `s` satisfying `s > tolerance * np.max(s)` are retained.

    Returns
    -------
    float
        The requested condition number as a Python float. Returns `np.nan`
        if `x` is not two-dimensional or is empty or if no singular values
        remain after applying the cutoff.

    Notes
    -----
    This function is intentionally not identical to `numpy.linalg.cond()`:
    it discards the singular values at or below the cutoff, which keeps
    the results reproducible across platforms.
    """
    x         = np.asarray(x, dtype=np.float64)
    norm      = str(norm).strip().lower()[:1] or "e"
    tolerance = 1e-14 if tolerance is None else float(tolerance)

    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        return np.nan
    s    = np.linalg.svd(x, compute_uv=False)
    smax = np.max(s)
    s    = s[s > tolerance * smax]
    if s.size == 0:
        return np.nan
    if norm == "e":
        return float(smax / np.min(s))
    else:
        return float(np.sqrt(np.sum(s**2)) * np.sqrt(np.sum((1.0 / s)**2)))
# an extra line to even the total number
