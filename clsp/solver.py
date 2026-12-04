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
from scipy.sparse import csc_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import lsq_linear, linprog
from .utils import (_numeric, _finite, _Options, _norm2, _std,
                    _exp2)
from .polish_en import _polish_en, _row_ratio

# connected blocks of A·Z whose scales differ by more than _SPLIT are solved
# apart (each at its own scales); a block whose rows differ in scale by more
# than _RANGE is outside the supported range (a RuntimeWarning)
_SPLIT = 1e6
_RANGE = 1e12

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

    Blocks: if r = 1 (or there are no M rows) and Z is diagonal, the connected
    blocks of A·Z (its rows and columns joined by its exact nonzeros) are
    solved apart, Step 1 and Step 2 each at its own scales, when the scales of
    two blocks (the largest term |b_i| + (|A|·|c|)_i of their rows, c = the
    bounds' point nearest 0) differ by more than 1e6; otherwise the model is
    solved whole. The cutoff rcond·σ_max is that of the whole A·Z (rank adds
    up), so that the split changes the computation, not the estimator.
    Supported range: in a connected block, the rows are met to their own terms
    only while their scales (|A|·|zhat| + |b|)_i differ by at most 1e12;
    beyond it, a RuntimeWarning says that the small rows may be inaccurate.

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
        - entries |e_i| ≤ tolerance · (|b_i| + (|M|·|x|)_i), within the
          tolerance of the row's own terms, count as zeros;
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
        - False: sqrt(max(m, n) · eps) (initial value), m the rows of A
          that are not exactly zero (a zero row appended to diag(1,
          2.3e-8) discarded 2.3e-8), n its columns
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
        - componentwise tolerances: each row is held to its own terms,
          (|A_k|·|z| + |w*|)_i, plus its floor fl_i, the rounding of its
          unknowns, 10 · eps · (|A_k|·σ)_i (σ_j: the size of u_j in its
          largest row at u_hat, (|A_k|·|u_hat| + |w*|)_i / |a_ij| over the
          a_ij above sqrt(eps) of the largest of column j), and,
          if singular values were discarded, the noise of A_k in the row,
          30 · eps · (|U_k|·S_k·|V_k|ᵀ·|z|)_i; each bound is held to the
          size of its own unknown; exact zero rows of A·Z are left out of
          A_k (they add b_i² to rho²);
        - without a solver: a feasible zhat0 that meets every row (within
          tolerance + 30 · eps of its own terms plus fl_i, each bound
          within tolerance of its unknown's size plus the rounding of
          zhat0) is returned (status["solver"] = "none (anchor
          feasible)"); otherwise, if A has no rows or no columns, zhat0
          clipped to the bounds, the exact minimizer ("none (no equality
          rows)");
        - scales: s_u = ‖zhat‖∞ (else ‖zhat0‖∞, else 1; in u = D⁻¹·z);
          the program is solved in the correction y = (u − u_hat) / s_d
          from the bounded Step 1 fit u_hat (s_d = min(‖u_hat − u0‖∞,
          s_u)), each row divided by its terms at u_hat, at least
          tolerance · (|A_k|·σ)_i and at most s_d times its largest
          coefficient, each bound (not for OSQP and the first SCS try)
          by the size of its variable, and for 0 < α < 1 the objective by
          the sum of its weights, 1 − α + α · s_d;
        - verification: z = zhat is returned with a RuntimeWarning if
          1) the solver fails; 2) a bound of z is crossed by more than
          sqrt(tolerance) times the size of its unknown (at least its
          size in the program: s_d, or for scaled bounds, its bound's
          scale); 3) in the units of z, ‖A_k⁺·(A_k·z − w*)‖₂ > tol_v =
          sqrt(tolerance) · s_u (a small singular value can hide a large
          error in z); 4) its objective exceeds that of zhat (which is
          feasible) by more than sqrt(tolerance) · max(f(zhat),
          tolerance · (s_u + s_u²)); 5) a row misses its tolerance
          sqrt(tolerance) · (|A_k|·|z| + |w*|)_i + fl_i (3) and 4), the
          checks of the whole point, can only reject it);
        - retry: the default OSQP is retried with CLARABEL, a given SCS
          with its bounds scaled, and CLARABEL (default or given) with
          static_regularization_constant = 1e-12 unless CLARABEL is given
          that option (status["retry"]), also if 5) fails (for α = 1,
          after the polish);
        - held variables: a variable that a row holds at a bound (its
          target at the row's minimum or maximum over the bounds, within
          the rounding of its terms plus fl_i) is set to that bound if
          the solver left it within its bound tolerance (see 2));
        - loose bounds: bounds that no minimizer can reach (outside
          z_a ± (2·r + tol_v), z_a = the anchor in u,
          r = min(f(zhat) / (1 − α), sqrt(f(zhat) / α))) are not passed
          to the solver, since a loose bound degrades its accuracy;
        - polish: for α = 1, a verified solution is polished on its
          active set (status["polish"]), the variables within their
          bound tolerance (see 2)) of a bound (then within the geometric
          mean of it and tolerance times their size, then within the
          latter) fixed at it; the polished point is kept only if every
          row is met and its objective is not larger than that of the
          solution (up to the tolerance of the comparison with zhat). The
          variables that it fixed in an unmet row are released, and a
          point so reached must meet the rows and the sign conditions of
          its multipliers at the rounding level. If no polished point
          meets every row, the one closest to the rows is kept if it is
          closer than the solution (status["polish"] False);
        - exact polish (a diagonal Z; for α = 1 after the polish above):
          the minimizer of an active-set method from it, with the tolerances
          of each row, cell and KKT condition (_polish_en), replaces the
          solution if it meets every row in its own terms (plus fl_i),
          passes 3) and its objective is not larger (as above); else the
          solution is kept (status["polish"] False).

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
        values, of A·Z·D if `scale` is True, padded with zeros to
        min(A.shape) - rank values (none for a tall A·Z of full column
        rank, also with exact zero rows; of a split model: the sum of the
        blocks' ranks and their discarded values, padded likewise).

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
        (singular values above the cutoff) under the bounds, with the
        exact zero rows of A·Z (w*_i = 0; of a split model, sqrt(Σ rho²)
        over its blocks and zero rows); None if `final` is False.

    self.residual : float
        Residual norm ‖b - A·z‖₂ with the original A; equals rho unless
        singular values were discarded.

    self.status : dict
        Statuses of Step 1 ("step1"), the w* fit ("rho") and Step 2
        ("final"), the Step 2 solver ("solver"), the reasons of its
        retries ("retry"), the polish ("polish"), the verification
        tolerance ("tol_v" = sqrt(tolerance)·s_u), the achieved errors
        ("kkt_error", "bound_error", "eq_error") and the column scaling
        ("scale"). Of a split model (see Blocks): the first Step 1 status
        other than "converged", the first fallback (else
        "optimal_inaccurate" if a block has it, else "optimal"), the
        solvers that ran, joined by ", " (else the first "none (...)"),
        the retries joined by "; ", "polish" True if every block that ran
        a solver was polished, the largest "tol_v" and "kkt_error", and
        the errors of the whole model ("eq_error" = sqrt(Σ eq_error²)).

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
    # (private) the solve of one block of a split model (_solve_blocks): no
    # split, no diagnostics of the whole model
    sub   = bool(kwargs.pop("_sub", False))
    # (private) the absolute singular-value cutoff of the whole model, for
    # the solve of one of its blocks
    cut_w = kwargs.pop("_cut", None)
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
            # 0-D: no len(); a complex entry of a list is rejected below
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
        # the cast below drops the imaginary part of a NumPy complex scalar
        # with a ComplexWarning (only a Python complex raises a TypeError)
        if any(np.iscomplexobj(e) for v in pairs for e in v):
            raise self.error("bounds must be real, not complex.")
        lb, ub = np.array([[-np.inf if v[0] is None else v[0],
                             np.inf if v[1] is None else v[1]]
                           for v in pairs] or [[-np.inf, np.inf]],
                          dtype=np.float64).T
        # lo = +inf or hi = -inf admits no finite value (zhat failed later)
        if (np.any(np.isnan(lb)) or np.any(np.isnan(ub)) or np.any(lb > ub)
                or np.any(lb == np.inf) or np.any(ub == -np.inf)):
            raise ValueError
    except OverflowError:                              # e.g. 10**400
        raise self.error("bounds must be numbers within the float range.")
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
    if final is not None:
        self.final = bool(final)
    self.alpha = np.float64(1.0 if alpha is None else alpha)
    # (blocks) the connected blocks of A·Z (its exact nonzeros), if their
    # scales differ by more than _SPLIT, are solved apart, Step 1 and Step 2
    # each at the scales of its own rows and unknowns (r = 1, a diagonal Z;
    # see _blocks): in one solve, the rounding of a block of 1e15 reached
    # the rows of a block of 1 (x = 0 for x = 1 in x = 1, y = 1e15, 0 ≤ x ≤
    # 2, 'optimal')
    blocks = (_blocks(self.A, self.Z, self.b, lb_z, ub_z)
              if not sub and r_max == 1 else None)
    # (optional) column scaling D = diag(d) of A·Z, u = D⁻¹·z, with
    # range-safe column lengths (np.linalg.norm: C = [[s, 2s]] gave d = 1
    # at s = 1e-170 and d = 0, rank 0, at s = 1e155)
    d_col  = lambda AZ: ((lambda n: 1.0 / np.where(n > 0, n, 1.0))(
                         _norm2(AZ, axis=0))
                         if self.scale else np.ones(AZ.shape[1]))
    if blocks is not None:
        # one cutoff for every block, rcond·σ_max of the whole A·Z·D (of
        # its rows that are not exactly zero): the split changes the
        # computation, not the estimator (with the cutoff of each block,
        # A = diag(1, 1e-9), b = (1e6, 1) gave x₂ = 1e9 when split and 0
        # whole, and one ulp of b₁ switched between them)
        A_w = self.A @ self.Z * d_col(self.A @ self.Z)
        A_w = A_w[np.any(A_w != 0.0, axis=1)]
        try:
            cut = rtol(A_w) * np.linalg.norm(A_w, 2)   # σ_max
        except np.linalg.LinAlgError:
            raise self.error("Pseudoinverse estimate zhat failed: SVD did "
                             "not converge.")
        _solve_blocks(self, blocks, lb_z, ub_z, kwargs, float(cut))
        return _finish(self, m, p, cond_tolerance)
    for n_iter in range(1, 1 + r_max):
        # save the NRMSE of the previous step, construct Q and augment Z
        if n_iter > 1:
            nrmse_prev = (lambda residuals, sd:
                          _norm2(residuals) / np.sqrt(sd.shape[0]) /
                          _sd(sd) if _sd(sd) > 0 else
                          np.inf)(self.b - self.A @ self.zhat, self.b)
            Mx         = (self.A[self.C_idx[0]:, :self.C_idx[1]] @
                          self.zhat[:self.C_idx[1]])
            e          = self.b[self.C_idx[0]:] - Mx   # e_M = b_M - M·x
            # rounding noise, relative to the terms of each row of b_M - M·x
            # (5.0.1: of the norms of b and M·x, which zeroed the misfit of
            # a small row next to large ones)
            e[np.abs(e) <= self.tolerance *
                           (np.abs(self.b[self.C_idx[0]:]) +
                            np.abs(self.A[self.C_idx[0]:, :self.C_idx[1]]) @
                            np.abs(self.zhat[:self.C_idx[1]]))] = 0.0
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
        d          = d_col(self.A @ self.Z)
        lb_u, ub_u = lb_z / d, ub_z / d                # bounds on u
        # the exact zero rows of A·Z·D are left out of A_k (r_in: the rows
        # kept): one with b_i = 0 changes nothing, one with b_i ≠ 0 only
        # adds b_i² to rho² (and residual²), and either made the rows of A_k
        # dependent (a zero row next to a block of 8.2e15 switched on a
        # floor of 55 in every row: the rows 23 were missed by 5.8)
        A_d        = self.A @ self.Z * d
        r_in       = np.any(A_d != 0.0, axis=1)
        b_r        = self.b[r_in]
        # A_k: A·Z·D with the singular values below the cutoff set to zero
        try:
            # an empty A·Z gives empty factors (as in rclsp)
            U, s, Vt = _svd(A_d[r_in])
        except (np.linalg.LinAlgError, ValueError):
            raise self.error("Pseudoinverse estimate zhat failed: SVD did "
                             "not converge.")
        # the cutoff rcond·σ_max, the default rcond counting the rows kept,
        # or that of the whole model (a block, see _solve_blocks)
        keep              = s > (rtol(A_d[r_in]) * np.max(s, initial=0.0)
                                 if cut_w is None else cut_w)
        A_k               = (A_d[r_in] if np.all(keep) else
                             (U[:, keep] * s[keep]) @ Vt[keep])
        self.rank         = int(np.sum(keep))
        # (with the zero singular values of the zero rows, min(A.shape) in
        # all)
        self.sv_discarded = np.r_[s[~keep], np.zeros(min(A_d.shape) -
                                                      s.size)]
        # the minimum-norm least-squares estimate, refined once in the
        # rows of A_k (_refine): an SVD mixes them, so that rows of 23 next
        # to one of 8.2e15 were met only to eps·8.2e15 with OpenBLAS; the
        # correction lies in the row space, so that u0 stays minimum-norm
        p_k               = lambda r: Vt[keep].T @ ((U[:, keep].T @ r) /
                                                    s[keep].reshape(-1, 1))
        u0                = _in_Z(self.Z, _refine(A_k, b_r, p_k))
        self.zhat0        = d.reshape(-1, 1) * u0
        # solve the bounded least-squares problem on A_k (BVLS), with the
        # bound tolerance of each component in the scale of its own rows
        # (see _bvls; 5.0.1: tolerance·max|b| / max|A·Z| for every one)
        if bounded:
            (u_hat, fixed,
             fixed_at, s_step1,
             e_step1) = _bvls(A_k, b_r, lb_u, ub_u,
                              np.diag(self.Z) > 0.5,
                              self.tolerance, self.iteration_limit,
                              U[:, keep], noise=(None if np.all(keep) else
                              (np.abs(U[:, keep]) * s[keep]) @
                              np.abs(Vt[keep])))
        else:
            u_hat    = u0.copy()
            fixed    = np.zeros(self.A.shape[1], dtype=bool)
            fixed_at = np.zeros(self.A.shape[1], dtype=int)
            s_step1  = "converged"
            e_step1  = float(np.max(np.abs(A_k.T @ (A_k @
                             u_hat - b_r)), initial=0.0))
        self.zhat  = to_z(u_hat)
        self.nrmse = (lambda residuals, sd:
                      _norm2(residuals) / np.sqrt(sd.shape[0]) /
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
    # (range) a connected block whose rows differ in scale by more than
    # _RANGE: its small rows are met only to the rounding of its large ones
    _warn_range(A_d[r_in], u_hat, b_r)

    # (z) Final solution (if available), or set self.z = self.zhat
    if self.final:
        # build the convex program (p_all(v), for a scaling v of the bounds),
        # its equality rows (c_cvx) and its solver (s_cvx) around the
        # anchor zhat0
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
        # the correction y = (u - u_hat) / s_d from the bounded Step 1 fit
        # u_hat, which meets every row (A_k·u_hat = w*): the rows become
        # A_k·y = 0, so the solver's error scales with the size s_d =
        # ‖u_hat - u0‖∞ (≤ s_u) of the correction, not with the largest
        # unknown or row (u = D⁻¹·z)
        z_cvx = (cp.Variable(A_csc.shape[1])
                 if not no_eq else None)
        s_d   = next((v for v in (min(np.max(np.abs(u_hat - u0),
                                         initial=0.0), s_u),
                                  s_u) if np.isfinite(v) and v > 0.0), 1.0)
        d_cvx = (z_cvx + (u_hat - u0).flatten() / s_d  # (u - u0) / s_d
                 if not no_eq else None)
        if self.alpha == 0:                            # Lasso
            f_obj = cp.norm1(d_cvx) if not no_eq else None
            # CLARABEL, not ECOS, which is inaccurate on weak columns (as in
            # rclsp)
            s_cvx = cp.CLARABEL
        elif self.alpha == 1:                          # Ridge
            f_obj = cp.sum_squares(d_cvx) if not no_eq else None
            s_cvx = cp.OSQP
        else:
            # Elastic Net: the objective in u / s_d, divided by the sum of
            # its weights (of order 1, also for s_d = 1e9 or 1e-9)
            f_obj = (((1 - self.alpha) * cp.norm1(d_cvx) +
                      self.alpha * s_d * cp.sum_squares(d_cvx)) /
                     (1 - self.alpha + self.alpha * s_d)
                     if not no_eq else None)
            s_cvx = cp.CLARABEL
        kw    = {k: v for k, v in kwargs.items()
                 if k not in {"rcond"}}
        s_cvx = kw.pop("solver", s_cvx)                # user override
        kw    = ({"eps_abs": 1e-10, "eps_rel": 1e-10,  # tight OSQP
                  "max_iter": 100_000} | kw if s_cvx == cp.OSQP else kw)
        # the solvers and their options: the default OSQP is retried with
        # CLARABEL, a given SCS with its bounds scaled (see v_b), and
        # CLARABEL (default or given) with a static regularization of 1e-12
        # (default 1e-8, unless given to CLARABEL), which perturbs the rows
        # less: on random tables, it turned some 'optimal_inaccurate'
        # results of CLARABEL into 'optimal'
        s_reg = {"static_regularization_constant": 1e-12}
        s_all = ([(s_cvx, kw)] +
                 ([(cp.CLARABEL, {})] if s_cvx == cp.OSQP and
                                         "solver" not in kwargs else []) +
                 ([(cp.SCS, kw)] if s_cvx == cp.SCS else []))
        s_all = s_all + ([(cp.CLARABEL, s_reg | (kw if s_cvx == cp.CLARABEL
                                                 else {}))]
                         if cp.CLARABEL in (t[0] for t in s_all) and
                            (s_cvx != cp.CLARABEL or
                             s_reg.keys().isdisjoint(kw)) else [])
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
        # in units of y, each bound multiplied by s_d / v_j, v_j = the size
        # |u_hat_j| of its variable (at least tolerance·s_u, at most s_d),
        # as the rows: the bound of a cell of 1 next to 1e9 is held to the
        # cell's own scale (in units of s_d, CLARABEL crossed it by up to
        # 1e-6·s_d, and the clipped point missed small rows by over 100 %);
        # not for the first-order OSQP and SCS (v_j = s_d), whose stopping
        # criteria apply to the unscaled constraints: OSQP (whose polished
        # points lie on their bounds) reached 100,000 iterations, and SCS
        # stopped far from the minimum (an objective 62 % too large); SCS
        # is retried with them (on tables with cells of 1e6 to 1e11 next to
        # cells of 0 to 10, it fell back on 69 of 300 without the retry)
        v_b   = np.minimum(np.maximum(np.abs(u_hat[:, 0]),
                                      self.tolerance * s_u), s_d)
        b_cvx = lambda z, v: (([cp.multiply(s_d / v[i_lb], z[i_lb]) >=
                                (lb_u[i_lb] - u_hat[i_lb, 0]) / v[i_lb]]
                               if i_lb.size else []) +
                              ([cp.multiply(s_d / v[i_ub], z[i_ub]) <=
                                (ub_u[i_ub] - u_hat[i_ub, 0]) / v[i_ub]]
                               if i_ub.size else []))
        # (bounded) least-squares fitted vector (w) and its residual (rho),
        # also of the zero rows left out of A_k (b_i, with w*_i = 0)
        w        = A_k @ u_hat                         # A_k·u0 if unbounded
        s_rho    = "bvls" if bounded else "pinv"
        s_ok     = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} # accepted statuses
        self.rho = _norm2(np.r_[(b_r - w).ravel(),
                                        self.b[~r_in].ravel()])
        # every tolerance of a row or an unknown below is componentwise: in the
        # row's own terms or the unknown's own size, with a floor equal to the
        # rounding error of the quantity computed (5.0.1 and former fixes: in
        # the scale f of the largest rows or s_u of the largest unknowns, which
        # hid a small row or unknown next to large ones); t_row, the terms of
        # each row at u_hat, and σ_j, the size of each unknown in its largest
        # row, (|A_k|·|u_hat| + |w*|)_i / |a_ij| over the coefficients above
        # sqrt(eps) of the largest of their column (0 in no row; above the
        # noise of A_k, n·eps·max|A_k|, an entry of noise next to 1 gave σ_j
        # ≈ 1e16): u_hat, a least-squares solution, is rounded at about
        # eps·σ_j (a cell at 0 is 0 only to the rounding of its rows: 2.5e-32
        # in a zero total whose cells were also in a row of 1, with OpenBLAS)
        eps      = np.finfo(float).eps
        eps_r    = 30.0 * eps
        A_abs    = np.abs(A_k)
        a_nz     = A_abs > (max(A_k.shape) * eps *
                            np.max(A_abs, initial=0.0))
        a_sg     = A_abs > np.sqrt(eps) * np.max(A_abs, axis=0, initial=0.0)
        t_row    = (A_abs @ np.abs(u_hat) + np.abs(w)).ravel()
        sig      = np.max(np.where(a_sg, t_row[:, None] /
                                   np.where(a_sg, A_abs, 1.0), 0.0),
                          axis=0, initial=0.0)
        # absolute floor of each row (fl_row): the rounding of its unknowns,
        # 10·eps·(|A_k|·σ)_i, and the noise of a truncated A_k (singular
        # values discarded), whose entries carry about eps·(|U_k|·S_k·
        # |V_k|ᵀ)_ij, 30·eps·(|U_k|·S_k·|V_k|ᵀ·|u|)_i: its rows are
        # consistent only to that level (a former fix: 30·eps·f in every row if
        # the rows were dependent, which a zero row made them: the rows 23
        # of a block next to one of 8.2e15 were missed by 5.8, 'optimal')
        U_k, s_k = U[:, keep], s[keep]
        U_a, V_a = np.abs(U_k), np.abs(Vt[keep])
        rnd      = 10.0 * eps * (A_abs @ sig)
        nz       = ((lambda u: 0.0) if np.all(keep) else
                    (lambda u: eps_r * (U_a @ (s_k * (V_a @
                                                      np.abs(np.ravel(u)))))))
        fl_row   = lambda u: rnd + nz(u)
        # A_k·u = w* (residual = rho) as A_k·y = 0, each row divided by its
        # own terms at u_hat, at least tolerance·(|A_k|·σ)_i (a row of
        # rounding noise, e.g. a zero total of cells at 0, in the scale of
        # its unknowns; 5.0.1: tolerance·f, of the largest rows): a row of
        # 1 is held as tightly as one of 1e8 (with one scale f, a row of 1
        # next to 1e8 was missed by 0.23, 'optimal')
        r_d      = np.maximum(t_row, self.tolerance * (A_abs @ sig))
        # but by at most s_d·(its largest coefficient above the rounding
        # noise): a row whose terms far exceed the correction keeps
        # coefficients of order 1 (of 1e-6, OSQP reported 'infeasible'); a
        # row whose terms and unknowns are all 0 at u_hat, by that bound
        a_row    = np.max(np.where(a_nz, A_abs, 0.0), axis=1, initial=0.0)
        r_d      = np.where(a_row > 0.0, np.minimum(r_d, s_d * a_row), r_d)
        r_d      = np.where(r_d > 0.0, r_d,
                            np.where(a_row > 0.0, s_d * a_row, 1.0))
        c_cvx    = ([csc_matrix(A_k * (s_d / r_d)[:, None]) @ z_cvx ==
                     np.zeros(A_k.shape[0])]
                    if not no_eq else [])
        p_all    = (lambda v: cp.Problem(cp.Minimize(f_obj),
                                         c_cvx + b_cvx(z_cvx, v)))
        # the normwise checks, which can only reject a point: tol_v of the
        # error in the units of u, ‖A_k⁺·(A_k·u - w*)‖₂ (along a small
        # singular value, a large error in u changes A_k·u only slightly; an
        # unknown there has no size of its own, so the scale is s_u, of the
        # unknowns of the block), reported in status["tol_v"]; tol_a, the
        # same for the anchor (the tolerance of each unknown's bounds is
        # set for each try, t_v)
        tol_v  = np.sqrt(self.tolerance) * s_u
        tol_a  = self.tolerance * s_u
        e_sol = lambda u: float(_norm2(
                (U_k.T @ (A_k @ u.reshape(-1, 1) - w)).ravel() /
                s_k)) if s_k.size else 0.0
        # largest ratio of a row's error to its tolerance (≤ 1: every row
        # met), |A_k·u - w*|_i ≤ c·(|A_k|·|u| + |w*|)_i + fl_row_i:
        # ‖A_k·u - w*‖₂, in the scale of the largest rows, does not see a
        # small row that is unmet by 100 % (x + y = 0, y + z = 1 next to
        # t = 1e8); it is no longer checked (5.0.1: ≤ sqrt(tolerance)·f)
        r_row = lambda u, c: float(np.max(
                np.abs(A_k @ u.reshape(-1, 1) - w).ravel() /
                np.maximum(c * (A_abs @ np.abs(u.reshape(-1, 1)) +
                                np.abs(w)).ravel() + fl_row(u),
                           np.finfo(float).tiny), initial=0.0))
        # variables held at a bound by their row: if w*_i is, within f_lh,
        # the smallest (largest) value of row i over the bounds (e.g. a
        # zero total of cells ≥ 0), each variable of the row lies at the
        # bound that attains it in every feasible point; a solver leaves
        # it at its own resolution off the bound, and the clipped point
        # missed the row by 100 % (a zero row next to a fixed zero cell),
        # so a solver value within its tolerance (t_v) of that bound is set
        # there (i_fix, v_fix); coefficients below sqrt(eps) of the row's
        # largest count as 0 (the rounding noise of A_k = U_k·S_k·V_kᵀ,
        # e.g. -1e-15 next to 1 on a cell ≥ 0, made the smallest -inf)
        a_big = A_abs > (np.sqrt(eps) *
                         np.max(A_abs, axis=1, initial=0.0)[:, None])
        v_lo  = np.where(A_k > 0.0, lb_u, ub_u)        # attains the minimum
        v_hi  = np.where(A_k > 0.0, ub_u, lb_u)        # the maximum
        with np.errstate(invalid="ignore"):            # 0·inf left out
            r_lo  = np.sum(np.where(a_big, A_k * v_lo, 0.0), axis=1)
            r_hi  = np.sum(np.where(a_big, A_k * v_hi, 0.0), axis=1)
        # f_lh: the rounding of the row's own terms, plus its part of w* on
        # the coefficients that count as 0, plus its floor fl_row (a zero
        # total whose cells u_hat left at 2.5e-32 is held at 0; a former fix
        # added 30·eps·f to every row if the rows were dependent, and f for
        # every row flagged a row of 23 next to one of 8.2e15 as held at 0)
        f_lh  = (eps_r * t_row +
                 np.sum(np.where(a_big, 0.0, A_abs * np.abs(u_hat).T),
                        axis=1) + fl_row(u_hat))
        f_lo  = np.isfinite(r_lo) & (w.ravel() - r_lo <= f_lh)
        f_hi  = np.isfinite(r_hi) & (r_hi - w.ravel() <= f_lh) & ~f_lo
        v_all = np.where(a_big & f_lo[:, None], v_lo,
                         np.where(a_big & f_hi[:, None], v_hi, np.nan))
        v_min = np.fmin.reduce(v_all, axis=0, initial=np.inf)
        i_fix = np.flatnonzero(np.isfinite(v_min) & (v_min == np.fmax.reduce(
                               v_all, axis=0, initial=-np.inf)))
        v_fix = v_min[i_fix]                           # (one bound each)
        # the clipped anchor and its distance to the bounds, within the
        # tolerance of its own size plus the rounding of u0 = A_k⁺·b,
        # 30·eps·(|V_k|·S_k⁻¹·|U_k|ᵀ·|b|)_j (5.0.1: tolerance·s_u, of the
        # largest unknowns)
        u_c   = np.clip(u0[:, 0], lb_u, ub_u).reshape(-1, 1)
        d_a   = np.maximum(np.maximum(lb_u - u0[:, 0], u0[:, 0] - ub_u), 0.0)
        a_in  = bool(np.all(d_a <= self.tolerance * np.abs(u0[:, 0]) +
                            eps_r * (V_a.T @ ((U_a.T @ np.abs(b_r).ravel()) /
                                              s_k))))
        retry = None
        kept  = None                                   # verified solution
        # the exact polish (a diagonal Z): every row in its own terms, with
        # the floor fl_row
        z_diag = not np.any(self.Z - np.diag(np.diag(self.Z)))
        # the anchor, without a solver: every row within tolerance + 30·eps
        # of its own terms (plus fl_row), also with dependent rows (if not,
        # the solver is run): with a floor of 30·eps·f, the clipped anchor
        # missed the rows 23 of a block next to one of 8.2e15 by 5.8, 'none
        # (anchor feasible)'; ‖A_k·u0 - w*‖₂ ≤ tolerance·f is no longer
        # checked
        if (a_in and e_sol(u_c) <= tol_a and           # no solver is called
            r_row(u_c, self.tolerance + eps_r) <= 1.0):
            kept  = (u_c, cp.OPTIMAL, "none (anchor feasible)", False)
            s_all = []
        elif no_eq:
            # no rows or no columns: the objective is separable, and the
            # clipped anchor is the exact minimizer
            kept  = (u_c, cp.OPTIMAL, "none (no equality rows)", False)
            s_all = []
        # solve, verify and polish, else retry or fall back to zhat
        for n_try, (s_cvx, s_kw) in enumerate(s_all):
            polish = False
            # bounds scaled (v_b), except for OSQP and the first SCS try
            # (the second SCS try has them scaled): the solver resolves u_j
            # to its accuracy times v_try_j, so the tolerance of each
            # unknown's bounds (and of its snap to a held bound and of the
            # active set of the α = 1 polish) is sqrt(tolerance) times its
            # own size, at least v_try_j (5.0.1: sqrt(tolerance)·s_u, of the
            # largest unknowns, for every one)
            v_try = (np.full_like(v_b, s_d)
                     if s_cvx == cp.OSQP or (s_cvx == cp.SCS and
                                             n_try == 0) else v_b)
            s_try = np.maximum(np.abs(u_hat[:, 0]), v_try)
            t_v   = np.sqrt(self.tolerance) * s_try
            try:
                with warnings.catch_warnings():        # status is verified
                    warnings.filterwarnings(
                        "ignore",
                        message=r"Solution may be inaccurate\.",
                        category=UserWarning
                    )
                    p_cvx = p_all(v_try)
                    p_cvx.solve(*args, solver=s_cvx, verbose=False,
                                **s_kw)
                if p_cvx.status not in s_ok or z_cvx.value is None:
                    reason = f"status {p_cvx.status}"
                else:
                    # u = u_hat + s_d·y
                    z_fin  = u_hat[:, 0] + s_d * np.asarray(
                             z_cvx.value, dtype=np.float64)
                    z_fin[i_fix] = np.where(np.abs(z_fin[i_fix] - v_fix) <=
                                            t_v[i_fix], v_fix, z_fin[i_fix])
                    # largest ratio of a bound's crossing to its tolerance
                    e_b    = float(np.max(np.maximum(np.maximum(
                                 lb_u - z_fin, z_fin - ub_u), 0.0) / t_v,
                                 initial=0.0))
                    # in the subspace of Z: an excluded u_j is free in
                    # A_k·u = w*, and s_d·(solver noise) is not 0
                    z_fin  = _in_Z(self.Z, np.clip(z_fin, lb_u,
                                   ub_u).reshape(-1, 1))
                    reason = (None if e_b <= 1.0 else
                              f"verification failed: a bound is crossed by "
                              f"{e_b:.3e} times its tolerance")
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
            if reason is None and self.alpha == 1:
                # not worse than z_fin; every row within its own terms (with
                # the floor fl_row); the tolerances of each unknown in its
                # own size (s_try), ‖A_k·u - w*‖₂ not checked (tol_eq = inf)
                z_fin, polish = _polish(A_k, U_k, w, u0, z_fin, lb_u, ub_u,
                                        self.tolerance * s_try, t_v, np.inf,
                                        f_tol, self.tolerance, fl_row)
            if reason is None and z_diag:
                # the solver meets the KKT conditions only relative to its
                # largest terms (a block of 3 next to one of 2e8 was off by
                # 0.67 at α = 0.35, 'optimal'; at α = 1, after the polish
                # above, by 0.25 next to 1e10); the exact polish is kept if
                # every row is met in its own terms, it passes the checks
                # above and it is not worse than z_fin, else z_fin is kept
                z_p, _ = _polish_en(A_k, w, z_fin, u0, lb_u, ub_u,
                                    float(self.alpha), fl_row)
                if z_p is not None:
                    z_p = _in_Z(self.Z, np.clip(z_p, lb_u, ub_u)
                                .reshape(-1, 1))
                    if (_row_ratio(A_k, w, z_p, fl_row) <= 1.0 and
                            e_sol(z_p) <= tol_v and
                            f_val(z_p) <= f_val(z_fin) + f_tol):
                        z_fin, polish = z_p, True
            # every row (of the polished point for α ≤ 1), else the retry
            r_f = (r_row(z_fin, np.sqrt(self.tolerance))
                   if reason is None else 0.0)
            if r_f > 1.0:
                reason = (f"verification failed: a row of A_k·z = w* is "
                          f"unmet by {r_f:.3e} times its tolerance")
            if reason is None:
                kept = (z_fin, p_cvx.status, s_cvx, polish)
                if p_cvx.status == cp.OPTIMAL:
                    break
            if n_try < len(s_all) - 1:                 # inaccurate or failed
                retry = "; ".join(filter(None, (retry, f"{s_cvx}: " +
                                  (reason or "status " + p_cvx.status))))
        polish = False                                 # (no verified try)
        if kept is not None:                           # last verified
            (z_fin, s_fin, s_cvx, polish), reason = kept, None
        if reason is None:                             # common final check
            # (z_fin lies within its bounds: it was clipped)
            e_s    = e_sol(z_fin)
            r_f    = r_row(z_fin, np.sqrt(self.tolerance))
            reason = (None if e_s <= tol_v else
                      f"final verification failed: ‖A_k⁺·(A_k·z - w*)‖₂ = "
                      f"{e_s:.3e} > tol_v = {tol_v:.3e}")
            # every row, also a small one next to large ones, within
            # sqrt(tolerance) of its terms (the accuracy of a solver), plus
            # its floor fl_row, the rounding of its unknowns and the noise
            # of A_k (zhat meets them all: w* = A_k·zhat)
            if reason is None and r_f > 1.0:
                reason = (f"final verification failed: a row of A_k·z = w* "
                          f"is unmet by {r_f:.3e} times its tolerance")
        if reason is None:
            self.z     = to_z(z_fin)
            self.nrmse = (lambda residuals, sd:
                          _norm2(residuals) / np.sqrt(sd.shape[0]) /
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
    self.residual              = float(_norm2(self.b - self.A @ self.z))
    self.status["bound_error"] = float(np.max(np.r_[lb_z - self.z[:, 0],
                                                    self.z[:, 0] - ub_z,
                                                    0.0]))
    self.status["eq_error"]    = (float(_norm2(A_k @ (self.z /
                                  d.reshape(-1, 1)) - w))
                                  if self.final else None)

    if sub:                                            # (a block)
        return self
    return _finish(self, m, p, cond_tolerance)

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

def _components(
    A: np.ndarray,
) -> tuple:
    """
    Connected components of the bipartite graph of the exact nonzeros of
    A (row i and column j joined if A_ij ≠ 0); a zero row or a zero column
    is a component of its own.

    Returns
    -------
    tuple
        (k, lab_r, lab_c): the number of components and the component of
        each row and of each column.
    """
    m, n   = A.shape
    i, j   = np.nonzero(A)
    graph  = coo_matrix((np.ones(i.size), (i, m + j)), shape=(m + n, m + n))
    k, lab = connected_components(graph, directed=False)
    return k, lab[:m], lab[m:]

def _blocks(
    A: np.ndarray,
    Z: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> list | None:
    """
    The connected blocks of A·Z to be solved apart, or None.

    The blocks are the connected components of the exact nonzeros of A·Z
    (no threshold) that have rows and columns; its zero rows and zero
    columns belong to no block. The scale of a block is the largest term
    of its rows, |b_i| + (|A|·|c|)_i, c = clip(0, lb, ub) (the smallest
    feasible size of each unknown). The model is split if the scales of
    two blocks differ by more than _SPLIT (a block of scale 0 next to any
    other); otherwise, as for one block or a non-diagonal Z, it is solved
    whole (None), so that a model of similar blocks gives the results of
    one solve and is not slowed by many small ones.

    Returns
    -------
    list or None
        [(rows, columns), ...]: the index arrays of each block.
    """
    if A.size == 0 or np.any(Z - np.diag(np.diag(Z))):
        return None
    A_z            = A * (np.diag(Z) > 0.5)            # (a 0/1 mask)
    k, lab_r, lab_c = _components(A_z)
    r_nz, c_nz     = np.any(A_z != 0.0, axis=1), np.any(A_z != 0.0, axis=0)
    ids            = np.unique(lab_r[r_nz])
    if ids.size < 2:
        return None
    t      = (np.abs(b).ravel() +
              np.abs(A_z) @ np.abs(np.clip(0.0, lb, ub)))
    scales = np.zeros(k)
    np.maximum.at(scales, lab_r[r_nz], t[r_nz])
    scales = scales[ids]
    if np.max(scales) <= _SPLIT * max(np.min(scales), np.finfo(float).tiny):
        return None
    return [(np.flatnonzero(r_nz & (lab_r == c)),
             np.flatnonzero(c_nz & (lab_c == c))) for c in ids]

def _solve_blocks(
    self,
    blocks: list,
    lb_z: np.ndarray,
    ub_z: np.ndarray,
    kwargs: dict,
    cut: float,
) -> None:
    """
    Solve the blocks of a split model apart and assemble it.

    Each block is solved as a model of its own (CLSPSolveInstance with its
    rows, columns, bounds and the diagonal of Z, r = 1, the settings and
    CVXPY options of the model): Step 1 and Step 2, with all their
    tolerances, at the scales of its own rows and unknowns, and with the
    absolute singular-value cutoff `cut` of the whole model. An unknown in
    no row takes its anchor 0 clipped to its bounds (the exact minimizer,
    also of the whole model); a zero row adds b_i² to rho² and residual².
    zhat0, zhat, z, fixed and fixed_at are assembled; rank adds up; the
    discarded singular values are joined (padded with zeros to min(m, n) -
    rank values); rho = sqrt(Σ rho_k² + Σ b_i²) over the zero rows; the
    statuses are combined: the first step1 status that is not 'converged',
    the first fallback (else 'optimal_inaccurate' if one is, else
    'optimal'), the solvers that ran (else the first label 'none (...)'),
    the retries joined, polish if every block that ran a solver was
    polished, and the largest tol_v and kkt_error; residual, bound_error and
    eq_error are of the whole model.
    """
    A, b     = self.A, self.b
    m, n     = A.shape
    free     = np.diag(self.Z) > 0.5
    bounded  = bool(np.any(np.isfinite(lb_z)) or np.any(np.isfinite(ub_z)))
    # unknowns in no row: the anchor 0 clipped to the bounds; fixed as by
    # Step 1 of the whole model (at a bound that excludes 0 or lb = ub,
    # or both bounds finite on one side of 0)
    z_0      = np.where(free, np.clip(0.0, lb_z, ub_z), 0.0)
    in_F     = (free & (lb_z < ub_z) &
                (np.isinf(lb_z) | np.isinf(ub_z) | ((lb_z < 0) & (ub_z > 0))))
    fixed    = bounded & free & (~in_F | (z_0 != 0.0))
    fixed_at = fixed.astype(int)
    zhat0    = np.zeros((n, 1))
    zhat     = z_0.reshape(-1, 1).copy()
    z        = zhat.copy()
    r_out    = np.ones(m, dtype=bool)                  # zero rows
    rank, svs, sts, rhos = 0, [], [], []
    for R, J in blocks:
        sub        = copy.copy(self)                   # settings, options
        sub.A_base = A[np.ix_(R, J)]
        sub.C_idx  = (int(R.size), int(J.size))        # all columns in x
        sub.S_idx  = (None, None)
        sub.spec   = dict(self.spec or {}, m=None, p=None)
        sub.bounds = [(None if np.isinf(lo) else float(lo),
                       None if np.isinf(hi) else float(hi))
                      for lo, hi in zip(lb_z[J], ub_z[J])]
        CLSPSolveInstance(sub, b=b[R], r=1, Z=np.diag(np.diag(self.Z)[J]),
                          final=self.final, alpha=float(self.alpha),
                          slack_sign=False, _sub=True, _cut=cut,
                          **kwargs)
        zhat0[J], zhat[J], z[J] = sub.zhat0, sub.zhat, sub.z
        fixed[J], fixed_at[J]   = sub.fixed, sub.fixed_at
        rank    += sub.rank
        r_out[R] = False
        svs.append(sub.sv_discarded)
        sts.append(sub.status)
        rhos.append(0.0 if sub.rho is None else float(sub.rho))
    sv                = np.sort(np.concatenate(svs))[::-1]
    self.zhat0        = zhat0
    self.zhat         = zhat
    self.z            = z
    self.rank         = int(rank)
    self.sv_discarded = np.r_[sv, np.zeros(max(0, min(m, n) - rank -
                                               sv.size))]
    self.fixed        = fixed
    self.fixed_at     = fixed_at
    self.r            = 1
    self.nrmse        = (lambda residuals, sd:
                         _norm2(residuals) / np.sqrt(sd.shape[0]) /
                         _sd(sd) if _sd(sd) > 0 else
                         np.inf)(b - A @ z, b)
    step1 = next((s["step1"] for s in sts if s["step1"] != "converged"),
                 "converged")
    if self.final:
        run      = [s for s in sts
                    if not str(s["solver"]).startswith("none")]
        names    = list(dict.fromkeys(str(s["solver"]) for s in run))
        fin      = next((s["final"] for s in sts
                         if str(s["final"]).startswith("fallback")),
                        cp.OPTIMAL_INACCURATE
                        if any(s["final"] == cp.OPTIMAL_INACCURATE
                               for s in sts) else cp.OPTIMAL)
        self.rho    = _norm2(np.r_[rhos, b[r_out].ravel()])
        self.status = {"step1": step1,
                       "rho": "bvls" if bounded else "pinv",
                       "final": fin,
                       "solver": (", ".join(names) if names else
                                  str(sts[0]["solver"])),
                       "retry": "; ".join(s["retry"] for s in sts
                                          if s["retry"]) or None,
                       "polish": bool(run) and all(s["polish"]
                                                   for s in run),
                       "tol_v": float(max(s["tol_v"] for s in sts))}
    else:
        self.rho    = None
        self.status = {"step1": step1, "rho": "skipped",
                       "final": "skipped", "solver": None, "retry": None,
                       "polish": None, "tol_v": None}
    self.status["kkt_error"]   = float(max(s["kkt_error"] for s in sts))
    self.status["scale"]       = self.scale
    self.residual              = float(_norm2(b - A @ z))
    self.status["bound_error"] = float(np.max(np.r_[lb_z - z[:, 0],
                                                    z[:, 0] - ub_z, 0.0]))
    self.status["eq_error"]    = (float(_norm2([s["eq_error"]
                                                for s in sts]))
                                  if self.final else None)

def _warn_range(
    A: np.ndarray,
    u: np.ndarray,
    b: np.ndarray,
) -> None:
    """
    Warn (RuntimeWarning) if, in a connected block of A (its exact
    nonzeros), the scales of the rows (|A|·|u| + |b|)_i differ by more
    than _RANGE: its small rows are then met only to the rounding of its
    large ones (about eps times their scale, which exceeds 1e-4 of the
    small rows' own terms), and their fit may be inaccurate. A row counts
    if b_i ≠ 0 or its terms exceed the rounding level 30·eps of the
    block's largest row (a zero total of cells at 0 is no small row).
    """
    if A.size == 0:
        return
    k, lab_r, _ = _components(A)
    a_u  = (np.abs(A) @ np.abs(u).reshape(-1, 1)).ravel()
    b_a  = np.abs(b).ravel()
    t    = a_u + b_a
    top  = np.zeros(k)
    np.maximum.at(top, lab_r, t)
    use  = (t > 0.0) & ((b_a > 0.0) |
                        (a_u > 30.0 * np.finfo(float).eps * top[lab_r]))
    if not use.any():
        return
    low  = np.full(k, np.inf)
    np.minimum.at(low, lab_r[use], t[use])
    ok   = np.isfinite(low) & (low > 0.0)
    rate = float(np.max(top[ok] / low[ok], initial=1.0))
    if rate > _RANGE:
        warnings.warn(f"the rows of a connected block of A differ in scale "
                      f"by a factor of {rate:.1e} (> {_RANGE:.0e}): its "
                      f"small rows are met only to the rounding of its "
                      f"large ones, and their fit may be inaccurate",
                      RuntimeWarning)

def _finish(
    self,
    m: int | None,
    p: int | None,
    cond_tolerance: float | None,
) -> "CLSP":
    """
    Last part of the solve, after Step 1 and Step 2 (of every block of
    a split model): the variable and slack parts of z, the condition
    numbers of A, the statistics of the M rows and the sensitivity
    band.

    Parameters
    ----------
    m, p : int or None
        Dimensions of X (the shape of x).
    cond_tolerance : float or None
        Relative singular-value cutoff of the condition numbers.

    Returns
    -------
    self
    """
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
        # R² of the M rows in one scaled unit: b_M and its residuals divided
        # by the same power of 2, that of the largest of their entries
        # (exactly: in range, the result is bit for bit that of the
        # unscaled formula), so that neither the mean of b_M (its sum
        # overflowed at b_M = 1e308·(0.75, 0.6, 0.5): R² NaN) nor the
        # squares overflow; the deviations from the mean (up to 2·max|b_M|)
        # stay scaled, and the ratio needs no unscaling
        k_M                = _exp2(max(np.max(np.abs(b_M), initial=0.0),
                                       np.max(np.abs(residuals_M),
                                              initial=0.0)))
        b_s, r_s           = np.ldexp(b_M, -k_M), np.ldexp(residuals_M, -k_M)
        self.r2_partial    = (1 - (np.linalg.norm(r_s) ** 2 /
                                   np.linalg.norm(b_s - np.mean(b_s)) ** 2)
                              if _sd(b_M) > 0 else
                              np.nan)
        self.nrmse_partial = (lambda residuals, sd:
                              _norm2(residuals) /
                              np.sqrt(sd.shape[0]) / _sd(sd)
                              if _sd(sd) > 0 else
                              np.inf)(residuals_M, b_M)
        del M, b_M, residuals_M, b_s, r_s

    # (z_lower), (z_upper) Condition-weighted sensitivity band (range-safe
    # norms: before, 0 / 0 at b = (1e-170, 1e-170) and inf / inf at 1e155)
    dz           = (self.kappaA * _norm2(self.b - self.A @ self.z) /
                    _norm2(self.b)
                    if _norm2(self.b) > 0 else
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
    noise: np.ndarray | None = None,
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
        Bound tolerance, a scalar or one value per component; if None
        (the solve), componentwise: tolerance times the size of z_j in its
        smallest row, min_i (|A|·|z| + |b|)_i / |a_ij| at the
        least-squares step (0 in no row; 5.0.1: tolerance · max|b| /
        max|A·Z| for every component, which let a cell of 1 next to 1e15
        cross its bound by 1.5e7), at least the rounding level of its rows,
        min_i e_i(z) / |a_ij|. A least-squares step beyond a bound by
        more than tol_b is interpolated to the first blocking bound;
        within tol_b, the step is clipped, and a component whose clip
        changes a row of A·z by more than its rounding level is fixed
        there and the free set solved again.
    noise : np.ndarray or None, default = None
        |U_k|·S_k·|V_k|ᵀ of a truncated A (singular values discarded),
        whose entries carry rounding noise of about eps times it; the
        rounding level of each row then includes 30·eps·(noise·|z|)_i
        (None: A is not truncated).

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
    eps      = np.finfo(float).eps
    c_n      = _norm2(A, axis=0)                       # column lengths
    c_w      = np.where(c_n > 0.0, c_n / max(np.max(c_n, initial=0.0),
                                             np.finfo(float).tiny), 1.0)
    # gradient per unit length of column j, w_j = ‖a_j‖₂ / max_k ‖a_k‖₂
    g_w      = lambda z: (A.T @ (A @ z - b)) / c_w
    v_kkt    = lambda z, g: np.where(~var, 0.0,       # KKT violations
                                     np.where(z <= lb, -g,
                                     np.where(z >= ub,  g, np.abs(g))))
    e_kkt    = lambda z, g: float(np.max(v_kkt(z, g), initial=0.0))
    # every tolerance per component or row, in its own terms: t_r(z), the
    # terms of each row of A·z - b, |A|·|z| + |b|, and e_r(z), their
    # rounding level, 10·eps·(n_i + 1)·t_r(z)_i (n_i: the entries of row i
    # above the noise of A); a fixed component is released above the
    # rounding level of its gradient, f_j = (|A|ᵀ·e_r(z))_j / w_j (units
    # of g_w), and z is accepted if every violation is ≤ tol_j =
    # max(tolerance·(|A|ᵀ·t_r(z))_j / w_j, f_j), i.e. relative to the
    # terms of g_j; one normwise tolerance (5.0.1: tolerance·‖Aᵀb‖∞) hid the
    # violation of a small component next to large ones (3 < 4.47 for a
    # cell of 1 in a table with a cell of 1e8), and so did a normwise
    # release threshold (a11092c: 10·eps·‖a_j‖₂·(‖|A|·|z|‖₂ + ‖b‖₂) / w_j =
    # 4.4 > 1 for x = 1 in x = 1, y = 1e15, 0 ≤ x ≤ 2: x stayed at 0)
    A_abs    = np.abs(A)
    a_pos    = A_abs > 0.0
    A_one    = np.where(a_pos, A_abs, 1.0)
    a_big    = A_abs > max(A.shape) * eps * np.max(A_abs, initial=0.0)
    n_r      = np.sum(a_big, axis=1) + 1.0
    t_r      = lambda z: A_abs @ np.abs(z) + np.abs(b)
    # the rounding level of each row also covers the rounding of its
    # unknowns, 10·eps·(|A|·σ(z))_i (σ_j: the size of z_j in its largest
    # row, max_i t_r(z)_i / |a_ij| over the entries above sqrt(eps) of the
    # largest of column j, 0 in no row; above n·eps·max|A|, an entry of
    # the noise of a truncated A next to 1 gave σ_j ≈ 1e16 and a level
    # above the rows' own terms, which accepted tables that missed their
    # totals), and the noise of a truncated A, 30·eps·(noise·|z|)_i, as
    # the floor fl_i of Step 2: a cell of a zero total next to 5.5 (its
    # rows' terms 0) had a gradient of 1.1e-15 from that noise, above a
    # tolerance of 0, and Step 1 'not converged' made the wrappers replace
    # every cell of the table
    a_sig    = A_abs > np.sqrt(eps) * np.max(A_abs, axis=0, initial=0.0)
    A_sig    = np.where(a_sig, A_abs, 1.0)
    sig      = lambda z: np.max(np.where(a_sig, t_r(z)[:, None] / A_sig,
                                         0.0), axis=0, initial=0.0)
    nz_r     = ((lambda z: 0.0) if noise is None else
                (lambda z: 30.0 * eps * (noise @ np.abs(z))))
    e_r      = lambda z: (10.0 * eps * (n_r * t_r(z) + A_abs @ sig(z)) +
                          nz_r(z))
    f_j      = lambda z: (A_abs.T @ e_r(z)) / c_w
    tol_j    = lambda z: np.maximum(np.maximum(
                          tolerance * (A_abs.T @ t_r(z)) / c_w,
                          f_j(z)), np.finfo(float).tiny)
    # the bound tolerance of each component: tolerance times its size in
    # its smallest row, min_i t_r(z)_i / |a_ij| (an entry of noise gives a
    # large ratio and is passed over; 0 in no row), at least the rounding
    # level of its rows, min_i e_r(z)_i / |a_ij|: a cell of a zero total
    # (its own row's terms 0) crossed 0 by rounding noise of 1e-14, which
    # was taken as a step to a bound (a re-solve per zero cell)
    min_r    = lambda v: (lambda c: np.where(np.isfinite(c), c, 0.0))(
                   np.min(np.where(a_pos, v[:, None] / A_one, np.inf),
                          axis=0, initial=np.inf))
    t_b      = ((lambda z: np.maximum(tolerance * min_r(t_r(z)),
                                      min_r(e_r(z))))
                if tol_b is None else (lambda z: tol_b))
    r_kkt    = lambda z, g: float(np.max(v_kkt(z, g) / tol_j(z),
                                         initial=0.0)) # ≤ 1: accepted
    visited  = set()
    reason   = "iteration_limit"
    for n_pass in range(1, 1 + max(1, iteration_limit)):
        # least-squares step on F, up to the first blocking bound
        while F.any():
            # refined once in the rows of A (_refine): the basis U mixes
            # them (with OpenBLAS, x₁ = 7.44 instead of 7.5 in a block of
            # rows of 23 next to one of 8.2e14)
            zs    = z.copy()
            P_F   = _pinv(U.T @ A[:, F])
            zs[F] = _refine(A[:, F], b - A[:, ~F] @ z[~F],
                            lambda r: P_F @ (U.T @ r))
            tb    = t_b(zs)
            lo    = F & (zs < lb - tb)
            hi    = F & (zs > ub + tb)
            if not np.any(lo | hi):
                # within tol_b of a bound: clipped; if the clip changes a
                # row of A·z by more than its rounding level, |a_ij|·|zs_j -
                # bound| > e_r(zs)_i, also fixed there, and the free set is
                # solved again (5.0.1 left it free, the others off their
                # optimum: rows x₁ = -1, x₂ = 1, x₁ + x₂ = 0, x₃ = 1e8 and
                # x ≥ 0 gave x₂ = 1 instead of 0.5)
                d_z  = np.maximum(np.maximum(lb - zs, zs - ub), 0.0)
                out  = F & np.any(A_abs * d_z > e_r(zs)[:, None], axis=0)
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
    tolerance: float | np.ndarray,
    tol_set: float | np.ndarray,
    tol_eq: float | None = None,
    tol_f: float = 0.0,
    tol_row: float = 0.0,
    floor_row=0.0,
) -> tuple:
    """
    Polish a Step 2 solution u (α = 1) on its active set.

    The components within `tol_set` (then sqrt(`tol_set`·`tolerance`),
    then `tolerance`) of a finite bound are fixed at it, and u0 is
    projected onto A·u = w on the free set. The result is kept if its
    bound violation and the KKT sign violation are ≤ `tolerance`,
    ‖A·u - w‖₂ ≤ `tol_eq`, every row satisfies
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
    its bound. If none is kept, of the first candidates (of the three
    thresholds) that failed only the rows, the one with the smallest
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
    tolerance, tol_set : float or np.ndarray
        Tolerance of the checks and of the first active set, scalars or
        one value per component (the solve: tolerance and sqrt(tolerance)
        times the size of each unknown, at least its size in the
        program); the second active set is detected with their geometric
        mean.
    tol_eq : float or None, default = None
        Tolerance of ‖A·u - w‖₂ (`tolerance` if None; the solve passes
        inf: every row is checked in its own terms instead).
    tol_f : float, default = 0.0
        Allowed increase of the objective over that of u.
    tol_row : float, default = 0.0
        Relative tolerance (the user's `tolerance`) of the check of each
        row; a fixed small unknown that a row needs leaves that row unmet
        by 100 %, which ‖A·u - w‖₂ ≤ `tol_eq`, in the scale of the largest
        rows, does not detect.
    floor_row : float, np.ndarray or callable, default = 0.0
        Absolute floor of the tolerance of each row, a scalar, one value
        per row or a function of u that returns them (the solve: the
        rounding of the row's unknowns and the noise of A_k). With
        tol_row = 0 and floor_row = 0, the rows are not checked.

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
    fl_row     = (floor_row if callable(floor_row) else
                  lambda v: floor_row)
    chk_row    = (tol_row > 0.0 or callable(floor_row) or
                  bool(np.any(np.asarray(floor_row) > 0.0)))
    r_rows     = lambda v, c: (np.abs(A @ v - w) / np.maximum(
                               c * (A_abs @ np.abs(v) + np.abs(w)) +
                               fl_row(v), np.finfo(float).tiny)
                               if chk_row else np.zeros(w.size))
    u_min, r_min = None, np.inf                        # rows unmet
    B          = U.T @ A                               # A in the U_k basis
    # the middle threshold separates, e.g., a cell of 0 that SCS left at
    # 2·tolerance from a cell of 51 within tol_set (= 108) of the bound 0
    for tol_s in (tol_set, np.sqrt(tol_set * tolerance), tolerance):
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
            e_ok   = _norm2(A @ u_c - w) <= tol_eq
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
                 np.broadcast_to(tolerance, u_s.shape)[I].astype(float))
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
    Population standard deviation of `x` (np.std, without overflow or
    underflow: see utils._std), 0 for an empty `x`, for which np.std
    returns NaN with RuntimeWarnings (an empty design: NRMSE = inf, R² =
    NaN, as in rclsp).

    Returns
    -------
    float
        The standard deviation.
    """
    return _std(x) if np.size(x) else 0.0

def _refine(
    A: np.ndarray,
    b: np.ndarray,
    solve,
) -> np.ndarray:
    """
    Least-squares solution x = solve(b) of A·x ≈ b, refined once.

    The residual b - A·x of every row is solved again (iterative
    refinement), and the correction is kept if no row's residual grows
    by more than its rounding, 10·eps·(n_i + 1)·(|A|·|x| + |b|)_i (n_i:
    the nonzero coefficients of row i), and x stays finite. A solve
    through an orthonormal basis or an SVD of A mixes its rows at the
    rounding level of the largest ones: with OpenBLAS, a block of rows of
    23 next to a row of 8.2e14 was met only to about eps·8.2e14 (x₁ =
    7.44 instead of 7.5, while the block alone was exact); the correction
    solves the residual of each row in its own scale. The correction
    lies in the range of `solve`, e.g. a minimum-norm solution stays one.

    Parameters
    ----------
    A, b : np.ndarray
        Matrix and right-hand side (a vector or a column).
    solve : callable
        Linear map of a right-hand side to its least-squares solution.

    Returns
    -------
    np.ndarray
        The refined solution, or the unrefined one.
    """
    eps = np.finfo(float).eps
    x   = solve(b)
    r_0 = b - A @ x
    x_1 = x + solve(r_0)
    r_1 = b - A @ x_1
    t   = (np.abs(A) @ np.abs(x_1)).ravel() + np.abs(b).ravel()
    n   = np.count_nonzero(A, axis=1) + 1.0
    ok  = (np.all(np.isfinite(x_1)) and
           np.all(np.abs(r_1).ravel() <=
                  np.abs(r_0).ravel() + 10.0 * eps * n * t))
    return x_1 if ok else x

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
