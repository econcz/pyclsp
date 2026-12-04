import numpy as np
from types import MethodType
from .errors import CLSPError
from .utils import CLSPCanonicalForm, CLSPCorrelogram, CLSPTTest
from .utils import CLSPSummary, CLSPCVAlpha, _Options
from .solver import CLSPSolve

class CLSP:
    def __init__(self):
        """
        Instantiate a CLSP (Convex Least Squares Programming) object.

        The object stores the inputs, settings and results of the two-step
        CLSP estimator for underdetermined, ill-posed or structurally
        constrained least-squares problems written in the canonical form
        A·z = b, A = [C | S; M | Q].

        Step 1 computes the pseudoinverse estimate zhat0 = A_k⁺·b, where A_k
        is A·Z with the singular values at or below the cutoff `rcond` set
        to zero (the Moore–Penrose inverse for Z = I, the Bott–Duffin
        inverse otherwise). Bounds on x and signs of the S-block slacks are
        enforced by bounded-variable least squares (BVLS; Lawson–Hanson,
        Stark–Parker) on A_k. If r > 1 and model rows exist, Step 1 is
        repeated with Q = diag(-sign(e_M)), which moves the misfit of the
        model rows into the residual slacks.

        Step 2 (optional) keeps the Step 1 fit w* = A_k·zhat and selects,
        among all solutions that attain it, the one closest to the anchor
        zhat0, with the weight α:
            • α = 0      → Lasso (ℓ₁ norm),
            • α = 1      → Ridge (ℓ₂ norm),
            • 0 < α < 1  → Elastic Net (ℓ₁ and ℓ₂ combined).

        All rows of A, the constraint rows C included, are least-squares
        rows; only the bounds and the slack signs are exact. The
        diagnostics are condition numbers, goodness-of-fit statistics, a
        row-deletion correlogram, t-tests on the NRMSE, sensitivity bands
        and the cross-validation of α over the M rows.

        Attributes
        ----------
        self.A : np.ndarray or None
            Canonical design matrix with block structure A = [C | S; M | Q].

        self.A_base : np.ndarray or None
            Canonical design matrix of the fit specification (without Q),
            reused by later solves.

        self.spec : dict or None
            Inputs of the fit specification (problem, C, S, M, m, p, i, j,
            zero_diagonal).

        self.C_idx : tuple
            Shape (k, n) of the C block in A: the number of constraint
            rows and the length of x.

        self.S_idx : tuple
            Column range (first, last + 1) of the S block in A.

        self.b : np.ndarray or None
            Right-hand side vector for the linear system A·z = b.

        self.Z : np.ndarray or None
            Projection matrix for Bott–Duffin inversion. Must be symmetric
            and idempotent. Defaults to identity for Moore–Penrose.

        self.rcond : float or bool
            Relative cutoff on the singular values of A·Z that defines A_k
            (False: sqrt(max(A.shape)·eps); True: `tolerance`).

        self.tolerance : float
            Convergence tolerance for the NRMSE change between iterations;
            it also scales the tolerances of both steps.

        self.iteration_limit : int
            Maximum number of iterations of the refinement loop and of
            passes of the bounded Step 1.

        self.cond_tolerance : float or None
            Relative cutoff of the condition numbers as supplied to
            `solve()` (None = the default); reused by the refits of `corr()`,
            `ttest()` and `cv_alpha()`.

        self.solver_kwargs : dict
            CVXPY options of the last `solve()` (`solver` and the solver
            settings, {} if none were given); reused by the refits of
            `corr()`, `ttest()` and `cv_alpha()`, at an α with another
            default solver only if `solver` was given; options that the
            solver of a refit rejects (a TypeError, e.g. an unknown name,
            or OSQP's "Unrecognized settings"; e.g. given at a fit that
            called no solver) are dropped there, `solver` is kept. Option
            values are shared, not copied, by `copy.deepcopy()`; those
            that the standard pickle cannot pickle are left out when the
            model is pickled (with cloudpickle; its own functions need it).

        self.bounds : tuple, list or None
            Bounds on x as supplied: None, a (lo, hi) pair or a sequence of
            (lo, hi) pairs (None = unbounded side).

        self.x_lb : np.ndarray or None
            Lower bounds on x (-inf if unbounded).

        self.x_ub : np.ndarray or None
            Upper bounds on x (inf if unbounded).

        self.slack_sign : bool
            Whether the S-block slack variables must be ≥ 0
            (S_ii = +1 encodes ≤, S_ii = -1 encodes ≥).

        self.scale : bool
            Whether the columns of A·Z are equilibrated in Steps 1 and 2
            (A·Z·D, D = diag(1/‖(A·Z)_j‖₂), u = D⁻¹·z).

        self.zhat : np.ndarray or None
            Step 1 estimate of z: zhat0 without bounds, otherwise the
            bounded least-squares (BVLS) solution on A_k.

        self.zhat0 : np.ndarray or None
            Unbounded pseudoinverse estimate A_k⁺·b, the anchor of Step 2.
            Equals zhat without bounds.

        self.rank : int or None
            Effective rank of A·Z (the rank of A_k), of A·Z·D if scaled.

        self.sv_discarded : np.ndarray or None
            Singular values of A·Z (A·Z·D if scaled) at or below the cutoff
            (possibly empty).

        self.fixed : np.ndarray or None
            Mask of the components of z fixed at a bound in Step 1 (the
            final working set, not the set of binding bounds).

        self.fixed_at : np.ndarray or None
            Step 1 pass at which each component of z was fixed
            (0 = not fixed).

        self.final : bool
            Whether Step 2 is solved (initially True).

        self.alpha : float or None
            Weight α of the Step 2 objective (1 if not given):
            - α = 0: Lasso (L1 norm),
            - α = 1: Ridge (L2 norm),
            - 0 < α < 1: Elastic Net.

        self.z : np.ndarray or None
            Final estimate of z. Equals zhat if Step 2 is skipped or falls
            back.

        self.rho : float or None
            Smallest residual norm ‖b - w*‖₂ of the retained system A_k
            under the bounds, w* = A_k·zhat (the target of Step 2); None if
            Step 2 is skipped.

        self.residual : float or None
            Residual norm ‖b - A·z‖₂ with the original A. Equals `rho` (up
            to solver accuracy) unless singular values were discarded.

        self.status : dict or None
            Statuses of the last solve:
            - "step1": outcome of the bounded Step 1;
            - "rho": source of w* ("pinv", "bvls" or "skipped");
            - "final": outcome of Step 2;
            - "solver": Step 2 solver used, "none (anchor feasible)" if the
              feasible anchor zhat0 was returned without a solver, "none
              (no equality rows)" if the anchor is infeasible and the
              system has no rows or columns (the clipped anchor is then
              the exact minimizer);
            - "retry": reasons of the Step 2 retries ("; "-separated);
            - "polish": whether the Step 2 solution was polished (on its
              active set, α ≤ 1; None if Step 2 is skipped);
            - "tol_v": bound tolerance of the verification;
            - "kkt_error", "bound_error", "eq_error": the achieved errors
              (Step 1 KKT, bounds, ‖A_k·z - w*‖₂);
            - "scale": column scaling.

        self.x : np.ndarray or None
            Variable component extracted from z, reshaped into m × p.

        self.y : np.ndarray or None
            Slack component of z: the S-block slacks, followed by the
            residual slacks of Q (if r > 1).

        self.r : int
            Number of refinement iterations performed during Step 1.
            Iteration stops when NRMSE stabilizes or the limit is reached.

        self.r_max : int
            Requested number of refinement iterations, reused by `corr()`,
            `ttest(simulate=True)` and `cv_alpha()`.

        self.kappaC : float or None
            Condition number of the constraint rows C_canon = [C | S | 0]
            of A.

        self.kappaB : float or None
            Condition number of B = A·C_canon⁺.

        self.kappaA : float or None
            Condition number of the canonical matrix A (with Q if r > 1).

        self.rmsa : float or None
            Total root mean square alignment (RMSA) of the constraint rows.

        self.rmsa_i : list of float
            Root mean square alignment RMSA_i of each constraint row of
            [C | S] with the other rows.

        self.rmsa_dkappaC : list of float
            Change in κ(C) caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_dkappaB : list of float
            Change in κ(B) caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_dkappaA : list of float
            Change in κ(A) caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_dnrmse : list of float
            Change in NRMSE caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_dzhat : list of float
            Change in ‖zhat‖_2 caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_dz : list of float
            Change in ‖z‖_2 caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_dx : list of float
            Change in ‖x‖_F|2 caused by removing one row from [C | S]
            and re-estimating the CLSP solution.

        self.rmsa_failures : int
            Number of failed refits of `corr()` (Step 1 not converged or
            Step 2 fallback).

        self.r2_partial : float or None
            R² statistic computed over the M block (nan without M rows).
            Reflects partial goodness-of-fit in structured systems.

        self.nrmse : float or None
            RMSE of b - A·z over the full system, normalized by sd(b).

        self.nrmse_partial : float or None
            NRMSE computed only over M block rows (nan without M rows).

        self.nrmse_ttest : list of float
            NRMSE sample under the null (bootstrap or simulation) used for
            the t-test of `ttest()`.

        self.nrmse_ttest_key : tuple or None
            Key (sample_size, seed, distribution, partial, simulate) of
            `nrmse_ttest`. Reset with all diagnostics by every solve.

        self.nrmse_ttest_failures : int
            Number of failed refits of `nrmse_ttest` (simulate=True).

        self.cv_alpha_result : dict or None
            Result of `cv_alpha()`. Reset by every solve.

        self.z_lower : np.ndarray or None
            Lower bound of the sensitivity band on z,
            z - |z|·κ(A)·‖b - A·z‖₂ / ‖b‖₂ (heuristic).

        self.z_upper : np.ndarray or None
            Upper bound of the sensitivity band on z. Symmetric to z_lower.

        self.x_lower : np.ndarray or None
            Lower bound of the sensitivity band on x (see z_lower).

        self.x_upper : np.ndarray or None
            Upper bound of the sensitivity band on x. Symmetric to x_lower.

        self.y_lower : np.ndarray or None
            Lower bound of the sensitivity band on y (see z_lower).

        self.y_upper : np.ndarray or None
            Upper bound of the sensitivity band on y. Symmetric to y_lower.

        self.seed : int
            Random seed of the bootstrap and Monte Carlo diagnostics.

        self.rng : np.random.Generator
            Random number generator initialized using `seed`.

        self.distribution : callable
            Generator of n standard normal draws, n -> self.rng.normal(...).
            Not used by `ttest()`, which selects its distribution by name.

        Methods
        -------
        self.error : class
            CLSPError, the exception raised for invalid inputs.

        self.canonize : method
            Construct matrix A = [C | S; M | Q] and define its partitions.

        self.solve : method
            Main estimation routine performing Step 1 and Step 2.

        self.corr : method
            Compute RMSA and condition diagnostics via leave-one-out row
            deletion on [C | S]. Populates all `self.rmsa_*` lists.

        self.ttest : method
            Bootstrap or Monte Carlo t-test of the NRMSE. Returns one-sided
            and two-sided p-values.

        self.cv_alpha : method
            K-fold cross-validation of α over the M rows. Returns the mean
            and sd of the prediction RMSE for each α and the best α.

        self.summary, self.summarize : method
            Return or print a summary of the settings and statistics.
        """
        # Variables (inputs, settings, results and diagnostics)
        self.A: np.ndarray | None = None                # design, [C|S;M|Q]
        self.A_base: np.ndarray | None = None           # design without Q
        self.spec: dict | None = None                   # fit specification
        self.C_idx: tuple[int | None, int | None] = (None, None)  # C block
        self.S_idx: tuple[int | None, int | None] = (None, None)  # S block
        self.b: np.ndarray | None = None                # right-hand side
        self.Z: np.ndarray | None = None                # Bott–Duffin projector
        self.rcond: float | bool = False                # cutoff of A_k
        self.cond_tolerance: float | None = None        # cutoff of κ
        self.solver_kwargs: dict = _Options()           # CVXPY options
        self.tolerance: float = float(np.sqrt(np.finfo(float).eps))
        self.iteration_limit: int = 50                  # limit of iterations
        self.bounds: tuple | list | None = None         # bounds on x
        self.x_lb: np.ndarray | None = None             # lower bounds on x
        self.x_ub: np.ndarray | None = None             # upper bounds on x
        self.slack_sign: bool = False                   # S slacks ≥ 0
        self.scale: bool = False                        # column scaling
        self.r: int = 0                                 # number of iterations
        self.r_max: int = 1                             # requested iterations
        self.zhat: np.ndarray | None = None             # Step 1 estimate
        self.zhat0: np.ndarray | None = None            # anchor of Step 2
        self.rank: int | None = None                    # effective rank of A·Z
        self.sv_discarded: np.ndarray | None = None     # discarded sing. values
        self.fixed: np.ndarray | None = None            # working set of Step 1
        self.fixed_at: np.ndarray | None = None         # pass of fixing
        self.final: bool = True                         # inclusion of Step 2
        self.alpha: float | None = None                 # weight α of Step 2
        self.z: np.ndarray | None = None                # final solution
        self.rho: float | None = None                   # ‖b - w*‖₂ on A_k
        self.residual: float | None = None              # ‖b - A·z‖₂
        self.status: dict | None = None                 # solver statuses
        self.x: np.ndarray | None = None                # variable part of z
        self.y: np.ndarray | None = None                # slack part of z
        self.kappaC: float | None = None                # κ(C_canon)
        self.kappaB: float | None = None                # κ(A·C_canon⁺)
        self.kappaA: float | None = None                # κ(A)
        self.rmsa: float | None = None                  # total RMSA
        self.rmsa_i: list[float] = []                   # list of RMSA_i
        self.rmsa_dkappaC: list[float] = []             # list of Δκ(C)
        self.rmsa_dkappaB: list[float] = []             # list of Δκ(B)
        self.rmsa_dkappaA: list[float] = []             # list of Δκ(A)
        self.rmsa_dnrmse: list[float] = []              # list of ΔNRMSE
        self.rmsa_dzhat: list[float] = []               # list of Δ‖zhat‖_2
        self.rmsa_dz: list[float] = []                  # list of Δ‖z‖_2
        self.rmsa_dx: list[float] = []                  # list of Δ‖x‖_F|2
        self.rmsa_failures: int = 0                     # failed refits
        self.r2_partial: float | None = None            # R² of the M rows
        self.nrmse: float | None = None                 # NRMSE of A
        self.nrmse_partial: float | None = None         # NRMSE of the M rows
        self.nrmse_ttest: list[float] = []              # NRMSE under H₀
        self.nrmse_ttest_key: tuple | None = None       # key of nrmse_ttest
        self.nrmse_ttest_failures: int = 0              # failed refits
        self.cv_alpha_result: dict | None = None        # result of cv_alpha()
        self.z_lower: np.ndarray | None = None          # sensitivity bands
        self.z_upper: np.ndarray | None = None
        self.x_lower: np.ndarray | None = None
        self.x_upper: np.ndarray | None = None
        self.y_lower: np.ndarray | None = None
        self.y_upper: np.ndarray | None = None
        self.seed: int = 123456789                      # bootstrap, Monte Carlo
        self.rng          = np.random.default_rng(self.seed)
        self.distribution = lambda n: self.rng.normal(loc=0, scale=1, size=n)
        # Methods
        self.error        = CLSPError
        self.canonize     = MethodType(CLSPCanonicalForm, self)
        self.solve        = MethodType(CLSPSolve, self)
        self.corr         = MethodType(CLSPCorrelogram, self)
        self.ttest        = MethodType(CLSPTTest, self)
        self.cv_alpha     = MethodType(CLSPCVAlpha, self)
        self.summarize    = MethodType(CLSPSummary, self)
        self.summary      = MethodType(CLSPSummary, self)

    def __repr__(self):
        """
        Return a short string representation of z, x and y.
        """
        if self.z is None:
            return "<CLSP: z=None, x=None, y=None>"

        z_str = (np.array2string(self.z, max_line_width=80))
        x_str = (np.array2string(self.x, max_line_width=80)
                 if self.x is not None else "None")
        y_str = (np.array2string(self.y, max_line_width=80)
                 if self.y is not None else "None")

        return f"<CLSP:\n z={z_str},\n x={x_str},\n y={y_str}>"
