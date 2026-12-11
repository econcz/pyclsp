# CLSP — Convex Least Squares Programming

**Convex Least Squares Programming (CLSP)** is a two-step estimator for underdetermined, ill-posed or structurally constrained least-squares problems, such as estimating a table from its row and column totals or a regression with linear restrictions on its coefficients. Step 1 computes a pseudoinverse (or, with bounds, a bounded least-squares) estimate, and an optional Step 2 selects among the equally well-fitting solutions by a Lasso, Ridge or Elastic Net criterion. All rows of the system, the constraint rows included, are fitted in least squares; only bounds on the unknowns and the signs of slack variables are enforced exactly. The package also reports condition numbers, partial R², normalized RMSE (NRMSE), Monte Carlo t-tests and heuristic sensitivity bands, all in numpy.float64 precision.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/pyclsp/blob/main/CHANGELOG.md).

The same estimator is available in R ([rclsp](https://cran.r-project.org/package=rclsp) 3.1.0, which implements the methodology of pyclsp 5.1.0), Julia ([CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0, a port of rclsp), MATLAB ([mclsp](https://github.com/econcz/mclsp) 1.1.2, which needs the Optimization Toolbox only for α < 1, and [mclspl2](https://github.com/econcz/mclspl2) 1.1.2 for α = 1 without it) and Stata ([`clsp`](https://github.com/econcz/stata-clsp) 2.1.0, which calls pyclsp, and [`clspl2`](https://github.com/econcz/stata-clspl2) 2.1.0, a Mata port for α = 1). They follow the same methodology, and their READMEs and help files contain similar examples with their output (examples with random data differ by the random-number generator).

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [How CLSP Works](#how-clsp-works): [In Plain Terms](#in-plain-terms), [Problem Types](#problem-types), [The Canonical Form](#the-canonical-form), [Notation](#notation), [Step 1](#step-1-pseudoinverse-estimate), [Step 2](#step-2-convex-correction), [Connected Blocks](#connected-blocks-and-row-scales), [Choosing α by Cross-Validation](#choosing-α-by-cross-validation), [Diagnostics](#diagnostics)
- [Examples](#examples):
  [1. CMLS (RP) with Prior Information](#1-cmls-rp-with-prior-information),
  [2. Inequality Constraints](#2-inequality-constraints-via-s-and-slack_sign),
  [3. Step 2](#3-step-2-α-ρ-residual-and-status),
  [4. Diagnostics](#4-diagnostics-summary-corr-ttest),
  [5. Cross-Validation](#5-choosing-α-by-cross-validation-cv_alpha),
  [6. Subspace Restriction](#6-subspace-restriction-with-z),
  [7. Residual-Sign Refinement](#7-residual-sign-refinement-r--1),
  [8. Truncation](#8-truncation-of-small-singular-values-rcond),
  [9. Grouped Totals and a Zero Diagonal](#9-ap-tm-with-grouped-totals-and-a-zero-diagonal),
  [10. Reading the Results](#10-reading-the-results),
  [11. Column Scaling](#11-column-scaling-scale)
- [User Reference](#user-reference): [`CLSP`](#the-clsp-class), [`status`](#the-status-dictionary), [`solve()`](#solver-method-solve), [`corr()`](#correlogram-method-corr), [`ttest()`](#t-test-method-ttest), [`cv_alpha()`](#cross-validation-method-cv_alpha), [`summary()`](#summary-method-summarize-or-summary)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
pip install pyclsp
```

The package requires Python ≥ 3.11 (the minimum of its dependency cvxpy ≥ 1.8.1; tested on Python 3.11, 3.12 and 3.13) and depends on numpy ≥ 2.0, scipy ≥ 1.13 (the minimums of cvxpy 1.8.1), cvxpy and the solvers ECOS, OSQP, SCS and CLARABEL (installed automatically).

**NumPy on macOS.** The NumPy 2.0 and 2.1 wheels (linked to Apple Accelerate) issue spurious *RuntimeWarning*s ("divide by zero", "overflow" or "invalid value encountered in matmul") for ordinary finite matrix products, also in plain NumPy (e.g. `a @ np.eye(16)`); the products are correct, but the warnings reach the user (and the shipped tests that count warnings fail). NumPy 2.4.6 and 2.5.5 do not issue them; upgrade NumPy if they appear.

## Quick Start

Estimate a 3 × 3 table X from its row and column sums, first without bounds and then with non-negative cells:

```python
import numpy as np
from clsp import CLSP

# AP (TM): estimate X ∈ ℝ^{3×3} from its row and column sums
m, p = 3, 3
b = np.array([1, 10, 10, 1, 10, 10])  # row sums, then column sums
model_u = CLSP().solve(problem="ap", b=b, m=m, p=p)  # x unbounded
model_b = CLSP().solve(problem="ap", b=b, m=m, p=p, bounds=(0, None))  # x ≥ 0

print("X hat (unbounded):")
print(np.round(model_u.x, 4))
print("X hat (bounds=(0, None)):")
print(np.round(model_b.x, 4))
print("fixed components of z:", np.flatnonzero(model_b.fixed),
      "at pass", model_b.fixed_at[model_b.fixed])
print("row sums:   ", np.round(model_b.x.sum(axis=1), 4))
print("column sums:", np.round(model_b.x.sum(axis=0), 4))
print("residual:   ", f"{model_b.residual:.6f}")
```

Output:

```text
X hat (unbounded):
[[-1.6667  1.3333  1.3333]
 [ 1.3333  4.3333  4.3333]
 [ 1.3333  4.3333  4.3333]]
X hat (bounds=(0, None)):
[[0.   0.5  0.5 ]
 [0.5  4.75 4.75]
 [0.5  4.75 4.75]]
fixed components of z: [0] at pass [1]
row sums:    [ 1. 10. 10.]
column sums: [ 1. 10. 10.]
residual:    0.000000
```

Six totals cannot determine nine cells, so the unbounded estimate is the minimum-norm solution, which contains a negative cell (x[0,0] = −1.6667).

With `bounds=(0, None)`, the bounded Step 1 fixes x[0,0] (component 0 of z) at 0 in its first pass and re-estimates the other cells. The estimate is non-negative and reproduces the row and column sums to floating-point precision (`residual` rounds to 0.000000). Step 2 (with the default α = 1) returns the same matrix, the minimum-norm non-negative solution of the totals.

To judge a fit, look first at:

- **`residual` and `rho`**: the fit;
- **`fixed`**: the final working set of the bounded Step 1;
- **`status`**: whether both steps succeeded ([Example 10](#10-reading-the-results)).

## How CLSP Works

### In Plain Terms

CLSP writes an estimation problem as one linear system `A`z = `b` and solves it in two steps. The rows of `A` are of two kinds:

- *constraint rows* (`C`), e.g. known totals or linear restrictions on the unknowns x;
- *model rows* (`M`), e.g. the observations of a regression or the known cells of a table.

An inequality is written as an equality with a slack variable (`S`). The system is usually underdetermined (more unknowns than independent equations), inconsistent (no exact solution) or both.

1. **Step 1** finds the best least-squares fit: the minimum-norm pseudoinverse solution, or, with `bounds` on x, a bounded least-squares solution (bounded-variable least squares, BVLS).
2. **Step 2** (optional) keeps this fit and selects, among all solutions that attain it, the one closest to the unbounded pseudoinverse estimate `zhat0` in a Lasso (L1), Ridge (L2) or Elastic Net sense, subject to the bounds. `zhat0` is the Step 1 solution before bounds and slack signs are enforced; without them, the two coincide.

The package then reports condition numbers, goodness-of-fit statistics, a row-deletion correlogram of the constraint rows, t-tests on the NRMSE, heuristic sensitivity bands and a cross-validation of α over the model rows.

Three properties matter most in practice:

- **All rows are least-squares rows**, the constraint rows `C` included. In an inconsistent system, the fit of the `C` rows is traded off against the fit of the `M` rows. Only `bounds` on x and the sign of the `S` slacks (`slack_sign`) are enforced exactly; a signed slack does not make its row a hard equality or inequality ([Example 2](#2-inequality-constraints-via-s-and-slack_sign)). A hard-constraint mode (`C`x + `S`y = `b`_C imposed exactly) is not implemented.
- **Both steps work with the numerical range of `A`**: singular values below a relative cutoff (`rcond`) are treated as zero. ρ measures the fit of this *retained* system; `residual` measures the fit of the returned estimate on the *original* `A` ([Step 2](#step-2-convex-correction)).
- **Ill-conditioning is made visible, not removed.** The cutoff `rcond`, the condition numbers and the verification of Step 2 make it visible and controllable; the sensitivity of an ill-conditioned problem itself remains ([Limitations](#limitations)).

### Problem Types

The argument `problem` of `solve()` selects how `A` is built. It is matched by a substring of the lower-cased string (*'ap'*, *'tm'*, *'cmls'* or *'rp'* anywhere in it, so that e.g. *'tmp'* also selects AP).

| `problem` | How `A` and `b` are built | Examples |
|---|---|---|
| `""` (default): general problem | `A` = [`C` `S` 0; `M` 0 `Q`] from the supplied blocks, at least one of `C` and `M`; a missing block is a zero block of conformable size (no `S`: no slack columns; no `C`: no constraint rows). `b` is `b`_C followed by `b`_M. | 6–8, 11 |
| `"ap"` or `"tm"`: allocation and tabular-matrix problems, AP (TM) | The unknowns are the cells of X ∈ ℝ^{m×p}, stored row by row in x and returned as an `m` × `p` matrix. The constraint rows are built from `m`, `p`, `i` and `j`: `m`/`i` row-sum rows (each covering `i` consecutive rows of X) and `p`/`j` column-sum rows (each covering `j` consecutive columns), and `b` starts with these totals. A supplied `C` (with `m`·`p` columns) is appended below them; `M` holds the model rows, e.g. the selection of known cells. | [Quick Start](#quick-start), 3, 5, 9 |
| `"cmls"` or `"rp"`: regression-type problems, CMLS (RP) | As for a general problem, but both `C` and `M` are required, e.g. `M` = a regression design matrix with `b`_M = y and `C` = linear restrictions on the coefficients. | 1, 2, 4, 10 |

`zero_diagonal=True` (AP (TM) only) adds the min(`m`, `p`) model rows x_kk = 0 and appends the zeros to `b`. These rows are least-squares rows like all others; an exact zero requires `bounds` with lo = hi = 0 ([Example 9](#9-ap-tm-with-grouped-totals-and-a-zero-diagonal)).

The companion packages `pytmpinv` (tabular matrix problems) and `pylppinv` (linear programming via regularized least squares) are documented separately.

### The Canonical Form

```text
A z = b,      A = [ C  S  0 ]      z = [ x     ]      b = [ b_C ]
                  [ M  0  Q ]          [ y     ]          [ b_M ]
                                       [ y_res ]
```

- x ∈ ℝⁿ are the unknowns of interest, returned as `self.x` (for AP (TM), the m × p matrix X stored row by row, n = m·p).
- `C` (k × n) are the constraint rows with right-hand side `b`_C. For AP (TM), the row- and column-sum rows are built from `m`, `p`, `i` and `j`, and a supplied `C` is appended below them.
- `S` (k × s) holds the coefficients of the slacks y of the constraint rows, e.g. S_ii = +1 for a "≤" row and S_ii = −1 for a "≥" row. It restricts the fit only if the slacks are signed (`slack_sign=True`).
- `M` (l × n) are the model rows with right-hand side `b`_M, e.g. a regression design matrix or the selection of known cells.
- `Q` (l × l) holds the coefficients of the residual slacks y_res. It is empty unless `r` > 1 and is rebuilt by every solve ([Residual-Sign Refinement](#residual-sign-refinement-r--1)).
- `Z` is a symmetric idempotent matrix (a projector) on the space of z. With `Z` = I (the default), Step 1 uses the Moore–Penrose inverse; otherwise, the Bott–Duffin inverse restricts the estimate to the range of `Z` (the check of a user `Z` is described under [`solve()`](#solver-method-solve)).

The slacks (y, y_res) are returned together as `self.y`; `self.S_idx` gives the column range of y in `A`.

### Notation

| Symbol | Meaning | In the package |
|---|---|---|
| `A` | canonical design matrix [`C` `S` 0; `M` 0 `Q`] | `self.A`; `self.A_base` without `Q` |
| `b` = (`b`_C, `b`_M) | right-hand side: constraint rows, then model rows | `self.b` |
| `C` | constraint rows, k × n | `self.A[:k, :n]`, `self.C_idx` = (k, n) |
| `S` | coefficients of the slacks y of the constraint rows, k × s | columns `self.S_idx` of `A` |
| `M` | model rows, l × n | `self.A[k:, :n]` |
| `Q` | coefficients of the residual slacks y_res, l × l (only for `r` > 1) | last l columns of `self.A` |
| `Z` | projector on the space of z (`Z` = I: Moore–Penrose; otherwise Bott–Duffin) | `self.Z` |
| z = (x, y, y_res) | all unknowns: x (n), the slacks y (s) and the residual slacks y_res | `self.z`; `self.x`; `self.y` = (y, y_res) |
| `A`_k | `A`·`Z` with the singular values σ ≤ `rcond`·σ_max set to zero (SVD `A`·`Z` = UΣVᵀ; U_k, Σ_k, V_k are the retained parts); `A`·`Z`·D with `scale=True` | `self.rank`, `self.sv_discarded` |
| zhat0 | unbounded Step 1 estimate `A`_k⁺`b` (D·`A`_k⁺`b` with `scale=True`), the anchor of Step 2 | `self.zhat0` |
| zhat | Step 1 estimate: zhat0 without bounds, otherwise the BVLS solution on `A`_k | `self.zhat` |
| w* | fitted vector `A`_k·zhat, the target of Step 2 (`A`_k z = w*) | not stored; see `self.rho` and `self.status["eq_error"]` |
| ρ | ‖`b` − w*‖₂, the smallest residual norm of the retained system `A`_k under the bounds | `self.rho` |
| α | weight of the Step 2 objective (0: Lasso, 1: Ridge, in between: Elastic Net) | `self.alpha` |
| m, p | dimensions of X in AP (TM) problems (n = m·p) | `self.x` is `m` × `p` |
| k | number of constraint rows (for AP (TM), the built totals plus the rows of a supplied `C`); the subscript k of `A`_k, U_k, Σ_k, V_k refers to the retained singular values, not to this number | `self.C_idx[0]` |
| n, s, l | numbers of unknowns x, of slacks y and of model rows | `self.C_idx[1]`, `self.S_idx`, `self.A.shape[0]` − k |

### Step 1: Pseudoinverse Estimate

```text
A_k   = U_k Σ_k V_kᵀ   (SVD of A·Z, σ ≤ rcond·σ_max set to zero)
zhat0 = A_k⁺ b
```

For `Z` = I, zhat0 is the minimum-norm least-squares solution of `A`_k z = `b`, which is that of `A`z = `b` when no singular value is discarded. One numerical-rank policy holds throughout: `A`_k replaces `A`·`Z` in the Step 1 estimate, in the bounded least-squares problem and its KKT check, in the target w* and ρ and in the Step 2 constraint. No second `rcond`-type cutoff is applied: the reduced least-squares problems below use only a machine-precision cutoff, and the condition numbers use `cond_tolerance` ([Diagnostics](#diagnostics)).

**Exact zero rows.** A row of `A`·`Z` whose coefficients are all exactly 0 is left out of `A`_k: with b_i = 0 it changes nothing, and with b_i ≠ 0 (an inconsistent zero row) it only adds b_i² to ρ² and to `residual`² (its w*_i is 0); it does not count in the default cutoff (a zero row appended to diag(1, 2.3·10⁻⁸) discarded 2.3·10⁻⁸), and `self.sv_discarded`, which holds min(m, n) − `rank` values (m × n the shape of `A`·`Z`), shows a zero for it only while the rows kept are fewer than the columns: a zero row appended to a tall matrix of full column rank leaves it empty. Kept in, it made the rows of `A`_k dependent, which switched on tolerances in the scale of the largest rows: with a zero row appended to the model at 8.2·10¹⁵ of *Feasible anchor* ([Step 2](#solvers-and-verification)), the rows of 23 were returned as (4.6, 0, 0, 0) instead of (7.5, 4, 3.75, 3.75), *'optimal'*.

**Iterative refinement.** zhat0 = V_kΣ_k⁻¹U_kᵀ`b` and the least-squares solutions of Step 1 on the free columns (see below) are refined once: the residual of every row of `A`_k is solved again with the same pseudoinverse, and the correction is kept if no row's residual grows by more than its rounding, 10·eps·(n_i + 1)·(|`A`_k|·|z| + |`b`|)_i (n_i: the nonzero coefficients of row i). The SVD and the basis U_k mix the rows at the rounding level of the largest ones: with OpenBLAS, the rows x₁ + 2x₂ + x₃ + x₄ = 23 and 2(x₂ + x₃ + x₄) = 23 next to a row of 8.2·10¹⁴ were met only to about eps·8.2·10¹⁴ (x₁ = 7.44 instead of 7.5, *'optimal'*), while the small block alone was exact; the correction solves the residual of each row in its own scale. It lies in the range of the pseudoinverse, so that zhat0 stays the minimum-norm solution.

- **Cutoff.** The default (`rcond=False`) is sqrt(max(m, n)·eps), with m the rows of `A` that are not exactly zero (see *Exact zero rows*) and n its columns. It reproduces the effective cutoff of the normal-equations form, is robust to the structural rank deficiency of AP (TM) problems and grows with the number of rows ([Limitations](#limitations)). `rcond=True` uses `tolerance`; a float is used as given. The effective rank is reported in `self.rank` and the discarded singular values in `self.sv_discarded`.
- **A discarded singular value is an exact zero.** With `A` = diag(1, 10⁻⁹) and `b` = (1, 2), the default cutoff gives x = (1, 0) and ρ = 2, although (1, 2·10⁹) fits `b` exactly ([Example 8](#8-truncation-of-small-singular-values-rcond)).
- **Bounds.** If `bounds` with a finite side are set or `slack_sign=True` (with `S` columns), Step 1 solves the bounded problem below. Unbounded variables (`bounds=(None, None)`) are the same problem as no bounds and give identical results.

#### Bounds and Signed Slacks (Bounded-Variable Least Squares)

```text
min ‖b − A_k z‖₂   subject to   lb ≤ z ≤ ub
                   (z restricted to the coordinates admitted by Z)
```

The problem is solved by bounded-variable least squares, the Lawson–Hanson active-set method in the bounded form of Stark and Parker. Its iterates are always feasible, and a bound-violating estimate is never returned.

- **Outcome.** `self.status["step1"]` is *'converged'*, *'bvls fallback'* (scipy's `lsq_linear(..., method="bvls")` after a failure, with a *RuntimeWarning*) or *'not converged: \<reason\>'* (the last feasible point is kept, with a *RuntimeWarning*). On convergence, zhat satisfies the KKT conditions of every variable within its own tolerance tol_j (see below), i.e. it is a minimizer up to these tolerances.
- **Uniqueness.** The fitted vector `A`_k·zhat is unique; zhat itself is unique only if the free columns have full column rank (the pseudoinverse then takes the minimum-norm free part).
- **Working set.** `self.fixed` reports the final working set, i.e. the variables the method fixed at a bound, and `self.fixed_at` the pass at which each was fixed (0 = free). It is not the set of binding bounds: with `C` = I₂, `b` = (2, 1) and bounds (0, 2), x = (2, 1) with no variable fixed. Count binding bounds from x and the bounds with an explicit tolerance.
- **Requirements.** Bounds require a diagonal (0/1) `Z`, and the coordinates excluded by `Z` (Z_jj = 0) must admit 0.

The algorithm in detail:

1. **Start** from a feasible point. A variable with an infinite side, or with 0 strictly inside its bounds, is free at the point of [lb, ub] nearest to 0; any other variable is fixed at the bound nearest to 0. A variable with lo = hi is fixed throughout.
2. **Solve** the least-squares problem on the free columns F, with the fixed values v moved to the right-hand side: z_F = (U_kᵀ`A`_k,F)⁺ U_kᵀ(`b` − `A`_k,B v). The columns are expressed in the orthonormal basis U_k of the range of `A`_k, which is exact and keeps rounding noise outside that range out of the reduced problem; z_F is refined once in the rows of `A`_k (see *Iterative refinement* above). This pseudoinverse uses only a machine-precision cutoff relative to its own largest singular value, not to σ_max of `A`: with `A` = [[1, 10⁻⁸], [0, 0]], `b` = (1, 0) and x₁ fixed at 0, the remaining column (singular value 10⁻⁸) belongs to the retained direction, and x₂ = 10⁸ fits `b` exactly. If z_F lies within the bounds up to tol_b, it is accepted after clipping, except that a variable whose clipping changes a row of `A`_k z by more than its rounding level, |a_ij|·|z_j − bound| > e_i(z) for a row i with e_i(z) = 10·eps·((n_i + 1)·(|`A`_k|·|z| + |`b`|)_i + (|`A`_k|·σ(z))_i), plus 30·eps·(|U_k|·Σ_k·|V_k|ᵀ·|z|)_i if singular values were discarded (n_i: the coefficients of row i above the rounding noise; σ_j(z): the size of z_j in its largest row, as in [Step 2](#solvers-and-verification), at z; a cell of a zero total, whose own rows have terms 0, is 0 only to the rounding of its other rows: without these terms, the 2×2 table with the totals (0, 5.5) by row and by column and x ≥ 0 ended *'not converged'* with a KKT error of 1.1·10⁻¹⁵, and the wrappers replaced every cell), is fixed at that bound and the free problem is solved again (a clipped variable left free would leave the others off their optimum: with rows x₁ = −1, x₂ = 1, x₁ + x₂ = 0, x₃ = 10⁸ and x ≥ 0, x₂ = 1 instead of 0.5). Otherwise, the method steps toward z_F up to the first blocking bound, fixes the blocking variables and repeats 2.
3. **Check** the KKT conditions with the column-weighted gradient g_j = a_jᵀ(`A`_k z − `b`) / w_j, where a_j is column j of `A`_k and w_j = ‖a_j‖₂ / max_k ‖a_k‖₂ (w_j = 1 for a zero column). The weight makes the check independent of the units of a single column: with `C` = [1, −10⁻⁹], `b` = −1 and 0 ≤ x ≤ 10¹², the raw gradient of x₂ at (0, 0) is only 10⁻⁹, yet x₂ = 10⁹ fits `b` exactly. A variable at its lower bound with g_j < −f_j, or at its upper bound with g_j > f_j, is released (the largest violation first), and the method returns to 2; f_j = (|`A`_k|ᵀe(z))_j / w_j is the rounding level of g_j, made up of the rounding levels e_i(z) of its own rows (see 2.), so that a small variable next to large ones is released in its own scale: a normwise level, 10·eps·‖a_j‖₂·(‖|`A`_k|·|z|‖₂ + ‖`b`‖₂) / w_j ≈ 4.4 for x = 1, y = 10¹⁵ with 0 ≤ x ≤ 2, exceeded the violation 1 of x at its bound 0, and (0, 10¹⁵) was returned as *'optimal'*.
4. **Verify** the full KKT conditions: |g_j| ≤ tol_j for the free variables, g_j ≥ −tol_j at a lower and g_j ≤ tol_j at an upper bound. The largest violation is reported in `self.status["kkt_error"]` (without bounds, the unweighted max_j |a_jᵀ(`A`_k zhat0 − `b`)|).

Each pass of 2 and 3 counts against `iteration_limit`. A repeated free set (a cycle) ends with *'converged'* if the point passes the verification of 4; otherwise a cycle, `iteration_limit` passes or a failed verification lead to the scipy fallback (`tol=1e-15`), which is verified in the same way. The two tolerances follow the scale of the problem:

- **Bound tolerance**, one per variable: tol_b,j = `tolerance`·min_i (|`A`_k|·|z| + |`b`|)_i / |a_ij| at the least-squares step (a_ij ≠ 0), i.e. `tolerance` times the size of z_j in its smallest row (0 for a variable in no row; with `scale=True`, in u = D⁻¹z), at least the rounding level of its rows, min_i e_i(z) / |a_ij| (a zero cell crossed 0 by rounding noise of 10⁻¹⁴, which was taken as a step to its bound and cost a re-solve per zero cell). One tolerance for every variable (5.0.1: `tolerance`·max|`b`| / max|`A`·`Z`|) accepted a least-squares step that crossed the bound of a cell of 1 next to a cell of 10¹⁵ by up to 1.5·10⁷, and clipped it there. It has no floor of 1, so the bounded first step does not depend on the units of the data (an earlier floor made it absolute for data in small units, e.g. a table in units of 10⁻⁹). The Elastic Net of Step 2 still depends on the units for 0 < α < 1 ([Step 2](#step-2-convex-correction)).
- **KKT tolerances**, one per variable: tol_j = max(`tolerance`·(|`A`_k|ᵀ(|`A`_k|·|z| + |`b`|))_j / w_j, f_j), i.e. relative to the magnitude of the terms of g_j, with the rounding level f_j as a floor. A single tolerance in the scale of the largest gradient (5.0.1: `tolerance`·min(max(1, ‖`A`_kᵀ`b`‖_∞), ‖`A`_k‖_F·‖`b`‖₂)) hid the violation of a small variable next to large ones: with row totals, column totals and a known diagonal all equal to (10⁸, 1, 1, 1) and bounds (0, 2·10⁸), which exclude no feasible table, the three unit cells were returned as 0 (violation 3 < 4.47), with *'converged'* and *'optimal'*. Rescaling `C` and `b` by a common factor does not change the result, and a tighter `tolerance` is enforced on the free variables as well. The tolerances are per variable, not per row: if the rows of one variable differ in scale by more than about 10⁵, the residual of its small rows can stay below the tolerance of g_j, and Step 1 can stop short of the minimizer without a warning. Blocks of rows with no variable in common are solved apart when their scales differ ([Connected Blocks](#connected-blocks-and-row-scales)); within a block, rows whose scales differ by more than 10¹² are reported with a *RuntimeWarning*. For a consistent system, divide the rows of `C`, `S`, `M` and `b` by their norms.

zhat0 equals the Bott–Duffin form (`Z`·`A`ᵀ`A`·`Z`)⁺`Z`·`A`ᵀ`b` with the cutoff squared on its eigenvalues, but does not square the condition number of `A`·`Z`. The same numeric cutoff on the eigenvalues would discard more: for `A` = diag(1, 10⁻⁵), `b` = (1, 1) and τ = 10⁻⁸, the SVD gives (1, 10⁵), whereas 10⁻⁸ on the eigenvalues gives (1, 0).

#### Residual-Sign Refinement (r > 1)

If `r` > 1 and the problem has model rows, Step 1 is repeated with

```text
Q = diag(−sign(e_M)),   e_M = b_M − M x,
```

which moves the misfit of the model rows into the residual slacks y_res.

- **When it acts.** Only if e_M ≠ 0, i.e. when the model rows cannot be fitted exactly together with the constraint rows; in a consistent system, the estimate equals that of `r` = 1. The signs of the residual slacks do not affect x, because y_res is unrestricted.
- **What it changes.** For `Z` = I and nonzero residuals in all model rows, (x, y) minimizes ‖x‖² + ‖y‖² + ‖`b`_M − `M`x‖² subject to `C`x + `S`y = `b`_C (if these rows are consistent): the constraint rows are then met exactly, and x is a Ridge-type compromise rather than the least-squares fit of `M` ([Example 7](#7-residual-sign-refinement-r--1)).
- **What the statistics refer to.** `nrmse` and `residual` refer to the augmented system and may be close to 0; `nrmse_partial` and `r2_partial` still measure `b`_M − `M`x.
- **Stopping.** Entries of e_M with |e_i| ≤ `tolerance`·(|`b`_M| + |`M`|·|x|)_i, in the terms of their own row, count as exact zeros (5.0.1: `tolerance`·max(‖`b`‖₂, ‖`M`x‖₂), which zeroed the misfit of a small row next to large ones), so rounding noise does not trigger the iteration. It stops when the NRMSE changes by less than `tolerance` (or is *inf* twice in a row, i.e. sd(`b`) = 0), after `r` iterations or once the iterations exceed `iteration_limit` (at most `iteration_limit` + 1); `self.r` reports the iterations performed.
- **Reproducibility.** `Q` is appended anew by every solve to `A` without `Q`, so a fit with `r` = 1 after one with `r` = 3 equals a fresh fit with `r` = 1.

### Step 2: Convex Correction

If `final=True` (the default), Step 2 computes

```text
w*  = A_k zhat,   zhat ∈ argmin ‖b − A_k z‖₂  subject to  lb ≤ z ≤ ub  (Step 1)
ρ   = ‖b − w*‖₂
z*  = argmin (1 − α)‖z − z_a‖₁ + α‖z − z_a‖₂²
      subject to   A_k z = w*,   lb ≤ z ≤ ub
```

with the anchor z_a = `self.zhat0` (which equals `self.zhat` without bounds). w* is unique: it is the projection of `b` onto the convex set {`A`_k z : lb ≤ z ≤ ub}, equal to `A`_k`A`_k⁺`b` without bounds. Step 2 thus "corrects only the correctable deviance": in a consistent, unbounded system, `A`_k z = w* coincides with `A`z = `b`. Since `A`_k vanishes outside the range of `Z`, zhat0, zhat and z are projected onto that range (the coordinates with Z_jj = 0 of a diagonal `Z` are set to exactly 0; the fit is unchanged).

**ρ and `residual`.** ρ (`self.rho`) is the smallest residual norm of the *retained* system `A`_k under the bounds, i.e. within the numerical range of `A` (singular values above `rcond`). `self.residual` = ‖`b` − `A`z‖₂ uses the *original* `A`; it equals ρ (up to solver accuracy) unless singular values were discarded. Two consequences follow:

- a fit can be *'optimal'* with ρ > 0, in an inconsistent system ([Example 3](#3-step-2-α-ρ-residual-and-status)) or when `rcond` discarded a direction needed for an exact solution ([Example 8](#8-truncation-of-small-singular-values-rcond));
- ρ = 0 means feasibility within the numerical rank, not that `A`z = `b` holds exactly. With `C` = diag(1, 10⁻⁹), `b` = (1, 0) and 1 ≤ x₂ ≤ 2, the default cutoff discards 10⁻⁹, and the fit is *'optimal'* with x = (1, 1), ρ = 0 and `residual` = 10⁻⁹ (see also the near-projector under `Z` in [`solve()`](#solver-method-solve), where ρ = 0 came with a residual of 5·10⁻⁶).

Properties of the program:

- it is always feasible, since zhat satisfies its constraints;
- for α > 0 the objective is strictly convex and z* is unique; for α = 0 (Lasso), several minimizers may exist, and the solver returns one of them;
- the residual ‖`b` − `A`_k z*‖₂ = ρ is identical for all α, which only selects among the equally well-fitting solutions;
- for α = 1 and `Z` = I, z* is the minimum-norm solution among all (bounded) least-squares solutions, since zᵀ·zhat0 is constant on {z : `A`_k z = w*};
- for 0 < α < 1, the L1 term grows linearly with the magnitude of the values of z and the squared L2 term quadratically, so the effect of a given α depends on the units of x; α = 0 and α = 1 do not ([Limitations](#limitations));
- without active `bounds` or `slack_sign` and with a diagonal `Z`, zhat already satisfies `A`_k z = w* and is the anchor, so z* = zhat for every α, in consistent and inconsistent systems alike. Step 2 changes the estimate only when bounds or signed slacks are present.

**Default α.** If α is not given, α = 1 (Ridge) is used: z* is then unique and, for `Z` = I, the minimum-norm (bounded) least-squares solution, which needs no tuning. α must be a single value in [0, 1]. The selection of α by NRMSE was removed in 5.0.0, because all α attain the same residual; α can instead be chosen by cross-validation over the model rows with `cv_alpha()`.

#### Solvers and Verification

In brief: Step 2 returns the anchor without a solver if it is already feasible; otherwise, a convex solver is run and its solution is verified, polished (see *Polish*) and replaced by zhat (with a *RuntimeWarning*) if it fails.

Every tolerance of a row or a variable is componentwise and follows the units of `C` and `b`: a row is held to its own terms (|`A`_k|·|z| + |w*|)_i and a variable to its own size, each with an absolute floor equal to the rounding error of the quantity computed, so that a small row or variable is checked in its own scale next to large ones. The floor of row i is fl_i = 10·eps·(|`A`_k|·σ)_i, plus 30·eps·(|U_k|·Σ_k·|V_k|ᵀ·|z|)_i if singular values were discarded (the noise of a truncated `A`_k), where σ_j = max_i (|`A`_k|·|zhat| + |w*|)_i / |a_ij| (over the coefficients above sqrt(eps) of the largest of their column; 0 in no row: an entry of rounding noise of a truncated `A`_k, 10⁻¹⁵ next to 1, gave σ_j ≈ 10¹⁶) is the size of z_j in its largest row: zhat, a least-squares solution, is rounded at about eps·σ_j (a zero total whose cells also lie in a row of 1 came out as 2.5·10⁻³², and a check without this floor rejected an exact solution). A floor in the scale of the largest rows instead accepts small rows missed by up to that floor (30·eps·‖`b`‖₂ is 55 at ‖`b`‖₂ = 8.2·10¹⁵). Two checks of the whole point remain normwise; they can only reject a point and use s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞; 1 if all are 0), the scale of the unknowns: the error in the units of z (an unknown along a small singular value has no size of its own) and the objective. With `scale=True`, all are taken in u = D⁻¹z.

- **Feasible anchor.** If every component of z_a lies within `tolerance`·|z_a,j| of its bounds (plus the rounding of z_a = `A`_k⁺`b`, 30·eps·(|V_k|·Σ_k⁻¹·|U_k|ᵀ·|`b`|)_j), the error of the clipped anchor in the units of z, ‖`A`_k⁺(`A`_k z − w*)‖₂, is ≤ `tolerance`·s_u, and every row satisfies |`A`_k z − w*|_i ≤ (`tolerance` + 30·eps)·(|`A`_k|·|z| + |w*|)_i + fl_i, each in its own terms, the clipped anchor is returned without a solver (the check of each row matters next to large rows: for x + y = 0, y + z = 1, t = 10⁸ and x ≥ 0, the clipped anchor (0, 1/3, 2/3, 10⁸) misses the first row by 100 %, but by only 1/3 normwise, next to 10⁸, while zhat = (0, 0, 1, 10⁸) is exact; with a floor of 30·eps·‖`b`‖₂ for every row, 55 at ‖`b`‖₂ = 8.2·10¹⁵, the clipped anchor (4.6, 4, 2.3, 2.3) missed the rows x₁ + 2x₂ + x₃ + x₄ = 23 and 2(x₂ + x₃ + x₄) = 23 next to x₅ + 2x₆ + 2x₇ = 8.2·10¹⁵ by 5.8, *'none (anchor feasible)'*, instead of z* = (7.5, 4, 3.75, 3.75)); `status["final"]` is *'optimal'* and `status["solver"]` *'none (anchor feasible)'*. An anchor that the bounds leave unchanged has objective 0, so it is the minimizer for every α (the unique one for α > 0). If clipping moves the anchor, the objective can be positive, and the returned point is optimal only within these tolerances: with `C` = I₂, `b` = (−10⁻¹⁰, 1), x ≥ 0 and α = 0, the clipped anchor (0, 1) is returned at distance 10⁻¹⁰ from z_a. Step 2 is thus exact without bounds and whenever the bounds do not cut off the anchor.
- **The clipped anchor is checked as well.** With `C` = [10⁸, 1], `b` = 1 and x₁ = 0, z_a ≈ (10⁻⁸, 10⁻¹⁶) is within the tolerance of the bound, but clipping x₁ to 0 removes 10⁸·10⁻⁸ = 1 from the fit, so the anchor is not used. If the anchor is not feasible and the canonical system has no rows or no columns, the clipped anchor is the exact minimizer and is returned with *'none (no equality rows)'*.
- **Solver.** The program is solved by CLARABEL for α < 1 and by OSQP for α = 1, unless `solver=` is passed. OSQP runs with `eps_abs` = `eps_rel` = 10⁻¹⁰ and `max_iter` = 100000 (solution polishing is on by default in CVXPY), unless these options are passed. If OSQP (as the default solver) fails, returns *optimal_inaccurate* or fails verification, the problem is solved once more by CLARABEL. If CLARABEL (as the default solver, as this retry or as `solver="CLARABEL"`) fails, returns *optimal_inaccurate* or fails verification (including the check of every row, see below), it is run once more with `static_regularization_constant` = 10⁻¹² instead of its default 10⁻⁸ (and with the other options passed), unless this option is passed to CLARABEL: the smaller regularization perturbs the rows less, and on random tables it turned some *optimal_inaccurate* results into *optimal*. With `solver="SCS"`, a failed, inaccurate or unverified solution is retried once by SCS with its bounds scaled (see *Scaling of the program*). If the retries fail, a verified *optimal_inaccurate* solution of an earlier try is kept. `status["solver"]` reports the solver actually used and `status["retry"]` the reasons of the retries, separated by "; " (*None* without one).
- **Scaling of the program.** It is solved in the correction y = (u − u_hat)/s_d from the bounded Step 1 fit u_hat (zhat in u), which meets every row (`A`_k u_hat = w*), with s_d = min(‖u_hat − u_a‖∞, s_u) (u_a: the anchor in u): the equality rows become `A`_k y = 0, and each is divided by its own terms at u_hat, (|`A`_k|·|u_hat| + |w*|)_i (at least `tolerance`·(|`A`_k|·σ)_i, σ as above), but by at most s_d times its largest coefficient (above the rounding noise, n·eps·max|`A`_k|), which keeps a row whose terms far exceed the correction at coefficients of order 1 (with coefficients of 10⁻⁶, OSQP reported a feasible program as *'infeasible'*). Likewise, each bound is multiplied by s_d/v_j, where v_j = |u_hat_j| is the size of its variable (at least `tolerance`·s_u, at most s_d): an interior-point solver stops near an active bound, not on it, and in the units of s_d, CLARABEL ended up to 6·10⁻¹³·s_d below the bound 0 of a zero cell whose partner in a zero row lay as far above it, so that the point clipped to the bounds missed that row (a 2×2 table with the totals (0, 5.5) by row and by column and x ≥ 0). This is not done for OSQP, whose polished solutions lie on their bounds and whose stopping criteria, which apply to the unscaled constraints, the scaled bounds made unreachable (100000 iterations), nor for the first try of SCS, the other first-order solver, which with scaled bounds can stop far from the minimum (on a problem with five variables, at an objective 62 % too large, as *optimal*); its retry uses them, which it needs on tables with mixed scales (on 300 tables with cells of 10⁶ to 10¹¹ next to cells of 0 to 10, the first try fell back to zhat on 67 at α = 0 and on 69 at α = 0.5, the retry on 1 and 0). The absolute tolerances of the solver thus apply to every row and bound in its own scale and to a correction of order 1; for 0 < α < 1, the objective is ((1 − α)‖d‖₁ + α·s_d·‖d‖₂²)/(1 − α + α·s_d), d = (u − u_a)/s_d, which has the same minimizer and is of order 1 for any s_d (without the divisor, CLARABEL stopped at points that missed the rows of a table in units of 10⁹ by 10³ times their tolerance). In 5.0.1, the program was solved in v = u/s_u with every row divided by one scale f ≈ ‖`b`‖₂, and a small row next to large ones was met only to about 10⁻⁹·f: for the rows x + y = 0, y + z = 1, t = 10⁸ with x ≥ 0 (see *Feasible anchor*) and `tolerance` = 10⁻¹², CLARABEL returned (0, 0.23, 0.77, 10⁸) at α = 0 as *'optimal'*. Bounds that no minimizer can reach are left out: every minimizer satisfies f(z) ≤ f(zhat) for the objective value f(·) (not the row scale f), hence |z_j − z_a,j| ≤ r = min(f(zhat)/(1 − α), sqrt(f(zhat)/α)), and a bound outside z_a,j ± (2r + tol_v) is not passed to the solver, since a loose bound far from the solution degrades its accuracy. The verification checks all bounds.
- **Variables held by their rows.** If a row's target w*_i lies within the rounding of its own terms, 30·eps·(|`A`_k|·|u_hat| + |w*|)_i, plus its part on the coefficients counted as rounding noise (plus its floor fl_i; a floor of 30·eps·‖`b`‖₂ for every row counted the row of 23 above as held at 0), of the smallest (or largest) value that the row can take over the bounds, counting only its coefficients above sqrt(eps) times its largest one (smaller ones are rounding noise, e.g. of `A`_k with `M` rows), every variable with such a coefficient must lie at the bound that attains it, e.g. every cell of a zero total with x ≥ 0. The solver leaves these variables at its own resolution, about 10⁻¹²·s_d from the bound, and the point clipped to the bounds can miss the row; a value within sqrt(`tolerance`)·max(|u_hat_j|, v_j) of that bound (its own size; v_j: the unit of its bounds in the program, s_d where they are not scaled, see *Scaling of the program*) is set to it. On 200 random trade tables of 3 to 7 countries with the diagonal fixed by the bounds (0, 0) and some zero rows, 15 to 30 per α (0.3, 0.5, 0.9 and 0.999999) fell back to zhat without this step, and none with it.
- **Verification.** Each solver output is checked, every condition in its own terms:
  - each variable crosses its bounds by at most t_j = sqrt(`tolerance`)·max(|u_hat_j|, v_j), its own size (v_j as in *Variables held by their rows*; 5.0.1: tol_v for every variable, in the scale of the largest unknowns), and the point is then clipped to the bounds;
  - every row satisfies |`A`_k z − w*|_i ≤ sqrt(`tolerance`)·(|`A`_k|·|z| + |w*|)_i + fl_i (after the polishes below);
  - the error in the units of z, ‖`A`_k⁺(`A`_k z − w*)‖₂, is ≤ tol_v = sqrt(`tolerance`)·s_u (≈ 1.2·10⁻⁴·s_u by default; along a small singular value σ, a large error δ in z changes `A`_k z by only σ·δ);
  - its objective does not exceed that of zhat, which is feasible for the program, by more than sqrt(`tolerance`)·max(f(zhat), `tolerance`·(s_u + s_u²)); a larger objective shows that the solver stopped at a feasible but not minimal point.

  ‖`A`_k z − w*‖₂ is not compared with a tolerance in the scale of the largest rows (5.0.1: sqrt(`tolerance`)·‖`b`‖₂): it does not see a small row missed by 100 %. If the solver (and the retries) fails, returns a status other than *optimal* or *optimal_inaccurate*, or fails verification, z = zhat is returned with a *RuntimeWarning* stating the reason. The row and z-units checks are applied once more to the returned z on every path (solver, polish and feasible anchor; z lies within its bounds), so `status["final"]` is never *'optimal'* with a row unmet in these terms or ‖`A`_k⁺(`A`_k z − w*)‖₂ > tol_v (*'fallback: final verification failed: …'* otherwise); a solver solution that misses a row (after the polishes below, which usually meet the rows) is not accepted and leads to the retry (see *Solver*), and after the retries zhat, which meets every row, is returned (*'fallback: verification failed: a row of A_k·z = w\* is unmet by … times its tolerance'*). A floor in the scale of the largest rows would accept a small row missed by up to that floor (`tolerance`·‖`b`‖₂ ≈ 1.5 in the example of *Feasible anchor*, where the row x + y = 0 was missed by 1/3; 30·eps·‖`b`‖₂ = 55 at 8.2·10¹⁵, where the rows of 23 were missed by 5.8). The floor fl_i allows only for the rounding of the row's own unknowns and of a truncated `A`_k, to which a row whose terms are zero (e.g. a zero total of a table) is met by the scaled program (see *Scaling of the program*), with the variables that such a row holds at a bound set to it (see *Variables held by their rows*). In the example of *Feasible anchor*, every α returns zhat = (0, 0, 1, 10⁸), *'optimal'*, also with `tolerance` = 10⁻¹².
- **Units of the tolerances.** tol_v (the solution space, units of z) is reported as `status["tol_v"]`; the rows are checked in their own terms (units of `b`), so that `eq_error` = ‖`A`_k z − w*‖₂ can exceed tol_v: with `C` = [10⁸, 2·10⁸], `b` = 5·10⁸, 0 ≤ x₁ ≤ 0.5, x₂ ≥ 0 and α = 0.5, an error of 0.03 in that row is 3·10⁻¹¹ of its terms (10⁹), although tol_v ≈ 3.1·10⁻⁴.
- **Inaccurate solutions.** CVXPY's *UserWarning* "Solution may be inaccurate" is suppressed: an *optimal_inaccurate* solution is verified like any other, and other inaccurate statuses lead to the retry or the fallback. The verification establishes approximate feasibility, not optimality of the Step 2 objective; optimality is established by the polish (*Polish (α = 1)*, and *Exact polish* for every α with a diagonal `Z`).

**Polish (α = 1).** A verified solver solution is polished on its active set (in u = D⁻¹z with `scale=True`):

1. the variables within t_j (their own size, see *Verification*) of a finite bound (the signed slacks at 0 included) are fixed at the bound;
2. the remaining projection, min ‖z_F − z_a,F‖₂ subject to `A`_k[:, F] z_F = w* − `A`_k[:, ¬F] z_¬F, is solved exactly in the basis U_k: z_F = z_a,F + P⁺(r − P z_a,F) with P = U_kᵀ`A`_k[:, F], r = U_kᵀ(w* − `A`_k[:, ¬F] z_¬F) and the pseudoinverse cutoff of the reduced problems of Step 1;
3. the polished point is accepted only if each variable's bound violation is ≤ `tolerance`·max(|u_hat_j|, v_j) (its own size), every row satisfies |`A`_k z − w*|_i ≤ `tolerance`·(|`A`_k|·|z| + |w*|)_i + fl_i (‖`A`_k z − w*‖₂ is not checked), the KKT sign conditions hold for the fixed variables within the same tolerance (the bound multipliers must be ≥ 0 at a lower and ≤ 0 at an upper bound; if the equality multipliers are not unique, a small linear program searches for multipliers with the correct signs), and its objective does not exceed that of the solver solution by more than the tolerance of the comparison with zhat. A point that fails the check of the rows has the variables that it fixed in its unmet rows released (not those with equal bounds, nor those whose coefficients in these rows are rounding noise, ≤ n·eps·max|`A`_k|, n the larger dimension of `A`_k) and is projected once more; then the variables that cross a bound by more than their tolerance are fixed again and those whose bound multipliers have the wrong sign are released, until a point is accepted or an active set repeats (at most 21 active sets per detection; see below). A point reached by a release is accepted only if it meets every row and the sign conditions at the rounding level (each row within 10·n·eps of its terms plus the floor above; each multiplier within 100·n·eps of its own terms plus the largest ones, ignoring coefficients at the rounding noise), since a release can also free a variable that the solution keeps at its bound. The check of each row matters when a small variable lies within tol_v of its bound next to large ones: fixing it leaves a small row unmet by 100 %, which a normwise check, in the scale of the largest rows, does not detect (in 5.0.1, a 2×2 table with row totals (10⁸ + 1, 10⁷), column totals (1, 1.1·10⁸) and x ≥ 0 was returned with the column total 1 fitted as 0); releasing the variable recovers it. The check of the objective matters along a near-null direction of `A`_k[:, F], e.g. two almost equal columns, which can otherwise move z_F far while all other checks pass.

Otherwise, the active set is detected once more within the geometric mean of the two tolerances of each variable, and then within `tolerance`·max(|u_hat_j|, v_j) (the middle threshold separates, e.g., a zero cell that SCS left just above its bound 0 from a cell of 51 near it); if these fail as well, the verified solver solution is kept, or, if the first polished point of any detection fails only the check of the rows, the one with the smallest largest ratio of a row's error to its tolerance if that ratio is smaller than for the solver solution. An accepted point satisfies the optimality conditions of the Step 2 program up to rounding errors; the solver solution and a polished point that misses rows are checked row by row only within sqrt(`tolerance`) of each row's terms (plus fl_i), so their small cells and rows can be off by up to that amount. `status["polish"]` reports the outcome (*True* for an accepted point, else *False*; *None* if Step 2 is skipped). *True* means that the point passed these checks, each row in its own terms plus its floor; it does not guarantee that every small total is met: in a connected block whose rows differ in scale by more than 10¹² ([Connected Blocks](#connected-blocks-and-row-scales)), a small row is met only to the rounding of the large ones. This polish is not applied for α < 1 (see the next paragraph) or to a feasible anchor, which is already exact.

**Exact polish.** With a diagonal `Z`, a verified solver solution (for α = 1, after *Polish (α = 1)*) is replaced by the exact minimizer of the Step 2 program, found by a primal active-set method started from it (in u = D⁻¹z with `scale=True`): every variable is free or fixed at a bound or at its anchor value (where |u_j − u_a,j| has its kink), the equality problem on the free variables is solved through the pseudoinverse of their columns of `A`_k (its rows and its part along their null space separately, so that a tiny α does not cancel against the anchor; for α = 0, a linear program, by simplex-like steps), a variable that reaches a bound or its anchor value is fixed there, and the fixed variable whose optimality condition is violated most is released, until all of them hold. Every tolerance is that of its own terms: a row is met within 10·eps·(n_i + 1)·(|`A`_k|·|u| + |w*|)_i (n_i: its coefficients above the rounding noise), plus its floor fl_i (the rounding of its unknowns and of a truncated `A`_k); a variable lies on a bound or its anchor value within the rounding of its own value (and anchor) plus the largest move that keeps each of its rows within its tolerance; an optimality condition holds within the rounding of its own terms. The polished point is accepted only if it meets every row in these terms and ‖`A`_k⁺(`A`_k z − w*)‖₂ ≤ tol_v, and its objective does not exceed that of the solver solution by more than the tolerance of the comparison with zhat; otherwise, or if the method does not converge (a repeated active set, also under Bland's rule), the verified solver solution is kept with `status["polish"]` *False*, without a warning. An interior-point solver meets the optimality conditions only relative to its largest terms: x + y = 3 with 0 ≤ x ≤ 2, y ≥ 0, next to an independent block with the total 2·10⁸, was returned at α = 0.35 as (x, y) = (0.83, 2.17) instead of (1.5, 1.5), *'optimal'*; it is now exact for every α, also with SCS. At α = 1, *Polish (α = 1)* detects the active set within tolerances of the largest values: with `C` = [[1, 1, 0, 1], [0, 1, 1, 0]], `b` = (S + 27, 54 − S), −20 ≤ x₂ ≤ 70, x₄ ≤ 0 and S = 10¹⁰, it fixed x₂ at its bound −20 instead of 27, *'optimal'*; the exact polish then returns 27 (to the rounding of S). The exact polish is not applied with a non-diagonal `Z` or to a feasible anchor.

### Connected Blocks and Row Scales

The rows of `A`·`Z` and its unknowns form connected blocks: two rows belong to one block if a chain of exact nonzero coefficients joins them (e.g. the totals of one table; two tables with no cell in common are two blocks). The blocks share no unknown, so the least-squares problem of Step 1 and the program of Step 2 separate into one problem per block, but a joint computation mixes them at the rounding level of the largest ones: with `C` = I₂, `b` = (1, 10¹⁵) and 0 ≤ x₁ ≤ 2, x₁ was returned as 0 instead of 1, *'optimal'*.

- **Split.** With r = 1 (or without `M` rows) and a diagonal `Z`, the blocks are found from the exact nonzeros of `A`·`Z` (no threshold). If their scales differ by more than 10⁶ — the scale of a block is its largest row term |b_i| + (|`A`|·|c|)_i, with c the point of the bounds nearest 0, and a block of scale 0 differs from any other — each block is solved as a model of its own: Step 1 and Step 2, with all their tolerances at its own scales, but with the singular-value cutoff of the whole model (rcond·σ_max of `A`·`Z`), so that the split changes the computation, not the estimator (with the cutoff of each block, `A` = diag(1, 10⁻⁹) and `b` = (10⁶, 1) gave x₂ = 10⁹ split and 0 whole, and one ulp of b₁ switched between them). Otherwise (similar scales, one block, a non-diagonal `Z`, or r > 1 with `M` rows), the model is solved whole.
- **Assembly.** zhat0, zhat, z, `fixed` and `fixed_at` are assembled from the blocks; an unknown in no row takes its anchor 0 clipped to its bounds (the exact minimizer), and a zero row adds b_i² to ρ² (see *Exact zero rows* in [Step 1](#step-1-pseudoinverse-estimate)). `rank` adds up, `sv_discarded` joins the discarded values of the blocks, padded with zeros to min(m, n) − `rank` values, and ρ = sqrt(Σ ρ_k² + Σ b_i²). The statuses are combined: `step1` is the first one other than *'converged'*, `final` the first fallback (else *'optimal_inaccurate'* if a block has it, else *'optimal'*), `solver` the solvers that ran, joined by ", " (else the first *'none (…)'*), `retry` the retries joined by "; ", `polish` *True* if every block that ran a solver was polished, and `tol_v` and `kkt_error` the largest; `residual`, `bound_error` and `eq_error` (sqrt(Σ eq_error²)) are those of the whole model.
- **Supported range.** Within a connected block, every tolerance is componentwise, but the SVD, the least-squares solves and the solvers mix its rows at about eps times the largest of them. A row is therefore met to its own terms only while the row scales (|`A`|·|zhat| + |`b`|)_i of its block differ by at most 10¹² (eps·10¹² ≈ 2·10⁻⁴ of the small rows' terms); a row whose terms are rounding noise (e.g. a zero total of cells at 0) does not count. Beyond that, a *RuntimeWarning* says that the small rows may be inaccurate, and *'optimal'* or `status["polish"]` *True* do not guarantee that they are met. The limit has a margin: in external tests, the first failures appeared at about 5·10¹⁴.

### Choosing α by Cross-Validation

`cv_alpha()` splits the model rows (`M`) at random into K folds; the constraint rows `C` are never held out. For every candidate α, it refits the model without each fold (with the fitted settings), predicts the held-out `b`_M by `M`x and reports the mean and standard deviation of the prediction RMSE over the folds. Ties are resolved in favor of the largest valid α (α = 1 if it is a candidate).

- **When the comparison is uninformative.** α can change the estimate only with active bounds or signed slacks. No refit is made, and `informative` is *False* (with `best` = 1 and a *RuntimeWarning*), if there are no model rows, fewer model rows than folds, `final=False` or no active bounds or signed slacks with a diagonal `Z`. After the refits, the result is also uninformative if all α give the same mean RMSE (relative difference ≤ `tolerance`).
- **Failed fold fits.** A fold fit is valid only if Step 1 converged (*'converged'* or *'bvls fallback'*) and Step 2 returned a verified solution, not a fallback to zhat. A failed fit is retried once with CLARABEL. An α with a failed fold is excluded from the selection (mean and standard deviation *nan*) and reported in `valid` and `failures` (α, fold, reason) with a *RuntimeWarning*; candidates are never averaged over different fold subsets, so all compared means rest on the same folds. If fewer than two α remain valid, the result is not informative (`best` = 1, or *nan* if no α or α = 1 itself is invalid).
- **What the scores mean.** They are prediction diagnostics under the chosen fold design. Random folds assume that holding out rows suits the application: time-dependent data need a blocked or forward design, which `cv_alpha()` does not provide, and constraint rows derived from the outcomes (e.g. totals computed from the observed `b`_M) leak the held-out outcomes into the fit and should be avoided or rebuilt per fold. The candidates between 0 and 1 also depend on the units of x, so the same data in other units can select another α ([Limitations](#limitations)).

### Diagnostics

All diagnostics below are heuristic: none of them has a demonstrated statistical coverage or significance level.

- **Condition numbers.** `kappaC` = κ(C_canon), where C_canon = [`C` `S` 0] are the constraint rows of `A`; `kappaB` = κ(`A`·C_canon⁺); `kappaA` = κ(`A`). κ = σ_max / σ_min over the singular values σ > `cond_tolerance`·σ_max (default 1e-14), which keeps the results reproducible across platforms. They are computed from `A` itself and do not depend on `rcond`.
- **Goodness of fit.** NRMSE = ‖`b` − `A`z‖₂ / (√N·sd(`b`)), with N the number of rows of `A` and the population standard deviation; `nrmse_partial` and `r2_partial` = 1 − ‖`b`_M − `M`x‖² / ‖`b`_M − mean(`b`_M)‖² use the model rows only. A zero standard deviation yields *inf* (NRMSE) or *nan* (R²).
- **RMSA and correlogram.** The total root mean square alignment of the constraint rows c_i of C_canon is RMSA = sqrt(2 / (k(k−1)) · Σ_{i<j} cos²(c_i, c_j)), and the row-wise one RMSA_i = sqrt(1 / (k−1) · Σ_{j≠i} cos²(c_i, c_j)). `corr()` deletes each constraint row in turn, refits the model with the fitted settings and reports the changes of κ, NRMSE and the norms of zhat, z and x (k refits, which can be slow). Refits whose Step 1 did not converge or whose Step 2 fell back to zhat are counted in `self.rmsa_failures` and reported by one summary *RuntimeWarning* after the loop; the same applies to the refits of `ttest(simulate=True)` (`"failures"` in its result).
- **t-test.** `ttest()` builds a sample of `sample_size` NRMSE values under H₀ and runs a one-sample t-test of H₀: *mean of the sampled NRMSE = observed NRMSE*, t = (NRMSE − mean) / (sd/√B), df = B − 1, with B = `sample_size`.
  - The bootstrap (default) resamples the fitted residuals with replacement. Their expected sum of squares equals the observed one, so the null mean is close to the observed NRMSE by construction: the test checks the resampling variability, not the goodness of fit.
  - The simulation (`simulate=True`) replaces `b` (or only `b`_M, with `partial=True`) by draws from a standard normal, a uniform (on [−1, 1)) or a Laplace (scale 1) distribution and re-estimates the model; it tests whether the observed NRMSE equals the mean NRMSE of a pure-noise right-hand side.
  - The test compares the observed value with the mean of the sampled values, not with their spread. Its denominator sd/√B is the Monte Carlo standard error, which shrinks as `sample_size` grows, so any nonzero difference becomes significant with enough draws, whereas a zero difference does not tend to significance; finite-sample p-values need not decrease monotonically with `sample_size`. The p-values are therefore descriptive.
- **Sensitivity bands.** z ∓ |z|·κ(`A`)·‖`b` − `A`z‖₂ / ‖`b`‖₂ (and the corresponding parts for x and y) are a condition-weighted measure of sensitivity. They have zero width for exact fits or zero components, are unbounded (−*inf*, +*inf*) for `b` = 0 and imply no statistical coverage.

## Examples

Each example below (and the [Quick Start](#quick-start)) is self-contained; the output shown was produced by running it with pyclsp 5.0.1 (numpy 64-bit floats; the last digits of solver-dependent values may differ across platforms and solver versions).

### 1. CMLS (RP) with Prior Information

Prior information on a regression function (its value at a point, the signs of its curvature and its stationary points) enters as constraint rows; the curvature signs are inequalities through signed slacks.

```python
import numpy as np
from clsp import CLSP

# CMLS (RP): y = D @ x + e with prior information on
# f(t) = x_1 + x_2·t + x_3·t² + x_4·t³
seed = 123456789
rng = np.random.default_rng(seed)

# sample (dataset): a cubic trend on an ordered grid
k = 100  # number of observations
c = 3  # known value f(1), the sum of coefficients
t = np.linspace(-1, 1, k)  # ordered grid, t_1 < ... < t_k
D = np.column_stack([np.ones(k), t, t**2, t**3])  # D = [1, t, t², t³]
b_true = np.array([2.0, -3.0, 0.0, 4.0])  # f(t) = 2 − 3t + 4t³
t_s = np.array([-0.5, 0.5])  # known stationary points, f'(t_s) = 0
e = rng.normal(scale=0.5, size=k)  # e ~ N(0, 0.5²)
y = D @ b_true + e

# model: constraint rows f(1) = c, the signs of f''(t_i) and f'(t_s) = 0;
# model rows y
b = np.concatenate([[c], np.zeros(k), np.zeros(t_s.size), y])
C = np.vstack([
    np.ones((1, 4)),  # f(1)
    np.column_stack([np.zeros((k, 2)), np.full(k, 2.0), 6 * t]),  # f''(t_i)
    np.column_stack([np.zeros(t_s.size), np.ones(t_s.size), 2 * t_s,
                     3 * t_s**2]),  # f'(t_s)
])
S = np.vstack([
    np.zeros((1, k)),
    # S_ii = +1: f''(t_i) ≤ 0 (t_i < 0), S_ii = −1: f''(t_i) ≥ 0 (t_i > 0)
    np.diag(-np.sign(t)),
    np.zeros((t_s.size, k)),
])
model = CLSP().solve(problem="cmls", b=b, C=C, S=S, M=D, r=1, alpha=1.0,
                     # s ≥ 0: the curvature rows are inequalities
                     slack_sign=True)

# results
x = model.x.ravel()
print("true beta (x_M):")
print(np.round(b_true, 4))
print("beta hat (x_M hat):")
print(np.round(x, 4))
print("f(1) = sum of beta hat (c = 3 in the first row of C):")
print(np.round(x.sum(), 4))
print("f'(t_s) at the stationary points t_s = ±0.5:")
print(np.round(C[-2:] @ x, 4))
print("share of points with the known sign of f''(t_i):")
print(np.round(np.mean(np.sign(C[1:k + 1] @ x) == np.sign(t)), 4))
print("slacks fixed at 0:", model.fixed.sum())
```

Output:

```text
true beta (x_M):
[ 2. -3.  0.  4.]
beta hat (x_M hat):
[ 1.9762 -3.1008  0.2013  3.9964]
f(1) = sum of beta hat (c = 3 in the first row of C):
3.0731
f'(t_s) at the stationary points t_s = ±0.5:
[-0.3048  0.0977]
share of points with the known sign of f''(t_i):
0.99
slacks fixed at 0: 1
```

The model rows are the 100 observations; the constraint rows carry the prior information:

- the first row (a row of ones with right-hand side c = 3) gives f(1) = 3;
- the next 100 rows give the signs of the curvature f''(t_i) (negative for t_i < 0, positive for t_i > 0);
- the last two rows give the stationary points f'(±0.5) = 0.

Like all rows of `A`, the constraint rows are fitted in least squares together with the observations rather than imposed: here, f(1) = 3.0731 and f'(t_s) = (−0.3048, 0.0977).

- **With `slack_sign=True`**, a curvature row whose sign holds is free, since its slack takes up the gap. A violated row becomes a least-squares row with its slack fixed at 0, which pulls the estimate toward the known sign without enforcing it (here, one slack is fixed at 0, and 99% of the points have the known sign).
- **Without `slack_sign`**, the slacks are free, and the curvature rows have no effect ([Example 2](#2-inequality-constraints-via-s-and-slack_sign)).
- **To impose a restriction exactly**, use `bounds` (sign and box restrictions on x).

### 2. Inequality Constraints via `S` and `slack_sign`

An inequality row is free with a free slack, soft on its violated side with a signed slack, and nearly binding only with a large row weight.

```python
import numpy as np
from clsp import CLSP

# CMLS (RP) with an inequality restriction beta_1 + beta_2 ≤ 1 encoded in S
seed = 1
rng = np.random.default_rng(seed)

# sample (dataset)
k = 50  # number of observations
# constant, regressor ~ N(0,1)
D = np.column_stack([np.ones(k), rng.normal(size=k)])
b_true = np.array([0.8, 0.6])  # beta_1 + beta_2 = 1.4
y = D @ b_true + 0.1 * rng.normal(size=k)

# model: beta_1 + beta_2 + s = 1, where S_11 = +1 encodes ≤ if s ≥ 0
C = np.array([[1.0, 1.0]])
S = np.array([[1.0]])
b = np.concatenate([[1.0], y])
for label, weight, slack_sign in [("free slack     ", 1.0, False),
                                  ("s ≥ 0          ", 1.0, True),
                                  ("s ≥ 0, row x1e3", 1.0e3, True)]:
    model = CLSP().solve(problem="cmls", C=weight * C, S=weight * S, M=D,
                         b=np.concatenate([[weight * b[0]], y]),
                         slack_sign=slack_sign, alpha=1.0)
    print(f"{label}: beta hat = {np.round(model.x.ravel(), 4)}, "
          f"sum = {model.x.sum():.4f}, s = {model.y[0, 0]:.4f}, "
          f"kappaA = {model.kappaA:.1f}")
```

Output:

```text
free slack     : beta hat = [0.7887 0.5955], sum = 1.3843, s = -0.3843, kappaA = 7.3
s ≥ 0          : beta hat = [0.781  0.5857], sum = 1.3668, s = 0.0000, kappaA = 7.3
s ≥ 0, row x1e3: beta hat = [0.6197 0.3803], sum = 1.0000, s = 0.0000, kappaA = 464.7
```

- **Free slack** (`slack_sign=False`). The inequality row is absorbed by s and has no effect: the estimate equals ordinary least squares, and s < 0 means that the row is satisfied as "≥".
- **Signed slack** (`slack_sign=True`). s is fixed at 0 in Step 1, and the row becomes an equality *least-squares* row on its violated side: it pulls the sum toward 1 but is traded off against the 50 model rows (sum = 1.3668).
- **Large row weight.** Scaling the row (`C`, `S` and `b`_C) by a large weight makes it nearly binding (sum ≈ 1), at the cost of a larger κ(`A`). This is a penalty approach, not a hard constraint.

### 3. Step 2: α, ρ, Residual and Status

With inconsistent totals and x ≥ 0, every α attains the same smallest residual ρ > 0 and only selects among the equally well-fitting solutions.

```python
import numpy as np
from clsp import CLSP

# AP (TM) with inconsistent totals (row sums: 21, column sums: 22) and x ≥ 0
b = np.array([1, 10, 10, 1, 10, 11])  # row sums, then column sums
for alpha in (0.0, 0.5, 1.0):  # Lasso, Elastic Net, Ridge
    model = CLSP().solve(problem="ap", b=b, m=3, p=3, bounds=(0, None),
                         alpha=alpha)
    st = model.status
    print(f"alpha = {alpha}: step1 = {st['step1']}, final = {st['final']}, "
          f"solver = {st['solver']}, bound_error ≤ tol_v: "
          f"{st['bound_error'] <= st['tol_v']}")
    print(f"  rho = {model.rho:.4f}, residual = {model.residual:.4f}")
    print(np.round(model.x, 4))
print("anchor zhat0 (unbounded Step 1 estimate):")
print(np.round(model.zhat0[:9].reshape(3, 3), 4))
```

Output:

```text
alpha = 0.0: step1 = converged, final = optimal, solver = CLARABEL, bound_error ≤ tol_v: True
  rho = 0.4082, residual = 0.4082
[[0.     0.4544 0.7123]
 [0.4167 4.6895 5.0605]
 [0.4167 4.6895 5.0605]]
alpha = 0.5: step1 = converged, final = optimal, solver = CLARABEL, bound_error ≤ tol_v: True
  rho = 0.4082, residual = 0.4082
[[0.     0.4167 0.75  ]
 [0.4167 4.7083 5.0417]
 [0.4167 4.7083 5.0417]]
alpha = 1.0: step1 = converged, final = optimal, solver = OSQP, bound_error ≤ tol_v: True
  rho = 0.4082, residual = 0.4082
[[0.     0.4167 0.75  ]
 [0.4167 4.7083 5.0417]
 [0.4167 4.7083 5.0417]]
anchor zhat0 (unbounded Step 1 estimate):
[[-1.7222  1.2778  1.6111]
 [ 1.2778  4.2778  4.6111]
 [ 1.2778  4.2778  4.6111]]
```

The row sums (21) and column sums (22) cannot both be met, so the smallest achievable residual under x ≥ 0 is ρ = 0.4082, and the fit is *'optimal'* with ρ > 0.

All three values of α attain it (`residual` = `rho`). α only selects among the equally well-fitting non-negative solutions by their L1 and/or L2 distance to the unbounded anchor `zhat0`. The Lasso minimizer is not unique here: many tables attain the smallest L1 distance (6.8889, attained also by the Elastic Net and Ridge solution), and CLARABEL, the default solver for α = 0, returns one of them. The printed Lasso table is therefore one possible solution and can differ between versions, solvers and platforms; ρ and the L1 distance do not.

`status` reports the outcome of both steps, the solver used and the achieved errors. The bound violation of each variable is compared with its own size and each row of `eq_error` with its own terms (units of `b`), whereas `tol_v` (units of z) bounds the error in the solution space (see [Solvers and Verification](#solvers-and-verification) and [the `status` dictionary](#the-status-dictionary)).

### 4. Diagnostics: `summary()`, `corr()`, `ttest()`

The summary, the row-deletion correlogram, the sensitivity bands and the t-tests of a regression with three soft linear restrictions.

```python
import numpy as np
from clsp import CLSP

# CMLS (RP) with three linear restrictions on beta, followed by diagnostics
seed = 42
rng = np.random.default_rng(seed)

# sample (dataset)
k = 40  # number of observations
# constant, regressors ~ N(0,1)
D = np.column_stack([np.ones(k), rng.normal(size=(k, 2))])
b_true = np.array([1.0, 0.7, 0.3])
y = D @ b_true + 0.5 * rng.normal(size=k)

# model
C = np.array([[0.0, 1.0, 1.0],  # beta_2 + beta_3 = 1
              [1.0, 1.0, 0.0],  # beta_1 + beta_2 = 1.7
              [1.0, 1.0, 1.0]])  # beta_1 + beta_2 + beta_3 = 2
b = np.concatenate([[1.0, 1.7, 2.0], y])
model = CLSP().solve(problem="cmls", C=C, M=D, b=b, alpha=1.0)

# results
print("beta hat:", np.round(model.x.ravel(), 4))
print("C @ beta hat:", np.round(C @ model.x.ravel(), 4))
print("x_lower:", np.round(model.x_lower.ravel(), 4))
print("x_upper:", np.round(model.x_upper.ravel(), 4))

print("Correlogram:")
for kw, val in model.corr().items():  # one refit per C row
    print(f"  {kw:<13}", np.round(val, 4))

model.summary(display=True)  # includes RMSA after corr()

for label, kwargs in [("bootstrap, NRMSE        ", dict()),
                      ("bootstrap, NRMSE_partial", dict(partial=True)),
                      ("simulation, NRMSE_partial",
                       dict(partial=True, simulate=True))]:
    res = model.ttest(sample_size=50, seed=seed, **kwargs)
    print(f"{label}: nrmse = {res['nrmse']:.4f}, mean_null = "
          f"{res['mean_null']:.4f}, p_two_sided = {res['p_two_sided']:.4g}")

print("rows with RMSA_i ≥ 0.7:", model.corr(threshold=0.7)["constraint"])
res = model.ttest(sample_size=50, seed=seed, partial=True, simulate=True,
                  distribution="laplace")
print("simulation (Laplace), NRMSE_partial: mean_null = "
      f"{res['mean_null']:.4f}, p_two_sided = {res['p_two_sided']:.4g}")
```

Output:

```text
beta hat: [0.8897 0.6921 0.305 ]
C @ beta hat: [0.997  1.5818 1.8868]
x_lower: [0.4614 0.3589 0.1582]
x_upper: [1.318  1.0252 0.4518]
Correlogram:
  constraint    [1 2 3]
  rmsa_i        [0.677  0.677  0.8165]
  rmsa_dkappaC  [-2.6029 -2.6029 -4.0964]
  rmsa_dkappaB  [-2.4188 -1.3432 -3.0651]
  rmsa_dkappaA  [ 0.0015 -0.0168 -0.0282]
  rmsa_dnrmse   [0.     0.0052 0.011 ]
  rmsa_dzhat    [-0.0001 -0.0041 -0.0047]
  rmsa_dz       [-0.0001 -0.0041 -0.0047]
  rmsa_dx       [-0.0001 -0.0041 -0.0047]
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               True
  Regularization (α):           1.0000
  Bounds (x):                     none
  Slack sign (S ≥ 0):            False
  Column scaling:                False
  Fixed variables:                   0

Numerical Stability:
  kappaC:                       5.8284
  kappaB:                       4.6823
  kappaA:                       1.5661
  rank:                              3
  rmsa:                         0.7265
  i:              min=    0.6770  max=    0.8165  mean=    0.7235  sd=    0.0805
  dkappaC:        min=   -4.0964  max=   -2.6029  mean=   -3.1007  sd=    0.8622
  dkappaB:        min=   -3.0651  max=   -1.3432  mean=   -2.2757  sd=    0.8698
  dkappaA:        min=   -0.0282  max=    0.0015  mean=   -0.0145  sd=    0.0150
  dnrmse:         min=    0.0000  max=    0.0110  mean=    0.0054  sd=    0.0055
  dzhat:          min=   -0.0047  max=   -0.0001  mean=   -0.0030  sd=    0.0025
  dz:             min=   -0.0047  max=   -0.0001  mean=   -0.0030  sd=    0.0025
  dx:             min=   -0.0047  max=   -0.0001  mean=   -0.0030  sd=    0.0025

Goodness of Fit:
  r2_partial:                   0.7354
  nrmse:                        0.4972
  nrmse_partial:                0.5144
  z_lower:        min=    0.1582  max=    0.4614  mean=    0.3262  sd=    0.1542
  z_upper:        min=    0.4518  max=    1.3180  mean=    0.9317  sd=    0.4406
  x_lower:        min=    0.1582  max=    0.4614  mean=    0.3262  sd=    0.1542
  x_upper:        min=    0.4518  max=    1.3180  mean=    0.9317  sd=    0.4406
  y_lower:        min=       nan  max=       nan  mean=       nan  sd=       nan
  y_upper:        min=       nan  max=       nan  mean=       nan  sd=       nan
bootstrap, NRMSE        : nrmse = 0.4972, mean_null = 0.5015, p_two_sided = 0.5736
bootstrap, NRMSE_partial: nrmse = 0.5144, mean_null = 0.5144, p_two_sided = 0.9953
simulation, NRMSE_partial: nrmse = 0.5144, mean_null = 0.9836, p_two_sided = 3.446e-60
rows with RMSA_i ≥ 0.7: [3]
simulation (Laplace), NRMSE_partial: mean_null = 0.9865, p_two_sided = 1.261e-65
```

- **Soft restrictions.** The true coefficients satisfy all three restrictions, but the estimate does not satisfy them exactly (`C @ beta hat`), since the constraint rows are least-squares rows.
- **Summary.** `corr()` adds the RMSA block to the summary (shown with the labels `i`, `dkappaC`, ..., i.e. `rmsa_i`, `rmsa_dkappaC`, ...); the `y_lower`/`y_upper` lines are *nan* because the model has no slack variables.
- **t-tests.** The bootstrap t-tests have null means close to the observed values by construction. The simulated test compares the observed NRMSE_partial with the mean NRMSE_partial obtained when `b`_M is pure N(0, 1) noise (0.98): the observed fit is better than that, and the tiny p-values, which are descriptive, say nothing more ([Diagnostics](#diagnostics)).
- **Options.** `corr(threshold=0.7)` limits the output to the constraint rows with RMSA_i ≥ 0.7 (here, the third row), and `distribution="laplace"` draws the simulated `b`_M from the Laplace distribution with scale 1 (`"uniform"`: from U(−1, 1)).

### 5. Choosing α by Cross-Validation: `cv_alpha()`

`cv_alpha()` is not informative without bounds, and with x ≥ 0 it changes the estimate only slightly; a small Monte Carlo study compares it with the default α = 1.

```python
import warnings
import numpy as np
from clsp import CLSP

# AP (TM) 4×4 with known totals and 8 noisy known cells, α chosen by
# cross-validation
seed = 7
rng = np.random.default_rng(seed)

# data: true X with empty cells, its row and column sums and 8 known cells
m, p = 4, 4  # dimensions of X
X_true = rng.uniform(0, 3, size=(m, p))
X_true[rng.random((m, p)) < 0.3] = 0.0  # empty cells
cells = rng.choice(m * p, size=8, replace=False)  # known cells
M = np.eye(m * p)[cells]  # selection rows


def draw_b():  # row sums, column sums, noisy cells
    return np.concatenate([X_true.sum(axis=1), X_true.sum(axis=0),
                           X_true.ravel()[cells] + 0.3 * rng.normal(size=8)])


# not informative: without bounds, Step 2 returns zhat for every α (no refits)
model = CLSP().solve(problem="ap", m=m, p=p, M=M, b=draw_b())
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # "not informative"
    res = model.cv_alpha(folds=4, seed=seed)
print("unbounded:", res["informative"], "-", res["reason"])

# x ≥ 0: a small Monte Carlo study, α chosen by 4-fold CV in each replication
selected, informative, err_cv, err_1 = [], 0, [], []
for rep in range(20):
    model = CLSP().solve(problem="ap", m=m, p=p, M=M, b=draw_b(),
                         bounds=(0, None))  # α = 1 (default)
    x_1 = model.x.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = model.cv_alpha(folds=4, seed=rep, refit=True)  # refit with best α
    if res["informative"] and informative == 0:  # first informative
        print(f"x ≥ 0, replication {rep + 1}:", res["reason"])
        print("  alpha:       ", res["alpha"])
        print("  cv_rmse_mean:", np.round(res["cv_rmse_mean"], 4))
        print("  best:        ", res["best"])
    informative += res["informative"]
    selected.append(model.alpha)
    err_cv.append(np.sqrt(np.mean((model.x - X_true) ** 2)))
    err_1.append(np.sqrt(np.mean((x_1 - X_true) ** 2)))
values, counts = np.unique(selected, return_counts=True)
print("informative replications:", informative, "of 20")
print("selected α:", dict(zip(values.tolist(), counts.tolist())))
print(f"RMSE of X hat: α by CV = {np.mean(err_cv):.4f}, "
      f"α = 1 = {np.mean(err_1):.4f}")
```

Output:

```text
unbounded: False - no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every α
x ≥ 0, replication 2: smallest mean RMSE
  alpha:        [0.0, 0.25, 0.5, 0.75, 1.0]
  cv_rmse_mean: [0.2943 0.2943 0.2943 0.2943 0.2943]
  best:         1.0
informative replications: 18 of 20
selected α: {0.0: 6, 0.25: 1, 1.0: 13}
RMSE of X hat: α by CV = 0.2469, α = 1 = 0.2465
```

- **Without bounds**, `cv_alpha()` makes no refit: the second step returns zhat for every α, so the folds cannot distinguish them, and the result is marked as not informative with `best` = 1.
- **With x ≥ 0**, α can change the estimate, but only in the directions left free by the totals, the known cells and the bounds. Here, the mean RMSEs differ in most replications, but only slightly, and the α selected by cross-validation does not improve the estimate of X over the default α = 1. The choice can rest on rounding: in one replication, the scores of α = 0.25 and 0.75 differ by only about 5.6·10⁻¹⁷, so either may be selected there, and the counts of `selected α` can differ by one on another platform or BLAS.
- **In a simulation**, `informative` and `reason` should be recorded together with `best`, since a result that is not informative returns α = 1 by construction.

### 6. Subspace Restriction with `Z`

A diagonal 0/1 `Z` excludes a coefficient from the estimation, like deleting its column while keeping the dimension of z.

```python
import numpy as np
from clsp import CLSP

# Linear regression with 4 regressors, the 4th coefficient excluded by a
# diagonal Z
seed = 3
rng = np.random.default_rng(seed)

# sample (dataset)
k = 30  # number of observations
# constant, regressors ~ N(0,1)
D = np.column_stack([np.ones(k), rng.normal(size=(k, 3))])
y = D @ np.array([1.0, 0.5, -0.5, 0.0]) + 0.2 * rng.normal(size=k)

# model: M = D only (a general problem without C rows)
Z = np.diag([1.0, 1.0, 1.0, 0.0])  # Z_44 = 0 excludes x_4
model_I = CLSP().solve(M=D, b=y)  # Z = I (Moore-Penrose)
model_Z = CLSP().solve(M=D, b=y, Z=Z)  # Bott-Duffin
ols = np.linalg.lstsq(D[:, :3], y, rcond=None)[0]  # OLS without the 4th column

# results
for label, model in [("Z = I               ", model_I),
                     ("Z = diag(1, 1, 1, 0)", model_Z)]:
    print(f"{label}: x = {np.round(model.x.ravel(), 4)}, "
          f"rank = {model.rank}, residual = {model.residual:.4f}, "
          f"inverse = {model.summary()['inverse']}")
print("OLS on columns 1-3  : x =", np.round(ols, 4))
```

Output:

```text
Z = I               : x = [ 1.0081  0.4884 -0.4712  0.044 ], rank = 4, residual = 1.1449, inverse = Moore-Penrose
Z = diag(1, 1, 1, 0): x = [ 1.0073  0.4878 -0.4778  0.    ], rank = 3, residual = 1.1652, inverse = Bott-Duffin
OLS on columns 1-3  : x = [ 1.0073  0.4878 -0.4778]
```

With `Z`_44 = 0, x_4 is exactly 0, the effective rank drops from 4 to 3, the residual is slightly larger and the other coefficients equal the ordinary least-squares estimate without the fourth column. `summary()` reports the Bott–Duffin inverse for any `Z` ≠ I.

A non-diagonal projector restricts the Step 1 estimate to a general subspace (the range of `Z`), but cannot be combined with `bounds`, `slack_sign` or `scale`. Without bounds and with a diagonal `Z`, Step 2 returns zhat for every α ([Step 2](#step-2-convex-correction)).

### 7. Residual-Sign Refinement (`r` > 1)

With `r` > 1, the misfit of the model rows moves into the residual slacks, so the constraint row is met exactly by a different estimator.

```python
import numpy as np
from clsp import CLSP

# General problem: the constraint row x_1 + x_2 = 1 conflicts with the model
# rows x_1 = 1, x_2 = 2
C = np.array([[1.0, 1.0]])  # x_1 + x_2 = 1
M = np.eye(2)  # x_1 = 1, x_2 = 2
b = np.array([1.0, 1.0, 2.0])
for r in (1, 3, 10):
    model = CLSP().solve(C=C, M=M, b=b, r=r)
    print(f"r = {r:<2}: iterations = {model.r}, "
          f"x = {np.round(model.x.ravel(), 4)}, "
          f"y_res = {np.round(model.y.ravel(), 4)}, "
          f"C @ x = {(C @ model.x).item():.4f}")
    print(f"        nrmse = {model.nrmse:.4f}, nrmse_partial = "
          f"{model.nrmse_partial:.4f}, step1 = {model.status['step1']}")

# the signs of the residual slacks do not affect x: flip Q and solve by pinv
A_flip = model.A.copy()
A_flip[1:, 2:] *= -1  # Q -> -Q
print("x with -Q:", np.round((np.linalg.pinv(A_flip) @ b)[:2], 4))
```

Output:

```text
r = 1 : iterations = 1, x = [0.3333 1.3333], y_res = [], C @ x = 1.6667
        nrmse = 1.4142, nrmse_partial = 1.3333, step1 = converged
r = 3 : iterations = 3, x = [0.25 0.75], y_res = [-0.75 -1.25], C @ x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
r = 10: iterations = 3, x = [0.25 0.75], y_res = [-0.75 -1.25], C @ x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
x with -Q: [0.25 0.75]
```

With `r` = 1, all three rows are fitted in least squares, and the constraint row is not met (`C @ x` = 1.6667). With `r` > 1, the residual slacks `Q` absorb the misfit of the model rows:

- the constraint row is met exactly, and x = (0.25, 0.75) minimizes ‖x‖² + ‖`b`_M − `M`x‖² subject to x_1 + x_2 = 1;
- `nrmse` (of the augmented system) is 0.0000, and `nrmse_partial` of the model rows increases from 1.3333 to 2.0616;
- the iteration stops after 3 iterations, when the NRMSE no longer changes, also for `r` = 10 (`self.r`);
- flipping the signs of `Q` leaves x unchanged, since y_res is unrestricted.

The refinement is thus not a better fit of the model rows but a different estimator ([Residual-Sign Refinement](#residual-sign-refinement-r--1)).

### 8. Truncation of Small Singular Values: `rcond`

A larger `rcond` discards a near-null direction: the estimate becomes stable, but ρ refers to the truncated system.

```python
import numpy as np
from clsp import CLSP

# General problem with two nearly collinear constraint rows
# (singular values ≈ 2 and 5e-7)
C = np.array([[1.0, 1.0],
              [1.0, 1.0 + 1e-6]])
b = np.array([2.0, 2.001])
for label, rcond in [("default", None),  # cutoff sqrt(max(A.shape)·eps)
                     ("1e-4   ", 1e-4)]:  # cutoff 1e-4·σ_max
    model = CLSP().solve(C=C, b=b, rcond=rcond)
    print(f"rcond = {label}: rank = {model.rank}, sv_discarded = "
          f"{model.sv_discarded}, x = {np.round(model.x.ravel(), 4)}")
    print(f"  rho = {model.rho:.6f}, residual = {model.residual:.6f}, "
          f"kappaA = {model.kappaA:.4g}")
```

Output:

```text
rcond = default: rank = 2, sv_discarded = [], x = [-998. 1000.]
  rho = 0.000000, residual = 0.000000, kappaA = 4e+06
rcond = 1e-4   : rank = 1, sv_discarded = [4.99999875e-07], x = [1.0002 1.0003]
  rho = 0.000706, residual = 0.000706, kappaA = 4e+06
```

- **Default cutoff** (sqrt(max(`A`.shape)·eps) ≈ 2.1·10⁻⁸ relative to σ_max ≈ 2). The small singular value 5·10⁻⁷ is kept, and the exact solution x = (−998, 1000) of the nearly singular system is returned (ρ = 0); it changes by about 1000 per 0.001 change of `b`_2.
- **`rcond=1e-4`.** The singular value is discarded (`rank` = 1, `sv_discarded`), and x ≈ (1, 1) is the minimum-norm solution of the truncated system `A`_k z = `b`, with ρ = 0.000706 > 0, although `A`z = `b` has an exact solution.

Here, `residual` equals `rho`, because z lies in the retained row space; ρ is "the smallest residual" only within the numerical range of `A` defined by `rcond`. `kappaA` is computed from `A` itself with `cond_tolerance` and is not affected by `rcond`.

### 9. AP (TM) with Grouped Totals and a Zero Diagonal

Grouped row and column totals (`i`, `j`) and a zero diagonal as soft model rows versus exact zeros through bounds.

```python
import numpy as np
from clsp import CLSP

# AP (TM) 4×4 with grouped totals: sums of row pairs (i = 2)
# and column pairs (j = 2)
# sums of rows 1-2 and 3-4, then of columns 1-2 and 3-4
b = np.array([10, 20, 12, 20])
model = CLSP().solve(problem="ap", m=4, p=4, i=2, j=2, b=b)
print("C rows x columns:", model.C_idx)
print("X hat (grouped totals, unbounded):")
print(np.round(model.x, 4))
print("row-pair sums:   ", np.round(model.x.reshape(2, 8).sum(axis=1), 4))
print("column-pair sums:",
      np.round(model.x.reshape(4, 2, 2).sum(axis=(0, 2)), 4))

# AP (TM) 3×3 with x ≥ 0: a zero diagonal as soft model rows vs. exact zeros
# via bounds
b = np.array([10, 1, 1, 10, 1, 1])  # row sums, then column sums
model_s = CLSP().solve(problem="ap", m=3, p=3, b=b, bounds=(0, None),
                       zero_diagonal=True)  # soft x_kk = 0
lohi = [(0, 0) if r == c else (0, None)  # exact x_kk = 0
        for r in range(3) for c in range(3)]
model_h = CLSP().solve(problem="ap", m=3, p=3, b=b, bounds=lohi)
for label, model in [("zero_diagonal=True", model_s),
                     ("bounds lo = hi = 0", model_h)]:
    print(f"{label}:")
    print(np.round(model.x, 4))
    print("  row sums:", np.round(model.x.sum(axis=1), 4),
          "column sums:", np.round(model.x.sum(axis=0), 4))
```

Output:

```text
C rows x columns: (4, 16)
X hat (grouped totals, unbounded):
[[0.8125 0.8125 1.8125 1.8125]
 [0.8125 0.8125 1.8125 1.8125]
 [2.0625 2.0625 3.0625 3.0625]
 [2.0625 2.0625 3.0625 3.0625]]
row-pair sums:    [10.5 20.5]
column-pair sums: [11.5 19.5]
zero_diagonal=True:
[[3.2 2.6 2.6]
 [2.6 0.  0. ]
 [2.6 0.  0. ]]
  row sums: [8.4 2.6 2.6] column sums: [8.4 2.6 2.6]
bounds lo = hi = 0:
[[0.     3.6667 3.6667]
 [3.6667 0.     0.    ]
 [3.6667 0.     0.    ]]
  row sums: [7.3333 3.6667 3.6667] column sums: [7.3333 3.6667 3.6667]
```

- **Grouped totals.** With `i` = `j` = 2, `C` consists of two row-pair sums and two column-pair sums (4 rows for 16 cells), and `b` starts with these four totals. The totals are inconsistent (30 vs. 32), so they are fitted in least squares (10.5, 20.5 and 11.5, 19.5).
- **Zero diagonal as model rows.** In the 3 × 3 problem, non-negative cells cannot meet the totals with a zero diagonal (row 1 must sum to 10 without x_11, but its other cells lie in columns 2 and 3, which sum to 1 each). `zero_diagonal=True` adds the rows x_kk = 0 as model rows (with zeros appended to `b` automatically), which are traded off against the totals: x_11 = 3.2.
- **Exact zeros** require bounds with lo = hi = 0 on the diagonal cells; the misfit is then carried by the totals alone.

### 10. Reading the Results

The estimates of both steps, the final working set of Step 1, ρ, the residual and the `status` dictionary of a bounded regression.

```python
import numpy as np
from clsp import CLSP

# CMLS (RP) with non-negative coefficients and a (soft) sum of 1, followed by
# the results
seed = 11
rng = np.random.default_rng(seed)

# sample (dataset)
k = 25  # number of observations
D = rng.normal(size=(k, 3))  # regressors ~ N(0,1)
y = D @ np.array([0.7, 0.4, -0.1]) + 0.1 * rng.normal(size=k)

# model
model = CLSP().solve(problem="cmls", C=np.ones((1, 3)), M=D,
                     b=np.concatenate([[1.0], y]), bounds=(0, None))

# results
print("x     :", np.round(model.x.ravel(), 4))  # final estimate (x part of z)
print("zhat  :", np.round(model.zhat.ravel(), 4))  # Step 1 (bounded)
# Step 1 (unbounded), the anchor
print("zhat0 :", np.round(model.zhat0.ravel(), 4))
print("fixed :", np.flatnonzero(model.fixed),  # final working set of Step 1
      "at pass", model.fixed_at[model.fixed])
print(f"rho = {model.rho:.4f}, residual = {model.residual:.4f}, "
      f"rank = {model.rank} of {model.A.shape[1]}")
for key in ("step1", "rho", "final", "solver", "retry", "polish",
            "tol_v", "kkt_error", "bound_error", "eq_error"):
    val = model.status[key]
    print(f"  {key:<12}", f"{val:.1e}" if isinstance(val, float) else val)
```

Output:

```text
x     : [0.6641 0.3575 0.    ]
zhat  : [0.6641 0.3575 0.    ]
zhat0 : [ 0.6755  0.3609 -0.0653]
fixed : [2] at pass [1]
rho = 0.5537, residual = 0.5537, rank = 3 of 3
  step1        converged
  rho          bvls
  final        optimal
  solver       OSQP
  retry        None
  polish       True
  tol_v        8.1e-05
  kkt_error    2.6e-15
  bound_error  0.0e+00
  eq_error     0.0e+00
```

- **`x`** is the final estimate (the first n components of z; the slacks are in `y`).
- **`zhat0` and `fixed`.** The anchor `zhat0` violates the bound (−0.0653), and component 2 is in the final working set of Step 1 (`fixed`, fixed in pass 1).
- **`zhat`** equals `x`: with full column rank, the bounded least-squares minimizer is unique, so Step 2 has no other solution to choose.
- **`rho`** equals `residual`, since no singular value was discarded (`rank` = 3 of 3).
- **`status`** shows that Step 1 converged, w* comes from BVLS and OSQP returned an *'optimal'* solution that was polished, with errors at the level of rounding (all keys are listed under [the `status` dictionary](#the-status-dictionary)). Values at the level of rounding errors (`kkt_error`, `eq_error`) differ across platforms.

A fit is usable as intended if `status["step1"]` is *'converged'* or *'bvls fallback'* and `status["final"]` does not start with *'fallback'*; this is the check applied to the refits of `corr()`, `ttest(simulate=True)` and `cv_alpha()`.

### 11. Column Scaling: `scale`

Column equilibration changes which of many exact solutions is chosen when the columns differ in magnitude.

```python
import numpy as np
from clsp import CLSP

# General problem: one budget row whose columns differ in magnitude by a
# factor of 1000
C = np.array([[1000.0, 1.0]])  # 1000·x_1 + x_2 = 1000
b = np.array([1000.0])  # (two goods priced 1000 and 1)
for scale in (False, True):
    model = CLSP().solve(C=C, b=b, scale=scale)
    x = model.x.ravel()
    print(f"scale = {scale!s:<5}: x = {np.round(x, 6)}, "
          f"C_j·x_j = {np.round(C.ravel() * x, 4)}, "
          f"residual = {model.residual:.1e}, "
          f"status['scale'] = {model.status['scale']}")

# with bounds: at most 300 units of good 2
for scale in (False, True):
    model = CLSP().solve(C=C, b=b, bounds=[(0, None), (0, 300)], scale=scale)
    x = model.x.ravel()
    print(f"scale = {scale!s:<5}, 0 ≤ x_2 ≤ 300: x = {np.round(x, 6)}, "
          f"C_j·x_j = {np.round(C.ravel() * x, 4)}, "
          f"final = {model.status['final']}")
```

Output:

```text
scale = False: x = [0.999999 0.001   ], C_j·x_j = [9.99999e+02 1.00000e-03], residual = 1.1e-13, status['scale'] = False
scale = True : x = [  0.5 500. ], C_j·x_j = [500. 500.], residual = 4.5e-13, status['scale'] = True
scale = False, 0 ≤ x_2 ≤ 300: x = [0.999999 0.001   ], C_j·x_j = [9.99999e+02 1.00000e-03], final = optimal
scale = True , 0 ≤ x_2 ≤ 300: x = [  0.7 300. ], C_j·x_j = [700. 300.], final = optimal
```

Both estimates fit the row exactly; they differ in which of the many exact solutions is chosen.

- **Without scaling**, the minimum-norm solution minimizes x_1² + x_2² and therefore uses almost only the column with the large coefficient: a small x_1 already contributes a lot to the row (good 1 accounts for 999.999 of the budget).
- **With `scale=True`**, the columns of `A`·`Z` are equilibrated to unit norm (u = D⁻¹z, d_j = 1/‖`A`·`Z`_j‖₂), and the minimum norm is taken in u, i.e. ‖u‖² = Σ_j ‖`A`·`Z`_j‖₂²·z_j²: every variable is measured in units of its own column, and the two goods contribute equally (500 each).
- **Bounds** are rescaled with the columns and enforced exactly in both cases (x_2 ≤ 300: 700 and 300).

Scaling thus changes the estimate only where the problem leaves a choice (an underdetermined or rank-deficient `A`, or Step 2). It can also change the effective rank, since the `rcond` cutoff is applied to the singular values of `A`·`Z`·D ([Notation](#notation)), whereas `kappaC`, `kappaB` and `kappaA` are computed from `A` itself. It requires a diagonal (0/1) `Z`.

## User Reference

The docstrings of the source files (`clsp/clsp.py`, `clsp/solver.py`) describe every method, its parameters, input formats and outputs; this section summarizes them. The method is described in [How CLSP Works](#how-clsp-works), and the reference links back to it instead of repeating it.

### The `CLSP` Class

```python
self.__init__()
```

Stores the solution, goodness-of-fit statistics and ancillary parameters.

The class has four core methods, `solve()`, `corr()`, `ttest()` and `cv_alpha()`, and a `summary()` (alias `summarize()`) method.

- **Stored settings.** The settings of `solve()` (`final`, `rcond`, `tolerance`, `iteration_limit`, `Z`, `bounds`, `slack_sign`, `scale`) are stored in the object and kept by later calls unless given again; `alpha` is not kept (*None* means 1).
- **Stored specification.** The fit specification (`problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`) is stored as well: a later `solve()` without `C`, `M` or (`m`, `p`) starts from the stored `A` without `Q` and applies the requested `r`, so that it equals a fresh fit with the same inputs.
- **Failed fits.** A failed `solve()` on an existing model (e.g. with an invalid `Z`) restores every attribute.

**Selected attributes:**

`self.A`             : *np.ndarray*<br>
design matrix `A` = [`C` | `S` | 0; `M` | 0 | `Q`], where `Q` is either empty (`r` = 1) or diag(-sign(e_M)) (`r` > 1).

`self.A_base`        : *np.ndarray*<br>
design matrix of the fit specification without `Q`, from which every `solve()` starts (the matrix built by `canonize()`, also used by the refits of `corr()`, `ttest()` and `cv_alpha()`).

`self.spec`          : *dict*<br>
inputs of the fit specification: `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`.

`self.C_idx`         : *tuple*<br>
shape (rows, columns) of the `C` block in `A`; the number of columns equals the length of x.

`self.S_idx`         : *tuple*<br>
column range (first, last + 1) of the `S` block (slack variables) in `A`.

`self.b`             : *np.ndarray*<br>
vector of the right-hand side.

`self.Z`             : *np.ndarray*<br>
projector of the Bott–Duffin inverse (the identity for the Moore–Penrose inverse).

`self.rcond`         : *float* or *bool*<br>
relative cutoff on the singular values of `A`·`Z` that defines `A`_k (initially *False*, see `solve()`).

`self.rank`          : *int*<br>
effective rank of `A`·`Z` (of `A`·`Z`·D if `scale` is *True*), i.e. the number of singular values above the cutoff (the rank of `A`_k; of a model split into blocks, the sum over the blocks).

`self.sv_discarded`  : *np.ndarray*<br>
singular values of `A`·`Z` (of `A`·`Z`·D if `scale` is *True*) at or below the cutoff, treated as zero, padded with zeros to min(m, n) − `rank` values in all (m × n the shape of `A`·`Z`; empty if `rank` = min(m, n), e.g. for a tall matrix of full column rank, also with exact zero rows appended); of a model split into blocks, those of each block at the cutoff of the whole model, padded likewise.

`self.cond_tolerance` : *float* or *None*<br>
relative cutoff of the condition numbers as supplied to `solve()` (*None* = the default 1e-14), reused by the refits of `corr()`, `ttest()` and `cv_alpha()`, so that the condition numbers of the deletion fits and of a `cv_alpha(refit=True)` use the cutoff of the baseline.

`self.solver_kwargs` : *dict*<br>
CVXPY options of the last `solve()` (`solver` and the solver settings; {} if none were given), reused by the refits of `corr()`, `ttest()` and `cv_alpha()`; at an α with another default solver (OSQP for α = 1, CLARABEL for α < 1), only if `solver` was given, since the settings of one solver (e.g. OSQP's `eps_abs`) are rejected by another. Options that the solver of a refit rejects with a *TypeError* (an unknown name; for CLARABEL and SCS also a value of the wrong type) or with OSQP's *SolverError* "Unrecognized settings" (e.g. options given at a fit that called no solver) are dropped for the refits, and `solver` is kept; other errors (e.g. for a value out of range, or OSQP's for a value of the wrong type) still make the refits fail. The option values are shared, not copied, by `copy.deepcopy()` (e.g. a solver environment), and values that the standard pickle cannot pickle are left out when the model is pickled (with cloudpickle, which the model's own functions need).

`self.bounds`        : *tuple*, *list* or *None*<br>
bounds on `x` as supplied: *None* (no bounds), a single (lo, hi) pair or a sequence of (lo, hi) pairs (*None* = unbounded side).

`self.x_lb`, `self.x_ub` : *np.ndarray*<br>
normalized lower and upper bounds on `x` (-inf and inf if unbounded).

`self.slack_sign`    : *bool*<br>
whether the slack variables of the `S` block are restricted to be ≥ 0 (S_ii = +1 encodes ≤, S_ii = -1 encodes ≥).

`self.scale`         : *bool*<br>
whether the columns of `A`·`Z` are equilibrated in both steps (initially *False*, see `solve()`).

`self.zhat`          : *np.ndarray*<br>
vector of the first-step estimate.

`self.zhat0`         : *np.ndarray*<br>
vector of the unbounded first-step estimate `A`_k⁺`b` (for the final `Q` if `r` > 1), at which the second step is anchored. It equals `self.zhat` without bounds.

`self.r`             : *int*<br>
number of refinement iterations performed in the first step.

`self.r_max`         : *int*<br>
requested number of refinement iterations `r`, reused by the diagnostic refits in `corr()`, `ttest(simulate=True)` and `cv_alpha()`.

`self.fixed`         : *np.ndarray*<br>
boolean mask over `z` of the final working set of the bounded first step, i.e. the components fixed at a bound by the active-set method (all *False* without bounds). It is not the set of binding bounds: a free component can also end at a bound ([Bounds and Signed Slacks](#bounds-and-signed-slacks-bounded-variable-least-squares)).

`self.fixed_at`      : *np.ndarray*<br>
first-step pass at which each component of `z` was fixed (0 = free; a component released by the KKT check gets 0 again).

`self.final`         : *bool*<br>
whether the second step is solved (initially *True*).

`self.alpha`         : *float*<br>
regularization parameter α of the second step (supplied, 1 by default or the best α of `cv_alpha(refit=True)`).

`self.z`             : *np.ndarray*<br>
vector of the final solution. If the second step is disabled or falls back, it equals `self.zhat`.

`self.rho`           : *float* or *None*<br>
smallest residual norm ρ = ‖`b` - w*‖₂ of the retained system `A`_k (singular values above the cutoff) under the bounds, where w* = `A`_k`zhat` is the target of the second step; not necessarily the residual of the returned `z` (see [ρ and `residual`](#step-2-convex-correction)). *None* if the second step is disabled.

`self.residual`      : *float*<br>
residual norm ‖`b` - `A``z`‖₂ of the returned `z` with the original `A`. It equals `self.rho` (up to solver accuracy) unless singular values were discarded. Both norms (like `eq_error`, the NRMSE, the partial R² and the sensitivity band) are computed without overflow or underflow, each vector scaled by the power of 2 of its largest entry (for R², `b`_M and its residuals by one power of 2, so that the mean of `b`_M cannot overflow either): with `C` = [[1], [0]] and `b` = (s, s), ρ = `residual` = |s| also at s = 10⁻¹⁷⁰ and 10¹⁵⁵.

`self.status`        : *dict*<br>
status of the last solve, see [the `status` dictionary](#the-status-dictionary).

`self.x`             : *np.ndarray*<br>
`m` x `p` matrix or vector containing the variable component of `z`.

`self.y`             : *np.ndarray*<br>
vector containing the slack component of `z` (the `S` slacks followed by the residual slacks of `Q`, if any).

`self.kappaC`, `self.kappaB`, `self.kappaA` : *float*<br>
spectral κ() for *C_canon*, for *B* = *`A`C_canon^+* and for `A` ([Diagnostics](#diagnostics)).

`self.rmsa`          : *float*<br>
total root mean square alignment (RMSA), computed by `corr()` (*None* before).

`self.rmsa_i`, `self.rmsa_dkappaC`, `self.rmsa_dkappaB`, `self.rmsa_dkappaA`, `self.rmsa_dnrmse`, `self.rmsa_dzhat`, `self.rmsa_dz`, `self.rmsa_dx` : *list[float]*<br>
row-wise results of `corr()` (empty before).

`self.rmsa_failures` : *int*<br>
number of refits of `corr()` whose first step did not converge or whose second step fell back to `zhat` (0 before).

`self.r2_partial`    : *float*<br>
R^2 for the `M` block in `A` (*nan* without `M` rows).

`self.nrmse` : *float*<br>
root mean square error calculated from `A` and normalized by standard deviation (NRMSE).

`self.nrmse_partial` : *float*<br>
root mean square error calculated from the `M` block in `A` and normalized by standard deviation (NRMSE; *nan* without `M` rows).

`self.nrmse_ttest`   : *list[float]*<br>
NRMSE sample under H₀ generated by `ttest()`.

`self.nrmse_ttest_key` : *tuple* or *None*<br>
key (`sample_size`, `seed`, `distribution`, `partial`, `simulate`) of `self.nrmse_ttest`; the sample is reused only if the key matches.

`self.nrmse_ttest_failures` : *int*<br>
number of failed refits of `ttest(simulate=True)` for `self.nrmse_ttest` (0 for the bootstrap).

`self.cv_alpha_result` : *dict* or *None*<br>
result of the last `cv_alpha()` (*None* before and after every `solve()`).

`self.z_lower`, `self.z_upper`, `self.x_lower`, `self.x_upper`, `self.y_lower`, `self.y_upper` : *np.ndarray*<br>
lower and upper bounds of the heuristic condition-weighted sensitivity band based on κ(`A`), e.g. `z` ∓ |`z`|·κ(`A`)·‖`b` - `A``z`‖₂ / ‖`b`‖₂, for `z`, `x` and `y`; no statistical coverage is implied.

`self.seed`          : *int*<br>
random seed of the Monte Carlo and bootstrap diagnostics (default *123456789*).

#### The `status` Dictionary

`self.status` reports the outcome of the last `solve()` (see [Step 1](#bounds-and-signed-slacks-bounded-variable-least-squares) and [Solvers and Verification](#solvers-and-verification); of a model split into blocks, the statuses of the blocks combined, see [Connected Blocks](#connected-blocks-and-row-scales)):

| Key | Meaning |
|---|---|
| `"step1"` | outcome of the bounded first step: *'converged'* (also without bounds), *'bvls fallback'* (scipy's BVLS solved the bounded problem) or *'not converged: \<reason\>'* (the last feasible point was kept) |
| `"rho"` | source of w* and ρ: *'pinv'* (no bounds), *'bvls'* (bounds) or *'skipped'* (`final=False`) |
| `"final"` | CVXPY status of Step 2 (*'optimal'* or *'optimal_inaccurate'*; *'optimal'* for a feasible anchor), *'fallback: \<reason\>'* (z = zhat) or *'skipped'* |
| `"solver"` | Step 2 solver actually used: *'none (anchor feasible)'* if the anchor, clipped to the bounds as needed, passed the numerical checks and was returned without a solver, *'none (no equality rows)'* if it did not and the canonical system has no rows or no columns (the anchor clipped to the bounds is then the exact minimizer), *None* if skipped |
| `"retry"` | reasons of the retries of Step 2, separated by "; ": with CLARABEL after a failed, inaccurate or unverified OSQP solution, with CLARABEL at `static_regularization_constant` = 10⁻¹² after such a CLARABEL solution, and with SCS on scaled bounds after such a solution of a given SCS (*None* without a retry) |
| `"polish"` | whether the Step 2 solution was polished, i.e. passed the checks of the exact Step 2 solution up to rounding, every row in its own terms; within a connected block whose rows differ in scale by more than 10¹², this does not guarantee that its small rows are met (α = 1: on its active set; with a diagonal `Z`, every α: by the active-set method of *Exact polish*; *False* if not applied, rejected or no polished point meets every row; *None* if Step 2 is skipped) |
| `"tol_v"` | solution-space tolerance sqrt(`tolerance`)·s_u of Step 2 in the units of z (*None* if skipped); the bounds and the rows (`eq_error`) are verified in the size of each variable and the terms of each row instead |
| `"kkt_error"` | largest column-weighted KKT violation of zhat on `A`_k (max\|g_j\| of the free variables, sign violations at the bounds; on convergence, each violation is at most its tolerance tol_j); without bounds, the unweighted max\|`A`_kᵀ(`A`_k zhat0 − `b`)\| |
| `"scale"` | whether the columns were scaled (`scale=True`; `kkt_error` and `eq_error` are then computed in u = D⁻¹z) |
| `"bound_error"` | largest bound violation of the returned z |
| `"eq_error"` | ‖`A`_k z − w*‖₂ of the returned z (*None* if skipped) |

### Solver Method: `solve()`

```python
self.solve(problem=..., C=..., S=..., M=..., b=..., m=..., p=..., i=...,
           j=..., zero_diagonal=..., r=..., Z=..., rcond=..., tolerance=...,
           iteration_limit=..., final=..., alpha=..., cond_tolerance=...,
           bounds=..., slack_sign=..., scale=...)

CLSP().solve(C=[[1.0]], b=[2.0])  # e.g.
```

Solves the Convex Least Squares Programming (CLSP) problem. The sketch uses keyword arguments (the first positional parameters of the method are `tolerance`, `final`, `alpha`, `bounds` and `slack_sign`, so that a positional call does not follow the order above).

This method performs a two-step estimation:<br>
(1) a pseudoinverse-based solution using either the Moore–Penrose or Bott–Duffin inverse, optionally iterated for refinement and, if `bounds` are set, computed by bounded-variable least squares;<br>
(2) a convex-programming correction using Lasso, Ridge or Elastic Net regularization (if enabled).

The rows of `C` are least-squares rows (soft), like the rows of `M`; only `bounds` and the sign of the `S` slacks are enforced exactly (see [In Plain Terms](#in-plain-terms)).

**Parameters:**

`problem` : *str*, optional<br>
    Structural template for matrix construction ([Problem Types](#problem-types)). One of:<br>
    - *'ap'* or *'tm'* : allocation (tabular) matrix problem (AP).<br>
    - *'cmls'* or *'rp'* : constrained-model least squares (regression) problem; requires both `C` and `M`.<br>
    - anything else: general CLSP problem (user-defined `C` and/or `M`).

`C`, `S`, `M` : *np.ndarray* or *None*<br>
    Blocks of the design matrix `A` = [`C` | `S`; `M` | `Q`]. If `C` and/or `M` are provided, the matrix `A` is constructed accordingly (for AP, `C` is constructed automatically and known values are specified in `M`; a supplied `C` with `m`·`p` columns is appended below the row and column sums).

`b` : *np.ndarray* or *None*<br>
    Right-hand side vector. Must have as many rows as `A` (for AP, it should start with row sums, followed by column sums, the rows of a supplied `C` and the rows of `M`). Required. If neither `C`, `M` nor (`m`, `p`) are provided, the stored specification (`A` without `Q`, `m`, `p`) is reused and a supplied `b` replaces the stored `b`.

`m`, `p` : *int* or *None*<br>
    Dimensions of X ∈ ℝ^{m×p}, relevant for AP. `x` is the row-major vectorization of X and is returned as an `m` x `p` matrix. In other problems, they only set the shape of `x`: `m`·`p` (or `m` or `p` alone, a divisor) must match the number of columns of `C` and `M`, and both must be positive whole numbers (else a *CLSPError*).

`i`, `j` : *int*, default = *1*<br>
    Grouping sizes for row and column sum constraints in AP (each row-sum row covers `i` consecutive rows of X, each column-sum row covers `j` consecutive columns; `m` and `p` must be divisible by `i` and `j`).

`zero_diagonal` : *bool*, default = *False*<br>
    If *True*, adds model rows x_kk = 0 for the diagonal of X in AP (least-squares rows, appended to `M` and `b`_M in this order; no row is merged or removed, so a known diagonal cell in `M` and its row x_kk = 0 are both fitted, e.g. x₁₁ = 3 and x₁₁ = 0 are traded off like any two observations). For an exact zero, use `bounds` with lo = hi = 0 for these cells.

`r` : *int*, default = *1*<br>
    Number of refinement iterations for the pseudoinverse-based estimator (≥ 1; used only if `M` rows are present). When `r` > 1, the slack block `Q` is set to diag(-sign(e_M)) of the model-row residual e_M = `b`_M - `M`x, with rounding-level entries treated as zeros; the iteration acts only when the model rows are not fitted exactly and then moves their misfit into the residual slacks ([Residual-Sign Refinement](#residual-sign-refinement-r--1)).

`Z` : *np.ndarray* or *None*<br>
    A symmetric idempotent matrix (projector) defining the subspace for Bott–Duffin pseudoinversion. If *None*, the stored matrix is kept (initially the identity matrix, reducing the Bott–Duffin inverse to the Moore–Penrose case). With `bounds`, `slack_sign` or `scale`, `Z` must be diagonal (0/1).<br>
    The check that `Z` is symmetric and idempotent is absolute, within `tolerance` (the entries of a projector are at most 1 in absolute value): a relative term of 10⁻⁵ (as in numpy's `allclose`) would accept e.g. `Z` = 0.999995 with `tolerance` = 10⁻¹², a fit that was *'optimal'* with ρ = 0 and a residual of 5·10⁻⁶.

`rcond` : *float*, *bool* or *None*, default = *None*<br>
    Relative cutoff on the singular values of `A`·`Z` that defines `A`_k, used in both steps, for w* and ρ ([Step 1](#step-1-pseudoinverse-estimate); `self.rank`, `self.sv_discarded`):<br>
    - *False*: the cutoff sqrt(max(`A`.shape) · eps), which reproduces the effective cutoff of the normal-equations form and is robust to the structural rank deficiency of AP (TM) problems;<br>
    - *True*: a cutoff equal to `tolerance`;<br>
    - a float: the relative cutoff at or below which small singular values are treated as zero, finite and in [0, 1) (NaN, inf, a negative value or a value ≥ 1, which would discard every singular value, raise a *CLSPError*);<br>
    - *None*: the stored value is kept (initially *False*).

`tolerance` : *float*, default = *square root of machine epsilon*<br>
    Convergence tolerance for NRMSE change between refinement iterations (the iteration also stops if NRMSE is *inf* in two successive iterations, i.e. sd(`b`) = 0).<br>
    It also scales the rounding threshold for e_M, the bound and KKT tolerances of the bounded first step, the check of `Z`, the tie threshold of `cv_alpha()` and the tolerances of the second-step verification (in the terms of each row and the size of each variable; tol_v = sqrt(`tolerance`) · s_u in the solution space). It must be a finite positive number (else a *CLSPError*). If *None*, the stored value is kept.

`iteration_limit` : *int*, default = *50*<br>
    Limit of the refinement loop (`r` > 1), which stops as soon as the number of iterations exceeds `iteration_limit`, i.e. after at most `iteration_limit` + 1 iterations; with `bounds` or `slack_sign`, also the maximum number of passes of the bounded first step (in each refinement iteration), after which scipy's BVLS is used. If *None*, the stored value is kept.

`final` : *bool* or *None*, default = *None*<br>
    If *True*, the second step is solved: `z` minimizes a weighted L1/L2 distance to the unbounded first-step estimate `zhat0` = `A`_k⁺`b` subject to `A`_k`z` = w* and to `bounds` and `slack_sign` (if set), where w* = `A`_k`zhat` is the fitted vector of the (bounded) first step ([Step 2](#step-2-convex-correction)).<br>
    A feasible anchor is returned without a solver; otherwise the solver solution is verified row by row, retried (with CLARABEL after the default OSQP, with CLARABEL at `static_regularization_constant` = 10⁻¹² after CLARABEL unless that option is given to it, and with scaled bounds after a given SCS), its variables that a row holds at a bound are set to it, and it is polished (α = 1 on its active set; every α with a diagonal `Z` exactly) ([Solvers and Verification](#solvers-and-verification)).<br>
    If the solution fails, `z` = `zhat` is returned with a *RuntimeWarning* stating the reason; a successful retry issues no warning, is recorded in `self.status["retry"]` and is printed by `summary()`. If *None*, the stored value is kept (initially *True*).

`alpha` : *float* or *None*, default = *None*<br>
    Regularization parameter (weight) in the final convex program, a single value in [0, 1]:<br>
    - `α = 0`: Lasso (L1 norm)<br>
    - `α = 1`: Tikhonov Regularization/Ridge (L2 norm)<br>
    - `0 < α < 1`: Elastic Net, whose effect depends on the units of x (see [Limitations](#limitations))<br>
    If *None*, α = 1: the solution is then unique and, for `Z` = I, the minimum-norm (bounded) least-squares solution.<br>
    A *list*, *tuple* or *np.ndarray* raises a *CLSPError* (the selection by NRMSE was removed in 5.0.0, since all α attain the same residual; use `cv_alpha()`), as do NaN, inf, booleans (as in rclsp), non-numeric and out-of-range values. The endpoints are exact (no rounding to 0 or 1).<br>
    The final convex program is solved with CLARABEL (α < 1) or OSQP (α = 1; `eps_abs` = `eps_rel` = 1e-10, `max_iter` = 100000 unless given), unless the anchor is feasible; another CVXPY solver can be selected via `solver=` in `**kwargs`. `alpha` is not used if `final` is *False*.

`cond_tolerance` : *float* or *None*, default = *None*<br>
    Relative singular-value cutoff of the condition numbers (`self.cond_tolerance`). If *None*, the implementation uses an internal relative cutoff of `1e-14`.

`bounds` : *tuple*, *list* or *None*, default = *None*<br>
    Bounds on the variables `x`, enforced in the first step by bounded-variable least squares on `A`_k, verified by the full KKT conditions (`self.status["kkt_error"]`), with a fallback to `scipy.optimize.lsq_linear(..., method="bvls")` and a *RuntimeWarning* ([Bounds and Signed Slacks](#bounds-and-signed-slacks-bounded-variable-least-squares); outcome in `self.status["step1"]`), and imposed as constraints in the second step. One of:<br>
    - *None* : no bounds (a previously set value is kept).<br>
    - *(lo, hi)* : the same bounds for all `x`.<br>
    - *[(lo, hi), ...]* : one pair per `x` variable (or a single pair).<br>
    *None* (or ±*np.inf*) inside a pair denotes an unbounded side, and (*None*, *None*) gives the same results as no bounds; lo ≤ hi is required.<br>
    Bounds require a diagonal (0/1) `Z`. The coordinates excluded by `Z` (`Z`_jj = 0) are 0 in the first step, so their bounds must admit 0 (lo ≤ 0 ≤ hi), otherwise a *CLSPError* is raised.<br>
    Since *None* keeps the stored bounds, previously set bounds are removed by passing (*None*, *None*) or by using a new `CLSP` object.

`slack_sign` : *bool* or *None*, default = *None*<br>
    If *True*, the slack variables of the `S` block must be ≥ 0, i.e. S_ii = +1 encodes ≤ and S_ii = -1 encodes ≥ (enforced in the same way as `bounds`, requiring a diagonal (0/1) `Z`). The constraint rows remain least-squares rows, fitted exactly on their feasible side and in least squares on their infeasible side ([Example 2](#2-inequality-constraints-via-s-and-slack_sign)). The residual slacks (`Q`) are never constrained. If *None*, a previously set value is kept (initially *False*).

`scale` : *bool* or *None*, default = *None*<br>
    If *True*, the columns of `A`·`Z` are equilibrated: both steps are solved for `A`·`Z`·D with D = diag(1/‖(`A`·`Z`)_j‖₂) (1 for zero columns; the column lengths are computed without overflow or underflow) in the variables u = D⁻¹`z` (with the bounds divided accordingly), and `z` = D·u is returned. `rcond`, `rank` and `sv_discarded` then refer to the singular values of `A`·`Z`·D, and the minimum-norm selection (`zhat0`, Step 2 with α = 1) and the Step 2 norms are taken in u, i.e. in ‖D⁻¹`z`‖₂, so that the estimate of an underdetermined problem can differ from the unscaled one ([Example 11](#11-column-scaling-scale)).<br>
    Requires a diagonal (0/1) `Z`. If *None*, the stored value is kept (initially *False*); the diagnostic refits use the stored value. See [Limitations](#limitations).

`*args`, `**kwargs` : optional<br>
    CVXPY arguments passed to the CVXPY solver of the second step (e.g. `solver=`, solver tolerances).

**Returns:**
*self*

**Errors and warnings:**

A *CLSPError* (`clsp.errors.CLSPError`) is raised for malformed or inconsistent inputs; the messages are listed under [Errors](#errors-clsperror):

- **Specification:** a missing `b`; neither `C`, `M` nor (`m`, `p`); missing `m`/`p`, `m`, `p`, `i` or `j` that are not positive whole numbers, or indivisible `i`/`j` for AP; missing `C` or `M` for CMLS; non-conformable blocks.
- **Values:** non-finite (NaN or inf) entries in `C`, `S`, `M`, `b` or `Z`; complex, ragged, non-numeric or higher-dimensional arrays (also on a refit with a new `b`).
- **Options:** `r` < 1; a `Z` that is not symmetric, idempotent and conformable; invalid `bounds`, empty `bounds` and `bounds` arrays that are not 1-D or 2-D; `bounds`/`slack_sign` or `scale` with a non-diagonal `Z`; bounds excluding 0 on a coordinate excluded by `Z`; invalid `alpha` (including a list, tuple or array of candidates); options that are not True/False (`final`, `slack_sign`, `scale`, `zero_diagonal`); an invalid `problem`, `rcond`, `tolerance`, `cond_tolerance`, `iteration_limit` or `solver`; invalid `seed`, `distribution` or flags of the diagnostics.
- **Estimation:** a failed pseudoinverse (non-convergent SVD or non-finite `zhat`).

Exceptions raised by user-supplied callables (e.g. the hooks of pytmpinvi) are passed through unchanged.

A *RuntimeWarning* is issued if the bounded first step does not converge (a cycle at a point that fails the KKT verification, `iteration_limit` passes or a failed KKT verification; scipy's BVLS is then used) or if the second step falls back to `zhat` ([Warnings of `solve()`](#warnings-of-solve)).

### Correlogram Method: `corr()`

```python
self.corr(reset, threshold)
```

Computes the structural correlogram of the CLSP constraint part ([Diagnostics](#diagnostics)).

This method performs a row-deletion sensitivity analysis on the canonical constraint matrix [`C` | `S`], denoted as *C_canon*, and evaluates the marginal effect of each constraint row on numerical stability, angular alignment and estimator sensitivity. For each row `i` in `C_canon`, it computes:<br>
    - the Root Mean Square Alignment (`RMSA_i`) with all other rows `j` ≠ `i`;<br>
    - the change in the condition numbers κ(`C`), κ(`B`) and κ(`A`) when row `i` is deleted;<br>
    - the changes in `nrmse`, `zhat`, `z` and `x` when row `i` is deleted.

The total `rmsa` summarizes the overall angular alignment of *C_canon*.

Each deletion is followed by a refit with the fitted settings (`final`, `alpha`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`, `cond_tolerance` and the CVXPY options, `self.solver_kwargs`), i.e. `k` refits for `k` constraint rows.

Warnings raised by the individual refits are suppressed; instead, the refits whose first step did not converge (neither *'converged'* nor *'bvls fallback'*) or whose second step fell back to `zhat` are counted in `self.rmsa_failures` and reported by one summary *RuntimeWarning* with their count and reasons.

**Parameters:**

`reset` : *bool*, default = *False*<br>
    If *True*, forces recomputation of all diagnostic values (otherwise, the stored results are reused). The stored values are invalidated by every `solve()`.

`threshold` : *float*, default = *0*<br>
    If positive, limits the output to constraints with `RMSA_i` ≥ `threshold`. A finite real number (else a *CLSPError*).

**Returns:**
*dict* of *list*<br>
    A dictionary containing per-row diagnostic values:<br>
    {<br>
        `"constraint"`   : `[1, 2, ..., k]`,  # 1-based indices<br>
        `"rmsa_i"`       : list of `RMSA_i` values,<br>
        `"rmsa_dkappaC"` : list of Δκ(`C`) after deleting row `i`,<br>
        `"rmsa_dkappaB"` : list of Δκ(`B`) after deleting row `i`,<br>
        `"rmsa_dkappaA"` : list of Δκ(`A`) after deleting row `i`,<br>
        `"rmsa_dnrmse"`  : list of Δ`nrmse` after deleting row `i`,<br>
        `"rmsa_dzhat"`   : list of Δ‖`zhat`‖_2 after deleting row `i`,<br>
        `"rmsa_dz"`      : list of Δ‖`z`‖_2 after deleting row `i`,<br>
        `"rmsa_dx"`      : list of Δ‖`x`‖_F|2 after deleting row `i`,<br>
    }

### T-Test Method: `ttest`

```python
self.ttest(reset, sample_size, seed, distribution, partial, simulate)
```

Perform bootstrap or Monte Carlo t-tests on the NRMSE statistic from the CLSP estimator.

This function builds an NRMSE sample under H₀ by either (a) a nonparametric bootstrap of the residuals, or (b) synthetic right-hand side vectors `b` drawn from a standard normal, uniform or Laplace distribution, with a refit of the model for each.

It then runs a one-sample t-test of whether the mean of the resampled or simulated NRMSE values equals the observed NRMSE. The p-values are descriptive (the denominator is the Monte Carlo standard error) and have no demonstrated coverage; see [Diagnostics](#diagnostics) for the interpretation.

**Parameters:**

`reset` : *bool*, default = *False*<br>
    If *True*, forces recomputation of the NRMSE null distribution under H₀ (otherwise, the stored sample is reused). The null distribution is also recomputed unless (`sample_size`, `seed`, `distribution`, `partial`, `simulate`) equal those of the stored sample, and after every `solve()`.

`sample_size` : *int*, default = *50*<br>
    Size of the Monte Carlo simulated sample under H₀ (an integer ≥ 2).

`seed` : *int* or *None*, optional<br>
    Optional random seed to override the default. If *None*, the stored seed and the current state of the random generator are used.

`distribution` : *str* or *None*, default = *'normal'*<br>
    Distribution for generating simulated `b` vectors. One of (standard): *'normal'*, *'uniform'* (on [-1, 1)) or *'laplace'* (in any case). Used only if `simulate` is *True*.

`partial` : *bool*, default = *False*<br>
    If *True*, runs the t-test on the partial NRMSE: during simulation, the C-block entries are preserved and the M-block entries are simulated; the bootstrap resamples the model-row residual e_M = `b`_M - `M`x, the quantity of `nrmse_partial`. Without `M` rows, a *RuntimeWarning* is issued and the full NRMSE is used.

`simulate` : *bool*, default = *False*<br>
    If *True*, performs a parametric Monte Carlo simulation by generating synthetic right-hand side vectors `b` (re-estimated with the fitted settings, `sample_size` refits). Failed refits (first step not converged, second step fallback) are counted (`"failures"`) and reported by one summary *RuntimeWarning*. If *False* (default), executes a nonparametric bootstrap procedure on residuals without re-estimation.

**Returns:**
*dict*<br>
    Dictionary with test results and null distribution statistics:<br>
    {<br>
        `'p_one_left'`  : left-tail t-test p-value P(T ≤ t), T ~ t(`sample_size` − 1) (small if nrmse < null mean),<br>
        `'p_one_right'` : right-tail t-test p-value P(T ≥ t) (small if nrmse > null mean),<br>
        `'p_two_sided'` : two-sided t-test p-value 2·P(T ≥ |t|),<br>
        `'nrmse'`       : observed value,<br>
        `'mean_null'`   : mean of the null distribution (under H₀),<br>
        `'std_null'`    : standard deviation of the null distribution (under H₀),<br>
        `'failures'`    : number of failed refits (0 for the bootstrap)<br>
    }<br>
    The p-values are *nan* (with one *RuntimeWarning*) if the observed NRMSE or the null sample is not finite (sd(`b`) = 0, or sd(`b`_M) = 0 for `partial=True`; `mean_null` and `std_null` are then *nan* for a non-finite null sample) or if the null sample has zero variance.<br>
    A *CLSPError* is raised for an invalid `sample_size` or `distribution`.

### Cross-Validation Method: `cv_alpha()`

```python
self.cv_alpha(alphas, folds, seed, refit)
```

Selects α for the second step by K-fold cross-validation over the `M` rows ([Choosing α by Cross-Validation](#choosing-α-by-cross-validation)).

For each fold and each candidate α, the model is refitted without the held-out `M` rows with the fitted settings (`final`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`, `cond_tolerance` and the CVXPY options, `self.solver_kwargs`, at an α with another default solver only if `solver` was given), `b`_M of the held-out rows is predicted by `M`x, and the root mean squared prediction error (RMSE) is recorded (`len(alphas)` · `folds` refits).

- **Refits.** Warnings raised by the individual refits are suppressed; every fold fit is checked, a failed one is retried once with CLARABEL, and the second-step solver and the retry of every fold fit are logged in `fits`.
- **Ties.** After the refits, the result is not informative ("all α give the same predictions") if the mean RMSE of every α equals that of the largest valid α (α = 1 if it is a candidate) within `tolerance`·max(its mean RMSE, rms(`b`_M)); the floor rms(`b`_M) treats rounding-level differences of exact fits, RMSE ≈ 10⁻¹⁴, as ties. Otherwise, ties are resolved in favor of that α.
- **Valid candidates.** If fewer than two α are valid, the result is not informative ("no valid α" or "one valid α") with a *RuntimeWarning*.

**Parameters:**

`alphas` : *tuple* or *list*, default = *(0, 0.25, 0.5, 0.75, 1)*<br>
    Candidate values of α in [0, 1], a flat sequence (a *tuple*, a *list* or a one-dimensional *np.ndarray*); nested sequences, arrays of other dimensions (including a zero-dimensional array) and booleans raise a *CLSPError*, as in rclsp. The effect of the candidates between 0 and 1 depends on the units of x, so their comparison holds only for the units of the fitted data (see [Limitations](#limitations)).

`folds` : *int*, default = *5*<br>
    Number of folds K (an integer ≥ 2).

`seed` : *int* or *None*, optional<br>
    Optional random seed to override the default (as in `ttest()`). If *None*, the stored seed and the current state of the random generator are used.

`refit` : *bool*, default = *False*<br>
    If *True* and the result is informative, the model is refitted with the best α (`self.alpha`) and the fitted settings, `cond_tolerance` and the CVXPY options included (at an α with another default solver, the options only if `solver` was given). Otherwise, the model is left unchanged.

**Returns:**
*dict*<br>
    Dictionary with the cross-validation results, also stored in `self.cv_alpha_result` (reset by every `solve()`):<br>
    {<br>
        `'alpha'`        : list of the candidate values of α,<br>
        `'cv_rmse_mean'` : list of the mean RMSE over the folds for each α (*nan* if no refit was made or α is invalid),<br>
        `'cv_rmse_sd'`   : list of the standard deviation of the RMSE over the folds for each α,<br>
        `'best'`         : α with the smallest mean RMSE among the valid α (1.0 if the result is not informative; *nan* if no α or α = 1 is invalid),<br>
        `'informative'`  : whether α changes the predictions,<br>
        `'reason'`       : reason of the result,<br>
        `'valid'`        : list of bool, whether all fold fits of each α are valid,<br>
        `'failures'`     : list of the failed fold fits, {`'alpha'`, `'fold'`, `'reason'`},<br>
        `'fits'`         : list of all fold fits, {`'alpha'`, `'fold'`, `'solver'`, `'retry'`, `'valid'`} (`'retry'`: reasons of the retries or *None*)<br>
    }<br>
    A *CLSPError* is raised for a model that is not fitted, invalid `alphas` or invalid `folds`.

### Summary Method: `summarize` or `summary`

```python
self.summarize(display)
self.summary(display)
```

Return or print a summary for the CLSP estimator.

**Parameters:**

`display` : *bool*, default = *False*<br>
    If True, prints the summary instead of returning a dictionary. It must be *True*, *False*, 0 or 1 (also a NumPy boolean); *None*, strings (e.g. *"no"*, which is truthy), *np.nan*, other numbers and arrays raise a *CLSPError* ("display must be True or False.").

**Returns:**
*dict* (or *None* if `display` is *True*)<br>
    Dictionary of estimator configuration, numerical stability and goodness of fit statistics (the stored attributes except the matrices and vectors `A`, `A_base`, `b`, `Z`, `zhat`, `zhat0`, `z`, `x`, `y`, `sv_discarded`, the bounds arrays, the index tuples, the masks, the fit specification, the t-test sample and the `cv_alpha()` result; the row-wise and band vectors are reduced to min, max, mean and sd):<br>
    {<br>
        `'inverse'`    : type of generalized inverse used ('Bott-Duffin' or 'Moore-Penrose'),<br>
        ...<br>
        `'final'`      : boolean flag indicating whether the second step was present,<br>
        ...<br>
        `'x_bounds'`   : bounds on x ('none', '[lo, hi]' or the ranges of the lower and upper bounds),<br>
        `'slack_sign'` : boolean flag indicating whether the S-block slacks are restricted to be ≥ 0,<br>
        `'n_fixed'`    : number of components of z in the final working set of the first step,<br>
        `'scale'`      : boolean flag indicating whether the columns of `A`·`Z` are scaled,<br>
        `'rho'`, `'residual'`, `'status'` : second-step target, residual and statuses,<br>
        `'rank'`       : effective rank of `A`·`Z`,<br>
        ...<br>
        `'rmsa'`       : total RMSA,<br>
        ...<br>
        `'r2_partial'` : coefficient of determination for the M block within A,<br>
        ...<br>
    }

If `display` is *True*, the printed estimator configuration includes the lines *Bounds (x)*, *Slack sign (S ≥ 0)*, *Column scaling* and *Fixed variables*, and *Step 2 retry* if the last solve retried Step 2; the numerical stability block includes `rank`; the RMSA block is printed after `corr()` has been called ([Example 4](#4-diagnostics-summary-corr-ttest)).

## Warnings and Troubleshooting

pyclsp reports problems in two ways:

- **Errors.** Invalid inputs raise a *CLSPError* (`clsp.errors.CLSPError`).
- **Warnings.** A numerical step that does not reach its target issues a *RuntimeWarning*, and the result is still returned. The fallback is recorded in `self.status` ([Example 10](#10-reading-the-results)), which is the reliable way to check a fit programmatically; Python's `warnings.simplefilter("error", RuntimeWarning)` turns these warnings into exceptions.

`corr()`, `ttest(simulate=True)` and `cv_alpha()` suppress the warnings of their individual refits and issue one summary warning instead.

### Warnings of `solve()`

| Warning | Meaning | What to do |
|---|---|---|
| *RuntimeWarning*: Bounded least-squares active set did not converge (*reason*); using scipy BVLS | The active-set method of the bounded Step 1 cycled at a point that failed the KKT verification (*cycle*), reached `iteration_limit` passes (*iteration_limit*), or its solution failed the KKT verification (*KKT error …, … times its componentwise tolerance*). `scipy.optimize.lsq_linear(..., method="bvls")` solved the same problem, and its solution passed the same verification; `status["step1"]` = *'bvls fallback'*. | Usually nothing: the result is a verified bounded least-squares solution. If it occurs often, check the scaling of the columns (`scale=True`, see [Limitations](#limitations)) or, for *iteration_limit*, increase `iteration_limit`. |
| *RuntimeWarning*: Bounded least-squares active set did not converge (*reason*; scipy BVLS: *error*); the last feasible estimate is kept | Both methods failed. zhat is the last feasible point of the active-set method: it satisfies the bounds but is not a verified minimizer; `status["step1"]` = *'not converged: \<reason\>'*, and `status["kkt_error"]` gives its KKT violation. Step 2 is still run, but its target w* is then not the bounded least-squares fit. | Do not use the estimate as a least-squares solution. Equilibrate the columns with `scale=True` (or rescale the columns of `C`, `S` and `M` and the bounds yourself), or discard near-null directions with a larger `rcond` ([Example 8](#8-truncation-of-small-singular-values-rcond)). |
| *RuntimeWarning*: the rows of a connected block of A differ in scale by a factor of … (> 1e+12): its small rows are met only to the rounding of its large ones, and their fit may be inaccurate | In a connected block of `A`_k, the row scales (\|`A`\|·\|zhat\| + \|`b`\|)_i differ by more than the supported range, 10¹² ([Connected Blocks](#connected-blocks-and-row-scales)): the SVD, the least-squares solves and the solvers meet the small rows only to about eps times the large ones. The result is still returned, also as *'optimal'* with `status["polish"]` *True*. | Check the small rows of the block (`b` − `A`·z). Measure the large and the small quantities in units closer to each other, or model them as separate blocks (no unknown in common), which are solved apart. |
| *RuntimeWarning*: Step 2 failed (*reason*); falling back to zhat | Step 2 was not accepted: the solver raised an error (*SolverError: …*), returned a status other than *optimal* or *optimal_inaccurate* (*status …*), or its solution failed the verification (*verification failed: a bound is crossed by … times its tolerance*, *… ‖A_k⁺·(A_k·z - w\*)‖₂ = … > tol_v = …*, *… a row of A_k·z = w\* is unmet by … times its tolerance* for a row missed in its own terms, e.g. a small row next to large ones, or *objective … exceeds that of zhat*; *final verification failed: …* for the check of the returned z); with the default solvers or `solver="CLARABEL"`, this happens only after the retries (with CLARABEL, and with CLARABEL at `static_regularization_constant` = 10⁻¹²), with `solver="SCS"` after its retry on scaled bounds. z = zhat, `status["final"]` = *'fallback: \<reason\>'*, and `residual` is that of zhat. | The Step 1 estimate remains a (bounded) least-squares solution; only the selection by α is lost. Try `scale=True`, another solver (`solve(..., solver="CLARABEL")`, `"ECOS"` or the less accurate first-order `"SCS"`) or solver options passed as keyword arguments; for an unmet row, α = 1 (whose polish usually meets every row) or tighter solver tolerances. Without active bounds or signed slacks and with a diagonal `Z`, Step 2 does not change zhat, and `final=False` skips it. |

CVXPY's *UserWarning* "Solution may be inaccurate" is not passed on (see [Solvers and Verification](#solvers-and-verification)). With sd(`b`) = 0, i.e. all entries of `b` (of `b`_M for R² and the partial NRMSE) exactly equal, `solve()` issues no warning: NRMSE is *inf*, R² is *nan*, the p-values of `ttest()` are *nan* (with a *RuntimeWarning*) and for `r` > 1 the iteration stops after the second iteration (np.std of equal entries can be a rounding residue, 1.4·10⁻¹⁷ for three entries of 0.1, which is not used).

### Warnings of the Diagnostics

| Warning (*RuntimeWarning*) | Meaning | What to do |
|---|---|---|
| corr(): *N* of *k* refits failed (*reasons*) | *N* of the *k* row-deletion refits had a Step 1 that did not converge (*step1: …*) or a Step 2 fallback (*final: …*); counted in `self.rmsa_failures`. Their values are still included in the correlogram. | Interpret the affected rows with care; the causes are those of the `solve()` warnings above. |
| ttest(): *N* of *S* refits failed (*reasons*) | The same for the refits of `ttest(simulate=True)`; counted in `"failures"`. Their NRMSE values are still included in the null sample. | As above. |
| No M-block present in A; falling back to full NRMSE t-test. | `partial=True` for a model without model rows. | Use `partial=False`. |
| The NRMSE is not finite (sd(b) = 0); p-values are undefined (nan). | The observed NRMSE or a value of the null sample is *inf*, i.e. sd(`b`) = 0 (sd(`b`_M) = 0 for `partial=True`); the p-values are *nan*, and so are `mean_null` and `std_null` if the null sample is not finite. | Expected for a constant right-hand side; use `residual` instead of the normalized statistics. |
| The null NRMSE sample has zero variance; p-values are undefined (nan). | All values of the (finite) null sample are equal, e.g. for an exact fit, so no t-statistic exists. | Check the model; no test is possible. |
| cv_alpha(): α = [*…*] invalid, *N* failed fold fits (*reasons*) | Fold fits that failed also after the retry with CLARABEL; these α are excluded from the selection (`valid`, `failures`). | Inspect `failures`; the causes are those of the `solve()` warnings above. |
| cv_alpha() is not informative (*reason*); best = *…* | *reason* is one of *no M rows*, *fewer M rows (l) than folds (K)*, *final is False, α is not used*, *no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every α* (no refits are made in these four cases), *no valid α*, *one valid α* or *all α give the same predictions*. `best` is 1.0 (*nan* if no α or α = 1 itself is invalid) and `informative` is *False*. | Expected when α cannot change the estimate: keep α = 1. Otherwise, reduce `folds` or inspect `failures`. |

### Errors (*CLSPError*)

| Message | Cause and remedy |
|---|---|
| Right-hand side vector b must be provided. | `b` is missing in a fit with new `C`, `M` or (`m`, `p`). |
| At least one of C, M, m, or p must be provided. / At least one of C or M must be provided. | No specification is given and none is stored (a first `solve()` needs `C` and/or `M`, or `m` and `p` for AP (TM)). |
| Both m and p must be specified. | An AP (TM) problem without `m` or `p`; note that any `problem` string containing *'ap'* or *'tm'* selects AP (TM). |
| m = … must be divisible by i = …. / p = … must be divisible by j = …. | Group sizes that do not divide the dimensions of X. |
| m must be a positive whole number. (likewise `p`, `i`, `j`) | A dimension or group size that is not a scalar, finite, positive whole number (e.g. `m=2.9`, `0`, *np.nan*, *True*); whole floats such as `2.0` are accepted. |
| C must have … columns. | A `C` supplied to an AP (TM) problem must have `m`·`p` columns. |
| Both C and M must be provided. | A CMLS (RP) problem requires both blocks. |
| C and S must have the same number of rows: …. / C and M must have the same number of columns: …. | Non-conformable blocks. |
| M and Q must have the same number of rows: …. | A `Q` passed to `canonize()` whose rows do not match those of `M` (also a `Q` without `M`, which has 0 rows). |
| m = … and p = … do not match the … columns of C and M (x is m × p). | In a general problem, `m`·`p` (or `m` or `p` alone, a divisor) must equal the number of columns. |
| The matrix A and vector b must have the same number of rows: …. | `b` must have one entry per row of `A`: the constraint rows (for AP (TM), the totals and then the rows of a supplied `C`), then the model rows (the zeros of `zero_diagonal` are appended automatically). Checked by `canonize()` itself, so also if it is called directly. |
| b must have … rows (C and M; the … zero-diagonal rows are appended), got …. | With `zero_diagonal`, `b` holds the rows of `C` and `M` only, and the zeros are appended; a surplus entry is an error. |
| C, S, M, Q and b must be finite (no NaN or inf). | Non-finite entries in the blocks or in `b`, checked by `canonize()` (also if called directly); `solve()` checks `Z` and a new `b` for a stored `A` with the message below. |
| C must not contain masked (missing) values. (likewise `S`, `M`, `Q`, `b`, `Z`) | An *np.ma* array with masked entries, also inside a list, a tuple or an object array: `np.asarray()` would use their hidden values (a masked 99 in `b` gave x = (99, 2)). A masked array without masked entries is accepted. |
| C must be numeric, not a date or time (convert it to numbers explicitly). (likewise `S`, `M`, `Q`, `b`, `Z`) | A *datetime64* or *timedelta64* array, or a date or time (*datetime64*, *timedelta64*, *datetime.date*, *datetime.time*, *datetime.timedelta*) inside a list, a tuple or an object array, which would become its days or seconds since 1970. |
| C could not be converted to a numeric array (…). (likewise `S`, `M`, `Q`, `b`, `Z`) | A conversion method of the input (e.g. `__array__`) raised an exception, which is the cause (`__cause__`) of the *CLSPError*. |
| C must not contain itself (a cyclic list or array). (likewise `S`, `M`, `Q`, `b`, `Z`) | A list or object array that contains itself, also at a deeper level (`bad = []; bad.append(bad)`). A list repeated without a cycle (`[r, r]`) is accepted. |
| solver must be None or the name of a CVXPY solver (a string). | A `solver` passed to `solve()` that is not one string, e.g. a list or an array of names; the case does not matter (*"clarabel"*), and a name that is not installed leads to the fallback to zhat with a *RuntimeWarning*. |
| Number of refinement iterations r must be ≥ 1. | An `r` that is not a scalar, finite whole number ≥ 1 (e.g. `0`, `1.5`, `"a"`). |
| iteration_limit must be a positive whole number. | An `iteration_limit` that is not a scalar, finite whole number ≥ 1. |
| C must be a numeric array (not ragged) of finite floating-point values. / C must have at most 2 dimensions, got …. / C must be a 2-D array. (likewise `S`, `M`, `b`, `Z`; at most 1 dimension for `b`, a column or row vector is accepted) | Inputs are converted with `np.asarray(…, dtype=float64)`, so lists and tuples are accepted; a scalar `C` or `M` is read as a 1 × 1 matrix and a scalar `b` as a vector of length 1. Non-numeric, ragged or higher-dimensional inputs, and 1-D `C`, `S`, `M` or `Z` (a row or a column?) are rejected. |
| corr() requires a fitted model. / ttest() requires a fitted model. | A diagnostic called before `solve()` (for `cv_alpha()`, see below). |
| Matrix Z must be symmetric, idempotent and match the number of columns in A: …. | `Z` acts on all columns of `A` (x and the slacks of `S`), so it is (n + s) × (n + s). The message gives the expected and the actual shape, or says that a `Z` of the right shape is not symmetric and idempotent (an absolute check within `tolerance`, see `Z` in [`solve()`](#solver-method-solve)). |
| bounds must be None, a (lo, hi) pair, or a sequence of … (or 1) (lo, hi) pairs with lo ≤ hi. | Malformed `bounds`, NaN, lo > hi, lo = +∞ or hi = −∞. |
| bounds must be real, not complex. | A complex endpoint in a `bounds` pair (a Python or NumPy complex, also with a zero imaginary part). |
| bounds must be numbers within the float range. | An endpoint too large for a float (e.g. 10**400); use *None* or ±*np.inf* for an unbounded side. |
| bounds require a diagonal (0/1) Z. / scale requires a diagonal (0/1) Z. | `bounds`, `slack_sign=True` or `scale=True` combined with a non-diagonal `Z`. |
| bounds conflict with Z: a coordinate excluded by Z (Z_jj = 0) is 0, but its bounds exclude 0. | A coordinate excluded by `Z` must admit 0. |
| alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0 — use cv_alpha(). / alpha must be a single value in [0, 1], got …. | A list, tuple or array of α, or a non-numeric, non-finite or out-of-range α. |
| C, S, M, b and Z must be finite (no NaN or inf). | Non-finite entries in the inputs; they are rejected before the SVD. |
| rcond must be None, True, False or a finite number in [0, 1). / tolerance must be a finite positive number. | An invalid cutoff (e.g. *np.nan*, which would discard every singular value) or tolerance. |
| Pseudoinverse estimate zhat failed: SVD did not converge. | The SVD of `A`·`Z` failed (rare for finite inputs). |
| Pseudoinverse estimate zhat failed. | The Step 1 estimate is not finite (e.g. by overflow for extremely large entries). |
| sample_size must be an integer ≥ 2, got …. / Unsupported distribution: …. | Invalid arguments of `ttest()`. |
| cv_alpha() requires a fitted model. / alphas must be a sequence of values in [0, 1], got …. / folds must be an integer ≥ 2, got …. | Invalid use or arguments of `cv_alpha()`. |
| display must be True or False. | A `display` of `summary()` that is not *True*, *False*, 0 or 1 (e.g. *None*, *"no"*, *np.nan* or an array). |
| threshold must be a finite number. | A `threshold` of `corr()` that is not a finite real number (e.g. *np.nan*, a string or a complex number). |

## Limitations

- **Soft constraint rows.** The rows of `C` are least-squares rows like those of `M`: in an inconsistent system, they are traded off against the model rows. Individual rows may still be met exactly (Examples 1, 4 and 9). A hard-constraint mode is not implemented; the alternatives are limited:
  - exact restrictions are available only as `bounds` on x (box and sign restrictions, lo = hi to fix a value; [Quick Start](#quick-start) and Example 9);
  - a large row weight approximates a linear restriction at the cost of a larger κ(`A`) (Example 2);
  - `r` > 1 meets the constraint rows exactly only under the conditions stated in [Residual-Sign Refinement](#residual-sign-refinement-r--1), by changing the estimator (Example 7).
- **Signed slacks are not hard inequalities.** `slack_sign=True` restricts the sign of the slacks of `S`, so that an inequality row is free on its feasible side; on its infeasible side, it remains a least-squares row (Example 2).
- **Step 2 needs active bounds.** Without active `bounds` or `slack_sign` and with a diagonal `Z` (in particular `Z` = I), Step 2 returns zhat for every α (the feasible anchor, without a solver), for consistent and inconsistent systems alike; α and `cv_alpha()` then have no effect (Example 5).
- **Numerical range.** All steps use `A`_k, so ρ, `rank` and the estimate depend on the cutoff `rcond`: a discarded singular value is treated as exactly zero, even if the full system has an exact solution, and ρ is the smallest residual only within the numerical range of `A` (Example 8). `kappaA` and the sensitivity bands are computed from `A` itself.
  - The default cutoff sqrt(max(dim(`A`))·eps) grows with the number of rows (exact zero rows do not count), so duplicating rows can discard a direction near the cutoff: `C` = diag(1, 2.5·10⁻⁸) with `b` = (1, 1) gives x = (1, 4·10⁷), but the same rows stacked twice give (1, 0). Pass a numeric `rcond` to compare fits of different sizes on the same numerical range.
- **Rows of very different scales.** Blocks of `A` with no unknown in common are solved apart when their scales differ by more than 10⁶, but within a connected block the rows are met to their own terms only while their scales (|`A`|·|zhat| + |`b`|)_i differ by at most 10¹² ([Connected Blocks](#connected-blocks-and-row-scales)). Beyond that, a *RuntimeWarning* is issued, and small rows (e.g. totals of 1 in a table with totals of 10¹⁴) may be inaccurate although the status is *'optimal'* and `status["polish"]` is *True*. Within the range, a variable whose own rows differ in scale by more than about 10⁵ can still stop short of its minimizer in Step 1 (see *KKT tolerances* in [Bounds and Signed Slacks](#bounds-and-signed-slacks-bounded-variable-least-squares)).
- **Ill-conditioning is reported, not removed.** A singular value above the cutoff is kept, and the estimate inherits its sensitivity: for `M` = diag(1, 10⁻⁶), changing b₂ from 10⁻⁶ to 2·10⁻⁶ changes x₂ from 1 to 2. `rcond=1e-5` discards that direction (x₂ = 0 in both cases) at the cost of a larger residual. Step 2 selects among solutions with the same fit and does not regularize this sensitivity away; `kappaA` and the sensitivity bands show it.
- **Which minimizer.** With bounds, Step 1 returns a bounded least-squares minimizer on `A`_k: its fitted vector is unique, but zhat itself is unique only if the free columns have full column rank. The minimum-norm (bounded) least-squares solution is obtained only by Step 2 with α = 1 and `Z` = I (exact up to rounding if `status["polish"]` is *True* or the anchor is feasible, within the supported range of row scales, otherwise within the solver accuracy); other α select by the L1/L2 distance to the unbounded anchor zhat0, not by the norm of z.
- **Common rescaling and `r` > 1.** Multiplying `C`, `S`, `M` and `b` by a common factor leaves the estimate unchanged for `r` = 1 without `scale`, and with `scale=True` for α = 0 and α = 1 (tested for factors from 10⁻¹² to 10⁴, and without `scale` up to 10⁹), since the tolerances follow the scale of the problem. Two cases are not invariant:
  - *`scale=True` and 0 < α < 1*, by the definition of the Elastic Net: the scaled displacement u − u_a changes with the factor s, the L1 term by s and the squared L2 term by s², so that their relative weight depends on the units (with `C` = [[3, 2, 2, −2], [−3, 3, −3, 2]], `b` = (2, −1), 0 ≤ x ≤ 2 and α = 0.5, multiplying `C` and `b` by 0.01 moves x₁ from 0.3195 to 0.3956).
  - *`r` > 1 and `scale=False`*: the refinement block `Q` = diag(−sign(e_M)) has entries ±1 in any units, so the minimum-norm trade-off between x and the `Q` slacks depends on the units of `M` and `b` (for `C`, `M`, `b` multiplied by 10⁻⁹, x can change by the order of x itself). With `scale=True`, the columns of `Q` are equilibrated like the others, and the estimate does not depend on a common factor.
- **Units of x and 0 < α < 1.** The Elastic Net weighs the L1 distance ‖z − zhat0‖₁, which grows linearly with the magnitude of the values of x, against the squared L2 distance ‖z − zhat0‖₂², which grows quadratically. A given α in (0, 1) therefore acts differently in different units of x (e.g. a table in thousands instead of units of a currency): for large values (a small unit), every α > 0 acts nearly like Ridge, for small values (a large unit) every α < 1 nearly like Lasso. α = 0 and α = 1 select the same solution in any units, and the bounded first step does not depend on the units (its bound tolerance has no floor, see [Bounds and Signed Slacks](#bounds-and-signed-slacks-bounded-variable-least-squares)).
  - *Example.* With `C` = [[3, 2, 2, −2], [−3, 3, −3, 2]], `b` = (2, −1), 0 ≤ x ≤ 2 and α = 0.5, x₁ = 0.3956 equals the Lasso estimate, but with `b` and the bounds multiplied by 100 (x in a unit 100 times smaller), x₁/100 = 0.3502, close to the Ridge estimate 0.3492.
  - *Cross-validation.* The candidates between 0 and 1 of `cv_alpha()` are therefore comparable only within fixed units: for a 4 × 4 AP problem with x ≥ 0 and eight noisy known cells, `cv_alpha()` selected α = 0.75, 0.5 and 1 with the totals and cells in thousandths, units and thousands.
  - *Remedy.* Fix the units of the data before choosing α, or use α = 0 or α = 1.
- **Scaling.** The tolerances are relative (to the terms of each row and of each gradient component (|`A`_k|ᵀ(|`A`_k|·|z| + |`b`|))_j, the size of each unknown, the scale s_u of the unknowns and σ_max), but by default the columns are not scaled, and columns of very different magnitude are hard for both steps.
  - In 30 random bounded regression problems (`bounds=(0, None)`) for each of three ranges of column scales, spanning 10¹², 10¹⁶ and 10²⁰, the bounded Step 1 did not end with *'converged'* in 0, 8 and 9 problems, and Step 2 fell back to zhat in 1, 11 and 8 problems; with `scale=True` (or with columns rescaled to unit norm before the fit), there were no such failures. The fallbacks keep a feasible Step 1 estimate and are reported (see [Warnings and Troubleshooting](#warnings-and-troubleshooting)).
  - If no singular values are discarded, scaling does not change the (bounded) least-squares fit, but it changes the minimum-norm selection of underdetermined problems, which is then made in the scaled variables (see `scale` in [`solve()`](#solver-method-solve)).
- **Heuristic diagnostics.** None of the diagnostics has a demonstrated statistical coverage or significance level:
  - the t-tests compare the observed NRMSE with the mean of a resampled or simulated null sample (for the bootstrap, close to the observed value by construction), and their p-values are descriptive (the denominator is the Monte Carlo standard error);
  - the sensitivity bands are condition-weighted heuristics without statistical coverage;
  - the RMSA and the correlogram describe the geometry of the constraint rows and the effect of deleting them, not statistical significance;
  - the diagnostic refits that failed are counted but still included (see [Diagnostics](#diagnostics)).
- **Cross-validation assumptions.** `cv_alpha()` holds out random model rows and never constraint rows: this assumes that random row splits suit the application (blocked or forward folds for time-dependent data are not provided), and constraint rows computed from the observed `b`_M leak the held-out outcomes. Small differences between the candidates need not translate into a better estimate (Example 5).
- **Dense linear algebra and problem size.** All matrices are dense NumPy arrays, including the projector `Z` of size (n + s) × (n + s), which is stored also when it is the identity. Every solve computes an SVD of `A`·`Z` (in every refinement iteration), checks the idempotency of `Z` by the dense product `Z`·`Z` and passes `A`_k to CVXPY, so time and memory grow quickly with the number of unknowns; `corr()` (k refits), `ttest(simulate=True)` (`sample_size` refits) and `cv_alpha()` (`len(alphas)`·`folds` refits) multiply the cost.

**Timings.** Indicative timings of `solve()` with `bounds=(0, None)` and `final=True` (α = 1, OSQP) for AP (TM) problems with inconsistent row and column sums of a random non-negative X (about 30 % empty cells, column sums scaled by 1.05) and m noisy known cells as model rows, median of 5 runs (2 for 80 × 80; `corr()`: one run) on an Apple-silicon (arm64) Mac with Python 3.12; all fits converged without fallbacks. The figures are indicative only and vary between runs by about 10 %:

| X | n | `A` | `solve()` | memory of `Z` | `corr()` |
|---|---|---|---|---|---|
| 10 × 10 | 100 | 30 × 100 | 0.006 s | 0.08 MB | 0.08 s (20 refits) |
| 20 × 20 | 400 | 60 × 400 | 0.03 s | 1.3 MB | 1.7 s (40 refits) |
| 40 × 40 | 1,600 | 120 × 1,600 | 0.3 s | 20 MB | 26 s (80 refits) |
| 80 × 80 | 6,400 | 240 × 6,400 | 4 s | 328 MB | not measured |

## Citing

If you use CLSP in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`clsp.__version__`):

pyclsp, version 5.1.0: Modular Two-Step Convex Optimization Estimator for Ill-Posed Problems [Python package]. [https://github.com/econcz/pyclsp](https://github.com/econcz/pyclsp)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@software{pyclsp,
  title   = {pyclsp: Modular Two-Step Convex Optimization Estimator for
             Ill-Posed Problems},
  version = {5.1.0},
  url     = {https://github.com/econcz/pyclsp}
}
```

## Acknowledgements

The preparation of versions 5.0.0, 5.0.1 and 5.1.0 — code changes, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](https://github.com/econcz/pyclsp/blob/main/LICENSE) file.
