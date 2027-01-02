# ADR-0740: Whole loops of iterative methods in compiled code

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0367, ADR-0454, ADR-0738

## Context

Conjugate gradients and GMRES call an operator, then form a few sums over vectors. With a kernel for the product the vectors still became lists of Python several times in every step. A
system with 1,600 unknowns took 36 ms with conjugate gradients, and one with 900 unknowns 146 ms with GMRES. The incomplete factors that serve as preconditioners ran in Python.

## Decision

1. **An operator says what a compiled loop needs of it.** `_loop_parts` returns the kind and the arrays: rows or columns of a sparse matrix, a dense matrix, the diagonal of a Jacobi
   preconditioner, the factors of incomplete LU and Cholesky. All other operators return nothing, and the loop of Python runs as before.
2. **A product of the user is never passed over.** Only the classes of the library itself hand over arrays. A class that inherits from one of them may have another product, and so may an object whose
   `matvec` was replaced. For both the loop of Python runs.
3. **Two functions hold the steps**: `_conjugate_steps` for conjugate gradients with and without a preconditioner, and `_arnoldi_steps` for one cycle of GMRES in all of its variants. They are
   the definition, and each has a kernel. Everything around them stays in Python: checks of the arguments, restarts, verified residuals, callbacks, and the report.
4. **Counts stay right.** A compiled loop does not call the operators, so the counters are told how many products it made. This holds for counters that the caller has put around an operator, and for
   the number of applications that a preconditioner keeps.
5. **The direction of a step is formed when the step begins.** Until now conjugate gradients applied the preconditioner once more after the last step that was allowed, for a direction that nobody
   used.
6. Incomplete factors are formed and applied by kernels as well.

## Evidence

| Case | Before | Now | Gain | Before, no kernels | Now, no kernels | Gain |
|---|---:|---:|---:|---:|---:|---:|
| `sparse/conjugate_gradient_1600` | 37.4 ms | 1.31 ms | 29 | 118 ms | 95 ms | 1.2 |
| `sparse/minimal_residual_900` | 119 ms | 3.84 ms | 31 | 148 ms | 148 ms | 1.0 |

- 12,000 random systems with all options, kinds of operators and preconditioners, callbacks, limits and scales: the kernels return the bits of the Python functions. 1,500 of them were compared with the
  code before this change. All results are the same, except for the application of the preconditioner that is no longer made.
- The residuals of 60 systems are formed in rational arithmetic.
- Nine planted errors in C are found.

## Consequences

- `preconditioner_applications` is smaller by one if conjugate gradients stop at `max_iterations`. A preconditioner that is not positive definite is noticed one step later in this case, or not at all if the
  limit comes first.
- With a callback every step is a call of its own and reads the matrix again. This is three times as fast as before, not 29 times.
- Operators that are functions, sums or products of operators, and the methods for least squares and MINRES, still have their loops in Python.
