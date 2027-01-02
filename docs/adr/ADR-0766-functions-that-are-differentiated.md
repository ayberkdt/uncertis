# ADR-0766: Functions of the user that the library differentiates

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0721, ADR-0734, ADR-0741

## Context

Many methods differentiate a function of the user by dual numbers, by the reverse mode or by power series: samplers, variational fits, the approximation of Laplace, the propagation of uncertainty, reliability, adjoint gradients, data assimilation, filters, control, geometry and calibrations. Three things went wrong there.

- The slowest example of the repository gained nothing from all records and kernels. Its model has a half-Cauchy law of its own, written with `math`. Such a function refuses numbers with derivatives. So the sampler took differences: 21 runs of the model for one gradient.
- About thirty methods refused a function with `math` with an error, although `with_admath` can make a copy that they accept.
- A function that finds a root by halving an interval was differentiated without a word. The numbers on the way are constants. The value is right, and the derivative lacks the root. `propagate_gum` returned a standard uncertainty of 0.0010 instead of 0.0250. `laplace_approximation` stopped at its start, with `converged=True`, a mode of 3.00 instead of 2.76 and a variance of 1.00 instead of 0.46. `form_hlrf(gradient="auto")` returned a probability of failure of 0.101 instead of 0.125, also with `converged=True`.

## Decision

1. **One class stands for a function that is differentiated.** `Differentiated(function)` is called like the function. All methods that differentiate a function of the user go through it:
   - statistics: the evaluators of gradients, the approximation of Laplace, calibration, the score of a Langevin sampler, divergences of velocities, moving boundaries of first passage times;
   - uncertainty: `propagate_gum`, `implicit_propagation`, `linearization_table`, derivative-based sensitivities, active subspaces, the search for a design point, recorded models, networks that are fitted to equations;
   - equations: sensitivities and adjoints of ordinary differential equations with their events, resets, jumps and costs, integrators with exponentials, flows as power series, implicit functions, weak forms, functions of matrices;
   - dynamics: 4D-Var, extended Kalman filters and their score, filters on groups, derivatives of state-space models, safety filters, brackets of vector fields, steering, optimal control, generators and moments of flows;
   - geometry and optimization: maps, metrics, fields, forms and connections, sparse derivatives, the callbacks for least squares, and recorded functions.
2. **A copy takes the place of a function that refuses.** After a `TypeError` the copy with `admath` is called, and from then on for all numbers with derivatives. It is made for every use, so it sees global names as they are. If the copy fails too, the error of the function is raised, for floats if there is one. `with_admath` also reaches a function of the user that a function of this library holds in one of its cells.
3. **The value of a copy is compared once.** A function may ask for the type of its argument and go another way.
4. **Derivatives are compared after many decisions.** Dual numbers and variables of the reverse mode count how often they are compared. After the first call with more than eight of these decisions, the derivatives at this point are compared with quotients of the function (EQ-AD-CONFIRM-001). A search with fewer decisions finds one of some hundred numbers, and the function is then really constant between its steps.
5. **A derivative that is refuted counts as one that does not exist.** `LostDerivativeError` is an `AutodiffUnsupportedError`. Options with a fallback take differences and name the reason. All others raise the error, which names the input and both slopes. Recorded functions and recorded models compare themselves, and nobody does it again.
6. **Programs look inside.** A probabilistic program runs a copy of its model, and of the density of a law that does not belong to this library, for numbers with derivatives. `ppl.condition` keeps the model as an argument, so that the copy reaches it.
7. **`gradient="auto"` of a sampler stays with differences for a function with `math`.** The forward mode of a copy takes three to five times as long. The reason names `"recorded"` and `"reverse"`, which differentiate the copy. `laplace_approximation` takes differences for the search and the exact Hessian of the copy at the mode.
8. **`trace_program` records a copy too.** It refuses decisions, so no derivative can be lost there.

## Evidence

| Task | Before | Now | Now, without kernels |
|---|---:|---:|---:|
| Eight schools with a half-Cauchy law written with `math`, 2 x 600 iterations | 9.3 s | 0.018 s | 0.24 s |
| Decay with 30 data, model written with `math`, 2 x 400 iterations | 3.2 s | 0.024 s | 0.25 s |
| The same as a density, 300 iterations without U-turns, `"recorded"` | refused | 0.025 s | 0.40 s |
| `laplace_approximation` of this density | 2.2 ms | 3.9 ms | 3.9 ms |

- The draws are those of the same function written with `admath`, in every bit. The approximation of Laplace takes longer, because the Hessian is exact now; the relative error of the covariance was `4e-8`.
- Of 10,000 random functions with exact derivatives 55 are refused. All of them have an input that is zero and measured in a unit below 0.01, and change over two very different distances. Of 4,639 functions with a search that provides more than 1.5 percent of a slope, 4,417 are found.
- Kinks at the point, tables that are searched in a loop, sorted numbers, iterations by Newton's method and functions beside a wall are accepted.
- The class costs 0.11 microseconds per call. The comparison takes one run of the forward mode and six calls for each input, up to 64 inputs, and happens once.
- `tests/test_math_everywhere.py` calls 19 methods with the same function written with `math` and with `admath`, and the results are equal in every bit. Before, all 19 refused `math`. With a bisection in the function, 14 of the methods returned a result without a word.
- The stiff solver iterates with the derivative, so a wrong one costs steps and no digits. A bisection in an equation with the rate 1,000 took 34,065 evaluations. With differences it takes 997, and the exact derivative takes 944.
- To find the places, the 107 test modules that use `admath` were run with `math` under that name. What still refuses are the functions that differentiate on request, sensitivities with `gradient="auto"`, which take differences, functions behind attributes of objects, and enclosures.
- Eleven mutants are found.

## Consequences

- Functions and models may be written with `math` wherever the library differentiates them. A method of an object that uses `math` is not reached, and an array of the language C takes no such numbers. These are refused as before. So are functions that are evaluated on intervals, Taylor models or tensor trains to prove a bound: no derivative is taken there, and they need `admath`.
- The comparison is a test at one point and no proof. A search that is not reached there, or that provides less than one percent of a slope, is not seen. `gradient`, `jacobian` and the other functions that differentiate on request compare nothing.
- The counts of a method contain the calls of the comparison where the method counts calls of the function. The counts of right-hand sides in adjoint sweeps do not.
- A model with `math` is now recorded by default in a program, so it has to depend on its data alone, as ADR-0734 says.
