# ADR-0727: Fits and difference Jacobians in compiled code

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0478, ADR-0697, ADR-0711, ADR-0719, ADR-0721

## Context

`least_squares` with recorded residuals took 0.87 ms for a curve with four parameters and 60 points. The 72
evaluations of the record are 0.26 ms of this. The rest was Python around it: for every point of a difference
quotient a call, a check and a copy, and for every trial step a dozen loops over vectors with four entries.

A second case of the same kind is an integration that ends at an event, with functions that are not recorded.

## Decision

1. **A Jacobian is formed from one request.** Where a function takes many points, `central_jacobian` asks for
   both sides of all coordinates together and forms the rows of the matrix in one kernel, as `central_gradient`
   does since ADR-0721. If one of the outcomes is an error, no vector of finite floats or a vector of another
   length, the general way goes on with the outcomes that are there. No point is evaluated twice.
2. **`RecordedFunction.outcomes`** returns values and errors at many points. So a recorded function answers such
   a request without a return to Python between the points. A `RecordingError` ends it, because it says
   something about all values.
3. **A record forms all differences around a point itself.** The points differ
   from their centre in one coordinate, so a function such as `exp` is called again only where its argument
   depends on that coordinate ([EQ-AD-REPLAY-002]). It answers `None` where the record does not hold at all
   points, where a comparison with the function is due, and without kernels. Then the request of number 1 is
   made.
4. **The numbers of a fit have kernels**: the norms of the columns, the cosines and the triangle of a Jacobian
   in one pass, and the trial step with the search for its damping. The system at a point is formed once, also
   for the check at the end. The definitions stay the Python functions of `nonlinear_least_squares`.
5. **A column or a residual whose norm exceeds `2^1021` ends a fit without convergence.** See "What was found".
6. **Loops around functions that are not recorded stay in Python.** The target for them is missed; see below.

## Consequences

`least_squares` is two to three times as fast for recorded residuals, and 3.4 times in the case above. Fits with
other residuals gain what the loop around them costs. Results, messages and counts of evaluations are the same,
bit by bit, apart from number 5.

| Points, parameters | Before | After |
| --- | --- | --- |
| 20, 2 | 0.21 ms | 0.09 ms |
| 60, 4 | 1.05 ms | 0.37 ms |
| 500, 6 | 25.4 ms | 9.3 ms |
| 300, 20 | 83.5 ms | 40.2 ms |

The table is for sums of exponentials, recorded, on one core. The best of three rounds is given.

## What was found

A column of the Jacobian whose norm is no longer a finite float was divided by infinity, had the cosine zero,
and counted as orthogonal to the residuals. So `least_squares` returned its start with `converged=True`. It
needs entries near `1e307`, which a wrong unit in a `jacobian` of the user can give. The fit now ends with
`converged=False` and says that the Jacobian is too large. The same holds for a residual. The limit is `2^1021`
and not the largest float, because the reflections form numbers up to three times as large as the norms.

## Evidence

- `loops/recorded_fit`: 0.87 ms before, 0.26 ms after. The target was a factor of three.
- 24,000 whole fits return the same text as the code before, with and without kernels: sums of exponentials,
  dependent parameters, plateaus, kinks, steps outside of a domain, limits of iterations, and Jacobians of the
  user with errors, zeros and infinite entries. Each run compares all fields of the result, with the message and
  the number of evaluations.
- The five kernels agree with their Python functions for 80,000 random arguments each, and for spoiled ones
  (`tests/test_kernels.py`).
- `tests/test_recorded_points.py` compares them with quotients of single calls for random functions with
  branches, for up to 70 inputs, and at a centre that has no value itself.
- For the Jacobian of the case above the C library is called 180 times for `exp` and 180 times for `cos`, and
  not 480 times each. A library that was put in front of it counted them.
- `tests/test_many_points.py` compares Jacobians from one request with those of single calls: ordinary vectors,
  lists, whole numbers, missing values, errors at one side and at both, and vectors that change their length.
- Thirteen planted errors in the C files and eight mutants of the Python code are found by the tests.

## The target that was missed

`loops/plain_fall`, an integration to an event with two short Python functions, was to become 1.8 times as fast.
It did not change. Of its 1.70 ms the two functions themselves take 0.71. A loop in C that only makes the lists
of numbers that it hands to them, and performs the same calls, takes 0.85 ms. The target was 0.91 ms, and so
just within reach for functions as short as these; for all others the gain is smaller.

Such a loop would also have to do what Python does if a function changes the list that it gets, returns the same
list again, returns fractions or numbers of `numpy`, or raises. It would be a second definition of the
integrator, for a gain that a record exceeds: with `recorded(...)` the same fall takes 0.31 ms. That was not
done.

## Alternatives

- **Exact Jacobians from the record.** The reverse mode would need no steps. It returns other numbers than the
  differences, so it is a choice of the caller, who can pass `jacobian`.
- **The whole fit in one kernel.** The loop has nine ways to end, each with a message and checks that call the
  residuals again. In C they would have to be kept in step with Python, and the time is spent elsewhere.
- **Sharing sums and products too.** The question whether a number is shared takes longer than an addition at 16 points.
