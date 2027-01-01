# How Do You Get the Same Digits in Less Time?

A faster program is often a slightly different program: it adds in another order, and the last digits change. Then every result has to be looked at again. This library keeps the two apart. Everything on this page makes a computation faster, and nothing on it changes a digit:

- record the functions that you hand to the library,
- give the library the whole work at once,
- keep what does not change from one call to the next,
- build the compiled kernels, and
- check that the digits stay the same, on your machine and for your data.

The decisions are recorded in [ADR-0699](../adr/ADR-0699-the-same-bits-in-less-python.md) to [ADR-0767](../adr/ADR-0767-numbers-with-derivatives-are-no-keys.md), the measurements in
[research/computing-core](../research/computing-core/README.md).

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/times-as-fast-dark.png"><img alt="For eleven kinds of work two marks on a logarithmic scale show how many times as fast it is than before, in Python alone and with compiled kernels" src="../images/guides/times-as-fast.png"></picture>

*The present code against the code before this work, for the same digits. In Python alone a recorded formula is 14 times as fast, and an inverse that solves for all its right-hand sides together is 11 times as fast. With the compiled kernels of section 3 the inverse is 688 times as fast and a linear system with 30 unknowns 109 times. A derivative that is not recorded gains nothing.*

## 1. Where does the time go?

A processor multiplies two numbers in less than a nanosecond. Python needs 30 to 50 nanoseconds to find the two numbers and to store the result. So the arithmetic is almost free, and what counts is how often Python has to do something.

Derivatives show it best. `gradient(f, x)` calls `f` with objects that carry a value and its derivatives, and every operation makes a new object. If the derivatives are needed at many points, the function can be recorded once. The recorded program is a list of operations on plain numbers. After thirty evaluations it becomes one function of its own, and with compiled kernels one loop:

```python
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program

def drag(x):
    speed, density = x
    return 0.5 * density * speed**2 * (1.0 + 0.2 * admath.exp(-speed / 300.0))

program = trace_program(drag, 2)
points = [(200.0 + k, 1.2 - 0.001 * k) for k in range(100)]
print(all(program.evaluate(p) == (drag(p),) for p in points))
print(*(f"{v:.6f}" for v in program.jacobian().evaluate(points[0])))
```

```text
True
256.429348 22053.668476
```

One gradient of this function takes 13 microseconds with `gradient` and 0.6 with the recorded program, or 0.3 with the kernels. A Hessian takes 54, 0.9 and 0.3. The recording costs as much as eleven gradients. For the value alone it does not pay: Python calls `drag` itself in 0.2 microseconds.

`trace_program` refuses a function with an `if` that depends on the numbers, because its list has only one branch.

### Your own functions, also with branches

`recorded` goes further. It writes down the comparisons too, and makes one list for every way through the function ([ADR-0715](../adr/ADR-0715-recorded-functions.md)). The loss of pressure in a pipe is an example, with one law for slow flow and another one for fast flow:

```python
from uncertis.numerics import recorded, reverse_value_and_gradient

def pressure_loss(x):
    speed, viscosity = x
    reynolds = speed * 0.05 / viscosity
    if reynolds < 2300.0:
        factor = 64.0 / reynolds
    else:
        factor = 0.3164 * reynolds**-0.25
    return factor * speed * speed

loss = recorded(pressure_loss, 2)
points = [(0.01 * k, 1e-6) for k in range(1, 101)]
print(all(loss(p) == pressure_loss(p) for p in points))
print(loss.value_and_gradient(points[50]) == reverse_value_and_gradient(pressure_loss, points[50]))
print(loss.report().paths)
```

```text
True
True
2
```

`loss` can be used where `pressure_loss` was used. In a sampler the option `gradient="recorded"` does the same for a log density, which may use `math`, and the whole chain runs in compiled code then. Probabilistic programs do this by themselves ([ADR-0734](../adr/ADR-0734-chains-in-compiled-code.md)). `integrate_fixed_step` and `integrate_to_event` run all steps in compiled code if their right-hand side is recorded. `least_squares` and the other methods that form differences ask a recorded function for all of them at once. The points differ from each other in one coordinate, so a function such as `exp` is called again only where its argument has changed ([ADR-0727](../adr/ADR-0727-fits-in-compiled-code.md)).

A record cannot know whether a function reads a clock, a random number or a list that changes. So the function is called with plain numbers as well before a record is kept, and again after 1, 2, 4, 8, ... uses. If the first call returns something else, there is no record. If a later one does, `RecordingError` says so.

One thing has no derivative, recorded or not: the result of a search that is steered by comparisons, such as a bisection. The numbers on the way are constants. Methods of the library that differentiate your function notice it and say so ([ADR-0766](../adr/ADR-0766-functions-that-are-differentiated.md)), or take differences. Newton's method in the place of the bisection has a derivative.

### Your models

An uncertainty study runs one model at thousands of points. `model.recorded()` returns the same model with a record of its function, which may use `math` and may call other functions of yours ([ADR-0721](../adr/ADR-0721-recorded-models.md)):

```python
import math
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.propagation import propagate

def orbit(p):
    motion = math.sqrt(398600.4418 / p["a"] ** 3)
    drift = -1.5 * motion * 1.08263e-3 * (6378.137 / p["a"]) ** 2
    return {"node": math.degrees(drift * math.cos(math.radians(p["i"]))) * 86400.0}

inputs = JointInput((RandomInput("a", Normal(7000.0, 20.0)), RandomInput("i", Uniform(97.0, 98.0))))
model = ProbabilisticModel(inputs, orbit, (QuantityOfInterest("node", "node drift", unit="deg/day"),))
quick = model.recorded()
print(propagate(quick, 5000, seed=1).outputs == propagate(model, 5000, seed=1).outputs)
print(quick.evaluations)
```

```text
True
5000
```

The function itself was called 13 times, to make the record and to compare it (`quick.model.report()` tells). Without the kernels of section 3 it is run as it is. Sensitivity and reliability methods take `quick` as well.

## 2. What can be kept?

Many methods first look at a structure and then at the numbers. If the structure stays, the first part can be kept. The factor of a sparse matrix is an example: which places are filled depends only on the pattern.

```python
from uncertis.numerics.linalg.sparse import sparse_poisson_2d
from uncertis.numerics.linalg.sparse_factorization import sparse_cholesky, symbolic_cholesky

grid = sparse_poisson_2d(20)
pattern = symbolic_cholesky(grid)
for stiffness in (1.0, 2.5):
    factor = sparse_cholesky(grid.scale(stiffness), symbolic=pattern)
    print(factor.status, factor.nnz, f"{sum(factor.solve([1.0] * 400)):.6f}")
```

```text
converged 5910 6784.837316
converged 5910 2713.934926
```

One matrix may also meet many right-hand sides. `lu_solve_many` eliminates it once; every solution has the digits of a call of its own ([ADR-0710](../adr/ADR-0710-one-matrix-and-many-right-hand-sides.md)). For the inverse of this matrix it takes a tenth of the time:

```python
from uncertis.numerics.linalg import identity, lu_solve, lu_solve_many

matrix = [[1.0 / (i + j + 1) + float(i == j) for j in range(30)] for i in range(30)]
columns = lu_solve_many(matrix, identity(30))
print(columns == tuple(lu_solve(matrix, side) for side in identity(30)))
```

```text
True
```

`solve_lower_many` and `cholesky_solve_many` do the same for a triangle and for a factor of Cholesky.

The same holds for transforms: `plan_fft(n)` keeps the roots of unity, and `convolve` remembers which lengths it has found best. Lists should be handed over as a whole: `ExactMoments.extend(values)` needs a quarter of the time of one `push` per value, and a sixtieth with the kernels of the next section.

Your own functions may save memory too. A right-hand side can write into one list and return this list at every call. The library copies what it needs later ([ADR-0709](../adr/ADR-0709-results-of-users-are-copied.md)).

### What if the points do not fit into memory?

`propagate` keeps every point, and a million points of a model with six inputs take 770 MB. `propagate_streaming` keeps sums and counts instead ([ADR-0722](../adr/ADR-0722-studies-in-constant-memory.md)). The mean and the variance come from exact sums. For the quantiles it counts how many outputs lie in each of some thousand narrow bins:

```python
from uncertis.uq.propagation import propagate_streaming

study = propagate_streaming(quick, 200_000, seed=1, thresholds={"node": [1.0]})
node = study["node"]
print(f"{node.mean:.4f} +- {node.standard_error:.4f}")
print("99 % quantile between", *(f"{x:.4f}" for x in node.quantile(0.99)))
print("above 1.0:", node.exceedance(1.0).events)
```

```text
0.9392 +- 0.0001
99 % quantile between 1.0088 1.0098
above 1.0: 7629
```

With a record and the kernels of the next section a hundred million points of the beam in our benchmarks take 20 seconds and 34 MB. All that is kept are integers, so the result has the same digits for every number of threads or processes (`executor=...`). A study can also go on later or on another computer: `first=200_000` starts behind these points, and `merge` puts both parts together.

## 3. What do the compiled kernels do?

The inner loops can run in compiled code. The default installation has none; with a C compiler they are built on request:

```bash
UNCERTIS_COMPILED=1 python -m pip install "uncertis @ git+https://github.com/ayberkdt/uncertis.git"
```

[native/README.md](../../native/README.md) names the compiler for Linux, macOS and Windows and says what was tested on which of them. Nothing has to be called differently. `kernel_report()` says whether they are used, and why not if they are not. Typical gains against the same function in Python:

| Work | Gain |
|---|---:|
| Linear system with 30 unknowns | 96 |
| Eigenvalues of a symmetric 30 by 30 matrix | 89 |
| Conjugate gradients for a sparse system with 1,600 unknowns | 61 |
| Exponential of a 24 by 24 matrix | 61 |
| Eigenvalues and vectors of a general 24 by 24 matrix | 58 |
| Product of two 30 by 30 matrices | 46 |
| Fourier transform of 1,000 numbers | 46 |
| Stiff equation with a recorded right-hand side | 45 |
| Quantiles of a gamma law | 32 |
| Bootstrap interval for a variance | 21 |
| Fit of a Gaussian process to 30 points | 16 |
| 4,000 runs of a recorded model with six inputs | 14 |
| Chain without U-turns for a recorded density | 13 |
| Factor of a sparse matrix with 1,600 unknowns | 12 |
| Fit of a curve with recorded residuals | 8 |
| Kalman filter with 6 states | 4.2 |
| Recorded program with 178 operations | 3.1 |

Work that is spread over many small Python functions gains little, unless these functions are recorded (section 1).

Your numbers may come in tuples, in lists or in arrays of NumPy, and whole numbers are fine as well: a kernel reads all of them, and so do the functions without one. A model of yours may return an array. The results are floats of Python in tuples. If you need an array, make one of the result. Masked arrays and the class `numpy.matrix` are left to the Python functions, because a loop over them gives something else than numbers.

A kernel is not a second version of the method. It returns what the Python function returns, in every bit, or it steps aside and the Python function runs. How is that possible for a sum, which depends on the order of its terms? Most inner products of the library are formed with `math.fsum`: the exact sum, rounded once. That number does not depend on the order, so a kernel may add eight terms at a time, as long as it knows that the last digit is right [EQ-LINALG-EXACT-001].

## 4. Do you have to believe that?

No. In the mode `check` both versions run, and every bit is compared:

```python
from uncertis.core import use_kernels
from uncertis.numerics.linalg.dense import lu_solve

matrix = [[1.0 / (i + j + 1) for j in range(8)] for i in range(8)]
with use_kernels("check"):
    checked = lu_solve(matrix, [1.0] * 8)
with use_kernels("off"):
    in_python = lu_solve(matrix, [1.0] * 8)
print(checked == in_python)
```

```text
True
```

A difference would raise `KernelMismatchError`. The environment variable `UNCERTIS_KERNELS=check` does the same for a whole program. It takes a little longer than Python alone.

`kernel_report().calls` counts for every function how many calls its kernel has answered and how many it has passed on. If a kernel passes on many calls, look at the types: it answers for floats, whole numbers and numbers of NumPy in lists, tuples and arrays. Fractions and masked arrays go to Python, and so do infinite and missing numbers.

## 5. What if the processor does not round as assumed?

Bounds that the library calls proved rest on rules about rounding: to the nearest number, and without dropping very small ones. A library that was compiled for speed can switch that off for a whole thread when it is loaded, and nothing tells you. The functions of `numerics.verified` check it and refuse to return a proof then. You can ask as well:

```python
from uncertis.core import check_arithmetic

report = check_arithmetic()
print(report.sound, report.violations)
```

```text
True ()
```

## What this does not do

- The digits are the same on one type of machine. The functions `exp`, `log` and `sin` come from the C library of the system, and another one may return another last digit.
- One call of a kernel uses one processor. `TaylorFlow.final_states` takes several with `workers`, and independent runs are spread over several with [`run_blocks`](engineering-infrastructure.md), whose result does not depend on their number. On a Python without the global lock (3.14t) the threads of a program use the kernels at the same time ([ADR-0717](../adr/ADR-0717-other-systems-and-no-global-lock.md)).
- For large dense matrices a tuned library is faster. `set_backend("numpy")` uses it, with other last digits.

## Common pitfalls

- **Fractions in a matrix.** One `Fraction` sends the whole matrix to Python. The result is right, only slower. Convert the data once, with `float`, where it is read.
- **A loop around a function for one vector.** Every call costs about 80 nanoseconds before it does anything, and every call reads the matrix again. Use the functions for matrices and for many right-hand sides.
- **Times that were taken in the mode `check`.** Both versions run there. Measure in the mode `on`.
- **An old module after an update.** In a checkout whose C files have changed the old module is not used. `kernel_report().reason` says so; build it again.
- **Recording a function for its values without the kernels.** On plain numbers the function itself is as fast then. A recording pays for derivatives, for enclosures with intervals and for Taylor series, and only from some ten evaluations on. With the kernels it pays for values too, from some ten operations on.
- **A function that counts its own calls.** While a record is used, the function is not called.
