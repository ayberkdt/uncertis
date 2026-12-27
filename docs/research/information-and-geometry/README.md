# Information theory, differential geometry and gaps of the core: audit, order of work and acceptance targets

Written on 2026-12-26 against the branch `fix-main-ci` at `aebd5ab7`, **before** any code of
this branch. The targets in section 4 were fixed before the first measurement. If a target is
missed, the report in [verification.md](verification.md) says so; the number here is not
changed.

## 1. What exists

All 1,318 source files were searched with several words for every topic. The class of every
method: **1** already there, **2** partly there, **3** the mathematics is there and the method
is not, **4** missing.

### Information theory

| Method | Class | What was found |
|---|---|---|
| Entropy, mutual information, divergences of finite laws | 1 | `stats.information`, for two variables |
| Closed forms for normal and other laws, optimal transport | 1 | `stats.information` |
| Entropy and mutual information from samples | 2 | two estimators for continuous data; nothing for counts, nothing with a condition |
| Maximum entropy on an interval | 1 | `stats.distributions.maximum_entropy`; nothing for finite tables |
| Information that several variables share | 4 | one nested estimator inside a design criterion |
| Channel capacity, rate and distortion | 4 | nothing |
| Description length, universal prediction of sequences | 4 | nothing; the choice of models uses AIC, BIC and cross-validation |
| Limits for tests and estimators | 2 | the Cramér-Rao bound; nothing for finite samples, for tests with several hypotheses, or for laws without a derivative |
| Information that a control loop needs | 4 | nothing |

### Differential geometry

| Method | Class | What was found |
|---|---|---|
| Tensors, forms, metrics, curvature, geodesics, transport | 1 | `numerics.geometry` |
| Curves: curvature, torsion, frames | 4 | nothing |
| Surfaces inside a space: second form, principal curvatures | 2 | the principal curvatures of a limit state inside SORM |
| Deviation of geodesics, conjugate points | 4 | nothing; `logarithm` finds a geodesic and does not say whether it can be the shortest |
| Connections without a metric, holonomy, geometric phases | 4 | nothing |
| Statistical manifolds | 2 | Fisher matrices and distances of one-parameter laws and of the normal law of one variable |
| Surfaces made of triangles | 4 | nothing |
| Random fields on curved surfaces | 4 | random fields on intervals and boxes |

### Core

| Method | Class | What was found |
|---|---|---|
| Stiff differential equations | 2 | an exponential method for large semi-linear systems in `numerics.spectral`. The adaptive explicit pair in `inverse` did not finish the problem of Robertson up to the time 10,000 within 60 s |
| Equations with algebraic constraints | 4 | nothing |
| Fatigue and crack growth | 4 | nothing in `engineering.reliability` |
| Hidden Markov models, point processes | 4 | finite chains inside probabilistic programs |
| Several objectives, integer variables, evolution strategies | 4 | nothing |
| Gaussian processes with thousands of points | 4 | the exact method; 800 points take 48 s with NumPy |

## 2. What depends on what

```text
convex duality ──┬── capacity ── cost of inputs ── error of codes, best quantizer
                 ├── rate and distortion ── information for control
                 ├── shared and joint information of several variables
                 └── projections and tables with given margins

Fisher metric ──┬── volume of a model ── description length
                ├── two dual connections ── projections of models, statistical curvature
                └── distance of normal laws

metric and geodesics ──┬── Jacobi fields ── conjugate points
                       ├── second form ── curvature of level sets ── confidence bands (tubes)
                       └── connections ── holonomy ── turning a body without a torque

triangles ── Laplacian ──┬── distances, harmonic fields
                         └── random fields on surfaces

implicit Runge-Kutta ── events ── constraints ── sensitivities
```

## 3. Order of work

1. Capacity, rate and distortion, description length.
2. Several variables, limits, projections, information for control.
3. Curves, surfaces inside a space, Jacobi fields, connections and holonomy, confidence bands.
4. Statistical manifolds, nonlinearity of a regression, limits of a model.
5. Surfaces made of triangles and random fields on them.
6. The stiff solver.
7. The other gaps of the core, in the order fatigue, hidden Markov models and point processes,
   optimization, Gaussian processes, as far as steps 1 to 6 leave room.

A part that is not finished is named as such in the report.

## 4. Targets, fixed in advance

"Reference" means a computation that shares no code with the method: closed forms, exact
enumeration, 30 or more digits with another library, or a different algorithm.

### Information theory

| Class of problem | Target |
|---|---|
| Capacity of finite channels | The distance of the two bounds is at most `1e-9` nats in 500 random channels with 2 to 12 inputs and outputs. No reference value lies outside. Closed forms of at least eight families |
| Capacity with a cost of the inputs | The same for 200 random problems with budgets below and above the cost of the free optimum |
| Rate and distortion | The distance of the two bounds is at most `1e-8` nats for 300 random sources; closed forms lie inside |
| Error of codes of finite length | The mean error of random codes, enumerated or simulated, is never above the bound |
| Best quantizer for two inputs | The same information as an exhaustive search in 200 random channels |
| Description length | Equal to the enumeration in rational numbers for up to 12 observations and 5 classes; the weight of context trees equals the sum over all trees up to the depth 3 |
| Histogram with the shortest description | Equal to an exhaustive search in 100 small samples |
| Several variables | Chain rules within `1e-12`. Shared, unique and joint information: distance of the bounds at most `1e-7` nats for 200 random laws, and the known answers of eight logical gates |
| Conditional information from samples | Within three standard errors of the exact value in five normal examples with 1,000 points; the size of the permutation test lies in the 99 % interval of the binomial law for 500 samples without dependence |
| Limits | In 300 random pairs of laws the exact error, by enumeration, lies between the bounds. No estimator of a list of six falls below a lower bound by more than four standard errors |
| Projections | Constraints within `1e-12`, distance of the bounds at most `1e-12` in 300 random problems. Constraints without a solution are reported with a proof in all of 100 cases |
| Information for control | The scalar closed form within `1e-12`. For 100 random systems the constructed sensor, filter and regulator reach the promised cost and information within `1e-8` |

### Differential geometry

| Class of problem | Target |
|---|---|
| Curves | Curvatures within `1e-11` of the reference, relative, for 200 random curves in three to five dimensions; a curve is found again from its curvatures within `1e-9` |
| Surfaces inside a space | The equation of Gauss holds within `1e-10`, relative, for 200 random surfaces in three to five dimensions |
| Jacobi fields | Conjugate points of spheres and products of spheres within `1e-10`. No geodesic that is called "not the shortest" is the shortest in 200 random cases on an ellipsoid |
| Holonomy | The angle after a closed loop equals the integral of the curvature within `1e-9` for 100 loops in five geometries |
| Turning a body without a torque | The angular momentum of the motion is zero within `1e-12`; the attitude agrees with a simulation of the parts within `1e-8` |
| Confidence bands | In simulations with 100,000 samples the coverage is never below the nominal value by more than three standard errors, for six designs; the band is narrower than that of Scheffé in every one |
| Statistical manifolds | Known curvatures of five families within `1e-9`. Distances of normal laws of several variables agree with integrated geodesics within `1e-7` for 100 pairs |
| Nonlinearity of a regression (added after step 3) | The intrinsic curvature does not change with the choice of the parameters, within `1e-10`, for 100 random models. The largest curvature is not below that of a search with 100,000 directions. The predicted bias of the estimates agrees with simulations within four standard errors in five models |
| Limits of a model (added after step 3) | In five models whose limits are known by hand the way along the weakest direction ends in one of them, and the parameters that grow without bound are named correctly. The width agrees with a reference integration within `1e-6` |
| Surfaces made of triangles | The sum of the angle defects is `2 pi chi` within `1e-10`. The eigenvalues of the sphere converge with an observed order between 1.8 and 2.2. Distances agree with an exhaustive unfolding on 100 small surfaces within `1e-9` |
| Fields on surfaces | The covariance on the sphere agrees with its series within 2 % for 2,562 points; the prediction from readings equals that of the dense formulas within `1e-8` |

### Core

| Class of problem | Target |
|---|---|
| Stiff equations | Eight problems of the usual collection: error at most 100 times the tolerance, at most three times the evaluations of the Radau method of SciPy at the same tolerance |
| Constraints of index one | The same solution as the equivalent differential equation within 100 times the tolerance in four problems. A constraint of higher index is refused, not integrated |
| Events and sensitivities | Event times within `1e-9`; derivatives with respect to parameters within `1e-5`, relative, of differences of the reference |

The targets of the parts in step 7 were added after step 6 and before their code:

| Class of problem | Target |
|---|---|
| Counting of load cycles | The same cycles as a definition by nested loops, in rational numbers, for 1,000 random signals. The damage of a narrow-band load within four standard errors of its closed form |
| Life curves from tests | Estimates with tests that were stopped early agree with a direct maximization within `1e-6`, relative, for 50 random data sets. In 2,000 simulations the design curve holds as often as it promises, within the 99 % interval |
| Growth of cracks | The closed form of Paris within `1e-10`; four growth laws against 30 digits within `1e-8`; loads in blocks against a sum over single cycles within 0.1 % |
| Inspections | The probability of failure between inspections within four standard errors of a simulation of 1,000,000 parts, in five cases |
| Integer programs | The optimum of an enumeration in 300 random problems, with a proof by bounds. Problems without a solution are recognized in all of 50 cases |
| Several goals | The dominated volume equals that of an inclusion and exclusion in rational numbers for 200 random sets. On four usual problems the volume is at least 99 % of that of the exact front |
| Limits for designs with several goals (added while its guide was written, before the code) | In three problems whose front lies on limits, one of them in several pieces, every returned design satisfies all limits, and the volume is at least 98 % of that of the exact front |
| Rough functions | The value `1e-9` in at least 19 of 20 runs for six usual functions of ten variables with one valley, with at most 1.3 times the evaluations of the program of the author of the method, in the median |
| Hidden Markov chains | Probabilities, most probable paths and expected counts equal an enumeration of all paths within `1e-12` for 200 random models. The likelihood never falls during a fit. The bounds of the entropy rate contain a value from simulation and are closer than `1e-6` |
| Gaussian processes with thousands of points | With all earlier points as neighbours, likelihood and predictions equal those of dense formulas within `1e-9` for 100 random problems. For 5,000 points in two dimensions with 30 neighbours: at most 0.01 nats per point are lost against the exact likelihood, the error of 1,000 predictions is at most 1 % above that of the exact method, and the whole fit takes at most ten minutes on one core without NumPy |
| Events that trigger events | The likelihood equals a double sum within `1e-12` for 200 random records. In 200 simulations the 95 % intervals of the parameters hold in at least 90 %. The transformed times of the true model pass a test at 5 % as often as they should, within the 99 % interval |

## 5. What came out, and where the methods end

All steps of section 3 were done. The records are ADR-0674 to ADR-0693, the measurements are in
[verification.md](verification.md), the derivations in [derivations.md](derivations.md). Missed
targets: one of 300 projections at a border, the third tone of a coarse sphere, one of six
covariances for a short length, and the error of predictions from neighbours with noise.

ADR-0694 to ADR-0698 followed from a question that was not planned: does an answer stay the same if
its numbers are given in other units? In many older functions it did not. Optimizers and fits could
return their start as the answer, and numerical derivatives could be wrong in every digit. The
same question for the origin of a covariate, such as the calendar year, found wrong standard errors.

- **Capacity and rates** need finite tables. Links with a memory are covered only where they add
  their errors ([hidden states](../../foundations/hidden-states.md)).
- **Information from samples** is an estimate. In more than a few dimensions it needs far more
  points than one has.
- **Geodesics and connections** work with coordinates that cover the way. A path that leaves its
  chart is refused.
- **Surfaces made of triangles** should have triangles without very flat angles. The exact shortest
  ways are meant for some thousand points.
- **The stiff solver** factorizes full tables. It is made for up to about a hundred unknowns. Large
  equations with sparse tables, and constraints of a higher index, are left out. A compiled solver
  is faster for small problems.
- **Fatigue** sums up damage and ignores the order of the loads. Two inspections of the same crack
  are taken as independent.
- **Integer programs** have no cuts. Some dozen limits and up to some hundred unknowns are the
  range that was tried.
- **Several goals and rough functions** are searches without a proof.
- **Hidden states** have durations with a geometric law, and **triggered events** fade
  exponentially. A changing base rate looks like triggering.
- **Gaussian processes from neighbours** lose more for very smooth kernels, for much noise, and in
  many dimensions.

While reading the library for this work, the rule of Gauss and Legendre was found in at least nine
places. Merging them is a task of its own.
