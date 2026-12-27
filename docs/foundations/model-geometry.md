# Can the Data Tell the Model From a Simpler One?

A fit of a nonlinear model returns numbers and standard errors. Two questions stay open. Are the standard errors true, although the model is not linear? And if one of them is
huge, what should be done about it? Both have an answer in the shape of the surface that the predictions of the model form. This guide shows how to

- see whether the tangent plane is a good picture inside of the confidence region,
- find out whether other parameters would help,
- correct the bias of the estimates, and
- find the simpler model that explains the data as well.

The tools are in `stats.inference`. The decision is recorded in
[ADR-0683](../adr/ADR-0683-geometry-of-fitted-models.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. How far is the fit from a linear one?

The speed of an enzyme reaction was measured at twelve concentrations; this is the example of Bates and Watts ([EQ-LM-NONLIN-001]):

```python
import math

from uncertis.numerics import admath
from uncertis.numerics.optimize import least_squares
from uncertis.stats.inference import nonlinearity

places = [0.02, 0.02, 0.06, 0.06, 0.11, 0.11, 0.22, 0.22, 0.56, 0.56, 1.10, 1.10]
speeds = [76, 47, 97, 107, 123, 139, 159, 152, 191, 201, 207, 200]


def law(t):
    return [t[0] * x / (t[1] + x) for x in places]


fit = least_squares(lambda t: [a - b for a, b in zip(law(t), speeds)], [200.0, 0.05])
sigma = math.sqrt(sum(r * r for r in fit.residuals) / 10)
shape = nonlinearity(law, fit.x, sigma, degrees=10)
print(f"estimates {fit.x[0]:.1f} and {fit.x[1]:.4f}, standard errors "
      f"{shape.standard_errors[0]:.1f} and {shape.standard_errors[1]:.4f}")
print(f"surface bends {shape.intrinsic:.2f}, parameters bend {shape.effects:.2f}")
```

```text
estimates 212.7 and 0.0641, standard errors 6.9 and 0.0083
surface bends 0.15, parameters bend 0.35
```

Both numbers are relative to the size of the confidence region. A value of 0.3 means that at the border of the region the surface is away from its tangent plane by half of that, 15 %. The first number
belongs to the model and stays. The second one belongs to the parameters and may change:

```python
logs = nonlinearity(lambda t: law([admath.exp(t[0]), admath.exp(t[1])]),
                    [math.log(v) for v in fit.x], sigma, degrees=10)
inverse = nonlinearity(lambda t: [x / (t[0] * x + t[1]) for x in places],
                       [1 / fit.x[0], fit.x[1] / fit.x[0]], sigma, degrees=10)
for name, found in (("usual", shape), ("logarithms", logs), ("straight line of 1/speed", inverse)):
    print(f"{name:<25} surface {found.intrinsic:.3f}, parameters {found.effects:.3f}")
```

```text
usual                     surface 0.150, parameters 0.349
logarithms                surface 0.150, parameters 0.243
straight line of 1/speed  surface 0.150, parameters 0.257
```

Logarithms and the parameters of the straight line are both better than the usual ones. None of the three makes the region an ellipse.

## 2. The mean error of the estimates

The same second derivatives give the bias ([EQ-LM-NONLIN-002]):

```python
for name, value, bias, error in zip(("highest speed", "half concentration"), fit.x, shape.bias,
                                    shape.standard_errors):
    print(f"{name:<19} {value:9.4f}, bias {bias:+.4f}, {abs(bias) / error:.1%} of the standard error")
```

```text
highest speed        212.6837, bias +0.1900, 2.7% of the standard error
half concentration     0.0641, bias +0.0004, 5.3% of the standard error
```

Here it does not matter. As a rule of thumb it starts to matter when it is more than a tenth of the standard error.

## 3. Which simpler model is near?

Now the reaction is measured at low concentrations only. The highest speed cannot be seen any more, and its standard error is large:

```python
from uncertis.stats.inference import model_limits

low = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def early(t):
    return [t[0] * x / (t[1] + x) for x in low]


estimates, noise = [120.0, 1.5], 0.8
print("standard errors: " + ", ".join(
    f"{e / v:.0%}" for e, v in zip(nonlinearity(early, estimates, noise).standard_errors, estimates)))
for limit in model_limits(early, estimates, noise):
    kind = "a fold" if limit.finite else "at infinity"
    print(f"edge {kind} at {limit.width:.2f} standard deviations, loss {limit.loss:.2f}: "
          f"growth ({limit.growth[0]:+.2f}, {limit.growth[1]:+.2f})")
```

```text
standard errors: 64%, 74%
edge at infinity at 1.51 standard deviations, loss 1.51: growth (+1.00, +1.00)
edge at infinity at 19.28 standard deviations, loss 16.87: growth (-0.00, -1.00)
```

The way in the weakest direction ends at an edge ([EQ-LM-LIMIT-001]). There both parameters grow at the same rate, so only their ratio is left: the law becomes `speed = ratio * concentration`. This
model has one parameter. The best one misses the predictions by 1.51 standard deviations in total, so the sum of squares grows by about 2.3. A test at 5 % needs 3.8, so these data cannot refuse
the simpler model. The other edge, where the half concentration goes to zero, is far away.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/valley-to-a-limit-dark.png"><img alt="Lines of equal misfit form a long valley that is open to the right; a way runs from the fit along the valley to large values of the highest speed" src="../images/guides/valley-to-a-limit.png"></picture>

*The way from the fit runs along the valley. The numbers are its length in standard deviations. It ends after 1.51, where the highest speed is infinite and only the ratio is left; the best ratio is
69.0.*

A second kind of edge is a fold. Two processes decay with nearly the same rate:

```python
times = [0.2 * k for k in range(1, 16)]
two = lambda t: [admath.exp(-t[0] * x) + admath.exp(-t[1] * x) for x in times]
near = model_limits(two, [1.0, 1.3], 0.05)[0]
print(f"{'fold' if near.finite else 'infinity'}: rates {near.parameters[0]:.4f} and "
      f"{near.parameters[1]:.4f}, loss {near.loss:.2f} standard deviations")
```

```text
fold: rates 1.1360 and 1.1360, loss 0.26 standard deviations
```

One rate is enough for these data. The model with two equal rates is the simpler one.

## Common pitfalls

- **A small curvature does not say that the model is right.** Look at the residuals first.
- **The curvatures belong to the estimates.** Far from the best fit they mean nothing.
- **A loss of one is not a proof.** It says that these data cannot tell both models apart. If the simpler model is wrong for other reasons, keep the larger one and state
  that the parameter is not known.
- **The formula is yours.** `model_limits` says what runs away. Taking the limit in the formula is done by hand, and then the simpler model is fitted again.
- **Parameters with a sign.** The way is followed in logarithms. For parameters that may be negative use `logarithms=False`.

## What it costs

| Task | Time |
|---|---|
| Curvatures and bias for 12 readings and 2 parameters | 2 ms |
| Both edges for 6 readings and 2 parameters | 0.2 s |
| Both edges for 15 readings and 3 parameters | 0.6 s |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| intrinsic curvature | how much the surface of all predictions bends, whatever the parameters are called |
| curvature of the parameters | how unevenly the parameters are spread over this surface |
| bias | mean of the estimate minus the truth |
| edge | a border of the surface, where a parameter has no influence any more |
| fold | an edge where two parameters become exchangeable |

## Reference

- API: [`uncertis.stats.inference`](../api-reference.md)
- Equations: [EQ-LM-NONLIN-001], [EQ-LM-NONLIN-002], [EQ-LM-LIMIT-001] in the [equation registry](../equation-registry.md)
- Sources: [REF-BATES-WATTS-1980] for the curvatures, [REF-TRANSTRUM-QIU-2014] for the edges
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [spaces of laws](spaces-of-laws.md), [curves and surfaces](curves-and-surfaces.md), [regression](regression-and-glms.md)
