# What If One Part Is a Thousand Times Faster?

A heater foil follows its current within a tenth of a second. The battery below it needs hours. Both are in one model, and a usual method must take tiny steps for the whole day, although the foil is boring for nearly all of it. Such equations
are called stiff. This guide shows how to

- integrate them with steps that fit to the slow part,
- switch things at the right moment,
- write a balance that has no derivative as what it is,
- get derivatives by parameters together with the solution, and
- know how accurate the result is.

The tools are in `numerics`. The decisions are recorded in [ADR-0686](../adr/ADR-0686-stiff-equations.md) and [ADR-0687](../adr/ADR-0687-events-and-derivatives-of-stiff-solutions.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. Two speeds in one model

A battery in space loses heat by radiation and gets some from its electronics. A foil of 40 W keeps it warm. The foil stores 0.5 J/K, the battery 2000 J/K, and 5 W/K flow between them:

```python
from uncertis.numerics import StiffEvent, consistent_start, integrate_stiff


def battery(t, y, p):
    foil, cell, on = y
    power, area = p
    flow = 5.0 * (foil - cell)
    lost = area * 5.67e-8 * 0.8 * cell**4
    return [(power * on - flow) / 0.5, (flow + 2.0 - lost) / 2000.0, 0.0]


warm = integrate_stiff(lambda t, y: battery(t, y, (40.0, 0.05)), [283.0, 283.0, 1.0], (0.0, 21600.0))
steps = len(warm.times) - 1
print(f"six hours with the heater on: {steps} steps, battery at {warm.final[1]:.2f} K")
print(f"longest step {max(b - a for a, b in zip(warm.times, warm.times[1:])):.0f} s, "
      f"an explicit method is limited to 0.28 s: {21600 / 0.28:.0f} steps")
```

```text
six hours with the heater on: 72 steps, battery at 367.97 K
longest step 993 s, an explicit method is limited to 0.28 s: 77143 steps
```

The foil reaches its balance in less than a second. After that an implicit method takes steps that fit to the battery ([EQ-ODE-RADAU-001]). An explicit method of the order four must keep its step below 2.78 divided by the fastest rate, here 10 per second,
or its error explodes.

## 2. A thermostat

The heater goes on below 278 K and off above 283 K. An event is a function whose zero matters, and `change` returns the state after it ([EQ-ODE-RADAU-003]):

```python
events = [
    StiffEvent(lambda t, y, p: y[1] - 278.0, -1, change=lambda t, y, p: (y[0], y[1], 1.0)),
    StiffEvent(lambda t, y, p: y[1] - 283.0, 1, change=lambda t, y, p: (y[0], y[1], 0.0)),
]
settings = dict(events=events, relative=1e-6, absolute=1e-4)
day = integrate_stiff(battery, [283.0, 283.0, 0.0], (0.0, 21600.0), parameters=(40.0, 0.05), **settings)
for event in day.events[:4]:
    print(f"{event.time:8.2f} s: heater {'off' if event.number else 'on'}")
print(f"{len(day.events)} switchings in six hours")
```

```text
  831.08 s: heater on
 1189.03 s: heater off
 2020.43 s: heater on
 2378.39 s: heater off
36 switchings in six hours
```

The minus one means that only a falling zero counts. The time of an event is not read from a curve between two steps. The step is repeated with other lengths until it ends exactly at the event, because the ends of steps are more accurate.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/steps-of-a-thermostat-dark.png"><img alt="Lengths of the steps over an hour on a logarithmic scale: after every switching they fall below a tenth of a second and grow back to minutes, far above the limit of an explicit method" src="../images/guides/steps-of-a-thermostat.png"></picture>

*One hour in 118 steps, with 6 switchings. Right after a switching the steps are shorter than 0.28 s, while the foil follows. Soon they are a thousand times longer; the longest one is 745 s. An explicit method would need at least
12857 steps.*

## 3. What if the foil has no heat capacity at all?

Half a joule per kelvin is a guess. It hardly matters, so why not say zero? Then the first line is not a differential equation any more but a balance. Give the capacities as the matrix in front of the derivative ([EQ-ODE-DAE-001]):

```python
def thin(t, y, p):
    foil, cell, on = y
    power, area = p
    flow = 5.0 * (foil - cell)
    return [power * on - flow, flow + 2.0 - area * 5.67e-8 * 0.8 * cell**4, 0.0]


capacities = (0.0, 2000.0, 1.0)
start = consistent_start(lambda t, y: thin(t, y, (40.0, 0.05)), (0.0, 283.0, 0.0), capacities)
print("start:", start)
flat = integrate_stiff(thin, start, (0.0, 21600.0), mass=capacities, parameters=(40.0, 0.05), **settings)
print(f"last switching {flat.events[-1].time:.2f} s, with half a joule per kelvin {day.events[-1].time:.2f} s; "
      f"{len(flat.times)} steps and not {len(day.times)}")
```

```text
start: (283.0, 283.0, 0.0)
last switching 21394.74 s, with half a joule per kelvin 21408.04 s; 113 steps and not 3849
```

The start had a wrong temperature of the foil. `consistent_start` changes the unknowns without a derivative and nothing else.

A constraint must determine its unknown. "The battery stays at 280 K, which power is needed?" looks similar, but the power does not occur in the constraint:

```python
def wish(t, y):
    cell, power = y
    return [(power + 2.0 - 0.05 * 5.67e-8 * 0.8 * cell**4) / 2000.0, cell - 280.0]


try:
    integrate_stiff(wish, (280.0, 0.0), (0.0, 100.0), mass=(1.0, 0.0))
except ValueError as error:
    print(error)
```

```text
at the time 0 the constraints do not determine the unknowns without a derivative: the index is higher than one, differentiate the constraint first
```

The remedy is in the message. The derivative of the constraint says that the temperature does not change, and this contains the power.

## 4. What if the heater were stronger?

With `parameters` the solution carries its derivatives ([EQ-ODE-RADAU-004]). They pass through all switchings. The time of the last switching depends on the power of the heater and on the radiating area:

```python
last = day.events[-1]
by_power, by_area = last.time_derivatives
print(f"last switching at {last.time:.1f} s: {by_power:.1f} s per W, {by_area / 1000:.1f} s per 10 cm2")
again = integrate_stiff(battery, [283.0, 283.0, 0.0], (0.0, 21600.0), parameters=(40.5, 0.05), **settings)
print(f"half a watt more: predicted {last.time + 0.5 * by_power:.1f} s, computed "
      f"{again.events[len(day.events) - 1].time:.1f} s")
```

```text
last switching at 21408.0 s: -230.3 s per W, -284.3 s per 10 cm2
half a watt more: predicted 21292.9 s, computed 21294.9 s
```

## 5. How accurate is it?

`relative` and `absolute` limit the estimated error of every step. What comes out at the end can only be seen by comparison:

```python
import math

for tolerance in (1e-4, 1e-6, 1e-8):
    swing = integrate_stiff(lambda t, y: [y[1], -1e4 * (y[1] + math.sin(t)) - (y[0] - math.cos(t)) * 1e4 - math.cos(t)],
                            [1.0, 0.0], (0.0, 10.0), relative=tolerance, absolute=tolerance)
    digits = -math.log10(abs(swing.final[0] - math.cos(10.0)))
    print(f"tolerance {tolerance:.0e}: {digits:2.0f} digits are right after about {round(len(swing.times), -1):3d} steps")
```

```text
tolerance 1e-04:  7 digits are right after about  40 steps
tolerance 1e-06:  8 digits are right after about  80 steps
tolerance 1e-08: 10 digits are right after about 170 steps
```

The method needs the derivative of the right-hand side by the unknowns. It is exact if functions of the unknowns are written with `admath`. A function that uses `math.exp`, a table or a bisection still works: then difference quotients are taken,
`exact_jacobian` of the result is false, and only the number of iterations suffers. Derivatives by parameters are exact for functions of `math` as well.

## 6. Without calling the function

[`recorded`](same-digits-in-less-time.md) writes down which operations a function performs and repeats them. Then `integrate_stiff` has the function and its derivative as lists of operations. With the
[compiled kernels](../../native/README.md) it makes whole steps without Python ([ADR-0743](../adr/ADR-0743-stiff-equations-from-records.md)). The shape says that the first argument is a number and the second one a
vector of length three:

```python
from uncertis.numerics import recorded

calls = 0


def reaction(t, y):
    global calls
    calls += 1
    slow, fast, square = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
    return [fast - slow, slow - fast - square, square]


for function in (reaction, recorded(reaction, (None, 3))):
    calls = 0
    end = integrate_stiff(function, (1.0, 0.0, 0.0), (0.0, 1e4))
    print(f"{end.evaluations} evaluations, more than 30 calls: {calls > 30}, first substance {end.final[0]:.9f}")
```

```text
1944 evaluations, more than 30 calls: True, first substance 0.107300429
1944 evaluations, more than 30 calls: False, first substance 0.107300429
```

The digits are the same. The function may use `math`: its record has exact derivatives all the same. It must not depend on anything else than its arguments, because it is hardly called any more. A record that is no longer right is noticed
after some uses, and a `RecordingError` follows.

## Common pitfalls

- **An absolute tolerance for everything.** Concentrations of 1e-12 need another one than temperatures. Give one number for each unknown.
- **Values between the steps.** `at` reads a polynomial that is less accurate than the ends of the steps. Name important times as `stops`.
- **Short events.** The sign of an event function is looked at nine times in a step. Two zeros in between are missed. Use `longest_step`.
- **Jumps in the function.** A right-hand side with an `if` on the time is not smooth if its value jumps there. Integrate the pieces one after the other, or use an event. A valve that opens gradually needs nothing.
- **A tolerance below rounding.** With `relative=1e-14` nothing improves any more.
- **Derivatives after jumps.** They can be very large for a moment and make steps short. Without `parameters` the same run is faster.

## What it costs

| Task | Time |
|---|---|
| Six hours of the battery with 36 switchings | 0.1 s |
| The same with two derivatives | 1.3 s |
| Reaction of three substances up to the time 10,000, tolerance 1e-8 | 17 ms |
| The same with a recorded function and the compiled kernels | 0.5 ms |
| Heat along a rod with 150 cells, tolerance 1e-8 | 0.3 s |
| Circuit with 15 unknowns and fast oscillations, 21,000 steps | 6 s |

All times but the fourth are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| stiff | with processes that are over long before the interesting part begins |
| implicit | the state at the end of a step is on both sides of its equation |
| constraint | an equation without a derivative |
| index one | the constraints determine the unknowns without a derivative |
| event | a zero of a function along the solution |
| stage | a time within a step at which the equation is satisfied |

## Reference

- API: [`uncertis.numerics`](../api-reference.md)
- Equations: [EQ-ODE-RADAU-001] to [EQ-ODE-RADAU-004], [EQ-ODE-DAE-001], [EQ-ODE-DAE-002] in the [equation registry](../equation-registry.md)
- Sources: [REF-HAIRER-WANNER-1996] and [REF-HAIRER-WANNER-1999] for the method
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [long-time behaviour of nonlinear systems](nonlinear-dynamics.md), [memory and derivatives of any order](memory-and-fractional-derivatives.md)
