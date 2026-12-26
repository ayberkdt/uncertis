# Do Faults Cause More Faults?

A log of faults rarely looks like rain on a roof. After a quiet month there are four entries within a week. Perhaps one fault leads to the next: a restart leaves something half done, and that fails too. Perhaps it is chance. The answer matters, because a cause can be removed, and because the days after a fault are more dangerous than others. This guide shows how to

- tell clusters from chance,
- find out how many faults are caused by others,
- check whether the model fits,
- forecast the next days, and
- see which kind of fault causes which.

The tools are in `stats.processes`. The decision is recorded in [ADR-0693](../adr/ADR-0693-events-that-trigger-events.md), the derivation in the [derivations](../research/information-and-geometry/derivations.md).

## 1. How many faults are caused by others?

The log is simulated here, so the truth is known: 0.05 faults per day come by themselves, and every fault causes on average 0.45 others, about three days later:

```python
import math

from uncertis.stats.processes import TriggeredEvents, fit_triggered_events

truth = TriggeredEvents(rates=(0.05,), followers=((0.45,),), decays=(1 / 3,))
days, _ = truth.sample(1500, seed=4)
fit = fit_triggered_events(days, end=1500)
model = fit.model
low, high = fit.interval(0, 1)
print(f"{len(days)} faults in 1500 days")
print(f"by themselves: {model.rates[0]:.3f} per day")
print(f"direct followers of a fault: {model.followers[0][0]:.2f}, 95 % interval {low:.2f} to {high:.2f}")
print(f"mean delay: {1 / model.decays[0]:.1f} days")
print(f"caused by others: {1 - model.rates[0] / model.mean_rates()[0]:.0%} of all faults")
rate = len(days) / 1500
alone = math.log(len(days)) - 2 * (len(days) * math.log(rate) - len(days))
print(f"criterion {fit.criterion:.0f}, for a constant rate {alone:.0f}")
```

```text
135 faults in 1500 days
by themselves: 0.052 per day
direct followers of a fault: 0.43, 95 % interval 0.28 to 0.65
mean delay: 3.3 days
caused by others: 43% of all faults
criterion 888, for a constant rate 925
```

The rate of new faults is a base rate plus a rise after every fault that fades ([EQ-PROC-TRIGGER-001]). The constant rate is clearly worse: a lower criterion is better, and a difference of ten is a lot. For a given speed of fading the likelihood has a single top, so base rate and followers are the best ones, with a proof. The speed itself
is searched on a grid first ([EQ-PROC-TRIGGER-005]).

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/faults-and-their-rate-dark.png"><img alt="Rate of faults over two hundred days: it jumps with every fault and falls back to the base rate, and faults that come close together push it far above" src="../images/guides/faults-and-their-rate.png"></picture>

*200 days of the log. Every dot is a fault. Each one raises the rate by 0.13 per day; the base rate is 0.052 per day.*

## 2. Does the model fit?

A better criterion is no proof of a good model. There is a direct check. On a clock that runs fast when the rate is high, the faults must come like rain: with gaps that are independent and have the exponential law ([EQ-PROC-TRIGGER-004]). The largest distance between the law of the gaps and this law is the measure. The model was
fitted to the same log, so its distance is smaller than it should be. A fair comparison comes from logs that the model draws itself, each with a fit of its own:

```python
from uncertis.stats.distributions import Exponential
from uncertis.stats.inference import kolmogorov_smirnov_test

def constant(log):
    return TriggeredEvents(rates=(len(log) / 1500,), followers=((0.0,),), decays=(1.0,))

def triggered(log):
    return fit_triggered_events(log, end=1500).model

def distance(fitter, log):
    gaps = fitter(log).rescaled_gaps(log, end=1500)[0]
    return kolmogorov_smirnov_test(gaps, Exponential(1.0)).statistic

for name, fitter in (("constant rate", constant), ("faults that cause faults", triggered)):
    seen, source = distance(fitter, days), fitter(days)
    drawn = [distance(fitter, source.sample(1500, seed=k)[0]) for k in range(99)]
    larger = sum(d >= seen for d in drawn)
    print(f"{name}: distance {seen:.3f}, p = {(1 + larger) / 100:.2f}")
```

```text
constant rate: distance 0.210, p = 0.01
faults that cause faults: distance 0.057, p = 0.28
```

The constant rate is refused, and the other model is not. Passing the check does not prove causes. A rate that changes with the seasons makes clusters too, and only a longer look at the log can tell the two apart.

## 3. What will the next days bring?

```python
quiet = [t for t in days if t < 1400]
for name, log, now in (("right after a fault", days, days[-1]), ("after a month of silence", quiet, quiet[-1] + 30)):
    calm = model.no_event(log, end=now, horizon=3)
    more = model.expected_events(log, end=now, horizon=30)[0]
    print(f"{name}: no fault within 3 days {calm:.0%}, faults expected within 30 days {more:.1f}")
```

```text
right after a fault: no fault within 3 days 55%, faults expected within 30 days 3.8
after a month of silence: no fault within 3 days 86%, faults expected within 30 days 2.5
```

Both numbers are formulas and no simulations. The number of faults to be expected contains the followers of followers ([EQ-PROC-TRIGGER-003]).

## 4. Which kind causes which?

Now two kinds, restarts of the computer and losses of the link. In the truth a restart causes 0.3 other restarts and 0.5 losses of the link, and a loss of the link never causes a restart:

```python
both = TriggeredEvents(rates=(0.05, 0.02), followers=((0.3, 0.0), (0.5, 0.1)), decays=(0.5, 1.0))
days, kinds = both.sample(1500, seed=6)
fit = fit_triggered_events(days, kinds, end=1500)
names = ("restart", "loss of the link")
for effect, row in zip(names, fit.model.followers):
    for cause, value in zip(names, row):
        print(f"a {cause} causes {value:.2f} x {effect}")
print(f"growth from generation to generation: {fit.model.growth():.2f}")
```

```text
a restart causes 0.34 x restart
a loss of the link causes 0.00 x restart
a restart causes 0.56 x loss of the link
a loss of the link causes 0.14 x loss of the link
growth from generation to generation: 0.34
```

The search finds the zero by itself, because a number of followers cannot be negative and the best value lies at the border. The last number is the most important one for a plant or a network. Below one, every chain of faults ends. At one and above, a single fault can set off a chain without an end.

## Common pitfalls

- **Rounded times.** A log with whole days puts faults on top of each other. The fit refuses equal times. Spread them within the day, at random, and repeat the fit with another draw.
- **The beginning.** The first faults may follow from faults before the log began. Leave out some mean delays at the start if this matters.
- **A rate that changes.** New software or a new season changes the base rate and looks like triggering.
- **Causes.** The model says what follows what. A hidden third thing can cause both.
- **Few events.** With thirty faults the interval for the followers is so wide that it says little. With ten, the record may not determine the delay at all; `fit.open_decays` names the kinds for which this happened.

## What it costs

| Task | Time |
|---|---|
| Fit with 135 events | 25 ms |
| Fit with 1,100 events | 0.8 s |
| Fit with 1,260 events of two kinds | 6.5 s |
| A forecast after 135 events | 0.4 ms |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| base rate | events per time that nothing in the log has caused |
| follower | an event that another one has triggered directly |
| decay | how quickly the rise after an event fades |
| growth | factor from one generation of followers to the next, in the long run |
| criterion | minus two times the logarithm of the likelihood, plus a price for every number of the model |

## Reference

- API: [`uncertis.stats.processes`](../api-reference.md)
- Equations: [EQ-PROC-TRIGGER-001] to [EQ-PROC-TRIGGER-005] in the [equation registry](../equation-registry.md)
- Sources: [REF-HAWKES-1971] for the process, [REF-OGATA-1988] for likelihood and check
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [hidden states](hidden-states.md), [survival analysis](survival-analysis.md), [stochastic processes](stochastic-processes-and-random-fields.md)
