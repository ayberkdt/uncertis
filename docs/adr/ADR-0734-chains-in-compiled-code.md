# ADR-0734: Markov chains in compiled code, and programs that repeat themselves from a record

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0019, ADR-0701, ADR-0715, ADR-0732, ADR-0733
- Changes point 3 of ADR-0715 and the default gradient of `ppl.sample`

## Context

With `gradient="recorded"` (ADR-0715) a density is evaluated in a few microseconds. The chain around it still ran in Python: momentum, leapfrog steps, the
tree of the no-U-turn sampler and the comparison of energies took about twice as long as the density. The samplers without gradients called a recorded
density through three functions of Python.

And who writes a probabilistic program got nothing of this. `ppl.sample` used the reverse mode, 50 to 100 times as slow as a record. The user had to know
the option `"recorded"` and to ask for it.

## Decision

1. **Six loops have a kernel**: random-walk Metropolis with its adaptation (`_walk`), Langevin steps (`_drift_and_noise`), slices along the coordinates
   (`_sweeps`) and along ellipses (`_ellipses`), Hamiltonian trajectories of fixed length and all three no-U-turn samplers with their warm-up (`_stretch`), and
   stretch moves of an ensemble (`_stretch_moves`). For this each loop became a function with plain arguments: the state of the generator, the density, the
   starting point and a plan. It stays the definition, and the kernel returns its bits.
2. **A loop never gives up in the middle.** Where the density has a record that holds, the loop runs the record itself. Where it has none, or where the
   comparison with the function is due, the loop calls the function of Python, once, and goes on. So a density without a record gets the compiled loop as
   well. Sums that a kernel cannot round with certainty are formed by `math.fsum` in the middle of the loop.
3. **Half of the walkers of an ensemble are evaluated together**, because no walker of one half depends on another one of the same half.
4. **`"auto-recorded"` is a new gradient option**: the reverse mode as `"auto-reverse"`, with its fallback to differences, repeated from a record where the function has
   one. If there is none, nothing is said. The reported method is `"reverse"`, because this is what the record contains.
5. **Probabilistic programs use it by default.** The option `"auto"` of `ppl.sample` and `ppl.fit_advi` means `"auto-recorded"` now, and the log density for samplers without gradients, the
   draws of variational fits and the transformation of draws repeat themselves as well. `ppl.laplace` needs few gradients and keeps the reverse mode.
   ADR-0715 did not record functions of the user without being asked, because a function may depend on more than its arguments. A program is written for
   this library, which runs it once for every density and has always refused programs whose structure changes between two runs. The record is
   still compared with the model at the 1st, 2nd, 4th, 8th ... use, and `RecordingError` says if it has changed.
6. **All chains of a run share one record.** Until now each chain made its own.
7. **The record is made after the first gradient** and not after ten. Who asks for a record needs hundreds of gradients, or a single one.
8. **What is counted.** With the default of a program every evaluation counts as one of the density, as before, whether the record or the model made it.
   With the explicit option `"recorded"` the calls of the function are reported, as ADR-0715 says. The checked mode runs a loop twice and would find other
   counts in the second run, so there the loop with this option stays in Python and only its parts are compared.

## Evidence

Times of `benchmarks/computing_core.py`, Python 3.13, before and now in turn:

| Case, with kernels | Before | Now | Gain | Target |
|---|---:|---:|---:|---:|
| `inference/program`: `ppl.sample` with its default options | 1,414 ms | 30.7 ms | 46 | 25 |
| `stats/program_sampling`: another program | 75 ms | 4.4 ms | 17 | |
| `recorded/schools_sampling`: two chains without U-turns | 80 ms | 8.7 ms | 9.2 | |
| `inference/no_u_turn`: 2 chains of 100 + 100 for a density with 40 data | 58 ms | 11.8 ms | 4.9 | 6 |
| `inference/metropolis`: 2 chains of 300 + 500 | 14.9 ms | 3.4 ms | 4.4 | 4 |
| `inference/langevin`: 500 steps | 8.7 ms | 4.5 ms | 2.0 | 4 |
| `inference/walkers`: stretch moves | 3.0 ms | 1.4 ms | 2.1 | 3 |
| `inference/slices`: 100 sweeps | 4.1 ms | 2.2 ms | 1.8 | 3 |

**Two of the six targets are met.** In the other four cases the density itself is most of what is left: 1.1 microseconds, or 2.9 with its gradient, and in short
runs also the making of the record, 3 to 6 milliseconds. The targets had been set without a look at this. Longer runs gain more:

| Longer runs with the same density | Before | Now | Gain |
|---|---:|---:|---:|
| No U-turns, 4 chains of 1,000 + 1,000 | 970 ms | 157 ms | 6.2 |
| Metropolis, 1,000 + 5,000 | 26.9 ms | 8.1 ms | 3.3 |
| Langevin, 5,000 | 51 ms | 17 ms | 3.1 |
| Slices, 2,000 | 79 ms | 47 ms | 1.7 |

Without kernels the two programs are 8.7 and 3.4 times as fast as before, because they repeat themselves from a record. The other cases take the same time as before.

The random numbers, the draws, the energies and the counts of `"auto-recorded"` are those of the version before, in all three modes. Random chains are compared
with the Python loops: densities with and without a record, with branches, with a limited support, functions that raise or return something unusual,
metrics of three kinds and arguments of the wrong kind. Nine planted errors in the loops and two mutants are found.

## Two errors that this work brought to light

- A Ctrl-C at the moment when a loop asks a density for its record would have been lost. The same error was in recorded programs, enclosures and Taylor
  series since ADR-0701 (corrected there).
- A name that C code looks up as a new string stays in the cache of Python for the attributes of types. A sampler that is called often fills it with
  thousands of entries that nobody finds again. All kernels use the one string that Python has for a name now.

## Consequences

- `GradientEvaluator` has the attribute `repeats` and the method `compiled`.
- A model that depends on more than its data, such as on a counter outside of it, raises `RecordingError`. `gradient="auto-reverse"` runs it every time.
- With `"recorded"` fewer calls are reported than before, because there is one record for all chains.
- A function that prints something prints it less often.
