# ADR-0722: A hundred million points in constant memory

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0350, ADR-0704, ADR-0718, ADR-0720, ADR-0721

## Context

`propagate` keeps every point and every output. A point of a model with six inputs and three outputs takes 770
bytes, so a hundred million of them would take 77 gigabytes. Rare failures need such numbers: the 0.99999
quantile of ten million outputs has a hundred values above it.

The library had parts of an answer. `run_blocks` divides a run into blocks with random numbers of their own.
`ExactMoments` adds without rounding. `ExceedanceCounter` counts. There were no quantiles that could be put together
from parts: `P2Quantile` is an estimate without a bound, and it depends on the order.

## Decision

1. **`propagate_streaming(model, samples, seed=...)` keeps integers only.** For every output they are the exact
   sum of the values and of their squares, the counts of bins, and the counts above thresholds that the user
   names. All of them can be added in any order. So the result has the same bits for one thread, several
   threads, processes, and several computers.
2. **The bins do not depend on the data.** A bin holds all doubles with the same sign, exponent and first ten
   binary digits ([EQ-STAT-BINS-001]). It is 0.1 % wide, and one more digit halves this. The new class
   `BinnedCounts` returns two floats with an order statistic or a quantile of the sample between them, and an
   interval for the quantile of the law without an assumption about the law ([EQ-PROP-QCI-001]). An output that
   covers ten powers of two fills 10,000 bins.
3. **Points have numbers.** Point `i` belongs to block `i // 100_000`, and a block has a generator whose seed
   follows from the seed of the study and the number of the block ([EQ-RNG-BLOCK-001]). A call with
   `first=10**8` goes on where another one ended. `StreamedPropagation.merge` puts studies together and refuses
   points that both have. `to_state` writes a study as JSON, so that parts can be saved or sent.
4. **The compiled module runs whole blocks** if the model has a record ([ADR-0721](ADR-0721-recorded-models.md))
   and the laws are known there: random numbers, inputs, the model, sums, bins and counts, without the lock of
   the interpreter. In front of a point that it cannot run it stops with the state of the generator, Python runs
   this point, and the module goes on. Every other model runs in Python with 4,096 points at a time, and the
   result is the same.
5. **Failed runs are counted by their type.** The first ten are kept with their inputs. If they are not to be
   left out, the study ends with the error of the first block that has one, whatever block is ready first.
6. **An error that says something about all results is no failed run.** `RecordingError` means that the model
   depends on more than its parameters. It ends every study now, also under the policies that leave failed runs
   out.

## Evidence

CPython 3.13, two cores; the beam of `benchmarks/computing_core.py` with six inputs, three outputs and two thresholds:

| | Time | Memory of the process |
|---|---:|---:|
| 100 million points, one thread | 20.2 s | 34 MB |
| the same, two threads | 10.3 s | 34 MB |
| `propagate`, 1 million points, all kept | 1.1 s | 770 MB |

The targets were 60 s, 100 MB and a factor of 1.7 for two threads. An input takes 15 nanoseconds with a uniform
law, 27 with a normal one, 50 with a Weibull law and 1.8 microseconds with a gamma law, whose quantile needs an
iteration.

The tests draw the same points one after the other, keep all outputs, and compare: sums in rational arithmetic,
sorted samples, counts. They do so for plain and recorded models with branches, correlated inputs, a copula, a
law of the user, and models that fail, with kernels, without them and in the checked mode, in threads and
processes, and for parts that are merged in several orders. The ranks for a hundred million values agree with
the expansion of the binomial law. Seven errors planted in the C files and six in Python are all found.

## Alternatives

- **Sketches with an error in the rank** (KLL, t-digest). Smaller, but their state depends on the order in which
  the data come, and a bound of the rank is no bound of the value.
- **Bins that are uniform in the logarithm**, as in DDSketch. About a third fewer bins for the same width, but
  each value needs a logarithm, and the bin of a value next to an edge depends on its rounding.
- **Checkpoints of the blocks** as in `run_blocks`. The state of a thousand blocks takes more memory than the
  study. Parts of a study that are saved and merged do the same job.
- **Quasi-random points.** Their errors need several randomizations, each of them a study. This can be added.

## Consequences

- A result has no list of outputs, so there is no histogram with other bins, no bootstrap and no correlation of outputs.
- The points are others than those of `propagate` with the same seed.
- `BinnedCounts` and `ExactMoments` are useful alone, for data that arrive piece by piece.
- Parts from computers with other mathematical libraries can be merged as well, but their outputs may differ in
  the last digits from those of one computer, because `math.sin` does.
