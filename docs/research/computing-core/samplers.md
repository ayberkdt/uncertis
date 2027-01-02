# Draws of the samplers against exact laws

Does a Markov chain of the library have the law that it is asked for? This page has the answer for ten million draws of
each sampler and each of seven laws, and says what they do not show. The decision behind it is
[ADR-0761](../../adr/ADR-0761-samplers-against-exact-laws.md).

## How it was measured

A usual test starts a chain somewhere, leaves out its first part, and compares a mean with the exact number. If they
differ, the chain may be too short, the first part too long, or the standard error wrong. A small error of the sampler
hides behind this.

`tools/sampler_laws.py` starts every chain at an exact draw of its law. A right sampler does not change this law. So every
state of the chain is an exact draw as well, however slowly it moves, and any mean over the chain has the exact
expectation. The chains are independent of each other. Their spread gives the standard error, and the error in units of it
is a standard normal number. Gandy and Scott ([REF-GANDY-SCOTT-2020](../../references.md#ref-gandy-scott-2020)) use the
same fact for tests of samplers.

```bash
python tools/sampler_laws.py --draws 10000000 --workers 2 --out laws.json   # needs NumPy
python tools/sampler_laws.py --page laws.json                               # writes the tables below
```

| Law | What it is | What is hard about it |
|---|---|---|
| normal | three numbers, two of them with a correlation of 0.9 | little |
| skewed | logarithms of two gamma variables with shapes 0.5 and 3 | one long tail |
| heavy tails | two numbers with Student's law for three degrees | steps are too short far out |
| two humps | a mixture of two normal laws, beside a normal number | a valley in between |
| curved | a normal number and one that follows its square | the scale changes along the curve |
| walls | an exponential number and one with density `2x` on `[0, 1]` | no density outside |
| ten scales | ten normal numbers with standard deviations from 0.1 to 10 | dimension |

The draws are turned into independent uniform numbers. For each of them nine probabilities from 0.001 to 0.999, the mean
and the square are compared, for every pair the product, and for every coordinate its mean and its variance. These are 23
to 175 quantities for a sampler and a law. An error above five standard errors is taken as one of the sampler. Among all
4,500 quantities of this page chance alone gives such an error with a probability of 0.3 percent.

Most chains have 100 draws and fixed settings. Two samplers tune themselves during the first 1,000 draws. The settings that
a chain finds depend on where it was, so its later draws are only nearly exact. These chains have 10,000 draws. The first
row holds exact draws instead of a chain and shows that the reference is right.

## Results

<!-- table: begin -->
Largest error in standard errors:

| Sampler | normal | skewed | heavy tails | two humps | curved | walls | ten scales |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact draws | 3.2 | 1.7 | 2.6 | 2.0 | 2.6 | 2.5 | 2.4 |
| Metropolis | 2.7 | 2.8 | 3.3 | 2.8 | 2.1 | 1.6 | 2.7 |
| Langevin | 1.8 | 2.9 | 2.7 | 1.4 | 2.5 | 2.1 | 2.7 |
| Hamiltonian | 3.0 | 1.6 | 2.1 | 1.7 | 2.4 | 2.5 | 3.0 |
| no U-turns | 2.5 | 1.4 | 1.8 | 2.8 | 2.4 | 2.1 | 2.7 |
| no U-turns, slices | 2.6 | 2.2 | 1.8 | 3.3 | 2.1 | 1.4 | 3.8 |
| Crank-Nicolson | 1.8 | 1.6 | 1.9 | 3.3 | 2.0 | 1.6 | 3.3 |
| slices | 2.1 | 2.9 | 2.2 | 2.0 | 2.4 | 2.6 | 3.0 |
| slices on ellipses | 1.9 | 2.9 | 1.4 | 1.7 | 1.6 | 1.7 | 2.8 |
| walkers | 2.0 | 1.3 | 1.7 | 1.5 | 2.0 | 3.0 | 2.3 |
| two stages | 1.6 | 3.1 | 1.5 | 2.4 | 1.9 | 2.1 | 2.8 |
| adaptive Metropolis | 1.7 | 1.8 | 2.4 | 2.0 | 1.8 | 1.7 | 2.8 |
| no U-turns, tuned | 2.5 | 1.7 | 2.1 | 2.1 | **5.8** | 2.3 | 2.5 |

Parallel tempering for a normal law: 2.4.

Independent draws with the same error of the median, in thousands:

| Sampler | normal | skewed | heavy tails | two humps | curved | walls | ten scales |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact draws | 9,936 | 9,940 | 9,955 | 9,959 | 10,031 | 9,985 | 9,946 |
| Metropolis | 465 | 1,224 | 1,047 | 1,021 | 493 | 740 | 493 |
| Langevin | 228 | 455 | 2,996 | 525 | 229 | 335 | 103 |
| Hamiltonian | 982 | 4,687 | 8,791 | 889 | 132 | 615 | 8,022 |
| no U-turns | 864 | 3,559 | 7,467 | 944 | 317 | 1,254 | 9,549 |
| no U-turns, slices | 867 | 3,114 | 6,588 | 842 | 317 | 1,256 | 9,528 |
| Crank-Nicolson | 222 | 236 | 601 | 266 | 295 | 512 | 102 |
| slices | 1,525 | 7,243 | 9,898 | 4,752 | 1,301 | 4,502 | 9,944 |
| slices on ellipses | 1,344 | 3,054 | 7,773 | 4,675 | 2,749 | 1,234 | 4,510 |
| walkers | 352 | 421 | 475 | 330 | 230 | 324 | 193 |
| two stages | 356 | 864 | 693 | 742 | 368 | 519 | 368 |
| adaptive Metropolis | 1,079 | 1,141 | 1,066 | 989 | 371 | 686 | 4 |
| no U-turns, tuned | 5,453 | 3,447 | 7,624 | 1,112 | 398 | 711 | 9,153 |

Parallel tempering: 2,088.
<!-- table: end -->

All chains ran in compiled code, which returns the bits of the Python functions
([ADR-0734](../../adr/ADR-0734-chains-in-compiled-code.md)). The smaller comparison in `tests/test_sampler_laws.py` runs in
both.

The second table shows how much a setting costs. The most extreme case is adaptive Metropolis for ten scales. Its draws have
the right law, but ten million of them are worth 4,000 independent ones. The sampler starts with equal steps in all
directions, and 1,000 draws are too few to learn scales from 0.1 to 10. If it gets 10,000 draws for this, a chain of 10,000
draws is worth 350 independent ones instead of 3.5 for the widest of the ten numbers.

## The one error beyond the limit

The sampler without U-turns with its own settings misses the lower end of the curved law. 0.034 percent of the draws were
there instead of 0.1 percent, 5.8 standard errors too few.

The standard error is wrong here, not the sampler. The step that suits the middle of this law is too long for its ends. So
few chains get there, between 61 and 83 of 1,000, but one of them can stay for a third of its draws or more. The mean over
all chains hangs on these few, and if there are fewer long visits than usual, the spread does not show it. Eight more runs
with ten million draws each had between 0.043 and 0.176 percent of their draws at one of the ends. The mean of all sixteen
numbers is 0.102 percent.

It matters for a user nevertheless. With chains of 1,000 draws only 0.04 percent of the draws were at an end on the
average, two fifths of the right share. The library says so: all of 100 such runs warned of diverged paths or of chains that do not agree, and
so did all of 40 runs with 10,000 draws. Fixed steps that suit the ends as well, or another form of the model, are the way
out.

## Would an error be found?

`tools/mutation_check.py` plants errors into the samplers. The test finds all of them with at most 200,000 draws:

| Sampler | Planted error | Law | Draws | Standard errors |
|---|---|---|---:|---:|
| Metropolis | differences of the density count 1.25 times | heavy tails | 40,000 | 8.9 |
| Langevin | the way back is judged with the gradient of the way there | normal | 40,000 | 30.5 |
| Hamiltonian | every path is accepted | normal | 20,000 | 285 |
| no U-turns | both halves of a path have the same weight | normal | 20,000 | 11.0 |
| no U-turns | the new part of a path is always taken | normal | 20,000 | 492 |
| no U-turns, slices | points a little below the slice are taken | heavy tails | 20,000 | 10.4 |
| Crank-Nicolson | the factor `1 - b^2 / 2` instead of `(1 - b^2)^(1/2)` | two humps | 200,000 | 6.4 |
| slices | the first interval has the point in its middle | two humps | 120,000 | 7.1 |
| slices on ellipses | a rejected angle leaves only one side | curved | 40,000 | 31.7 |
| walkers | the exponent of the factor is the dimension, not one less | heavy tails | 80,000 | 19.2 |
| two stages | the second stage accepts everything | heavy tails | 40,000 | 9.8 |
| tempering | half of the exponent decides about an exchange | four temperatures | 40,000 | 20.0 |

Ten million draws show errors that are 7 to 22 times smaller. The smallest one of the table, that of the factor in the
steps of Crank and Nicolson, changes a variance of the uniform numbers by 0.003.

## What this does not show

- **How long a chain needs.** The chains start at exact draws. From another point it can take any number of steps to get to
  the law. The diagnostics are for this, and they are only hints.
- **Other laws and settings.** Each sampler ran with one choice of settings for each law.
- **An error that keeps the law.** A sampler that never moves would pass. The second table shows that they move: it says how
  many independent draws give the same standard error of the median.
