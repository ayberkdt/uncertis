# ADR-0712: Packages load a name when somebody asks for it

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0073, ADR-0452

## Context

Every package file imported all modules of its package, so that `from package import name` works.
One module of the library asks another package for a name, that package loads everything it has,
and so on. `from uncertis.inverse.filtering import kalman_filter` loaded 965 of the 1,377 modules
and took 2.1 s; the Kalman filter needs 21 modules. In a profile of all examples, loading was the
largest single item: 89 of 497 s, and two thirds of that went into making 3,038 data classes.

Everybody pays this at every start: a script, a notebook, a test that starts a process, and every
worker of a parallel run.

## Decision

1. **A package knows where its names are and loads nothing.** Its first use of a name calls
   `__getattr__` of the package, which imports the module that defines the name and stores the
   value in the package [REF-PEP-562]. The next use finds it there, without a call.
2. **The import statements stay in the package files**, under `if TYPE_CHECKING`. So there is one
   place where a name is added, and type checkers and editors read what they read before. An
   unknown name is still an error for them.
3. **The table of the places is generated.** `tools/generate_name_table.py` reads the statements
   and writes `uncertis/_where.py`. If a package offers a name of another package, the table holds
   the module that defines it. A test compares the file with the statements.
4. **Every package does this**, also the ones without names of their own. So `package.module` works
   without an import of the module. Only the root package stays as it was: it holds the version.
5. **Fourteen functions have the name of their module**, for example `gmres`. After an import of the
   module Python stores the module in the package under that name and would hide the function. These
   packages do not accept a module under such a name.

## Alternatives

- **Import inside of functions.** It hides what a module needs, and there are 1,377 modules.
- **`importlib.util.LazyLoader`.** `from module import name` asks for an attribute at once and loads
  the module.
- **The statement `lazy import` of Python 3.15.** The library supports Python 3.11.
- **Faster data classes.** They would have to be written by hand or generated before the
  installation. Not loading them costs nothing.

## Consequences

Time of a new process with one statement, Python 3.13, smallest of nine:

| Statement | Before | Now |
|---|---:|---:|
| `from uncertis.numerics.linalg import matmul` | 224 ms | 49 ms |
| `from uncertis.stats.distributions import Normal` | 380 ms | 66 ms |
| `from uncertis.uq.modeling import ProbabilisticModel` | 857 ms | 129 ms |
| `from uncertis.inverse.filtering import kalman_filter` | 2,123 ms | 62 ms |
| an empty program | 12 ms | 12 ms |

- An error in a module shows when a name of it is used, not when its package is imported.
- Two tables were computed when `uq.sampling.designs` was loaded: 1,024 primes and the numbers of
  Joe and Kuo. They are computed at their first use now, 30 ms later or never.
- The order in which modules are loaded is no longer the same in every program. Each of the
  1,379 modules can be the first one. `tools/generate_name_table.py --alone` tries it, and CI runs
  this on every version of Python.
