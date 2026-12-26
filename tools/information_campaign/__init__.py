"""Measure the methods for information theory and geometry against fixed targets.

The targets are in section 4 of ``docs/research/information-and-geometry/README.md``;
they were written before the code. The parts draw random problems and compare every
result with a reference that does not use the code under test. A bound that is broken or
a target that is missed is a violation, and the exit status is one::

    PYTHONPATH=src:. python -m tools.information_campaign --seed 1
    PYTHONPATH=src:. python -m tools.information_campaign --part channels --count 20

Needs NumPy, SciPy, ``mpmath`` and ``clarabel`` for the references.

References:
    [EQ-INFO-CAP-001], [EQ-INFO-RD-001], [EQ-INFO-NML-001], [EQ-INFO-CTW-001],
    [EQ-INFO-MULTI-003], [EQ-INFO-SAMPLE-001], [EQ-INFO-LIMIT-001],
    [EQ-INFO-PROJECT-001], [EQ-OPT-GP-001].

"""
