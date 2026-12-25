"""Measure the methods for groups and operators against targets fixed in advance.

The targets are in section 4 of ``docs/research/groups-and-operators/README.md``;
they were written before the code. The parts draw random problems and compare every
result with a reference that does not use the code under test. A bound that is broken or
a target that is missed is a violation, and the exit status is one::

    PYTHONPATH=src:. python -m tools.groups_campaign --seed 1
    PYTHONPATH=src:. python -m tools.groups_campaign --part densities --count 20

Needs ``mpmath``, NumPy and SciPy for the references.

References:
    [EQ-LIE-ALG-001], [EQ-LIE-BCH-002], [EQ-LIE-HARM-001], [EQ-DIR-BINGHAM-001],
    [EQ-FILT-GROUP-001], [EQ-POSE-SYNC-002], [EQ-SPEC-FUN-001], [EQ-SPEC-ACT-001],
    [EQ-OPER-RES-001], [EQ-OPER-GAP-001], [EQ-OPER-ULAM-003], [EQ-CARL-002],
    [EQ-MATEQ-ADI-003], [EQ-REDUCE-BT-001], [EQ-SETS-LP-001], [EQ-DYN-BARRIER-001],
    [EQ-SPDE-MODE-001], [EQ-SYM-OBS-001], [EQ-OPER-LIFT-002].

"""
