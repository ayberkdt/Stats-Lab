"""Time and memory of the library's nonlinear multistart solver for degree-9 rules.

Runs ``solve_ninth_degree_rule(n, seed, restarts)`` with the settings that produced the
stored rules (ADR-0319 Decision 4) and prints wall time, peak traced memory, points and
negative mass. Usage: ``PYTHONPATH=src python formal/scripts/time_nonlinear_solver.py N
SEED RESTARTS``.
"""

import json
import sys
import time
import tracemalloc

from uncertis.measurement.estimation.cubature_ninth_degree import (
    solve_ninth_degree_rule,
)

n, seed, restarts = (int(v) for v in sys.argv[1:4])
tracemalloc.start()
t0 = time.perf_counter()
try:
    rule = solve_ninth_degree_rule(n, seed=seed, restarts=restarts)
    out = dict(
        points=len(rule.points),
        negative_mass=rule.negative_mass,
        max_residual=max(abs(r) for r in rule.residuals),
    )
except ValueError as exc:
    out = dict(error=str(exc))
out.update(
    dim=n,
    seed=seed,
    restarts=restarts,
    seconds=round(time.perf_counter() - t0, 1),
    peak_mb=round(tracemalloc.get_traced_memory()[1] / 2**20, 1),
)
print(json.dumps(out))
