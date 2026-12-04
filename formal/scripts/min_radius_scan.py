"""Smallest node radius (grid 1/4) at which the LP finds a certified positive rule.

For each dimension it scans the radius limit upwards in steps of 1/4 from 2.0 and stops
at the first certified rule (dense pool: up to d non-zero entries, two distinct radii).
Run: ``python formal/scripts/min_radius_scan.py 2 3 4 5 6``.
"""

import json
import sys

sys.path.insert(0, "formal/scripts")
from positive_cubature_lp import build  # noqa: E402

for d in (int(v) for v in sys.argv[1:]):
    r = 2.0
    while r <= 6.0:
        info, rule = build(d, 9, 4, r, 0.0, False, max_nonzero=d, max_distinct=2)
        if info.get("result") == "certified":
            print(
                json.dumps(
                    dict(
                        dim=d,
                        min_radius_limit=r,
                        points=info["points"],
                        max_radius=info["max_radius"],
                        seconds=info["total_s"],
                    )
                )
            )
            break
        r += 0.25
    else:
        print(json.dumps(dict(dim=d, min_radius_limit=None)))
