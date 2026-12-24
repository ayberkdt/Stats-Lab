"""Counts and measured numbers of one part of the campaign.

References:
    [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

REFUSALS = (ValueError, ArithmeticError)


@dataclass
class Tally:
    """Counts of one part of the campaign.

    Attributes:
        checks: Number of comparisons.
        outcomes: Counts by name.
        numbers: Measured numbers by name, of which the report gives quantiles.
        violations: Descriptions of broken bounds and missed targets.

    References:
        [EQ-OPER-RES-001]. No equation is evaluated.

    """

    checks: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    numbers: dict[str, list[float]] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)

    def expect(self, holds: Any, where: str) -> None:
        """Count a comparison and note a failure.

        References:
            [EQ-OPER-RES-001]. No equation is evaluated.

        """
        self.checks += 1
        if not holds:
            self.violations.append(where)

    def note(self, name: str, value: float) -> None:
        """Store a measured number.

        References:
            [EQ-OPER-RES-001]. No equation is evaluated.

        """
        self.numbers.setdefault(name, []).append(float(value))
