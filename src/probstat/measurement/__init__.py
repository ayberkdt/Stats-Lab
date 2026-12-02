"""Physical measurement: calibration, inverse prediction and measurement records.

The package sits at layer 5, beside ``design`` and ``validation``: it may
import ``inverse`` (4), ``inference`` and ``uq`` (2) and the foundations,
and it is imported by ``risk`` (6) and ``workflow`` (7). Units, dimensions
and scale types are records in :mod:`probstat.foundations`; measurement
sources and their scoped covariance are in :mod:`probstat.uq`.

Main entry points:
    ``ols_line``, ``deming_line``, ``york_line``: the straight-line
        calibration ladder, fitted with the indication as a function of the
        reference value. ``york_line`` returns both standard-error
        conventions in use.
    ``inverse_prediction``: ``x = (z - b) / a`` with a covariance-aware
        :class:`~probstat.uq.UncertaintyBudget` and an optional Monte Carlo
        measure of the first-order gap.
    ``read_indications_csv``: the import of recorded indications with
        their source identifiers; missing cells stay missing.
    ``polynomial_calibration``: weighted polynomial calibration by scaled
        QR; predictions carry their uncertainty and an extrapolation flag.
    ``normal_detection_limits``, ``poisson_critical_count``: decision
        levels and detection limits; ``fieller_set``: the exact confidence
        set of a ratio, unbounded when the denominator is uncertain.
    ``split_holdout`` and ``holdout_check``: keep one reference level out of
        the fit and test the inverse prediction against it.

    The seeded run plan is ``probstat.design.randomized_run_order``; the
    campaign report is ``probstat.workflow.calibration_report``.

Assumptions:
    Calibration is the relation between reference values and indications
    (VIM 2.39); it is not adjustment. Exact references are a declared
    limiting case (``ols_line``), not a default.

Common pitfalls:
    - York standard errors come in two conventions; ``StraightLineFit``
      carries the stated-uncertainty covariance and, separately, the one
      scaled by the reduced chi-square.
    - A Deming fit needs a known variance ratio; an arbitrary ratio changes
      the slope.
    - A ``fieller_set`` may be two rays or the whole line; it is never
      truncated to an interval. ``PolynomialCalibration.predict`` returns
      extrapolated values with ``extrapolated=True`` instead of refusing.
    - First-order inverse uncertainty is low when ``u(a) / a`` is not
      small; request the Monte Carlo check before trusting it.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [REF-JCGM-200-2012, entries 2.39 and 2.48],
    [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-JCGM-100-2008],
    [REF-CURRIE-1968], [REF-FIELLER-1954].

"""

from .calibration import (
    InversePrediction,
    StraightLineFit,
    deming_line,
    deming_slope,
    inverse_prediction,
    ols_line,
    york_line,
)
from .detection import (
    FiellerSet,
    NormalDetectionLimits,
    PoissonCriticalCount,
    fieller_set,
    normal_detection_limits,
    poisson_critical_count,
)
from .holdout import HoldoutCheck, HoldoutSplit, holdout_check, split_holdout
from .polynomial import (
    CalibrationPrediction,
    PolynomialCalibration,
    polynomial_calibration,
)
from .records import (
    REQUIRED_COLUMNS,
    IndicationRecord,
    IndicationTable,
    read_indications_csv,
    records_to_csv,
)

__all__ = [
    "REQUIRED_COLUMNS",
    "HoldoutCheck",
    "HoldoutSplit",
    "IndicationRecord",
    "IndicationTable",
    "holdout_check",
    "read_indications_csv",
    "records_to_csv",
    "split_holdout",
    "InversePrediction",
    "StraightLineFit",
    "deming_line",
    "deming_slope",
    "inverse_prediction",
    "ols_line",
    "york_line",
    "FiellerSet",
    "NormalDetectionLimits",
    "PoissonCriticalCount",
    "fieller_set",
    "normal_detection_limits",
    "poisson_critical_count",
    "CalibrationPrediction",
    "PolynomialCalibration",
    "polynomial_calibration",
]
