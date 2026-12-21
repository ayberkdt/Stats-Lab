"""Run-level leakage check between calibration and validation records.

Points of one run are correlated through the run's shared conditions, so a
validation set that contains points from a run used for calibration, or for
threshold tuning, is not independent of it even when no single point repeats.
:func:`check_run_leakage` reports every run that appears in both sets, every
record that appears in both sets and every record whose run identifier is
missing; a record without a run identifier cannot be placed on either side of
the split, so it is reported instead of being assumed clean
[EQ-MEAS-QC-016].

Experimental (unreleased; ADR-0170).

References:
    Equation [EQ-MEAS-QC-016]. [REF-JCGM-200-2012] for the notion of
    repeatability conditions of one run.

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method

__all__ = ["RunLeakageReport", "check_run_leakage"]


@dataclass(frozen=True)
class RunLeakageReport:
    """Result of a run-level leakage check.

    Attributes:
        shared_runs: Run identifiers present in both sets, sorted.
        shared_records: Record identifiers present in both sets, sorted.
        missing_run_calibration: Record identifiers without a run identifier
            in the calibration set.
        missing_run_validation: Record identifiers without a run identifier
            in the validation set.
        n_calibration_runs: Distinct run identifiers in the calibration set.
        n_validation_runs: Distinct run identifiers in the validation set.

    References:
        [EQ-MEAS-QC-016]. No mathematical equation is evaluated.

    """

    shared_runs: tuple[str, ...]
    shared_records: tuple[str, ...]
    missing_run_calibration: tuple[str, ...]
    missing_run_validation: tuple[str, ...]
    n_calibration_runs: int
    n_validation_runs: int

    @property
    @_equation("EQ-MEAS-QC-016")
    def clean(self) -> bool:
        """Return whether no run is shared and no run identifier is missing.

        References:
            [EQ-MEAS-QC-016]. No mathematical equation is evaluated.

        """
        return not (
            self.shared_runs
            or self.shared_records
            or self.missing_run_calibration
            or self.missing_run_validation
        )


@_equation("EQ-MEAS-QC-016")
def _pairs(records: Iterable[Any]) -> list[tuple[str, str | None]]:
    """Return ``(record id, run id)`` pairs from records or 2-tuples.

    Args:
        records: Objects with ``record_id`` and ``run_id`` attributes, or
            ``(record_id, run_id)`` pairs.

    Returns:
        The pairs; an empty or ``None`` run identifier becomes ``None``.

    References:
        [EQ-MEAS-QC-016]. No mathematical equation is evaluated.

    """
    out: list[tuple[str, str | None]] = []
    for item in records:
        if hasattr(item, "record_id"):
            record_id, run_id = item.record_id, item.run_id
        else:
            record_id, run_id = item
        run = None if run_id is None or not str(run_id).strip() else str(run_id)
        out.append((str(record_id), run))
    return out


@_equation("EQ-MEAS-QC-016")
@_scientific_method(
    "uncertis.check_run_leakage", operation="measurement.data.run_leakage_check"
)
def check_run_leakage(
    calibration: Sequence[Any], validation: Sequence[Any]
) -> RunLeakageReport:
    """Report runs and records that appear in both sets, and missing run IDs.

    Args:
        calibration: Calibration (training, threshold-tuning) records, as
            objects with ``record_id`` and ``run_id`` or as pairs.
        validation: Validation records in the same form.

    Returns:
        The report; ``clean`` is true only if the sets share no run and no
        record and every record has a run identifier.

    References:
        [EQ-MEAS-QC-016]. No mathematical equation is evaluated.

    """
    cal = _pairs(calibration)
    val = _pairs(validation)
    cal_runs = {run for _, run in cal if run is not None}
    val_runs = {run for _, run in val if run is not None}
    shared_records = {rid for rid, _ in cal} & {rid for rid, _ in val}
    return RunLeakageReport(
        tuple(sorted(cal_runs & val_runs)),
        tuple(sorted(shared_records)),
        tuple(rid for rid, run in cal if run is None),
        tuple(rid for rid, run in val if run is None),
        len(cal_runs),
        len(val_runs),
    )
