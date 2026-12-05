"""A single study object that runs every UQ analysis on one model.

``UQStudy`` is the integration layer: it owns one
:class:`~uncertis.uq.modeling.ProbabilisticModel`, one root random stream, and a
log of every analysis performed. Each stage draws its randomness from a named
child stream, so the whole study is reproducible from one seed, and every
stage records the forward-model evaluations it charged. The study does not
re-implement any method; it calls the domain packages and keeps their results.

Accounting and provenance:

- Every stage record states its status (``"complete"``, ``"aborted"``, or
  ``"budget-exceeded"``), completed and failed evaluations, cache hits, the
  stage settings, any convergence warnings, and the input law it used
  (a label such as ``"prior"`` or ``"posterior #1"`` with a stable hash).
  A stage that raises after spending evaluations is still recorded, so
  :attr:`UQStudy.total_evaluations` never under-states the cost.
- An optional ``evaluation_budget`` refuses a stage whose cost is known and
  too large before it runs, and stops any other stage at the limit.
- :meth:`UQStudy.adopt_posterior` (or :meth:`UQStudy.with_inputs`) replaces
  the input law, so stages after a calibration use the posterior.
- :meth:`UQStudy.to_dict`, :meth:`UQStudy.to_json`, and
  :meth:`UQStudy.save_json` write a JSON record with the library and Python
  versions, platform, UTC creation time, root seed, and every stage.

The implementation is split by domain: ``_records`` holds the result
records, ``_context`` and ``_base`` the shared bookkeeping, one mixin module
per group of stages holds the stage methods, and ``_core`` composes
:class:`UQStudy` (ADR-0073). Only the names imported here are public.

References:
    [REF-SMITH-UQ-2024, Chapter 1].

"""

from uncertis.workflow.study._core import UQStudy as UQStudy
from uncertis.workflow.study._records import STAGE_STATUSES as STAGE_STATUSES
from uncertis.workflow.study._records import DesignPointAnalysis as DesignPointAnalysis
from uncertis.workflow.study._records import (
    DesignRecommendation as DesignRecommendation,
)
from uncertis.workflow.study._records import DiscrepancyAnalysis as DiscrepancyAnalysis
from uncertis.workflow.study._records import (
    DiscrepancyStudyPrediction as DiscrepancyStudyPrediction,
)
from uncertis.workflow.study._records import (
    InformationSensitivity as InformationSensitivity,
)
from uncertis.workflow.study._records import StageRecord as StageRecord
from uncertis.workflow.study._records import TailAnalysis as TailAnalysis
from uncertis.workflow.study._records import TargetedPropagation as TargetedPropagation
