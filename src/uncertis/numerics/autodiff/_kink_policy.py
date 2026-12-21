"""Context-local policy for derivative conventions at kinks (ADR-0343).

At a kink such as ``abs`` at 0 the function has two different one-sided
derivatives and no derivative. Forward mode (:mod:`uncertis.numerics.autodiff.forward`)
and reverse mode (:mod:`uncertis.numerics.autodiff.reverse`) return the
convention 0 there, an element of the subdifferential, and that default is
unchanged. This private module holds the switch that makes the same sites
raise :class:`NonDifferentiableError` instead; the public context manager
that sets it is :func:`uncertis.numerics.strict_kinks`.

The switch is a :class:`contextvars.ContextVar`: it is restored on exit even
after an exception and no module-level flag is mutated. It follows the usual
context-variable rules: a new thread starts with an empty context, an
``asyncio`` task created inside the block inherits it, and a generator
suspended inside the block keeps it on in the caller.

Experimental (unreleased; ADR-0343).

References:
    [REF-GRIEWANK-WALTHER-2008, Chapter 14], [REF-PYTHON-DATAMODEL].

"""

from __future__ import annotations

from contextvars import ContextVar

from uncertis._scimeta import source as _source

__all__: list[str] = []

_STRICT_KINKS: ContextVar[bool] = ContextVar(
    "uncertis_numerics_strict_kinks", default=False
)


class NonDifferentiableError(ValueError):
    """A derivative was requested where it is unbounded or undefined.

    Raised during the recording pass of reverse mode, for example by
    ``admath.sqrt(v)`` at ``v = 0``, and, under the strict kink policy
    (:func:`uncertis.numerics.strict_kinks`), by ``abs`` and ``hypot`` at
    their kinks in both modes. It subclasses ``ValueError`` so that code
    mapping numerical domain errors to ``-inf`` (the HMC/NUTS targets, the PPL
    log-density) treats the point as outside the support.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 14].

    """


# The class was defined in ``reverse_autodiff`` before it moved here (the move
# lets forward mode raise it without an import cycle); keep its public path.
NonDifferentiableError.__module__ = "uncertis.numerics.autodiff.reverse"


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def strict_kinks_active() -> bool:
    """Return whether the strict kink policy is active in this context.

    Returns:
        ``True`` inside :func:`uncertis.numerics.strict_kinks`, ``False``
        otherwise.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    return _STRICT_KINKS.get()


@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Chapter 14",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def kink_refusal(operation: str, point: object) -> NonDifferentiableError:
    """Return the error raised by a kink primitive under the strict policy.

    Args:
        operation: Name of the primitive, for example ``"abs"``.
        point: Primal value at which the kink was evaluated.

    Returns:
        The error to raise; the message names the primitive, the point and
        the convention that the default policy would have returned.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 14]. No mathematical equation is
        evaluated.

    """
    return NonDifferentiableError(
        f"{operation} has a kink at {point!r}: the derivative is not defined "
        "and the strict kink policy refuses the convention 0"
    )
