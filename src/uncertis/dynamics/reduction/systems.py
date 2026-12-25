"""Linear systems with inputs and outputs.

References:
    [REF-ANTOULAS-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis.numerics.linalg import CSCMatrix, CSRMatrix
from uncertis.numerics.matrix_equations import (
    ShiftedSystem,
    low_rank_lyapunov,
    lyapunov_factor,
)

Matrix = tuple[tuple[float, ...], ...]
Rows = Sequence[Sequence[float]]
Sparse = CSRMatrix | CSCMatrix


@dataclass(frozen=True)
class LinearSystem:
    """The system ``M x' = A x + B u`` with the outputs ``y = C x + D u``.

    Args:
        state: The matrix ``A`` as rows, or sparse for many states.
        inputs: The matrix ``B``, one row per state.
        outputs: The matrix ``C``, one row per output.
        feedthrough: The matrix ``D``; zero if it is left out.
        mass: The symmetric positive definite matrix ``M``; one if it is left out.

    References:
        [EQ-REDUCE-SYS-001], [REF-ANTOULAS-2005]. No other equation is evaluated.

    """

    state: Rows | Sparse
    inputs: Rows
    outputs: Rows
    feedthrough: Rows | None = None
    mass: Rows | Sparse | None = None

    @_equation("EQ-REDUCE-SYS-001")
    def __post_init__(self) -> None:
        """Check the shapes and store plain matrices as tuples.

        References:
            [EQ-REDUCE-SYS-001]. No other equation is evaluated.

        """
        for name in ("state", "inputs", "outputs", "feedthrough", "mass"):
            value = getattr(self, name)
            if value is None or isinstance(value, CSRMatrix | CSCMatrix):
                continue
            rows = tuple(tuple(float(v) for v in row) for row in value)
            if not rows or not rows[0] or len({len(row) for row in rows}) != 1:
                raise ValueError(f"{name} must be a matrix")
            if not all(math.isfinite(v) for row in rows for v in row):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, rows)
        n = self.size
        shapes = [(self.state, (n, n), "state")]
        if self.mass is not None:
            shapes.append((self.mass, (n, n), "mass"))
        for matrix, wanted, name in shapes:
            found = (
                matrix.shape
                if isinstance(matrix, CSRMatrix | CSCMatrix)
                else (len(matrix), len(matrix[0]))
            )
            if found != wanted:
                raise ValueError(f"{name} must be square and fit to the inputs")
        if len(self.outputs[0]) != n:
            raise ValueError("outputs must have one column per state")
        if self.feedthrough is not None and (
            len(self.feedthrough) != len(self.outputs)
            or len(self.feedthrough[0]) != len(self.inputs[0])
        ):
            raise ValueError("feedthrough must have the rows of C and the columns of B")

    @property
    @_equation("EQ-REDUCE-SYS-001")
    def size(self) -> int:
        """Return the number of states.

        References:
            [EQ-REDUCE-SYS-001]. No other equation is evaluated.

        """
        return len(self.inputs)

    @property
    @_equation("EQ-REDUCE-SYS-001")
    def is_sparse(self) -> bool:
        """Return whether the matrix of the states is sparse.

        References:
            [EQ-REDUCE-SYS-001]. No other equation is evaluated.

        """
        return isinstance(self.state, CSRMatrix | CSCMatrix)

    @_equation("EQ-REDUCE-SYS-001")
    def transfer(self, value: complex) -> tuple[tuple[complex, ...], ...]:
        """Return ``C (s M - A)^(-1) B + D``.

        For ``s = i w`` this is the response to a periodic input with the frequency
        ``w``.

        Raises:
            ArithmeticError: If ``s`` is an eigenvalue.

        References:
            [EQ-REDUCE-SYS-001]. No other equation is evaluated.

        """
        solver = ShiftedSystem(self.state, self.mass)
        columns = [list(c) for c in zip(*self.inputs, strict=True)]
        # ``(A - s M)^(-1) B`` has the opposite sign.
        real, imaginary = solver.solve(-complex(value), columns)
        found = []
        for i, row in enumerate(self.outputs):
            line = []
            for j in range(len(columns)):
                total = -complex(
                    math.fsum(a * b for a, b in zip(row, real[j], strict=True)),
                    math.fsum(a * b for a, b in zip(row, imaginary[j], strict=True))
                    if imaginary
                    else 0.0,
                )
                if self.feedthrough is not None:
                    total += self.feedthrough[i][j]
                line.append(total)
            found.append(tuple(line))
        return tuple(found)

    @_equation("EQ-REDUCE-SYS-001")
    def noise_deviation(self) -> tuple[tuple[float, float], ...]:
        """Return bounds of the standard deviation of each output driven by noise.

        ``u`` is white noise with unit intensity, ``M dx = A x dt + B dW``, and the
        system has forgotten its start.

        Raises:
            ValueError: If the system is not stable, if noise reaches an output
                directly, or if the energy of a sparse system need not fall.

        References:
            [EQ-REDUCE-SYS-001]. No other equation is evaluated.

        """
        if self.feedthrough is not None and any(v for r in self.feedthrough for v in r):
            raise ValueError(
                "an output with a direct part of the noise has no variance"
            )
        if self.is_sparse:
            solution = low_rank_lyapunov(self.state, self.inputs, mass=self.mass)
            pairs = [solution.quadratic(row) for row in self.outputs]
        else:
            assert not isinstance(self.state, CSRMatrix | CSCMatrix)
            assert not isinstance(self.mass, CSRMatrix | CSCMatrix)
            root = lyapunov_factor(self.state, self.inputs, mass=self.mass)
            values = [_square(row, root) for row in self.outputs]
            slack = 64.0 * self.size * 2.0**-53
            pairs = [(v * (1.0 - slack), v * (1.0 + slack)) for v in values]
        return tuple((math.sqrt(low), math.sqrt(high)) for low, high in pairs)


@_equation("EQ-REDUCE-SYS-001")
def _square(row: Sequence[float], root: Matrix) -> float:
    """Return ``c L L' c'``.

    References:
        [EQ-REDUCE-SYS-001]. No other equation is evaluated.

    """
    return math.fsum(
        math.fsum(c * r[j] for c, r in zip(row, root, strict=True)) ** 2
        for j in range(len(root[0]))
    )
