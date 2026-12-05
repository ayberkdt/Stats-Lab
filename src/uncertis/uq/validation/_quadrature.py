"""Compatibility import: tanh-sinh quadrature now lives in ``numerics``."""

from uncertis.numerics.quadrature.double_exponential import DEQuadrature, tanh_sinh

__all__ = ["DEQuadrature", "tanh_sinh"]
