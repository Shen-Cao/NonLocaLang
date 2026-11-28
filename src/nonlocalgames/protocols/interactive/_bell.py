"""Shared rational Bell projectors in label order 2*x+z (ZZ, XX parity bits)."""
from fractions import Fraction

from ...quantum.exact import RationalMatrix


# Relative to Φ+, apply X^x Z^z to the second qubit. Only the normalized
# projectors need rational entries, not the four kets themselves.
BELL_PROJECTORS = tuple(
    RationalMatrix(tuple(tuple(Fraction(a*b, 2) for b in ket) for a in ket))
    for ket in ((1, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, 0), (0, 1, -1, 0))
)
