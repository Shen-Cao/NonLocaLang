"""Rational Bell projectors and the split-input XOR test, label t = 2*x+z."""
from fractions import Fraction

from ...quantum.exact import RationalMatrix
from .model import Continuation


# Relative to Φ+, apply X^x Z^z to the second qubit. Only the normalized
# projectors need rational entries, not the four kets themselves.
BELL_PROJECTORS = tuple(
    RationalMatrix(tuple(tuple(Fraction(a*b, 2) for b in ket) for a in ket))
    for ket in ((1, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, 0), (0, 1, -1, 0))
)


_NO, _YES = RationalMatrix(((0,),)), RationalMatrix(((1,),))


def split_bell_xor_test(label: int, question: int) -> tuple[Continuation, ...]:
    """Deliver a fixed Bob question at every Alice answer; accept iff a XOR b = label."""
    return tuple(Continuation(question, tuple(_YES if (a ^ b) == label else _NO for b in range(4)))
                 for a in range(4))
