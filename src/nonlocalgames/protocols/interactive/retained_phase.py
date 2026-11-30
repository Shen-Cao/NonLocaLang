"""Two fixed X readouts and a phase-sensitive terminal effect on the verifier's qubit."""
from fractions import Fraction
from typing import Literal

from ...quantum.exact import RationalMatrix
from ...quantum.exact.algebra import scale
from .model import (
    BobMove, Continuation, FirstMove, KrausTerm, PrivateCase, TwoProverProtocol,
    TwoProverStrategy,
)


_Source = Literal["matched", "conjugate", "dephased"]
_Readout = Literal["phase", "x", "y"]


def _ghz_density(source: _Source) -> RationalMatrix:
    if source not in ("matched", "conjugate", "dephased"):
        raise ValueError("source must be matched, conjugate, or dephased")
    # R_keep ⊗ Q_B ⊗ Q_A. R-dephasing removes just the |111><000| pair.
    real = [[0]*8 for _ in range(8)]
    imag = [[0]*8 for _ in range(8)]
    real[0][0] = real[7][7] = Fraction(1, 2)
    if source != "dephased":
        real[7][0] = real[0][7] = Fraction(3, 10)
        imag[7][0] = Fraction(2 if source == "matched" else -2, 5)
        imag[0][7] = -imag[7][0]
    return RationalMatrix(real, imag)


def _equatorial_effects(x, y):
    """Projectors for signs +1 and -1 of x X + y Y (x² + y² = 1)."""
    return tuple(scale(RationalMatrix(((1, s*x), (s*x, 1)), ((0, -s*y), (s*y, 0))),
                       Fraction(1, 2)) for s in (1, -1))


def retained_verifier_phase(
    source: _Source = "matched", *, readout: _Readout = "phase",
) -> tuple[TwoProverProtocol, TwoProverStrategy]:
    """Test answer parity on a retained GHZ qubit; no answer or parity is forwarded.

    The matched state has |111> amplitude (3+4i)/5 relative to |000>.
    Controls conjugate that phase or Z-dephase the verifier's qubit. Both
    provers always measure X. The verifier reads (3X+4Y)/5, X or Y and
    accepts when its sign equals the product of the two reported X signs.
    """
    state = _ghz_density(source)
    x_effects = _equatorial_effects(1, 0)
    if readout == "phase":
        verifier_effects = _equatorial_effects(Fraction(3, 5), Fraction(4, 5))
    elif readout == "x":
        verifier_effects = x_effects
    elif readout == "y":
        verifier_effects = _equatorial_effects(0, 1)
    else:
        raise ValueError("readout must be phase, x, or y")
    # Only the terminal verifier effect depends on both answers.
    follow = tuple(Continuation(0, tuple(verifier_effects[a ^ b] for b in range(2)))
                   for a in range(2))
    protocol = TwoProverProtocol(reference_dimension=2, alice_dimension=2, bob_dimension=2,
                                 cases=(PrivateCase(1, 0, state, follow),))
    alice = FirstMove(0, tuple((KrausTerm(1, p),) for p in x_effects))
    return protocol, TwoProverStrategy((alice,), (BobMove(0, x_effects),))
