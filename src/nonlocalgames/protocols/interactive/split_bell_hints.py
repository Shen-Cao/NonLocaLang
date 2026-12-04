"""Discriminating a trusted split Bell input with the same classical hint at both provers."""
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from ...quantum.exact import RationalMatrix
from ...quantum.exact.scalars import exact_scalar
from ._bell import BELL_PROJECTORS, split_bell_xor_test
from ._plan import _bounded, _label, _table
from .model import (
    BobMove, FirstMove, KrausTerm, PrivateCase, ReplayLimits, Scalar, TwoProverProtocol,
    TwoProverStrategy,
)
from .two_prover_events import TwoProverProgram


# One private draw per listed (Bell label t, common hint h, joint mass p).
HintLaw = tuple[tuple[int, int, Scalar], ...]
_Readout = Literal["local_pauli", "hint_only"]
_LABELS = range(4)
_ZERO = RationalMatrix(((0, 0), (0, 0)))
_ID = RationalMatrix(((1, 0), (0, 1)))
_Z = (RationalMatrix(((1, 0), (0, 0))), RationalMatrix(((0, 0), (0, 1))))
_HALF = Fraction(1, 2)
_X = tuple(RationalMatrix(((_HALF, sign*_HALF), (sign*_HALF, _HALF))) for sign in (1, -1))


def phase_bit_hint() -> HintLaw:
    """Uniform t = 2*x+z; the common hint is z."""
    return tuple((t, t % 2, Fraction(1, 4)) for t in _LABELS)


def reveal_or_erase_hint(reveal: Scalar) -> HintLaw:
    """Uniform t. Reveal t with the given probability, independently of t; 4 means erasure.

    Each label's reveal and erase draws are kept, even at probabilities zero and one.
    """
    r = exact_scalar(reveal)
    if not 0 <= r <= 1:
        raise ValueError("reveal must lie in [0, 1]")
    yes, no = exact_scalar(r / 4), exact_scalar((1-r) / 4)
    return tuple(draw for t in _LABELS for draw in ((t, t, yes), (t, 4, no)))


def _joint(law, limits, *, replay):
    if not isinstance(limits, ReplayLimits):
        raise TypeError("Expected ReplayLimits")
    cap, bits = limits.exact.max_events, limits.exact.max_scalar_bits
    _table(law, cap, "hint draws")
    if replay:
        _bounded(16*len(law), cap, "transcript leaves")
    rows, draws = {}, []
    total = Fraction(0)
    for draw in law:
        if type(draw) is not tuple or len(draw) != 3:
            raise ValueError("Expected a (Bell label, hint, joint mass) tuple per draw")
        t, h, value = draw
        if type(t) is not int or t not in _LABELS:
            raise ValueError("Bell labels must be integers 0 to 3")
        _label(h)
        p = exact_scalar(value, max_bits=bits)
        if not 0 <= p <= 1:
            raise ValueError("Joint mass must lie in [0, 1]")
        row = rows.setdefault(h, {})
        if t in row:
            raise ValueError("Duplicate (Bell label, hint) draw")
        row[t] = p
        total = exact_scalar(total+p, max_bits=bits)
        draws.append((t, h, p))
    if total != 1:
        raise ValueError("Joint masses must sum to one")
    return draws, rows


def _top_pair(row):
    # Smaller label breaks ties, including in all-zero rows (never condition on them).
    return sorted(_LABELS, key=lambda t: -row.get(t, 0))[:2]


@dataclass(frozen=True, slots=True)
class CommonHintScores:
    """Optimal guessing probabilities without and with the trusted split input, respectively."""
    hint_only: Fraction
    with_bell_input: Fraction


def common_hint_scores(law: HintLaw, *, limits: ReplayLimits = ReplayLimits()) -> CommonHintScores:
    """Add the top one and top two *joint masses* per hint, without dividing by a hint's mass.

    The latter is tight for the specified Bell ensemble and shared hint, with no communication
    or shared entanglement other than the input. Any auxiliary state must be separable and
    label-independent given the hint. See docs/split-bell-hints.md for the proof.
    """
    _, rows = _joint(law, limits, replay=False)
    best = pair = Fraction(0)
    bits = limits.exact.max_scalar_bits
    for row in rows.values():
        t, u = _top_pair(row)
        best = exact_scalar(best+row.get(t, 0), max_bits=bits)
        pair = exact_scalar(pair+row.get(t, 0)+row.get(u, 0), max_bits=bits)
    return CommonHintScores(best, pair)


def _moves(h, row, readout):
    t, u = _top_pair(row)
    a = [_ZERO]*4
    b = [_ZERO]*4
    if readout == "hint_only" or not row.get(u, 0):
        a[t] = b[0] = _ID
    else:
        delta = t ^ u
        # ZZ measures bit 1 (shift x); XX measures bit 0 (phase z).
        bit = 1 if delta & 2 else 0
        offset = (t >> bit) & 1
        for i, effect in enumerate(_Z if bit else _X):
            # Answer XOR is t when the parity matches t's sign, and u otherwise.
            a[t ^ (delta * (i ^ offset))] = effect
            b[delta * i] = effect
    return (FirstMove(h, tuple((KrausTerm(1, effect),) for effect in a)), BobMove(h, tuple(b)))


def split_bell_hint_program(law: HintLaw, *, readout: _Readout = "local_pauli",
                            limits: ReplayLimits = ReplayLimits()) -> TwoProverProgram:
    """Build a case-only program attaining the corresponding common_hint_scores entry.

    Each distinct (t,h,p) is a private case in the supplied order, including zero-mass cases.
    Both provers receive h, one qubit of Bell[t], and nothing else. Their two-bit answers are
    XORed by the verifier. Local Pauli readout distinguishes the most likely pair at each h;
    hint_only ignores the qubits. Limits bound the draw/leaf count and scalar parsing here;
    pass any custom limits to replay_two_prover too for full table and physics validation.
    """
    if readout not in ("local_pauli", "hint_only"):
        raise ValueError("readout must be local_pauli or hint_only")
    draws, rows = _joint(law, limits, replay=True)
    cases = tuple(PrivateCase(p, h, BELL_PROJECTORS[t], split_bell_xor_test(t, h))
                  for t, h, p in draws)
    protocol = TwoProverProtocol(reference_dimension=1, alice_dimension=2, bob_dimension=2,
                                 cases=cases)
    moves = tuple(_moves(h, rows[h], readout) for h in sorted(rows))
    strategy = TwoProverStrategy(tuple(a for a, _ in moves), tuple(b for _, b in moves))
    return TwoProverProgram.from_tables(protocol, strategy,
                                        bob_questions_by_case=tuple(h for _, h, _ in draws))
