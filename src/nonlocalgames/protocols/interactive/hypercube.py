"""A fixed-role, two-bit slice of the Clifford-verifier hypercube protocol."""
from fractions import Fraction
from typing import Literal

from ...quantum.exact import RationalMatrix
from .model import (
    BobMove, Continuation, FirstMove, KrausTerm, PrivateCase, TwoProverProtocol, TwoProverStrategy,
)


_LABELS = (0, 1, 2, 3)  # the ordered two-bit strings 00, 01, 10, 11
_GLOBAL = 4  # Alice's other constraint questions are 4+s for s = 1, 2, 3.
_GLOBAL_MASKS = (0, 1, 2, 4, 8)  # restricted alphabet: all plus or a single minus
_PAIR_MASKS = (0, 1, 2, 3)  # full two-sign assignment
_FRAMES = (
    _LABELS, (0, 2, 1, 3), (2, 3, 0, 1), (1, 0, 3, 2), (0, 1, 3, 2), (0, 3, 2, 1),
)  # I, swap, X1, X2, CNOT 1→2, CNOT 2→1; qubit 1 is the high bit.
_BITS = (0, 1)
_REJECT, _ACCEPT = RationalMatrix(((0,),)), RationalMatrix(((1,),))
_Frame = Literal["matched", "stale_state", "stale_question"]
_Responses = Literal["canonical", "all_plus"]


def _parity_set(s: int) -> tuple[int, ...]:
    return tuple(i for i in _LABELS if (i & s).bit_count() % 2)


def _state(xs: tuple[int, ...], frame: tuple[int, ...], dephase: bool) -> RationalMatrix:
    # In B⊗A order, the ket has equal amplitude on |frame[x], x⟩, x in xs.
    # Form its normalized *density* directly; no irrational ket entries.
    support = {4*frame[x] + x for x in xs}
    weight = Fraction(1, len(xs))
    return RationalMatrix(tuple(tuple(
        weight if i in support and j in support and (not dephase or i == j) else 0
        for j in range(16)) for i in range(16)))


def _projectors(answers: tuple[int, ...], n: int) -> tuple[RationalMatrix, ...]:
    """Group the four basis states by their declared answer, including empty groups."""
    return tuple(RationalMatrix(tuple(tuple(int(i == j and answers[i] == y) for j in _LABELS)
                                      for i in _LABELS)) for y in range(n))


def _strategy(responses: _Responses) -> TwoProverStrategy:
    def measurement(answers, n):
        return _projectors((0, 0, 0, 0) if responses == "all_plus" else answers, n)

    def alice_move(question, effects):
        # For a projector P, a single Kraus operator P has effect P†P=P.
        return FirstMove(question, tuple((KrausTerm(1, p),) for p in effects))

    generators = tuple(measurement(tuple(int(x == j) for x in _LABELS), 2) for j in _LABELS)
    alice = [alice_move(i, generators[i]) for i in _LABELS]
    alice.append(alice_move(_GLOBAL, measurement((1, 2, 3, 4), len(_GLOBAL_MASKS))))
    for s in (1, 2, 3):
        left, right = _parity_set(s)
        # Bit 0 (resp. 1) says the left (resp. right) generator has sign −1.
        masks = tuple(int(x == left) + 2*int(x == right) for x in _LABELS)
        alice.append(alice_move(_GLOBAL+s, measurement(masks, len(_PAIR_MASKS))))
    return TwoProverStrategy(tuple(alice), tuple(BobMove(j, generators[j]) for j in _LABELS))


def _constraint(j: int, position: int, masks: tuple[int, ...], target: int):
    # Alice reports an entire assignment; Bob independently reports one sign.
    return tuple(Continuation(j, tuple(
        _ACCEPT if mask.bit_count() % 2 == target and ((mask >> position) & 1) == b else _REJECT
        for b in _BITS)) for mask in masks)


def hypercube_slice(
    responses: _Responses = "canonical", *, flip_private_parity: bool = False,
    type3_frame: _Frame = "matched", dephase: bool = False,
) -> tuple[TwoProverProtocol, TwoProverStrategy]:
    """Build 40 private cases and shared Alice/Bob tables for replay_two_prover.

    The three test families have equal prior. Alice is always the constraint
    prover (or the first generator in Type 3); Bob receives only a generator.
    Sign −1 is encoded by bit 1. Responses may be canonical projectors or all
    plus. flip_private_parity reverses only the Type-2 verifier test; stale
    frames omit either the Type-3 state rotation or Bob's question rotation.
    dephase removes off-diagonal entries from every prepared input.

    This is a finite example of Section 4.1 of arXiv:2606.16425v1, not the
    full sampler, a strategy optimizer, or a circuit-depth certificate.
    """
    if responses not in ("canonical", "all_plus"):
        raise ValueError("responses must be canonical or all_plus")
    if type3_frame not in ("matched", "stale_state", "stale_question"):
        raise ValueError("type3_frame must be matched, stale_state, or stale_question")
    if type(flip_private_parity) is not bool or type(dephase) is not bool:
        raise TypeError("flip_private_parity and dephase must be booleans")

    bell = _state(_LABELS, _LABELS, dephase)
    cases = [PrivateCase(Fraction(1, 12), _GLOBAL, bell, _constraint(j, j, _GLOBAL_MASKS, 1))
             for j in _LABELS]
    for s in (1, 2, 3):
        js = _parity_set(s)
        # Complementary parity subspaces each have Born probability 1/2.
        projected = (_state(tuple(x for x in _LABELS if x not in js), _LABELS, dephase),
                     _state(js, _LABELS, dephase))
        for position, j in enumerate(js):
            for t in _BITS:
                follow = _constraint(j, position, _PAIR_MASKS, t ^ flip_private_parity)
                cases.append(PrivateCase(Fraction(1, 36), _GLOBAL+s, projected[t], follow))
    for frame in _FRAMES:
        state = bell if type3_frame == "stale_state" else _state(_LABELS, frame, dephase)
        for i in _LABELS:
            j = i if type3_frame == "stale_question" else frame[i]
            follow = (Continuation(j, (_ACCEPT, _REJECT)), Continuation(j, (_REJECT, _ACCEPT)))
            cases.append(PrivateCase(Fraction(1, 72), i, state, follow))
    return (TwoProverProtocol(reference_dimension=1, alice_dimension=4, bob_dimension=4,
                              cases=tuple(cases)), _strategy(responses))
