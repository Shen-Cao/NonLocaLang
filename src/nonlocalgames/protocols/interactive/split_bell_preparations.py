"""Two separated readouts of a Bell input and a trusted, possibly label-dependent resource."""
from fractions import Fraction
from typing import Literal

from ...core._tensor import _basis_indices
from ...quantum.exact import ExactBudget, RationalMatrix, verify_psd_complex
from ...quantum.exact.algebra import add, kron, scale
from ...quantum.exact.budgets import bounded_dimension
from ...quantum.exact.scalars import exact_scalar
from ._bell import BELL_PROJECTORS
from .model import (
    BobMove, Continuation, FirstMove, KrausTerm, PrivateCase, Scalar, TwoProverProtocol,
    TwoProverStrategy,
)


_Readout = Literal["bell", "local_z"]
# Grouped (I_B, I_A, S_B, S_A) ↔ delivered (I_B, S_B, I_A, S_A).
# The middle-wire swap is its own inverse; Q_B precedes Q_A in replay.
_SWAP = _basis_indices((2, 2, 2, 2), (0, 2, 1, 3), 16)


def _swap_middle(state: RationalMatrix) -> RationalMatrix:
    return RationalMatrix(*(tuple(tuple(grid[i][j] for j in _SWAP) for i in _SWAP)
                            for grid in (state.real, state.imag)))


def _diagonal(entries) -> RationalMatrix:
    return RationalMatrix(tuple(tuple(value if i == j else 0 for j in range(4))
                                for i, value in enumerate(entries)))


def _fixture(resources, readout):
    if readout == "bell":
        effects = BELL_PROJECTORS
    elif readout == "local_z":
        # Each party returns 2*(Z bit on input) + (Z bit on resource).
        effects = tuple(_diagonal(tuple(int(i == a) for i in range(4))) for a in range(4))
    else:
        raise ValueError("readout must be bell or local_z")
    alice = FirstMove(0, tuple((KrausTerm(1, projector),) for projector in effects))
    strategy = TwoProverStrategy((alice,), (BobMove(0, effects),))

    no, yes = RationalMatrix(((0,),)), RationalMatrix(((1,),))
    cases = []
    for t, (bell, resource) in enumerate(zip(BELL_PROJECTORS, resources, strict=True)):
        state = _swap_middle(kron(bell, resource))
        follow = tuple(Continuation(0, tuple(yes if (a ^ b) == t else no for b in range(4)))
                       for a in range(4))
        cases.append(PrivateCase(Fraction(1, 4), 0, state, follow))
    return TwoProverProtocol(reference_dimension=1, alice_dimension=4, bob_dimension=4,
                             cases=tuple(cases)), strategy


def independent_split_bell(
    weights: tuple[Scalar, Scalar, Scalar, Scalar] = (1, 0, 0, 0), *, readout: _Readout = "bell",
) -> tuple[TwoProverProtocol, TwoProverStrategy]:
    """Uniform hidden Bell input t and a *fixed* Bell-diagonal two-qubit resource.

    weights are in Φ+, Φ−, Ψ+, Ψ− order. Each party gets one input and one
    resource qubit; both classical questions are 0. Accept exactly when a XOR b = t.
    """
    if type(weights) is not tuple or len(weights) != 4:
        raise ValueError("weights must be a four-entry tuple in Bell-label order")
    weights = tuple(map(exact_scalar, weights))
    if min(weights) < 0 or sum(weights) != 1:
        raise ValueError("Bell weights must be nonnegative and sum to one")
    resource = scale(BELL_PROJECTORS[0], weights[0])
    for w, projector in zip(weights[1:], BELL_PROJECTORS[1:], strict=True):
        resource = add(resource, scale(projector, w))
    return _fixture((resource,)*4, readout)


def phase_linked_split_bell(
    epsilon: Scalar = 1, *, readout: _Readout = "local_z",
) -> tuple[TwoProverProtocol, TwoProverStrategy]:
    """Replace the independent resource, not the Bell input, with separable phase side information.

    With weight epsilon a fair resource bit r and r XOR (t mod 2) go to the two
    parties in the Z basis; otherwise their bits are independent and fair.
    Neither prover learns t from its own qubits or its constant question.
    """
    e = exact_scalar(epsilon)
    if not 0 <= e <= 1:
        raise ValueError("epsilon must lie in [0, 1]")
    resources = []
    for z in range(2):
        diag = tuple((1 + (e if (r ^ s) == z else -e))/4 for r in range(2) for s in range(2))
        resources.append(_diagonal(diag))
    return _fixture(tuple(resources)*2, readout)  # t = 2*x + z


def common_split_bell_resource(protocol: TwoProverProtocol) -> RationalMatrix | None:
    """Return the density σ when all four case matrices equal Bell[t] ⊗ σ.

    A factorization mismatch returns None without deciding whether the case
    matrices are physically valid. Raise for an incorrect layout or if every
    case factors with the same σ but σ is not a density. This only tests the
    supplied preparations; use replay_two_prover for protocol/strategy validation.
    """
    if not isinstance(protocol, TwoProverProtocol):
        raise TypeError("Expected a TwoProverProtocol")
    budget = ExactBudget()
    dims = (protocol.reference_dimension, protocol.bob_dimension, protocol.alice_dimension)
    if tuple(bounded_dimension(d, budget) for d in dims) != (1, 4, 4):
        raise ValueError("Expected R, Q_B, Q_A dimensions (1, 4, 4)")
    if type(protocol.cases) is not tuple or len(protocol.cases) != 4:
        raise ValueError("Expected four cases in Bell-label order")
    for case in protocol.cases:
        if not isinstance(case, PrivateCase) or not isinstance(case.state, RationalMatrix):
            raise TypeError("Expected private cases with exact matrices")
        if case.state.dimension != 16:
            raise ValueError("Expected a four-qubit preparation")
        case.state.check_budget(budget)

    # Tr_I ρ_0 yields the only possible common two-qubit resource; retain its
    # off-diagonals. Comparing FULL states also checks the specified Bell inputs.
    first = _swap_middle(protocol.cases[0].state)
    sigma = RationalMatrix(*(tuple(tuple(sum(grid[4*i+r][4*i+s] for i in range(4))
                                        for s in range(4)) for r in range(4))
                            for grid in (first.real, first.imag)))
    if any(c.state != _swap_middle(kron(bell, sigma))
           for c, bell in zip(protocol.cases, BELL_PROJECTORS, strict=True)):
        return None
    if sigma.trace() != (1, 0):
        raise ValueError("Common resource must have trace one")
    verify_psd_complex(sigma)
    return sigma
