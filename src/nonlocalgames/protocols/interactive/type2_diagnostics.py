"""Trusted, two-bit preparation readouts, separate from the hypercube game's score."""
from dataclasses import dataclass
from fractions import Fraction

from ...quantum.exact import ExactBudget, ExactBudgetExceeded, RationalMatrix
from ...quantum.exact.budgets import coerce_budget
from ...quantum.exact.scalars import exact_scalar
from .model import (
    BobMove, Continuation, FirstMove, KrausTerm, PrivateCase, ReplayLimits, Scalar,
    TwoProverProtocol, TwoProverStrategy,
)
from .two_prover import replay_two_prover
from .two_prover_events import TwoProverProgram


_LABELS = range(4)  # two local bits, 00 through 11
_Z, _H, _PX, _PY = range(4)
# (Alice basis, Bob basis); ZZ doubles as a parity-Z/free-Z setting by relabeling.
_SETTINGS = ((_Z, _Z), (_H, _H), (_Z, _H), (_H, _Z), (_PX, _PX), (_PY, _PY))
_Table = tuple[tuple[Fraction, ...], ...]


def _sector(mask, parity):
    if type(mask) is not int or mask not in (1, 2, 3):
        raise ValueError("mask must be a nonzero two-bit integer")
    if type(parity) is not int or parity not in (0, 1):
        raise ValueError("parity must be the integer 0 or 1")
    return tuple(x for x in _LABELS if (x & mask).bit_count() % 2 == parity)


def _state_budget(budget):
    b = coerce_budget(budget)
    if b.max_joint_dimension < 16 or b.max_matrix_entries < 16**2:
        raise ExactBudgetExceeded("Two-bit preparation needs a 16-by-16 matrix")
    return b


def _correlated_density(entries, budget):
    # Embed a 4-by-4 kernel on the |x,x> strings of Q_B tensor Q_A.
    grid = [[0]*16 for _ in range(16)]
    for x in _LABELS:
        for y in _LABELS:
            grid[4*x+x][4*y+y] = entries(x, y)
    return RationalMatrix(grid, budget=budget)


def type2_preparation(mask: int | None = None, parity: int | None = None, *,
                      coherence: Scalar = 1, budget: ExactBudget = ExactBudget()) -> RationalMatrix:
    """Normalized two-bit Type 2 state. Omit both labels to skip the projection.

    With probability 1-coherence, completely dephase the state in the computational
    basis. The coefficients stay exact. This models the normalized preparation for
    one private outcome, not the prior probability of drawing that outcome.
    """
    b = _state_budget(budget)
    support = tuple(_LABELS) if mask is None and parity is None else _sector(mask, parity)
    visibility = exact_scalar(coherence, max_bits=b.max_scalar_bits)
    if not 0 <= visibility <= 1:
        raise ValueError("coherence must lie in [0, 1]")
    diagonal = Fraction(1, len(support))

    def entries(x, y):
        if x not in support or y not in support:
            return 0
        return diagonal if x == y else visibility * diagonal

    return _correlated_density(entries, b)


def type2_ambiguity_pair(
    mask: int, parity: int, *, budget: ExactBudget = ExactBudget(),
) -> tuple[RationalMatrix, RationalMatrix]:
    """Two mixtures with identical full local Z/H laws, but different target overlaps.

    In the target sector's (+,-) and the opposite sector's (+,-) phase modes,
    the mixtures have weights (7,2,1,0)/10 and (8,1,0,1)/10 respectively.
    """
    b = _state_budget(budget)
    target = _sector(mask, parity)
    other = _sector(mask, 1-parity)

    def mixture(target_weights, other_weights):
        def entries(x, y):
            for sector, (plus, minus) in ((target, target_weights), (other, other_weights)):
                if x in sector and y in sector:
                    # Each normalized plus/minus ket has squared amplitudes 1/2.
                    return Fraction(plus + minus if x == y else plus - minus, 20)
            return 0
        return _correlated_density(entries, b)

    return mixture((7, 2), (1, 0)), mixture((8, 1), (0, 1))


@dataclass(frozen=True, slots=True)
class Type2Readouts:
    """Normalized joint laws [Alice answer][Bob answer], conditional on each basis pair."""
    zz: _Table
    hh: _Table
    zh: _Table
    hz: _Table
    parity_x: _Table  # each local answer is 2*(parity bit) + (free sign bit)
    parity_y: _Table


@dataclass(frozen=True, slots=True)
class Type2Diagnostic:
    """Exact verifier-side statistics for one named target sector."""
    mask: int
    parity: int
    readouts: Type2Readouts
    hadamard_xor: tuple[Fraction, ...]  # Pr[k_A XOR k_B = d] for d=0,1,2,3
    computational_pass: Fraction
    hadamard_pass: Fraction
    fidelity_interval: tuple[Fraction, Fraction]
    parity_pass: Fraction  # k: both measured parity bits match the target
    free_correlators: tuple[Fraction, Fraction, Fraction]  # X, Y, Z; failures contribute zero
    trusted_fidelity: Fraction


def _fiber_effect(pair, sign, y_axis, budget):
    # In ascending word order the encoded free qubit has basis |0>, |1>.
    # Project onto (|0> + sign*(i if Y else 1)*|1>)/sqrt(2) in this parity sector.
    i, j = pair
    half = Fraction(1, 2)
    real, imag = ([[0]*4 for _ in _LABELS] for _ in range(2))
    real[i][i] = real[j][j] = half
    if y_axis:
        imag[i][j], imag[j][i] = -sign*half, sign*half
    else:
        real[i][j] = real[j][i] = sign*half
    return RationalMatrix(real, imag, budget=budget)


def _readout_program(state, mask, budget):
    z = tuple(RationalMatrix(tuple(tuple(int(i == j == k) for j in _LABELS)
                                   for i in _LABELS), budget=budget) for k in _LABELS)
    # H tensor H has (k,x) entry (-1)^(k dot x)/2. Its row projector is rational.
    h = tuple(RationalMatrix(tuple(tuple(Fraction((-1)**((k & (i ^ j)).bit_count()), 4)
                                         for j in _LABELS) for i in _LABELS), budget=budget)
              for k in _LABELS)
    # Projectively read BOTH parity sectors; the secret outcome t is not needed.
    pairs = tuple(_sector(mask, bit) for bit in (0, 1))
    px, py = (tuple(_fiber_effect(pair, sign, y_axis, budget)
                    for pair in pairs for sign in (1, -1)) for y_axis in (False, True))
    bases = (z, h, px, py)
    alice = tuple(FirstMove(q, tuple((KrausTerm(1, effect),) for effect in effects))
                  for q, effects in enumerate(bases))
    bob = tuple(BobMove(q, effects) for q, effects in enumerate(bases))
    # We collect all outcomes, not a game score. Only local basis labels are sent.
    yes = RationalMatrix(((1,),), budget=budget)
    prior = Fraction(1, len(_SETTINGS))
    cases = tuple(PrivateCase(prior, a, state, (Continuation(v, (yes,)*4),)*4)
                  for a, v in _SETTINGS)
    protocol = TwoProverProtocol(reference_dimension=1, alice_dimension=4, bob_dimension=4,
                                 cases=cases)
    return TwoProverProgram.from_tables(protocol, TwoProverStrategy(alice, bob),
                                        bob_questions_by_case=tuple(v for _, v in _SETTINGS))


def diagnose_type2(state: RationalMatrix, *, mask: int, parity: int,
                   limits: ReplayLimits = ReplayLimits()) -> Type2Diagnostic:
    """Replay trusted readouts of one supplied two-bit density in B tensor A order.

    The same normalized state is used in every setting. Only the verifier scores
    the requested parity; it is not a classical input to either instrument.
    The mask calibrates the free-qubit readouts. Fidelity here means overlap
    with the specified pure target, not its square root.
    """
    sector = _sector(mask, parity)
    if not isinstance(limits, ReplayLimits):
        raise TypeError("Expected ReplayLimits")
    b = _state_budget(limits.exact)
    if not isinstance(state, RationalMatrix):
        raise TypeError("Expected a RationalMatrix in B tensor A order")
    if state.dimension != 16:
        raise ValueError("Expected a normalized two-bit state per party (joint dimension 16)")
    state.check_budget(b)
    # Fixed finite geometry. The common replay planner checks the full work and
    # input-slot counts before positivity checks or dense Born contractions.
    if b.max_psd_size < 32 or b.max_parties < 2 or b.max_events < 16*len(_SETTINGS):
        raise ExactBudgetExceeded("Two-bit readout exceeds PSD size, party or transcript limit")
    report = replay_two_prover(_readout_program(state, mask, b), limits=limits)

    def bounded(value):
        return exact_scalar(value, max_bits=b.max_scalar_bits)

    tables = [[[Fraction(0)]*4 for _ in _LABELS] for _ in _SETTINGS]
    for leaf in report.transcripts:
        # Replay returns unconditional probabilities including the setting prior.
        tables[leaf.private_case][leaf.alice_answer][leaf.bob_answer] = bounded(
            len(_SETTINGS)*leaf.probability)
    readouts = Type2Readouts(*(tuple(tuple(row) for row in table) for table in tables))
    xor = tuple(bounded(sum(readouts.hh[k][k ^ d] for k in _LABELS)) for d in _LABELS)
    p = bounded(sum(readouts.zz[x][x] for x in sector))
    q = bounded(xor[0] + xor[mask])
    bounds = (bounded(max(0, p+q-1)), min(p, q))

    k = bounded(sum(readouts.zz[a][z] for a in sector for z in sector))
    cz = bounded(2*p-k)  # among parity passes the free Z bits agree exactly on the p test

    def free_correlation(table):
        # The parity filter is common to all three settings. Never divide by k.
        i = 2*parity
        same = table[i][i] + table[i+1][i+1]
        opposite = table[i][i+1] + table[i+1][i]
        if same + opposite != k:
            raise ArithmeticError("Calibrated settings disagree on the common parity pass rate")
        return bounded(same - opposite)

    cx, cy = free_correlation(readouts.parity_x), free_correlation(readouts.parity_y)
    fidelity = bounded((k + cx - cy + cz)/4)
    return Type2Diagnostic(mask=mask, parity=parity, readouts=readouts, hadamard_xor=xor,
                           computational_pass=p, hadamard_pass=q, fidelity_interval=bounds,
                           parity_pass=k, free_correlators=(cx, cy, cz), trusted_fidelity=fidelity)
