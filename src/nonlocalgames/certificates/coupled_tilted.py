"""Two exact, same-size coupled tilted Bell fixtures (Wang, arXiv:2609.10162v3).

The finite quantum artifact proves attainment, not a universal quantum upper
bound. Local and nonsignalling artifacts independently certify both endpoints.
"""
from fractions import Fraction
from itertools import pairwise, product

from ..analysis.classical import classical_value
from ..claims import EvidenceKind, make_evidence
from ..core.game import Game, Scenario
from ..core.resources import ResourceSpec
from ..core.scalar_wire import parse_rational
from ..quantum.exact import ExactQuantumStrategy, RationalMatrix
from ..quantum.exact.algebra import add, identity, kron, multiply, scale, subtract
from ..quantum.exact.references import _pauli, _povm
from .quantum import certify_quantum_strategy

# A rational Pauli operator S with S² = (1-c²)I for each c = q/4.
_AUXILIARY = {
    Fraction(98, 99): (Fraction(210, 4999), (3, 2, 3)),
    Fraction(999, 1000): (Fraction(60, 1001999), (1054, 5, 13)),
}
_BRIDGE = (0, 2)
_CHSH = {(x, y): (-1 if x % 2 == y % 2 == 1 else 1)
         for x, y in product(range(4), repeat=2) if x // 2 == y // 2}


def _parameters(slope):
    t = parse_rational(slope)
    if t not in _AUXILIARY:
        raise ValueError("Supported coupled tilted slopes are 98/99 and 999/1000")
    # Rational chord q = 4 + t(α−2) on q² = 8 + 2α².
    alpha = 2 - 8 * (1 - t) / (2 - t*t)
    return t, alpha, 4 + t * (alpha - 2)


def coupled_tilted_game(slope):
    """Compile one promised acceptance game. Output 0 denotes +1, output 1 denotes −1."""
    t, alpha, _ = _parameters(slope)
    g, weight = (2 - alpha) / 2, 16 + 4*alpha
    prior = {xy: 2 / weight for xy in _CHSH}
    prior[_BRIDGE] = 4*alpha / weight

    def reward(xy, ab):
        a, b = ab
        if xy == _BRIDGE:
            return (alpha - g) / (2*alpha) if a != b else 1 - a
        return int(xy in _CHSH and (-1)**(a ^ b) == _CHSH[xy])

    return Game.from_rule(Scenario((4, 4), (2, 2)), reward, distribution=prior,
                          name=f"Coupled tilted CHSH (t={t})")


def _state(s, c, r):
    # The auxiliary pair is supported on matching S eigenvalues. The diagonal
    # and off-diagonal main-qubit blocks on |00>, |11> act on this same pair.
    sigma = scale(add(identity(4), scale(kron(s, s), 1 / (1-c*c))), Fraction(1, 4))
    coherence = scale(multiply(kron(s, identity(2)), sigma), 1 / (2*c))
    blocks = ((scale(sigma, (1+r)/2), coherence), (coherence, scale(sigma, (1-r)/2)))

    # Assemble directly in the checker's party order (A main, A aux, B main, B aux).
    basis = [(a, 2*i+j) if a == b else None for a, i, b, j in product(range(2), repeat=4)]

    def grid(part):
        return [[getattr(blocks[row[0]][col[0]], part)[row[1]][col[1]]
                 if row is not None and col is not None else 0 for col in basis] for row in basis]

    return RationalMatrix(grid("real"), grid("imag"))


def coupled_tilted_strategy(slope):
    """Construct a rational complex (4,4)-dimensional strategy under default exact budgets."""
    t, alpha, q = _parameters(slope)
    c = q / 4
    x, y, z = _pauli(None)
    factor, (nx, ny, nz) = _AUXILIARY[t]
    s = scale(add(add(scale(x, nx), scale(y, ny)), scale(z, nz)), factor)
    rho = _state(s, c, 2*alpha/q)
    unit = identity(2)
    z0, x0, y0 = (kron(p, unit) for p in (z, x, y))
    cz, sx, sy = scale(z0, c), kron(x, s), kron(y, s)
    # Bob's −Y (not Y) compensates the sign of YY in the matched main-qubit state.
    observables = ((z0, x0, add(cz, sy), subtract(cz, sy)),
                   (add(cz, sx), subtract(cz, sx), z0, scale(y0, -1)))
    effects = tuple(tuple(_povm(o, None) for o in party) for party in observables)
    return ExactQuantumStrategy(rho, effects, (4, 4))


def _ns_payload(game, alpha):
    # Perfect signed parity on the eight CHSH edges, equal signs on the bridge.
    # On unused questions use the independent fair extension, not a row of zeros.
    parities = {**_CHSH, _BRIDGE: 1}
    primal = [Fraction(1, 4) if xy not in parities else
              Fraction(int((-1)**(a ^ b) == parities[xy]), 2)
              for xy in game.inputs for a, b in game.outputs]

    # Walk from each tilted observable to its negative. Vertices encode
    # (question, sign); paths alternate parties, starting with Alice then Bob.
    # For adjacent signed outcomes u,v the nonnegative slack before scaling
    # is 1-uv-α(u-v)/2. Hence W*(coefficient+slack/W) = 2-α(u-v)/2.
    # On the bridge, adding g(1-ab) instead gives 2α+α(a+b).
    paths = (((0, 1), (0, 1), (1, 1), (1, -1), (0, -1)),
             ((2, 1), (2, 1), (3, 1), (3, -1), (2, -1)))
    weight = 16 + 4*alpha
    normal = {xy: 2 / weight for xy in _CHSH}
    normal[_BRIDGE] = 2*alpha / weight
    marginals = [{xy: Fraction(0) for xy in game.inputs} for _ in range(2)]
    for start, path in enumerate(paths):
        for step, ((i, u), (j, v)) in enumerate(pairwise(path)):
            left = (start + step) % 2   # party holding the current signed observable
            xy = (i, j) if left == 0 else (j, i)
            marginals[left][xy] -= u * alpha / (2*weight)
            marginals[1-left][xy] += v * alpha / (2*weight)
    for table in marginals:
        table[_BRIDGE] += alpha / weight

    # v1 rows: normalization, then complement-input/complement-output/changed-input.
    # The input-zero coefficient is supplied by the minus side of each equality;
    # telescoping the paths makes each marginal coefficient sum to zero there.
    alice, bob = marginals
    dual = [normal.get(xy, 0) for xy in game.inputs]
    dual.extend((-1)**b * bob[x, y] for y in range(4) for b in range(2) for x in range(1, 4))
    dual.extend((-1)**a * alice[x, y] for x in range(4) for a in range(2) for y in range(1, 4))
    # Repository checks the min-form dual A.T*y <= -c rather than the max form.
    return {"primal": list(map(str, primal)), "dual": [str(-v) for v in dual]}


def coupled_tilted_evidence(slope):
    """Return the game and three raw evidence envelopes for ordinary claim replay.

    No numerical LP, SDP, rational reconstruction, or tolerance is used. The
    finite quantum evidence has no upper bound. Use verify_evidence_bundle or
    the claim CLI to admit the returned artifacts rather than trusting labels.
    """
    t, alpha, _ = _parameters(slope)
    game = coupled_tilted_game(t)
    local = classical_value(game)
    point = certify_quantum_strategy(game, coupled_tilted_strategy(t))
    return game, (
        make_evidence(game, ResourceSpec("local"), EvidenceKind.LOCAL_ENUMERATION,
                      {"value": str(local.value), "strategy": local.witness}),
        make_evidence(game, ResourceSpec("quantum_finite"), EvidenceKind.QUANTUM_STRATEGY,
                      point.witness),
        make_evidence(game, ResourceSpec("nonsignalling"), EvidenceKind.NONSIGNALLING_LP,
                      _ns_payload(game, alpha)),
    )
