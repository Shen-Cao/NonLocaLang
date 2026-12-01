"""Independent raw scores, Born tables, proof roles, and controls at two gap scales."""
from fractions import Fraction as F
from itertools import product

import pytest

from nonlocalgames.analysis import verify_nonsignalling_certificate
from nonlocalgames.certificates.coupled_tilted import (
    coupled_tilted_evidence, coupled_tilted_game, coupled_tilted_strategy,
)
from nonlocalgames.claims import VerificationBudget, verify_evidence_bundle
from nonlocalgames.quantum.exact import ExactQuantumStrategy, realification
from nonlocalgames.quantum.exact.algebra import multiply


POINTS = [
    ("98/99", F(9602, 4999), F(19604, 4999),
     F(24599, 29598), F(24601, 29598), F(24797, 29598)),
    ("999/1000", F(1995998, 1001999), F(4000004, 1001999),
     F(5001995, 6003994), F(5001999, 6003994), F(5005995, 6003994)),
]


@pytest.mark.parametrize("slope,alpha,q,local,quantum,ns", POINTS)
def test_game_compiles_raw_bell_scores(slope, alpha, q, local, quantum, ns):
    game = coupled_tilted_game(slope)
    weight, g = 16+4*alpha, (2-alpha)/2
    offset = 8+2*alpha-g
    assert (2*q+g+offset)/weight == quantum
    assert (8+g+offset)/weight == ns
    assert game.is_acceptance_game
    assert game.distribution.count(0) == 7
    for xy in game.inputs:
        if not game.probability(xy):
            assert all(game.reward(xy, ab) == 0 for ab in game.outputs)

    scores = []
    for bits in product((0, 1), repeat=8):
        a, b = bits[:4], bits[4:]
        a0, a1, a2, a3, b0, b1, b2, b3 = ((-1)**bit for bit in bits)
        # Eq. 2 in raw Bell units, independent of the compiled payoff or LP schema.
        raw = (alpha*(a0+b2) + g*a0*b2 + a0*(b0+b1) + a1*(b0-b1)
               + a2*(b2+b3) + a3*(b2-b3))
        score = sum(game.coefficient((x, y), (a[x], b[y])) for x, y in game.inputs)
        assert score == (raw+offset)/weight
        scores.append(score)
    assert max(scores) == local
    assert scores.count(local) == 16


@pytest.mark.parametrize("slope,alpha,q,local,quantum,ns", POINTS)
def test_entire_complex_born_table_and_wrong_y_control(slope, alpha, q, local, quantum, ns):
    game = coupled_tilted_game(slope)
    strategy = coupled_tilted_strategy(slope)
    assert strategy.dimensions == (4, 4)
    assert len(realification(strategy.state)) == 32
    assert all(multiply(effect, effect) == effect for party in strategy.measurements
               for measurement in party for effect in measurement)

    # Closed form from two-qubit X/Y/Z correlators, including all 28 output cells
    # at unused question pairs (where correct total scores alone test nothing).
    r, m, c, v = 2*alpha/q, alpha/2, q/4, (16-q*q)/(4*q)
    alice, bob = (r, 0, m, m), (m, m, r, 0)
    corr = ((c, c, 1, 0), (v, -v, 0, 0), (c*c, c*c, c, v), (c*c, c*c, c, -v))
    expected = tuple((F(1) + a*alice[x] + b*bob[y] + a*b*corr[x][y])/4
                     for x, y in game.inputs for a, b in product((1, -1), repeat=2))
    probabilities = strategy.probabilities()
    assert probabilities == expected
    assert probabilities.count(0) == 2
    assert sum(p*c for p, c in zip(probabilities, game.coefficients)) == quantum

    # Swapping the labels of Bob's final measurement measures Y rather than −Y:
    # feasible with the same local marginals, but it loses 4v raw score.
    a_povms, b_povms = strategy.measurements
    flipped = ExactQuantumStrategy(strategy.state, (a_povms, b_povms[:3] + (b_povms[3][::-1],)))
    assert flipped.score(game) == quantum - 4*v/(16+4*alpha)


@pytest.mark.parametrize("slope,alpha,q,local,quantum,ns", POINTS)
def test_solver_free_bound_admission_and_mutations(slope, alpha, q, local, quantum, ns, monkeypatch):
    def unexpected_solve(*args, **kwargs):
        pytest.fail("Exact fixtures must not ask a numerical solver for a witness")

    monkeypatch.setattr("scipy.optimize.linprog", unexpected_solve)
    game, evidence = coupled_tilted_evidence(slope)
    checked = verify_evidence_bundle(game, evidence)
    assert checked.execution == "completed" and not checked.issues
    bounds = {c.resource.value: (c.lower, c.upper) for c in checked.checks}
    assert bounds == {"local": (local, local), "quantum_finite": (quantum, None),
                      "nonsignalling": (ns, ns)}
    assert next(c for c in checked.checks if c.resource == "quantum_finite").actual_dimensions == (4, 4)

    _, point, ns_artifact = evidence
    budget = VerificationBudget(max_matrix_size=31)
    assert verify_evidence_bundle(game, (point,), budget=budget).execution == "budget_exceeded"
    p, y = ns_artifact.payload["primal"], ns_artifact.payload["dual"]
    # Break a marginal while preserving normalization and every scored cell.
    row = (0, 3)
    assert game.probability(row) == 0
    i = 4 * game.scenario.input_index(row)
    assert p[i:i+4] == ["1/4"]*4
    corrupt = p.copy()
    corrupt[i:i+4] = ["1/2", "1/2", "0", "0"]
    with pytest.raises(ValueError, match="exact equality"):
        verify_nonsignalling_certificate(game, corrupt, y)
    with pytest.raises(ValueError, match="exact inequality"):
        verify_nonsignalling_certificate(game, p, [-F(v) for v in y])


@pytest.mark.parametrize("value", [True, 0.99, F(99, 100)])
def test_only_the_two_exact_points_are_supported(value):
    with pytest.raises((TypeError, ValueError)):
        coupled_tilted_game(value)
