"""Independent ket projections for the verifier's retained GHZ register."""
from fractions import Fraction as F
from itertools import product

import pytest
from sympy import I, Matrix, Rational as Q, eye, kronecker_product, sqrt, zeros

from nonlocalgames.protocols.interactive import TwoProverProgram, replay_two_prover
from nonlocalgames.protocols.interactive.retained_phase import retained_verifier_phase


def _ensemble(source):
    zero, one = eye(8)[:, 0], eye(8)[:, 7]
    if source == "dephased":
        return ((Q(1, 2), zero), (Q(1, 2), one))
    phase = (3 + 4*I)/5
    if source == "conjugate":
        phase = phase.conjugate()
    return ((1, (zero + phase*one)/sqrt(2)),)


def _sign_ket(axis, bit):
    phase = {"phase": (3+4*I)/5, "x": 1, "y": I}[axis]
    return Matrix((1, (-1)**bit * phase))/sqrt(2)


def _matrix(m):
    return Matrix(m.real) + I*Matrix(m.imag)


@pytest.mark.parametrize("source,readout,score", [
    ("matched", "phase", 1), ("conjugate", "phase", F(9, 25)), ("dephased", "phase", F(1, 2)),
    ("matched", "x", F(4, 5)), ("conjugate", "x", F(4, 5)), ("dephased", "x", F(1, 2)),
    ("matched", "y", F(9, 10)), ("conjugate", "y", F(1, 10)), ("dephased", "y", F(1, 2)),
])
def test_each_mass_against_ket_projection_with_constant_local_questions(source, readout, score):
    p, s = retained_verifier_phase(source, readout=readout)
    program = TwoProverProgram.from_tables(p, s, bob_questions_by_case=(0,))
    report = replay_two_prover(program)
    assert replay_two_prover(p, s) == report
    case, = p.cases
    alice, = s.alice
    bob, = s.bob
    assert (p.reference_dimension, p.bob_dimension, p.alice_dimension) == (2, 2, 2)
    assert case.probability == 1
    assert case.question == alice.question == bob.question == 0
    assert tuple(c.question for c in case.after_first) == (0, 0)

    # Flipping both reported bits would preserve the parity score; pin both X labels.
    for bit, terms, effect in zip(range(2), alice.outcomes, bob.effects, strict=True):
        x = _sign_ket("x", bit)
        operators = ((t.weight, _matrix(t.operator)) for t in terms)
        assert sum((w*k.H*k for w, k in operators), zeros(2)) == _matrix(effect) == x*x.H

    # Check the declared phase, not just the score (conjugating every complex
    # operator together would preserve all probabilities).
    ensemble = _ensemble(source)
    rho = sum((w*ket*ket.H for w, ket in ensemble), zeros(8))
    assert (_matrix(case.state) - rho).expand() == zeros(8)
    for bit in (0, 1):
        ket = _sign_ket("x", bit)
        effect = sum((t.weight * _matrix(t.operator).H * _matrix(t.operator)
                      for t in alice.outcomes[bit]), zeros(2))
        assert effect == _matrix(bob.effects[bit]) == ket*ket.H

    expected = {}
    for a, b in product(range(2), repeat=2):
        # Project the two local kets away; keep the *unnormalized* reference ket.
        bra = kronecker_product(eye(2), _sign_ket("x", b).H, _sign_ket("x", a).H)
        passed = _sign_ket(readout, a ^ b)
        assert (_matrix(case.after_first[a].accept[b]) - passed*passed.H).expand() == zeros(2)
        prob = won = 0
        for weight, ket in ensemble:
            ref = bra*ket
            prob += weight*(ref.H*ref)[0]
            amplitude = (passed.H*ref)[0]
            won += weight*amplitude.conjugate()*amplitude
        expected[(0, 0, a, 0, b)] = F(prob.expand()), F(won.expand())

    actual = {(t.private_case, t.alice_question, t.alice_answer, t.bob_question, t.bob_answer):
              (t.probability, t.accepted_mass) for t in report.transcripts}
    assert len(report.transcripts) == 4 and actual == expected
    assert set(expected.values()) == {(F(1, 4), F(score, 4))}
    assert report.acceptance_probability == score


def test_unknown_source_or_readout_fails_instead_of_selecting_a_control():
    with pytest.raises(ValueError, match="source"):
        retained_verifier_phase("unknown")
    with pytest.raises(ValueError, match="readout"):
        retained_verifier_phase(readout="unknown")
