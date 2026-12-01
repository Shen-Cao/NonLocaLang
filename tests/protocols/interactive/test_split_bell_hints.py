"""Independent transcript laws, exact Bell-discrimination effects, and hint visibility."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import permutations, product

import pytest
import sympy as sp

from nonlocalgames.protocols.interactive import ReplayLimits, TwoProverProgram, replay_two_prover
from nonlocalgames.protocols.interactive.split_bell_hints import (
    CommonHintScores, common_hint_scores, phase_bit_hint, reveal_or_erase_hint,
    split_bell_hint_program,
)
from nonlocalgames.protocols.interactive.two_prover_events import CaseQuestion
from nonlocalgames.quantum.exact import ExactBudget, ExactBudgetExceeded


def _matrix(m):
    return sp.Matrix(m.real) + sp.I*sp.Matrix(m.imag)


def _bell(t):
    # Trusted B,A ket ∝ Σ_i (-1)^(z*i) |i, i XOR x>.
    x, z = divmod(t, 2)
    ket = sp.Matrix([(-1)**(z*i) if j == i ^ x else 0 for i, j in product(range(2), repeat=2)])
    return ket*ket.H / 2


def _check(law, readout, conditional):
    program = split_bell_hint_program(law, readout=readout)
    protocol, strategy = program.lower()
    assert protocol.reference_dimension == 1
    assert protocol.bob_dimension == protocol.alice_dimension == 2
    assert len(protocol.cases) == len(law)
    (schedule,) = (e for e in program.events if isinstance(e, CaseQuestion))
    assert schedule.by_case == tuple(h for _, h, _ in law)
    assert [a.question for a in strategy.alice] == [b.question for b in strategy.bob] == sorted(
        {h for _, h, _ in law})
    report = replay_two_prover(program)
    expected = {}
    for i, ((t, h, p), case) in enumerate(zip(law, protocol.cases, strict=True)):
        assert case.question == h and _matrix(case.state) == _bell(t) and case.probability == p
        for a, b in product(range(4), repeat=2):
            follow = case.after_first[a]
            assert follow.question == h and _matrix(follow.accept[b]) == sp.Matrix([[int(a ^ b == t)]])
            mass = p*conditional(t, h, a, b)
            expected[i, h, a, h, b] = mass, mass if a ^ b == t else 0
    assert len(report.transcripts) == 16*len(law)
    assert {(r.private_case, r.alice_question, r.alice_answer, r.bob_question, r.bob_answer):
            (r.probability, r.accepted_mass) for r in report.transcripts} == expected
    assert sum(m for m, _ in expected.values()) == 1
    return report.acceptance_probability


@pytest.mark.parametrize("readout", ["local_pauli", "hint_only"])
def test_phase_bit_all_64_leaves(readout):
    law = phase_bit_hint()
    assert law == tuple((t, t & 1, F(1, 4)) for t in range(4))
    assert common_hint_scores(law) == CommonHintScores(F(1, 2), F(1))

    def conditional(t, h, a, b):
        if readout == "hint_only":
            return int(a == h and b == 0)
        # z is delivered, parity of the two Z measurements tells x.
        return F(1, 2) if (a & 1) == h and (b & 1) == 0 and a ^ b == t else 0

    assert _check(law, readout, conditional) == (1 if readout == "local_pauli" else F(1, 2))


@pytest.mark.parametrize("r", [F(0), F(1, 3), F(1, 2), F(1)])
@pytest.mark.parametrize("readout", ["local_pauli", "hint_only"])
def test_reveal_or_erase_all_128_leaves_including_impossible_draws(r, readout):
    law = reveal_or_erase_hint(r)
    assert law == tuple(item for t in range(4) for item in ((t, t, r/4), (t, 4, (1-r)/4)))
    assert common_hint_scores(law) == CommonHintScores((1+3*r)/4, (1+r)/2)

    def conditional(t, h, a, b):
        if h != 4:
            return int(a == t and b == 0)
        if readout == "hint_only":
            return int(a == b == 0)
        # Erasure: choose Φ+, Φ− in the uniform four-way tie; XX tells their phase.
        return F(1, 2) if a < 2 and b < 2 and a ^ b == t % 2 else 0

    assert _check(law, readout, conditional) == ((1+r)/2 if readout == "local_pauli" else (1+3*r)/4)


def _entropy_given_hint(law):
    # All positive-mass posteriors of these particular channels are uniform
    # on a support of power-of-two size, so no floating logs or MI approximations.
    ent = F(0)
    for h in {h for _, h, _ in law}:
        row = [p for _, k, p in law if k == h and p]
        if row:
            n = len(row)
            assert len(set(row)) == 1 and n in (1, 2, 4)
            ent += sum(row)*(n.bit_length()-1)
    return ent


def test_matched_information_vs_matched_classical_guessing():
    phase, fair, third = (phase_bit_hint(), reveal_or_erase_hint("1/2"), reveal_or_erase_hint("1/3"))
    assert [2 - _entropy_given_hint(law) for law in (phase, fair, third)] == [1, 1, F(2, 3)]
    assert [common_hint_scores(law) for law in (phase, fair, third)] == [
        CommonHintScores(F(1, 2), 1), CommonHintScores(F(5, 8), F(3, 4)),
        CommonHintScores(F(1, 2), F(2, 3))]


@pytest.mark.parametrize("winner,runner_up", tuple(permutations(range(4), 2)))
def test_all_ordered_top_pairs_with_calibrated_signs_and_separable_effects(winner, runner_up):
    weights = [F(1, 10)]*4
    weights[winner], weights[runner_up] = F(1, 2), F(3, 10)
    law = tuple((t, 17, w) for t, w in enumerate(weights))
    program = split_bell_hint_program(law)
    _, strategy = program.lower()
    (alice,), (bob,) = strategy.alice, strategy.bob
    # Contract the returned operators independently of replay, grouping by the *reported* XOR.
    outcomes = [sum((term.weight * _matrix(term.operator).H * _matrix(term.operator)
                     for term in group), sp.zeros(2)) for group in alice.outcomes]
    guesses = [sum((sp.kronecker_product(_matrix(bob.effects[g ^ a]), outcomes[a])
                    for a in range(4)), sp.zeros(4)) for g in range(4)]
    assert sum(guesses, sp.zeros(4)) == sp.eye(4)
    for t, m in enumerate(guesses):
        d = (_bell(t)*m).trace()
        assert d == int(t in (winner, runner_up))
        assert 0 <= d <= 1 and d <= m.trace()/2
    report = replay_two_prover(program)
    for t, p in enumerate(weights):
        assert sum(r.accepted_mass for r in report.transcripts if r.private_case == t) == (
            p if t in (winner, runner_up) else 0)
    assert report.acceptance_probability == common_hint_scores(law).with_bell_input == F(4, 5)


def test_nonuniform_hint_marginals_ties_order_and_never_delivered_hint():
    law = ((3, 8, "1/3"), (2, 8, "1/4"), (1, 8, "1/12"),
           (2, 19, "1/6"), (0, 19, "1/6"), (1, 2**31-1, 0))
    scores = CommonHintScores(F(1, 2), F(11, 12))
    for table in (law, law[::-1]):
        assert common_hint_scores(table) == scores
        for readout, expected in (("local_pauli", scores.with_bell_input),
                                  ("hint_only", scores.hint_only)):
            program = split_bell_hint_program(table, readout=readout)
            assert replay_two_prover(program).acceptance_probability == expected

    # Even a never-delivered hint / impossible Alice answer cannot enable an adaptive Bob label.
    program = split_bell_hint_program(law)
    p, s = program.lower()
    last = p.cases[-1]
    bad = replace(last, after_first=(*last.after_first[:3], replace(last.after_first[3], question=8)))
    bad_p = replace(p, cases=(*p.cases[:-1], bad))
    with pytest.raises(ValueError, match="CaseQuestion disagrees"):
        replay_two_prover(TwoProverProgram.from_tables(bad_p, s, bob_questions_by_case=tuple(
            h for _, h, _ in law)))


def test_all_969_four_label_priors_with_denominator_16_against_best_parity_decoder():
    # Enumerate both output parity classes of each Pauli. Pick the best guess in each class.
    for i in range(17):
        for j in range(17-i):
            for k in range(17-i-j):
                n = (i, j, k, 16-i-j-k)
                law = tuple((t, 0, F(w, 16)) for t, w in enumerate(n))
                best = max(sum(max(n[t] for t in range(4) if (t & m).bit_count() % 2 == v)
                               for v in (0, 1)) for m in (1, 2, 3))
                assert common_hint_scores(law) == CommonHintScores(F(max(n), 16), F(best, 16))


@pytest.mark.parametrize("law,error", [
    ([], TypeError), ((), ValueError), (((0, 1),), ValueError), (([0, 0, 1],), ValueError),
    (((True, 0, 1),), ValueError), (((4, 0, 1),), ValueError), (((-1, 0, 1),), ValueError),
    (((0, True, 1),), ValueError), (((0, -1, 1),), ValueError), (((0, 2**31, 1),), ValueError),
    (((0, 0, F(-1, 2)),), ValueError), (((0, 0, 2),), ValueError), (((0, 0, 0),), ValueError),
    (((0, 0, 1), (0, 0, 0)), ValueError), (((0, 0, 1.0),), TypeError), (((0, 0, True),), TypeError),
    (((0, 0, "2/2"),), ValueError),
])
def test_invalid_laws_fail_for_both_analytic_and_replay_ingress(law, error):
    for f in (common_hint_scores, split_bell_hint_program):
        with pytest.raises(error):
            f(law)


def test_limits_and_controls_are_explicit():
    law = phase_bit_hint()
    tiny = ReplayLimits(exact=ExactBudget(max_events=63))
    assert common_hint_scores(law, limits=tiny).with_bell_input == 1  # consumes draws, not leaves
    with pytest.raises(ExactBudgetExceeded, match="transcript leaves"):
        split_bell_hint_program(law, limits=tiny)
    with pytest.raises(ExactBudgetExceeded, match="hint draws"):
        common_hint_scores(law, limits=ReplayLimits(exact=ExactBudget(max_events=3)))
    for f in (common_hint_scores, split_bell_hint_program):
        with pytest.raises(ExactBudgetExceeded, match="max_scalar_bits"):
            f(law, limits=ReplayLimits(exact=ExactBudget(max_scalar_bits=2)))
        with pytest.raises(TypeError, match="ReplayLimits"):
            f(law, limits=None)
    with pytest.raises(ValueError, match="readout"):
        split_bell_hint_program(law, readout="private_case")
    for value in (F(5, 4), -1):
        with pytest.raises(ValueError, match="reveal"):
            reveal_or_erase_hint(value)
    for value in (0.5, True):
        with pytest.raises(TypeError):
            reveal_or_erase_hint(value)
