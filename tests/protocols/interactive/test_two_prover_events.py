"""Exercise opt-in event validation at the public, separated replay entry point."""
from dataclasses import replace
from enum import IntEnum
from fractions import Fraction as F
from itertools import product
from unittest.mock import ANY

import pytest
from numpy import bool_, int64

from nonlocalgames.protocols.interactive import (
    BobMove, Continuation, FinalMove, FirstMove, KrausTerm, LocalHistory, PrivateCase, ReplayLimits,
    TwoProverProgram, TwoProverProtocol, TwoProverStrategy, TwoRoundProgram, replay, replay_two_prover,
)
from nonlocalgames.protocols.interactive.events import Deliver
from nonlocalgames.protocols.interactive.examples import split_bell_label, two_prover_bit_relay
from nonlocalgames.protocols.interactive.two_prover_events import (
    AliceInstrument, AliceReply, BobMeasure, BobReply, CaseQuestion, ChooseContinuation,
    ClassicalRegister, DeliverToAlice, DeliverToBob, PreparePair, QuantumRegister, Score,
)
from nonlocalgames.quantum.exact import ExactBudgetExceeded
from nonlocalgames.quantum.exact.algebra import identity, scale


def _change(program, i, **fields):
    event = replace(program.events[i], **fields)
    return replace(program, events=(*program.events[:i], event, *program.events[i+1:]))


@pytest.fixture
def hidden():
    return TwoProverProgram.from_tables(*two_prover_bit_relay(), bob_questions_by_case=(0, 1, 0, 1))


@pytest.mark.parametrize("forward,assert_fixed", [(False, True), (False, False), (True, False)])
def test_all_verifier_leaves_and_which_move_can_read_each_bit(forward, assert_fixed):
    p, s = two_prover_bit_relay(forward_answer=forward)
    prog = TwoProverProgram.from_tables(p, s, bob_questions_by_case=(0, 1, 0, 1) if assert_fixed else None)
    assert type(prog.events[5]) is (CaseQuestion if assert_fixed else ChooseContinuation)
    pp, ss = prog.lower()
    assert (pp, ss) == (p, s) and pp.cases is p.cases and ss.alice is s.alice and ss.bob is s.bob
    result = replay_two_prover(prog)
    assert result == replay_two_prover(p, s)
    assert result.acceptance_probability == (1 if forward else F(1, 2))
    for t, (case, y, z) in zip(result.transcripts, product(range(4), range(2), range(2)), strict=True):
        x, coin = divmod(case, 2)
        v = y if forward else coin
        prob = F(y == x and z == v, 4)
        assert (t.private_case, t.alice_question, t.alice_answer, t.bob_question, t.bob_answer,
                t.probability, t.accepted_mass) == (case, x, y, v, z, prob, prob if z == x else 0)


def test_case_only_does_not_mean_uncorrelated_and_is_checked_off_the_realized_support():
    # v preselected as x and v copied from y agree on every realized transcript, since y=x.
    # Only the former admits a case-only lookup: the check includes impossible y≠x.
    forwarded, s = two_prover_bit_relay(forward_answer=True)
    by_case = (0, 0, 1, 1)
    preselected = replace(forwarded, cases=tuple(
        replace(c, after_first=tuple(replace(a, question=c.question) for a in c.after_first))
        for c in forwarded.cases))
    fixed = replay_two_prover(TwoProverProgram.from_tables(preselected, s, bob_questions_by_case=by_case))
    adaptive = replay_two_prover(TwoProverProgram.from_tables(forwarded, s))
    assert adaptive.acceptance_probability == fixed.acceptance_probability == 1
    assert [t for t in adaptive.transcripts if t.probability] == [
        t for t in fixed.transcripts if t.probability]
    assert adaptive.transcripts != fixed.transcripts
    with pytest.raises(ValueError, match="private case 0, Alice answer 1"):
        replay_two_prover(TwoProverProgram.from_tables(forwarded, s, bob_questions_by_case=by_case))


def test_case_only_check_includes_zero_prior_cases(hidden):
    p, s = hidden.lower()
    c0, c1, *rest = p.cases
    c0 = replace(c0, probability=F(1, 2))
    c1 = replace(c1, probability=0,
                 after_first=(replace(c1.after_first[0], question=0), c1.after_first[1]))
    p = replace(p, cases=(c0, c1, *rest))
    assert replay_two_prover(p, s).acceptance_probability == F(3, 4)
    with pytest.raises(ValueError, match="private case 1, Alice answer 0"):
        TwoProverProgram.from_tables(p, s, bob_questions_by_case=(0, 1, 0, 1)).lower()


def test_private_scoring_can_use_case_and_answer_even_with_one_fixed_bob_row():
    unit = identity(1)
    yes_no = (unit, scale(unit, 0))
    alice = FirstMove(7, ((KrausTerm(F(1, 3), unit),), (KrausTerm(F(2, 3), unit),)))
    s = TwoProverStrategy((alice,), (BobMove(0, yes_no),))
    # c=0 accepts z=y, c=1 accepts z≠y, but v and z are always 0.
    cases = tuple(PrivateCase(prior, 7, unit, tuple(
        Continuation(0, yes_no[::-1] if c ^ y else yes_no) for y in range(2)))
        for c, prior in enumerate((F(3, 4), F(1, 4))))
    p = TwoProverProtocol(reference_dimension=1, alice_dimension=1, bob_dimension=1, cases=cases)
    report = replay_two_prover(TwoProverProgram.from_tables(p, s, bob_questions_by_case=(0, 0)))
    assert report == replay_two_prover(p, s)
    assert report.acceptance_probability == F(5, 12)
    for t in report.transcripts:
        won = t.bob_answer == (t.private_case ^ t.alice_answer)
        assert t.accepted_mass == (t.probability if won else 0)


def test_author_directly_with_misleading_names_and_commuting_deliveries():
    p, s = two_prover_bit_relay()
    c, x, y, v, z = map(ClassicalRegister, ("v", "case", "z", "y", "x"))
    r, qb, qa = (QuantumRegister("alice", 1), QuantumRegister("ref", 1), QuantumRegister("bob", 1))
    program = TwoProverProgram((
        PreparePair(c, x, r, qb, qa, p.cases), DeliverToAlice(qa), DeliverToAlice(x),
        AliceInstrument(x, qa, y, s.alice), AliceReply(y), CaseQuestion(c, v, (0, 1, 0, 1)),
        DeliverToBob(qb), DeliverToBob(v), BobMeasure(v, qb, z, s.bob), BobReply(z), Score(c, y, z, r),
    ))
    assert program.lower() == (p, s)
    assert replay_two_prover(program) == replay_two_prover(p, s)


def test_requires_each_role_specific_event_even_for_dimension_one(hidden):
    ev = hidden.events
    assert ev[0].reference.dimension == ev[0].alice_wire.dimension == ev[0].bob_wire.dimension == 1
    for i in range(len(ev)-1):
        swapped = TwoProverProgram((*ev[:i], ev[i+1], ev[i], *ev[i+2:]))
        if i in (1, 6):
            assert swapped.lower() == hidden.lower()
        else:
            with pytest.raises(ValueError, match="Event"):
                swapped.lower()
    for wrong in (ev[1:], ev[:7]+ev[8:], ev+(ev[-1],)):
        with pytest.raises(ValueError, match="exactly 11 events"):
            TwoProverProgram(wrong).lower()
    for i, wrong in ((1, DeliverToBob(ev[0].alice_question)), (4, BobReply(ev[3].answer)),
                     (6, Deliver(ev[5].question)), (9, AliceReply(ev[8].answer))):
        with pytest.raises(ValueError, match="Event"):
            TwoProverProgram((*ev[:i], wrong, *ev[i+1:])).lower()


def test_transfers_are_linear_and_deliver_only_the_right_label_to_each_role(hidden):
    p, _, _, alice, _, select, _, _, bob, _, _ = hidden.events
    for slot, wrong in ((1, p.private_case), (2, p.reference), (2, p.bob_wire), (2, p.alice_question),
                        (1, alice.answer), (1, select.question), (6, p.private_case), (6, alice.answer),
                        (6, p.alice_question), (7, p.reference), (7, p.alice_wire), (7, select.question),
                        (7, bob.answer), (6, ANY)):
        with pytest.raises(ValueError, match="deliveries must"):
            replay_two_prover(_change(hidden, slot, register=wrong))


def test_local_moves_cannot_read_private_future_or_other_prover_registers(hidden):
    p, _, _, alice, _, select, _, _, bob, _, _ = hidden.events
    for bad in (p.private_case, select.question, alice.answer, bob.answer):
        with pytest.raises(ValueError, match="Alice instrument"):
            _change(hidden, 3, question=bad).lower()
    for bad in (p.bob_wire, p.reference):
        with pytest.raises(ValueError, match="Alice instrument"):
            _change(hidden, 3, wire=bad).lower()
    for bad in (p.private_case, p.alice_question, alice.answer, bob.answer, ANY,
                (p.alice_question, alice.answer, select.question)):
        with pytest.raises(ValueError, match="Bob POVM"):
            _change(hidden, 8, question=bad).lower()
    for bad in (p.alice_wire, p.reference, replace(p.bob_wire, dimension=2),
                (p.bob_wire, p.alice_wire)):
        with pytest.raises(ValueError, match="Bob POVM"):
            _change(hidden, 8, wire=bad).lower()


def test_verifier_only_reads_bound_case_and_received_replies(hidden):
    p, _, _, alice, _, _, _, _, bob, _, _ = hidden.events
    for slot, fields, match in ((4, {"answer": bob.answer}, "Alice reply"),
                                (5, {"private_case": alice.answer}, "Case-only Bob"),
                                (9, {"answer": alice.answer}, "Bob reply"),
                                (10, {"private_case": p.alice_question}, "Verifier score"),
                                (10, {"first_answer": bob.answer}, "Verifier score"),
                                (10, {"reference": p.bob_wire}, "Verifier score")):
        with pytest.raises(ValueError, match=match):
            _change(hidden, slot, **fields).lower()
    adaptive = TwoProverProgram.from_tables(*two_prover_bit_relay(forward_answer=True))
    for fields in ({"private_case": p.alice_question}, {"first_answer": bob.answer}):
        with pytest.raises(ValueError, match="Verifier continuation"):
            _change(adaptive, 5, **fields).lower()


def test_distinct_fresh_bindings_and_strict_event_types(hidden):
    p, _, _, a, _, _, _, _, _, _, _ = hidden.events
    for i, fields in ((0, {"alice_question": p.private_case}), (0, {"bob_wire": p.alice_wire}),
                      (3, {"answer": ClassicalRegister(p.reference.name)}), (5, {"question": a.answer}),
                      (8, {"answer": p.private_case})):
        with pytest.raises(ValueError, match="fresh"):
            _change(hidden, i, **fields).lower()
    for i, fields in ((0, {"reference": p.private_case}), (3, {"answer": p.alice_wire})):
        with pytest.raises(TypeError, match="declared kind"):
            _change(hidden, i, **fields).lower()
    for slot, field in ((0, "cases"), (3, "moves"), (8, "moves"), (5, "by_case")):
        with pytest.raises(TypeError, match="tuple"):
            _change(hidden, slot, **{field: iter(getattr(hidden.events[slot], field))}).lower()
    with pytest.raises(TypeError, match="events must be a tuple"):
        TwoProverProgram(list(hidden.events)).lower()


@pytest.mark.parametrize("by_case,match", [
    ((0, 1), "one Bob question"), ((0, 1, 0, 1, 0), "one Bob question"),
    ((0, 1, -1, 1), "31-bit"), ((0, True, 0, 1), "31-bit"), ((0, 2**31, 0, 1), "31-bit"),
])
def test_case_only_values_are_exactly_one_valid_label_per_case(hidden, by_case, match):
    with pytest.raises(ValueError, match=match):
        replay_two_prover(_change(hidden, 5, by_case=by_case))


def test_wrong_dialects_rows_and_extra_strategy_still_refused(hidden):
    p, s = hidden.lower()
    with pytest.raises(TypeError, match="already supplies"):
        replay_two_prover(hidden, s)
    with pytest.raises(TypeError, match="TwoProverProtocol and TwoProverStrategy"):
        replay_two_prover(p)
    with pytest.raises(TypeError, match="TwoRoundProtocol and LocalStrategy"):
        replay(hidden)
    with pytest.raises(TypeError, match="TwoProverProtocol and TwoProverStrategy"):
        replay_two_prover(TwoRoundProgram.from_tables(*split_bell_label()))
    with pytest.raises(TypeError, match="TwoProverProtocol and TwoProverStrategy"):
        TwoProverProgram.from_tables(*split_bell_label())
    with pytest.raises(TypeError, match="ReplayLimits"):
        replay_two_prover(hidden, limits=object())
    moves = hidden.events[8].moves
    wrong = FinalMove(LocalHistory(0, 0, 0), moves[0].effects)
    invalid_povm = (replace(moves[0], effects=(identity(1),)*2), moves[1])
    for bad, error, reason in (((wrong,), TypeError, "BobMove"),
                               (moves[:1], ValueError, "Missing final move"),
                               (moves*2, ValueError, "Duplicate Bob question"),
                               (moves+(replace(moves[0], question=4),), ValueError, "unused moves"),
                               ((replace(moves[0], question=(0, 0)), moves[1]), ValueError, "31-bit"),
                               (invalid_povm, ValueError, "sum to identity")):
        prog = _change(hidden, 8, moves=bad)
        assert prog.lower()[1].bob is bad
        with pytest.raises(error, match=reason):
            replay_two_prover(prog)


def test_case_only_projection_is_bounded_without_traversing_unadmitted_rows(hidden):
    p, _ = hidden.lower()
    # At two continuations per case and cap=4, do not inspect a row in case three.
    cases = (*p.cases[:2], replace(p.cases[2], after_first=(object(),)), p.cases[3])
    limits = ReplayLimits()
    limits = replace(limits, exact=replace(limits.exact, max_events=4))
    with pytest.raises(ExactBudgetExceeded, match="verifier continuations"):
        _change(hidden, 0, cases=cases).lower(limits=limits)
    with pytest.raises(TypeError, match="Expected Continuation"):
        _change(hidden, 0, cases=cases).lower()
    with pytest.raises(TypeError, match="Expected PrivateCase"):
        _change(hidden, 0, cases=(None, *p.cases[1:])).lower()


def test_case_only_projection_uses_caller_cap_not_default_and_does_not_charge_syntax_as_leaves():
    unit = identity(1)
    s = TwoProverStrategy((FirstMove(1, ((KrausTerm(1, unit),),)),), (BobMove(4, (unit,)),))
    case = PrivateCase(1, 1, unit, (Continuation(4, (unit,)),))
    p = TwoProverProtocol(reference_dimension=1, alice_dimension=1, bob_dimension=1, cases=(case,))
    limits = ReplayLimits()
    one = replace(limits, exact=replace(limits.exact, max_events=1))
    prog = TwoProverProgram.from_tables(p, s, bob_questions_by_case=(4,))
    assert replay_two_prover(prog, limits=one).acceptance_probability == 1

    n = limits.exact.max_events+1
    p = replace(p, cases=(case,)+(replace(case, probability=0),)*(n-1))
    prog = TwoProverProgram.from_tables(p, s, bob_questions_by_case=(4,)*n)
    with pytest.raises(ExactBudgetExceeded, match="private cases"):
        prog.lower()
    raised = replace(limits, exact=replace(limits.exact, max_events=n))
    assert prog.lower(limits=raised) == (p, s)
    assert replay_two_prover(prog, limits=raised) == replay_two_prover(p, s, limits=raised)


def test_adapter_keeps_legacy_integral_dimensions_and_is_not_a_default_joint_dimension_guard():
    class Dim(IntEnum):
        ONE = 1
    p, s = two_prover_bit_relay()
    legacy = replace(p, alice_dimension=int64(1), bob_dimension=Dim.ONE, reference_dimension=int64(1))
    prog = TwoProverProgram.from_tables(legacy, s)
    prep = prog.events[0]
    assert all(type(q.dimension) is int for q in (prep.reference, prep.alice_wire, prep.bob_wire))
    assert replay_two_prover(prog) == replay_two_prover(legacy, s)
    for field in ("alice_dimension", "bob_dimension", "reference_dimension"):
        for dimension in (True, bool_(True), F(1), 1.0, 0, -1):
            with pytest.raises(ValueError, match="positive integers"):
                TwoProverProgram.from_tables(replace(p, **{field: dimension}), s)
    large = TwoProverProgram.from_tables(replace(p, bob_dimension=int64(17)), s)
    assert large.lower()[0].bob_dimension == 17
    with pytest.raises(ExactBudgetExceeded, match="max_joint_dimension"):
        replay_two_prover(large)
