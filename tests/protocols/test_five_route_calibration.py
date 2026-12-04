"""Full exact tables, not just scores, and independently checked parity receipts."""
from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

from nonlocalgames.protocols.fermion_reference import (
    REFERENCE_STATISTICS, ReadoutContext, balanced_strategy_target, reference_target,
)
from nonlocalgames.protocols.five_route_calibration import (
    ParityConflict, UnmatchedRow, assess_five_route_calibration,
)
from nonlocalgames.protocols.five_route_score import five_route_score
from nonlocalgames.protocols.quadratic import Quadratic
from nonlocalgames.protocols.quadratic_behavior import QuadraticBehavior, QuadraticWiringTarget
from nonlocalgames.protocols.quadratic_wire import target_id
from nonlocalgames.protocols.wiring import WiringArena


@pytest.fixture(scope="module")
def ordinary():
    return reference_target(statistics="ordinary_tensor")


def _view(i, j, x):
    return ReadoutContext(receiver=i, incoming_sender=j, question=x)


def _branches(target):
    return dict(zip(target.arena.routes, target.behaviors, strict=True))


def _row(target, route, x):
    b = _branches(target)[route]
    start = 64 * b.scenario.input_index(x)
    return dict(zip(b.scenario.outputs, b.probabilities[start:start+64], strict=True))


def _transform(row, swaps):
    return {tuple((0, 2, 1, 3)[a] if swap else a for a, swap in zip(answers, swaps, strict=True)): p
            for answers, p in row.items()}


def _verify_conflict(target, ref, conflict):
    def matches(route, x):
        expected, actual = _row(ref, route, x), _row(target, route, x)
        return [bits for bits in product((0, 1), repeat=3) if _transform(expected, bits) == actual]

    if isinstance(conflict, UnmatchedRow):
        assert matches(conflict.route, conflict.questions) == []
        return
    assert isinstance(conflict, ParityConflict)
    counts, total = Counter(), 0
    for eq in conflict.equations:
        fits = matches(eq.route, eq.questions)
        assert fits
        for v in eq.contexts:
            assert eq.route[v.receiver] == v.incoming_sender
            assert eq.questions[v.receiver] == v.question
        assert {sum(bits[v.receiver] for v in eq.contexts) % 2 for bits in fits} == {eq.parity}
        counts.update(eq.contexts)
        total ^= eq.parity
    assert all(not n % 2 for n in counts.values()) and total == 1


def _verify_by_route(target, result):
    assert tuple(r.route for r in result.by_route) == target.arena.routes
    for r in result.by_route:
        if r.swap_sign_labels is not None:
            assert all(r.route[v.receiver] == v.incoming_sender for v in r.swap_sign_labels)
            replay = balanced_strategy_target(statistics=result.statistics, swap_sign_labels=r.swap_sign_labels)
            assert _branches(replay)[r.route] == _branches(target)[r.route]


@pytest.mark.parametrize("kind", REFERENCE_STATISTICS)
def test_returns_one_replayable_calibration_on_every_route_with_shared_and_self_views(kind):
    swaps = tuple(_view(i, j, x) for i, j, x in product(range(3), range(3), range(2))
                  if (i + 2*j + x) % 3 != 1)
    target = balanced_strategy_target(statistics=kind, swap_sign_labels=swaps)
    fit = assess_five_route_calibration(target, statistics=kind)
    assert fit.compatible and fit.statistics == kind and fit.target_id == target_id(target)
    assert fit.conflict is fit.equal_view_conflict is None
    assert fit.swap_sign_labels  # The supplied target is not identical to the zero-swap table.
    assert balanced_strategy_target(statistics=kind, swap_sign_labels=fit.swap_sign_labels) == target
    _verify_by_route(target, fit)


def test_unobservable_swaps_need_not_be_recovered(ordinary):
    # B receives its own balanced superposition: Z is unbiased, so swapping
    # its two outcomes at that setting leaves the full target unchanged.
    gauge = _view(1, 1, 0)
    assert balanced_strategy_target(statistics="ordinary_tensor", swap_sign_labels=[gauge]) == ordinary
    fit = assess_five_route_calibration(ordinary, statistics="ordinary_tensor")
    assert fit.compatible and fit.swap_sign_labels == () and fit.conflict is None


@pytest.mark.parametrize("kind", ["ordinary_tensor", "fermionic_even_pair"])
def test_all_five_individually_compatible_but_one_shared_calibration_impossible(kind):
    target = reference_target()
    fit = assess_five_route_calibration(target, statistics=kind)
    assert not fit.compatible and fit.swap_sign_labels is None
    assert fit.equal_view_conflict is None  # All equal-view marginals agree.
    assert all(r.swap_sign_labels is not None for r in fit.by_route)
    _verify_by_route(target, fit)
    assert isinstance(fit.conflict, ParityConflict)
    _verify_conflict(target, reference_target(statistics=kind), fit.conflict)


def test_below_score_ceiling_still_incompatible(ordinary):
    target = balanced_strategy_target(swap_sign_labels=[_view(1, 0, 1)])
    # The scalar witness cannot reject; the full-table joint checker can.
    assert five_route_score(target).score == Fraction(1, 5)
    fit = assess_five_route_calibration(target, statistics="ordinary_tensor")
    assert not fit.compatible and all(r.swap_sign_labels is not None for r in fit.by_route)
    _verify_conflict(target, ordinary, fit.conflict)


def test_unmatched_unscored_inputs_with_every_scored_cell_unchanged(ordinary):
    changed = balanced_strategy_target(statistics="ordinary_tensor", swap_sign_labels=[_view(1, 0, 0)])
    # Half-mixture with a sign relabeling for B's Z readout when A sent to B.
    # No scored row uses it, yet this mixture is not a deterministic relabeling.
    branches = {r: QuadraticBehavior(b.scenario, ((p + q)/2 for p, q in zip(
        b.probabilities, _branches(changed)[r].probabilities, strict=True)))
        for r, b in _branches(ordinary).items()}
    target = QuadraticWiringTarget(ordinary.arena, branches)
    differing = [(r, x) for r in target.arena.routes for x in target.arena.scenario.inputs
                 if _row(target, r, x) != _row(ordinary, r, x)]
    assert differing and all(r[1] == 0 and x[1] == 0 for r, x in differing)
    assert five_route_score(target).to_dict()["contrasts"] == five_route_score(ordinary).to_dict()["contrasts"]
    fit = assess_five_route_calibration(target, statistics="ordinary_tensor")
    assert not fit.compatible and fit.equal_view_conflict is None
    assert {r.route for r in fit.by_route if r.swap_sign_labels is None} == {
        (1, 0, 2), (2, 0, 1)}
    assert isinstance(fit.conflict, UnmatchedRow)
    assert fit.conflict.questions[1] == 0
    _verify_conflict(target, ordinary, fit.conflict)


def test_rowwise_input_dependent_swaps_need_not_be_one_calibration_even_on_one_route(ordinary):
    route, x = (1, 2, 0), (0, 1, 1)
    branches = _branches(ordinary)
    b = branches[route]
    flipped = _transform(_row(ordinary, route, x), (0, 1, 0))
    entries = list(b.probabilities)
    start = 64 * b.scenario.input_index(x)
    entries[start:start+64] = [flipped[a] for a in b.scenario.outputs]
    branches[route] = QuadraticBehavior(b.scenario, entries)  # still nonsignalling
    target = QuadraticWiringTarget(ordinary.arena, branches)
    fit = assess_five_route_calibration(target, statistics="ordinary_tensor")
    assert not fit.compatible and fit.equal_view_conflict is None
    assert [r.route for r in fit.by_route if r.swap_sign_labels is None] == [route]
    assert isinstance(fit.conflict, ParityConflict)
    _verify_conflict(target, ordinary, fit.conflict)


def test_unequal_marginal_on_identical_view_is_a_separate_necessary_obstruction(ordinary):
    branches = _branches(ordinary)
    route = (1, 0, 2)
    s = ordinary.arena.scenario
    # Both exact targets below obey within-route nonsignalling; only the
    # cross-route local-view convention constrains their assembly.
    branches[route] = QuadraticBehavior(s, (Quadratic(int(a == (0, 0, 0)))
                                             for _ in s.inputs for a in s.outputs))
    target = QuadraticWiringTarget(ordinary.arena, branches)
    fit = assess_five_route_calibration(target, statistics="ordinary_tensor")
    assert not fit.compatible
    c = fit.equal_view_conflict
    assert c is not None and c.first_probability != c.second_probability
    assert c.first_route[c.party] == c.second_route[c.party] == c.sender
    for r, p in [(c.first_route, c.first_probability), (c.second_route, c.second_probability)]:
        for x in s.inputs:
            if x[c.party] == c.question:
                assert p == sum(v for a, v in _row(target, r, x).items() if a[c.party] == c.output)
    assert fit.to_dict()["equal_view_marginal_conflict"]["receiver"] == c.party


def test_check_requires_exact_reference_arena_and_known_family(ordinary):
    with pytest.raises(TypeError, match="quadratic wiring target"):
        assess_five_route_calibration({})
    reduced = WiringArena(ordinary.arena.scenario, ordinary.arena.routes[:-1])
    with pytest.raises(ValueError, match="reference five routes"):
        assess_five_route_calibration(QuadraticWiringTarget(reduced, {
            r: _branches(ordinary)[r] for r in reduced.routes}))
    with pytest.raises(ValueError, match="statistics"):
        assess_five_route_calibration(ordinary, statistics="ordinary")
