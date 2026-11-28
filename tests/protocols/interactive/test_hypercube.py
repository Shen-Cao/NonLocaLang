"""Independent two-bit basis enumeration for every private draw and output."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import groupby

import pytest

from nonlocalgames.protocols.interactive import replay_two_prover
from nonlocalgames.protocols.interactive.hypercube import hypercube_slice


@dataclass(frozen=True)
class Draw:
    family: int
    question: int
    generators: tuple  # signs reported by Alice, in this order
    reports: tuple  # answer y -> tuple of bits, where 1 means minus
    parity: int | None
    bob_question: int
    compare_position: int
    pairs: tuple  # (Alice basis, Bob basis) pairs in the verifier ket


def _apply_gate(g, x):
    high, low = divmod(x, 2)
    a, b = ((high, low), (low, high), (1-high, low), (high, 1-low),
            (high, low ^ high), (high ^ low, low))[g]
    return 2*a + b


def _draws(frame):
    xs = tuple(range(4))
    pairs = tuple(zip(xs, xs))
    global_reports = ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    for j in xs:
        yield Draw(1, 4, xs, global_reports, 1, j, j, pairs)
    pair_reports = ((0, 0), (1, 0), (0, 1), (1, 1))
    for s, js in enumerate(((1, 3), (2, 3), (1, 2)), 1):
        for pos, j in enumerate(js):
            for t in (0, 1):
                parity_eigenspace = tuple((x, x) for x in xs if int(x in js) == t)
                yield Draw(2, 4+s, js, pair_reports, t, j, pos, parity_eigenspace)
    for g in range(6):
        for i in xs:
            pairs = tuple((x, x if frame == "stale_state" else _apply_gate(g, x)) for x in xs)
            j = i if frame == "stale_question" else _apply_gate(g, i)
            yield Draw(3, i, (i,), ((0,), (1,)), None, j, 0, pairs)


@pytest.mark.parametrize("options,scores", [
    ({}, (1, 1, 1)),
    ({"responses": "all_plus"}, (0, F(1, 2), 1)),
    ({"flip_private_parity": True}, (1, 0, 1)),
    ({"type3_frame": "stale_state"}, (1, 1, F(17, 24))),
    ({"type3_frame": "stale_question"}, (1, 1, F(17, 24))),
    ({"dephase": True}, (1, 1, 1)),
])
def test_exact_private_cases_and_all_transcripts(options, scores):
    protocol, strategy = hypercube_slice(**options)
    dims = (protocol.reference_dimension, protocol.bob_dimension, protocol.alice_dimension)
    assert dims == (1, 4, 4)
    assert sorted(move.question for move in strategy.alice) == list(range(8))
    assert sorted(move.question for move in strategy.bob) == list(range(4))
    result = replay_two_prover(protocol, strategy)  # standard limits, no optimization or CLI
    assert len(protocol.cases) == 40 and len(result.transcripts) == 232
    frame = options.get("type3_frame")
    totals = Counter()
    by_case = groupby(result.transcripts, key=lambda leaf: leaf.private_case)
    for index, (spec, case, (k, leaves)) in enumerate(
        zip(_draws(frame), protocol.cases, by_case, strict=True)
    ):
        prior = F(1, 3 * {1: 4, 2: 12, 3: 24}[spec.family])
        assert k == index and case.probability == prior and case.question == spec.question
        # Check coherence explicitly: diagonal measurements alone cannot detect its loss.
        support = {4*b+a for a, b in spec.pairs}
        for row in range(16):
            for col in range(16):
                in_block = row in support and col in support
                allowed = in_block and (not options.get("dephase") or row == col)
                assert case.state.real[row][col] == F(int(allowed), len(support))
                assert case.state.imag[row][col] == 0

        counts = Counter()
        for a, b in spec.pairs:
            signs = tuple(int(a == generator) for generator in spec.generators)
            yz = (spec.reports.index(signs), int(b == spec.bob_question))
            counts[(0, 0) if options.get("responses") == "all_plus" else yz] += 1
        leaves = {(leaf.alice_answer, leaf.bob_answer): leaf for leaf in leaves}
        assert len(leaves) == 2 * len(spec.reports)
        for y, signs in enumerate(spec.reports):
            cont = case.after_first[y]
            assert cont.question == spec.bob_question  # no forwarding, even on impossible y
            parity = spec.parity
            if spec.family == 2 and options.get("flip_private_parity"):
                parity = 1-parity
            for z in (0, 1):
                parity_ok = parity is None or sum(signs) % 2 == parity
                good = signs[spec.compare_position] == z and parity_ok
                assert cont.accept[z].real == ((int(good),),)
                leaf = leaves[y, z]
                assert leaf.alice_question == spec.question
                assert leaf.bob_question == spec.bob_question
                p = prior * F(counts[y, z], len(spec.pairs))
                assert (leaf.probability, leaf.accepted_mass) == (p, p if good else 0)
                totals[spec.family] += leaf.accepted_mass

    assert tuple(3*totals[f] for f in (1, 2, 3)) == scores
    assert result.acceptance_probability == sum(scores, F(0))/3


def test_controls_change_only_the_declared_component():
    protocol, strategy = hypercube_slice()
    assert hypercube_slice("all_plus")[0] == protocol
    for options in ({"flip_private_parity": True}, {"type3_frame": "stale_state"},
                    {"type3_frame": "stale_question"}, {"dephase": True}):
        assert hypercube_slice(**options)[1] == strategy


@pytest.mark.parametrize("options,error", [
    ({"responses": "optimize"}, ValueError), ({"type3_frame": "unknown"}, ValueError),
    ({"flip_private_parity": 1}, TypeError), ({"dephase": "yes"}, TypeError),
])
def test_unknown_control_rejected(options, error):
    with pytest.raises(error):
        hypercube_slice(**options)
