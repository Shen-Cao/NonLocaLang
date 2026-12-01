"""Independent two-bit word and probability oracles for trusted preparation readouts."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest

from nonlocalgames.protocols.interactive import ReplayLimits
from nonlocalgames.protocols.interactive.hypercube import hypercube_slice
from nonlocalgames.protocols.interactive.type2_diagnostics import diagnose_type2, type2_preparation
from nonlocalgames.quantum.exact import ExactBudget, ExactBudgetExceeded, RationalMatrix


# Explicit pairs of equal parity, independently of the production bit-dot convention.
SECTORS = {1: ((0, 2), (1, 3)), 2: ((0, 1), (2, 3)), 3: ((0, 3), (1, 2))}


@pytest.mark.parametrize("mask,parity", tuple(product((1, 2, 3), (0, 1))))
def test_preparation_and_full_two_basis_tables(mask, parity):
    p, _ = hypercube_slice()
    rho = type2_preparation(mask, parity)
    assert rho == p.cases[4+4*(mask-1)+parity].state
    result = diagnose_type2(rho, mask=mask, parity=parity)
    r = result.readouts
    subset = SECTORS[mask][parity]
    for a, b in product(range(4), repeat=2):
        assert r.zz[a][b] == F(a == b and a in subset, 2)
        assert r.hh[a][b] == F(a ^ b in (0, mask), 8)
        assert r.zh[a][b] == F(a in subset, 8)
        assert r.hz[a][b] == F(b in subset, 8)
    assert result.hadamard_xor == tuple(F(d in (0, mask), 2) for d in range(4))
    assert (result.computational_pass, result.hadamard_pass) == (1, 1)
    assert result.fidelity_interval == (1, 1)


@pytest.mark.parametrize("source,visibility,hist,p,q,bounds", [
    ((1, 0), 0, (1, 1, 1, 1), 1, F(1, 2), (F(1, 2), F(1, 2))),  # dephased
    ((1, 0), F(3, 5), (4, 4, 1, 1), 1, F(4, 5), (F(4, 5), F(4, 5))),
    ((), 1, (1, 0, 0, 0), F(1, 2), 1, (F(1, 2), F(1, 2))),  # skipped
    ((2, 0), 1, (1, 0, 1, 0), F(1, 2), F(1, 2), (0, F(1, 2))),  # wrong mask
    ((3, 1), 1, (1, 0, 0, 1), F(1, 2), F(1, 2), (0, F(1, 2))),
    ((1, 1), 1, (1, 1, 0, 0), 0, 1, (0, 0)),  # wrong private parity
])
def test_controls(source, visibility, hist, p, q, bounds):
    rho = type2_preparation(*source, coherence=visibility)
    result = diagnose_type2(rho, mask=1, parity=0)
    assert result.hadamard_xor == tuple(F(n, sum(hist)) for n in hist)
    for a, b in product(range(4), repeat=2):
        assert result.readouts.hh[a][b] == F(hist[a ^ b], 4*sum(hist))
    assert (result.computational_pass, result.hadamard_pass, result.fidelity_interval) == (
        p, q, bounds)


def test_skipped_and_dephased_fixtures_match_existing_replay():
    coherent, _ = hypercube_slice()
    dephased, _ = hypercube_slice(dephase=True)
    assert type2_preparation() == coherent.cases[0].state
    assert type2_preparation(2, 1, coherence=0) == dephased.cases[9].state


@pytest.mark.parametrize("mask,parity", [(0, 0), (4, 0), (True, 1), (1, True), (1, 2),
                                         (1, None), (None, 0)])
def test_no_ambiguous_mask_or_outcome(mask, parity):
    with pytest.raises(ValueError):
        type2_preparation(mask, parity)
    with pytest.raises(ValueError):
        diagnose_type2(type2_preparation(), mask=mask, parity=parity)


@pytest.mark.parametrize("q,error", [(-1, ValueError), ("3/2", ValueError), (0.5, TypeError)])
def test_visibility_requires_exact_probability(q, error):
    with pytest.raises(error):
        type2_preparation(1, 0, coherence=q)


def test_replay_validates_arbitrary_state():
    with pytest.raises(ValueError, match="dimension 16"):
        diagnose_type2(RationalMatrix(((1,),)), mask=1, parity=0)
    rho = type2_preparation(1, 0)
    bad = [list(row) for row in rho.real]
    bad[0][0] -= 1
    with pytest.raises(ValueError, match="trace one"):
        diagnose_type2(RationalMatrix(bad), mask=1, parity=0)
    bad[15][15] += 1
    with pytest.raises(ValueError, match="PSD"):
        diagnose_type2(RationalMatrix(bad), mask=1, parity=0)


@pytest.mark.parametrize("budget", [
    ExactBudget(max_joint_dimension=15), ExactBudget(max_psd_size=31),
    ExactBudget(max_parties=1), ExactBudget(max_events=63), ExactBudget(max_matrix_entries=255),
])
def test_replay_caps(budget):
    with pytest.raises(ExactBudgetExceeded):
        diagnose_type2(type2_preparation(), mask=1, parity=0, limits=ReplayLimits(exact=budget))


def test_preparation_and_work_caps():
    with pytest.raises(ExactBudgetExceeded):
        type2_preparation(1, 0, budget=ExactBudget(max_matrix_entries=255))
    with pytest.raises(ExactBudgetExceeded, match="max_dense_work"):
        diagnose_type2(type2_preparation(), mask=1, parity=0,
                       limits=replace(ReplayLimits(), max_dense_work=1))
