"""Independent two-bit word and probability oracles for trusted preparation readouts."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest

from nonlocalgames.protocols.interactive import ReplayLimits
from nonlocalgames.protocols.interactive.hypercube import hypercube_slice
from nonlocalgames.protocols.interactive.type2_diagnostics import (
    diagnose_type2, type2_ambiguity_pair, type2_preparation,
)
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
    assert (result.mask, result.parity) == (mask, parity)
    assert (result.computational_pass, result.hadamard_pass) == (1, 1)
    assert result.fidelity_interval == (1, 1)
    assert (result.parity_pass, result.free_correlators, result.trusted_fidelity) == (
        1, (1, -1, 1), 1)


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
    # Independent overlap from the two target support entries on each ket/bra leg.
    support = (0, 10)
    assert result.trusted_fidelity == sum(rho.real[i][j] for i in support for j in support)/2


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
    ExactBudget(max_parties=1), ExactBudget(max_events=95), ExactBudget(max_matrix_entries=255),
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

@pytest.mark.parametrize("mask,parity", [(1, 0), (3, 1)])
def test_entire_two_basis_behavior_does_not_identify_fidelity(mask, parity):
    target = SECTORS[mask][parity]
    low, high = (diagnose_type2(s, mask=mask, parity=parity)
                 for s in type2_ambiguity_pair(mask, parity))
    # Not only two scalar scores: all four conditional tables, including zeros.
    for a, b in product(range(4), repeat=2):
        for r in (low.readouts, high.readouts):
            assert r.zz[a][b] == (F(9 if a in target else 1, 20) if a == b else 0)
            assert r.hh[a][b] == (F(1, 10) if (a ^ b) in (0, mask) else F(1, 40))
            assert r.zh[a][b] == F(9 if a in target else 1, 80)
            assert r.hz[a][b] == F(9 if b in target else 1, 80)
    assert low.computational_pass == high.computational_pass == F(9, 10)
    assert low.hadamard_pass == high.hadamard_pass == F(4, 5)
    assert low.fidelity_interval == high.fidelity_interval == (F(7, 10), F(4, 5))
    assert low.parity_pass == high.parity_pass == F(9, 10)
    assert low.free_correlators == (F(1, 2), -F(1, 2), F(9, 10))
    assert high.free_correlators == (F(7, 10), -F(7, 10), F(9, 10))
    assert (low.trusted_fidelity, high.trusted_fidelity) == (F(7, 10), F(4, 5))


def _pure_state(amps):
    # Unnormalized Gaussian-integer amplitudes in ordered (Bob, Alice) basis.
    norm = sum(r*r+i*i for r, i in amps)
    return RationalMatrix(
        [[F(r*s+i*j, norm) for s, j in amps] for r, i in amps],
        [[F(i*s-r*j, norm) for s, j in amps] for r, i in amps])


def _ket_bases(mask):
    # Dictionaries contain computational word -> phase exponent of i. H order
    # comes from the explicit 4-by-4 Walsh matrix, not the production bit-dot rule.
    z = tuple({x: 0} for x in range(4))
    h = tuple(dict(enumerate(row)) for row in ((0, 0, 0, 0), (0, 2, 0, 2),
                                               (0, 0, 2, 2), (0, 2, 2, 0)))
    x, y = (tuple({u: 0, v: (axis+2*bit) % 4}
                  for u, v in SECTORS[mask] for bit in (0, 1)) for axis in (0, 1))
    return (z, z), (h, h), (z, h), (h, z), (x, x), (y, y)


def _born(amps, a, b, norm):
    # Project the ket rather than taking an effect-density trace. Conjugate
    # BOTH local readout amplitudes; the imaginary Y signs matter separately.
    re = im = 0
    for (v, j), (u, k) in product(b.items(), a.items()):
        r, i = amps[4*v+u]
        real, imag = ((r, i), (-i, r), (-r, -i), (i, -r))[(-j-k) % 4]
        re, im = re+real, im+imag
    return F(re*re+im*im, norm*len(a)*len(b))


@pytest.mark.parametrize("mask,parity", tuple(product((1, 2, 3), (0, 1))))
def test_every_cell_and_target_overlap_on_asymmetric_complex_input(mask, parity):
    amps = tuple(zip((1, 4, -2, 1, 3, -1, 0, 2, -1, 1, 2, 4, 1, -3, 2, 1),
                     (0, 1, 3, -1, 2, 1, 3, 0, -2, 4, -1, -2, 1, 3, 1, 1), strict=True))
    norm = sum(r*r+i*i for r, i in amps)
    result = diagnose_type2(_pure_state(amps), mask=mask, parity=parity)
    r = result.readouts
    for table, (alice, bob) in zip((r.zz, r.hh, r.zh, r.hz, r.parity_x, r.parity_y),
                                   _ket_bases(mask), strict=True):
        assert table == tuple(tuple(_born(amps, a, b, norm) for b in bob) for a in alice)
    u, v = SECTORS[mask][parity]
    r1, i1 = amps[4*u+u]
    r2, i2 = amps[4*v+v]
    overlap = F((r1+r2)**2 + (i1+i2)**2, 2*norm)
    assert result.trusted_fidelity == overlap
    assert result.fidelity_interval[0] <= overlap <= result.fidelity_interval[1]


def test_y_signs_role_order_and_zero_pass():
    # In the s=01, t=0 sector, Alice has free Y+, Bob has free Y-.
    amps = [(0, 0)]*16
    for idx, a in zip((0, 2, 8, 10), ((1, 0), (0, 1), (0, -1), (1, 0)), strict=True):
        amps[idx] = a
    rho = _pure_state(amps)
    result = diagnose_type2(rho, mask=1, parity=0)
    assert result.readouts.parity_y[0][1] == 1
    assert result.parity_pass == 1
    assert result.free_correlators == (0, -1, 0)
    assert result.trusted_fidelity == F(1, 2)
    other = diagnose_type2(rho, mask=1, parity=1)
    assert other.readouts == result.readouts  # t is postprocessing, never a setting
    assert (other.parity_pass, other.free_correlators, other.trusted_fidelity) == (0, (0, 0, 0), 0)
