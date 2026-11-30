"""Closed-form transcript laws and independent qubit-index checks for the split-Bell fixture."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from nonlocalgames.protocols.interactive import replay_two_prover
from nonlocalgames.protocols.interactive.split_bell_preparations import (
    common_split_bell_resource, independent_split_bell, phase_linked_split_bell,
)
from nonlocalgames.quantum.exact import RationalMatrix


_CELLS = tuple(product(range(4), repeat=3))
_BITS = tuple(product(range(2), repeat=4))  # I_B, S_B, I_A, S_A


def _check(report, mass):
    expected = {(t, 0, a, 0, b): (p, p if a ^ b == t else 0)
                for (t, a, b), p in mass.items()}
    assert len(report.transcripts) == len(expected) == 64
    assert {(r.private_case, r.alice_question, r.alice_answer, r.bob_question, r.bob_answer):
            (r.probability, r.accepted_mass) for r in report.transcripts} == expected
    assert sum(mass.values()) == 1
    for t, k in product(range(4), repeat=2):
        # Each party's four answers are uniform even conditional on the private label.
        assert sum(mass[t, k, b] for b in range(4)) == F(1, 16)
        assert sum(mass[t, a, k] for a in range(4)) == F(1, 16)


def _matrix(rho):
    return sp.Matrix(rho.real) + sp.I*sp.Matrix(rho.imag)


def _exact(matrix):
    return RationalMatrix(*(tuple(tuple(F(f(m)) for m in matrix.row(i))
                                  for i in range(matrix.rows)) for f in (sp.re, sp.im)))


def _bell(t):
    # Independent ket description: Z sign (-1)^(z u) on |u, u XOR x>.
    x, z = divmod(t, 2)
    ket = sp.Matrix([(-1)**(z*u) if u ^ v == x else 0 for u, v in product(range(2), repeat=2)])
    return ket*ket.H/2


@pytest.mark.parametrize("w", [
    (1, 0, 0, 0), (F(1, 2), F(1, 2), 0, 0), (F(1, 4),)*4,
    tuple(F(k, 10) for k in (1, 2, 3, 4)),  # all relative error labels distinguishable
])
def test_independent_bell_resource_law_including_zeros_and_accepted_masses(w):
    protocol, strategy = independent_split_bell(w)
    expected_resource = sum((p*_bell(k) for k, p in enumerate(w)), sp.zeros(4))
    assert _matrix(common_split_bell_resource(protocol)) == expected_resource
    report = replay_two_prover(protocol, strategy)
    _check(report, {(t, a, b): F(w[t ^ a ^ b], 16) for t, a, b in _CELLS})
    assert report.acceptance_probability == w[0]


def _reduce(state, keep):
    """Trace out the other wires from the *actual* delivered density by bit indexing."""
    rho = _matrix(state)
    out = sp.zeros(2**len(keep))
    indices = [sum(bits[k] << shift for shift, k in enumerate(reversed(keep))) for bits in _BITS]
    for i, a in enumerate(_BITS):
        for j, b in enumerate(_BITS):
            if all(a[k] == b[k] for k in range(4) if k not in keep):
                out[indices[i], indices[j]] += rho[i, j]
    return out


@pytest.mark.parametrize("e", [F(0), F(2, 5), F(1)])
def test_local_z_with_phase_linked_resource_matches_every_independent_bell_transcript(e):
    protocol, strategy = phase_linked_split_bell(e)
    report = replay_two_prover(protocol, strategy)
    # Z readout always recovers x. For a fixed a the two b's with that x
    # differ in their resource-bit parity. Include both the prior and Alice's mass.
    mass = {}
    for t, a, b in _CELLS:
        x_error, z_error = divmod(t ^ a ^ b, 2)
        mass[t, a, b] = 0 if x_error else (1 + (-e if z_error else e))/32
    _check(report, mass)
    assert report.acceptance_probability == (1+e)/2
    other_protocol, other_strategy = independent_split_bell(((1+e)/2, (1-e)/2, 0, 0))
    assert other_strategy != strategy
    assert replay_two_prover(other_protocol, other_strategy) == report  # not just its score

    resources = []
    for t, case in enumerate(protocol.cases):
        assert _reduce(case.state, (0, 2)) == _bell(t)  # the quantum question remains intact
        joint = _reduce(case.state, (1, 3))
        sign = (-1)**(t % 2)
        assert joint == (sp.eye(4) + sign*e*sp.diag(1, -1, -1, 1))/4
        resources.append(joint)
        # Even both received qubits at *one* party jointly reveal no private label.
        assert _reduce(case.state, (0, 1)) == _reduce(case.state, (2, 3)) == sp.eye(4)/4
    assert sum(resources, sp.zeros(4))/4 == sp.eye(4)/4
    if e:
        assert resources[0] != resources[1]
        assert common_split_bell_resource(protocol) is None
    else:
        assert _matrix(common_split_bell_resource(protocol)) == sp.eye(4)/4
        assert (protocol, strategy) == independent_split_bell((F(1, 4),)*4, readout="local_z")


def test_holding_each_readout_fixed_changes_only_the_preparations():
    reference, bell = independent_split_bell()
    linked, local_z = phase_linked_split_bell()
    dephased, same_bell = independent_split_bell(("1/2", "1/2", 0, 0))
    no_link, same_z = phase_linked_split_bell(0)
    assert same_bell == bell != local_z == same_z
    assert independent_split_bell(readout="local_z") == (reference, local_z)
    assert phase_linked_split_bell(readout="bell") == (linked, bell)
    for p in (linked, dephased, no_link):
        assert all(replace(c, state=r.state) == r for c, r in zip(p.cases, reference.cases,
                                                                 strict=True))
    # One delivered question and one POVM per party, not four hidden-label-indexed rows.
    assert len(bell.alice) == len(bell.bob) == len(local_z.alice) == len(local_z.bob) == 1


def _distributed(t, sigma):
    # Construct directly in delivered-bit order, independent of the production tensor shuffle.
    bell = _bell(t)
    pairs = [(2*i+j, 2*r+s) for i, r, j, s in _BITS]
    return _exact(sp.Matrix([[bell[i, j]*sigma[r, s] for j, s in pairs] for i, r in pairs]))


def test_factorization_checks_complex_joint_resource_and_intended_input_not_just_marginals():
    p, _ = independent_split_bell()
    ket = sp.Matrix([0, 3, 4*sp.I, 0])
    sigma = ket*ket.H/25
    cases = tuple(replace(c, state=_distributed(t, sigma)) for t, c in enumerate(p.cases))
    p = replace(p, cases=cases)
    assert _matrix(common_split_bell_resource(p)) == sigma

    # Same diagonals and same single-party marginals; only one joint coherence changed.
    bad_last = replace(cases[-1], state=_distributed(3, sigma.conjugate()))
    assert common_split_bell_resource(replace(p, cases=(*cases[:3], bad_last))) is None
    # Now the conditional joint resource is exactly right, but the Bell *inputs* are permuted.
    assert common_split_bell_resource(replace(p, cases=cases[::-1])) is None

    for nonstate, reason in ((2*sigma, "trace one"), (sp.diag(2, -1, 0, 0), "not PSD")):
        bad = tuple(replace(c, state=_distributed(t, nonstate)) for t, c in enumerate(cases))
        with pytest.raises(ValueError, match=reason):
            common_split_bell_resource(replace(p, cases=bad))


def test_fixture_dimensions_case_order_and_probability_controls_are_explicit():
    p, _ = independent_split_bell()
    with pytest.raises(TypeError, match="TwoProverProtocol"):
        common_split_bell_resource(None)
    with pytest.raises(ValueError, match="dimensions"):
        common_split_bell_resource(replace(p, bob_dimension=2))
    with pytest.raises(ValueError, match="four cases"):
        common_split_bell_resource(replace(p, cases=p.cases[:3]))
    with pytest.raises(ValueError, match="four-qubit"):
        common_split_bell_resource(replace(p, cases=(replace(p.cases[0], state=_exact(sp.eye(4))),
                                                     *p.cases[1:])))
    for w in ((1, 0, 0), (0, 0, 0, 0), (2, -1, 0, 0)):
        with pytest.raises(ValueError, match="weights"):
            independent_split_bell(w)
    for w in ((1.0, 0, 0, 0), (True, 0, 0, 0)):
        with pytest.raises(TypeError):
            independent_split_bell(w)
    for e in (F(-1, 3), F(4, 3)):
        with pytest.raises(ValueError, match="epsilon"):
            phase_linked_split_bell(e)
    for e in (True, 0.5):
        with pytest.raises(TypeError):
            phase_linked_split_bell(e)
    for fixture in (phase_linked_split_bell, independent_split_bell):
        with pytest.raises(ValueError, match="readout"):
            fixture(readout="hidden_label")
