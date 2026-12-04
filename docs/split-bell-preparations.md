# One split-Bell transcript, two different preparations

Two provers can reproduce **the same 64 verifier-side transcript cells** in
two ways: with an independent Bell pair and local Bell measurements, or with
a separable auxiliary pair correlated with the verifier's label and local Z
measurements. The second model does not need to send the label to either
prover. The distinction is in the **conditional joint resource**, not in its
one-party marginals or the score.

## Run the comparison

```python
from fractions import Fraction as F
from nonlocalgames.protocols.interactive import replay_two_prover
from nonlocalgames.protocols.interactive.split_bell_preparations import (
    common_split_bell_resource, independent_split_bell, phase_linked_split_bell,
)

independent, bell = independent_split_bell()
linked, local_z = phase_linked_split_bell()
ideal = replay_two_prover(independent, bell)
assert ideal == replay_two_prover(linked, local_z)  # all labels, probabilities, accepted masses
assert sum(t.probability != 0 for t in ideal.transcripts) == 16
assert len(ideal.transcripts) == 64 and ideal.acceptance_probability == 1
assert common_split_bell_resource(independent) is not None
assert common_split_bell_resource(linked) is None

# Hold the Bell measurements fixed; Z-dephase just the independent resource.
dephased, same_bell = independent_split_bell((F(1, 2), F(1, 2), 0, 0))
assert same_bell == bell
assert replay_two_prover(dephased, bell).acceptance_probability == F(1, 2)

# Hold the local Z measurements fixed; weaken only the label correlation.
partial, same_z = phase_linked_split_bell(F(2, 5))
unlinked, _ = phase_linked_split_bell(0)
assert same_z == local_z
assert replay_two_prover(partial, local_z).acceptance_probability == F(7, 10)
assert replay_two_prover(unlinked, local_z).acceptance_probability == F(1, 2)
```

## Registers, labels, and the 64 cells

The verifier chooses a uniform private label `t = 2*x + z`. It prepares the
input qubits in Bell state `t`: Φ⁺, Φ⁻, Ψ⁺, Ψ⁻ in label order. Here `x` and
`z` are the ZZ and XX parity bits (0 means eigenvalue +1). Independently of
the measurements, each party receives its input qubit **I** and its auxiliary
resource qubit **S**. The [two-prover replay](two-prover-replay.md) stores
the four-qubit density in **I_B, S_B, I_A, S_A** order, with a trivial
retained reference. Both classical questions are constant, even after Alice
replies. Each party gives a two-bit answer (integers `a,b` from 0 to 3);
accept exactly when `a XOR b == t`.

**Independent Bell-diagonal resource.** Set `weights=w` in
`independent_split_bell(w)`. Every conditional preparation is the product
of Bell input `t` and the *same* mixture of Bell resource states with
probabilities `w[0:4]`. For a Bell component `s`, both local Bell
measurements read the commuting ZZ and XX parities of that party's input
and resource. Multiplying the two parties' signs gives the product of the
input and resource signs, so `a XOR b = t XOR s`. Alice's local pair is
maximally mixed, making her four outcomes equiprobable even at fixed `t,s`.
Including the prior, each leaf has mass

    P(t,a,b) = w[t XOR a XOR b] / 16.       Score = w[0].

A pure Φ⁺ resource has 16 winning leaves of mass 1/16 and 48 impossible
ones. Its Z-dephased version, the equal mixture of |00⟩ and |11⟩, has
weights (1/2, 1/2, 0, 0) and scores 1/2 with those *same* measurements.
For the independent resource I/4, Bell readout instead scores 1/4.

**Phase-linked separable resource.** Set `epsilon=e` in
`phase_linked_split_bell(e)`, for exact rational 0 ≤ e ≤ 1 within the exact-scalar budget. With probability
e the verifier supplies a fair Z bit r to one party and r XOR z to the other
as computational-basis qubits. Otherwise it supplies two independent fair
bits. At fixed label the input is still the actual Bell state; its auxiliary
pair is now the diagonal density

    σ_z = [I + (−1)^z e (Z ⊗ Z)] / 4.

Each party measures Z separately on its two qubits and returns its input bit
first and resource bit second. The two input bits always have parity x. The
resource bits have parity z with probability (1+e)/2. For each triple
`(t,a,b)`, the mass including the prior is:

| Input bits' parity | Resource bits' parity | Mass |
| --- | --- | ---: |
| not x | either | 0 |
| x | z | (1+e)/32 |
| x | not z | (1−e)/32 |

The score is (1+e)/2. In fact, **at every e**, the whole table equals the
independent-resource Bell-readout table with weights ((1+e)/2, (1−e)/2, 0, 0).
This equality compares *different* preparations and local measurements. The
fixed-readout comparisons in the code isolate a preparation change instead.

## What the preparation check adds

For each label and each e the phase-linked resource has local marginals I/2;
even the **two qubits received by either party together** are I/4. The
label-averaged **joint auxiliary pair** is also I/4. None of these checks
distinguishes e>0 from e=0. But the joint resource's ZZ expectation conditional
on the phase is +e or −e. For e>0 there is no common auxiliary state.

`common_split_bell_resource(protocol)` tests the **supplied** case matrices
in this four-label layout. It traces the input out of the first case to get
the only possible common auxiliary state σ, then checks every complete case
matrix against Bell[t] ⊗ σ in delivered wire order, including complex
coherences. It returns that density on a match and `None` on a mismatch.
This check does not inspect the strategy or classical messages; the examples
fix their visibility explicitly. A matching transcript does not certify
source independence, entanglement of the auxiliary pair, or which measurements
an experiment used. The separable control still uses *entangled verifier
input questions*. The replay itself only scores the supplied strategy.

## Why independence matters for the 1/2 ceiling

There is a short *analytic* bound for this particular uniform trusted Bell
ensemble. Assume the auxiliary state is both independent of the input and
separable across the parties, with no other shared entanglement or communication.
Conditioning on a product term of the separable auxiliary turns the fixed
local readouts into local POVMs on the input qubits. Summing their product effects
over answers with `a XOR b = t` and mixing the terms gives a separable
effective POVM {M_t} on the input pair. Its effects sum to I₄ by local
POVM completeness.

For its Bell projector P_t and **any normalized product ket**, the squared
overlap with that Bell state is at most 1/2 by Cauchy–Schwarz (the two Schmidt
coefficients are 1/√2). Each M_t is a nonnegative sum of such product
projectors, so tr(P_t M_t) ≤ tr(M_t)/2. Uniform success is therefore at most
(1/8) Σ_t tr(M_t) = tr(I₄)/8 = **1/2**. The unlinked local-Z example attains
it. This bound uses independence to obtain *one* effective POVM for all four
inputs; the phase-linked control does not meet that premise for e>0. If the
verifier explicitly delivers the same classical hint to both parties, the
[common-hint controls](split-bell-hints.md) give the tight posterior bound.

Run the leaf, marginal, and product-preparation checks with:

```sh
python -m pytest -q tests/protocols/interactive/test_split_bell_preparations.py
```
