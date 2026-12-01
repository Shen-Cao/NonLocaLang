# How much does a shared classical hint help distinguish a split Bell input?

Knowing the phase bit of a uniformly chosen Bell label lets two separated
provers identify the whole label in their answer XOR. Knowing the whole label
half the time and nothing otherwise does not: their best score is **3/4**.
Both hints carry one bit of mutual information. The difference is which Bell
labels must still be distinguished *after* the hint.

| Common hint for uniform label T | I(T;H), bits | Best hint-only guess | Best with split Bell input |
| --- | ---: | ---: | ---: |
| Phase bit, always | 1 | 1/2 | 1 |
| Full label with probability 1/2, else erasure | 1 | 5/8 | 3/4 |
| Full label with probability 1/3, else erasure | 2/3 | 1/2 | 2/3 |

The first and third rows instead match **classical guessing probability**,
yet again have different Bell-assisted scores. For reveal probability r the
coin is independent of T, and erasure is explicit. The remaining label
entropy is 0 on reveal and 2 bits on erasure, so I(T;H) = 2r. With just the
hint the score is r + (1−r)/4; with the qubits it is r + (1−r)/2.

## Run both readouts

```python
from fractions import Fraction as F
from nonlocalgames.protocols.interactive import replay_two_prover
from nonlocalgames.protocols.interactive.split_bell_hints import (
    common_hint_scores, phase_bit_hint, reveal_or_erase_hint, split_bell_hint_program,
)

for law, expected in ((phase_bit_hint(), (F(1, 2), 1)),
                      (reveal_or_erase_hint("1/2"), (F(5, 8), F(3, 4))),
                      (reveal_or_erase_hint("1/3"), (F(1, 2), F(2, 3)))):
    scores = common_hint_scores(law)
    assert (scores.hint_only, scores.with_bell_input) == expected
    for mode, score in zip(("hint_only", "local_pauli"), expected):
        report = replay_two_prover(split_bell_hint_program(law, readout=mode))
        assert report.acceptance_probability == score
        assert len(report.transcripts) == 16 * len(law)
```

A law is a tuple of **(Bell label t, common hint h, joint probability)**
triples. There is one private case per triple in the supplied order. Omitted
pairs have mass zero; explicitly listed zero-mass pairs keep their cases.
Pairs must be distinct, h is a nonnegative 31-bit integer, and probabilities
are exact nonnegative rationals summing to one over the whole table. For
reveal-or-erase, hints 0–3 reveal the label; 4 means erasure. Even reveal
probabilities 0 and 1 keep all eight draws. For example, an arbitrary
(nonuniform) law using hint IDs 8 and 19 is:

```python
law = ((3, 8, "1/3"), (2, 8, "1/4"), (1, 8, "1/12"),
       (2, 19, "1/6"), (0, 19, "1/6"))
assert common_hint_scores(law).with_bell_input == F(11, 12)
assert replay_two_prover(split_bell_hint_program(law)).acceptance_probability == F(11, 12)
```

Each party receives h and one qubit of the trusted state P_t. Nothing is
forwarded from Alice to Bob: a typed [case-only question](two-prover-events.md)
delivers h for *every* Alice outcome. Each prover reports a two-bit integer
a or b; the verifier uses the same `a XOR b == t` test as the
[split-Bell preparation controls](split-bell-preparations.md). Inspecting the
16 (a,b) leaves per case shows **unconditional** masses including the prior,
also for impossible outcomes. Replay checks one supplied strategy; it does
not optimize over measurements.

## The exact bound and a local strategy attaining it

For each hint h of positive probability, let q_t = P(T=t | H=h). The tight
success probability at h is the **sum of the two largest q_t**. With no
qubit readout it is the largest q_t. Weight by P(H=h) and sum; equivalently
sum the top two (or top one) *joint masses* per h, as `common_hint_scores`
does. No posterior is assigned to a zero-probability hint.

**Assumptions.** Each private preparation is P_t ⊗ σ_h, where P_t is the
specified pure two-qubit Bell projector with one qubit delivered to each
prover. Any extra resources, including shared randomness, are separable
across the provers and their joint state σ_h is independent of t given h.
There is no inter-prover communication and both classical questions disclose
exactly the same h. The implemented witness needs no auxiliary system.

**Upper bound.** Fix h. For each product component of σ_h the parties'
operations induce local POVMs on the two input qubits. Group their product
effects by the guessed XOR label and mix over components: this gives four
separable positive effects E_t with Σ E_t = I₄, the *same measurement* for
every possible true label at this hint. Set d_t = tr(P_t E_t). Then
0 ≤ d_t ≤ 1. The squared overlap of a normalized product ket with a Bell
ket is at most 1/2 by its two equal Schmidt coefficients. Decomposing the
separable E_t into weighted product projectors gives d_t ≤ tr(E_t)/2;
hence Σ d_t ≤ 2. If q₀ ≥ q₁ ≥ q₂ ≥ q₃ after sorting, the score is at most
(q₀−q₁)d₀ + q₁ Σ d_t ≤ q₀+q₁. Without the qubits the answers can only
randomize a guess conditional on h; guessing a most likely label is optimal.

**Attainment without communication.** Write t = 2x+z: x is the ZZ parity
bit and z the XX parity bit (0 denotes eigenvalue +1). Let g₀,g₁ be the two
most likely distinct labels, ties broken by smaller label. If their shift
bits differ, both provers measure Z; otherwise their phase bits differ and
both measure X. Let k be the distinguishing bit of g₀, Δ = g₀ XOR g₁, and
i,j the two local measurement bits. Alice reports
`g₀ XOR (Δ * (i XOR k))`; Bob reports `Δ * j`. Their XOR is g₀ on parity k
and g₁ on the opposite parity. It is correct on both selected labels and
can never name either other label. A one-label branch just outputs a
constant guess. For the phase-bit channel, for instance, each party reads
Z, their parity supplies x, and the delivered phase z supplies the other bit.

This ceiling is not a bound on **split hints** (possibly correlated signals
different at the two provers), **quantum leakage**, or an independent extra
entangled pair. Equal one-party marginals do not establish the required
conditional independence: the [phase-linked resource](split-bell-preparations.md)
is a counterexample. Nor does a score certify how its preparation was made.

```sh
python -m pytest -q tests/protocols/interactive/test_split_bell_hints.py
```
