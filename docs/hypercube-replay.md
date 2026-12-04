# Two-bit hypercube verifier: three tests, one Bob table

What changes if the verifier checks the wrong private parity bit, or rotates
Bob's question but forgets to rotate his quantum input? This finite example
implements all three acceptance rules in
[Hsieh et al., §4.1, Definition 4.1 and Eqs. (4.1–4.5)](https://arxiv.org/html/2606.16425v1#S4.SS1).
It fixes two bits and fixes Alice as the constraint prover. It uses the
[two-prover replay API](two-prover-replay.md), not a one-round game score.

```python
from fractions import Fraction
from nonlocalgames.protocols.interactive import replay_two_prover
from nonlocalgames.protocols.interactive.hypercube import hypercube_slice

def score_by_type(report):
    # Case blocks have masses 1/3 each. Returned leaves include their priors.
    return tuple(3 * sum(t.accepted_mass for t in report.transcripts
                         if start <= t.private_case < stop)
                 for start, stop in ((0, 4), (4, 16), (16, 40)))

honest = replay_two_prover(*hypercube_slice())
assert len(honest.transcripts) == 232 and honest.acceptance_probability == 1
assert score_by_type(honest) == (1, 1, 1)
flipped = replay_two_prover(*hypercube_slice(flip_private_parity=True))
assert score_by_type(flipped) == (1, 0, 1)
stale = replay_two_prover(*hypercube_slice(type3_frame="stale_state"))
assert score_by_type(stale) == (1, 1, Fraction(17, 24))
```

## What the verifier sends and checks

Each prover receives a four-dimensional register. Label the computational basis
00, 01, 10, 11 by 0, 1, 2, 3. The binary observable for generator j is
zⱼ = I − 2|j⟩⟨j|: a minus sign is bit 1, a plus sign bit 0. Every Bob
question, in every family, selects one of the **same four** binary POVMs.
The verifier never adds Alice's answer, a family tag, the parity outcome, or a
frame name to that question. This is a dispatch restriction: a received j
can itself rule out some cases (Type 2 never sends j=0), and a quantum
register can carry information about the preparation.

* **Type 1, cases 0–3.** Prepare two Bell pairs, written
  ½ Σₓ |x⟩A|x⟩B. Ask Alice the global constraint (question 4) and Bob a
  uniform j. Accept if Alice's assignment has odd minus-sign parity **and**
  her sign at j agrees with Bob's. This slice's global answer alphabet
  contains all plus (answer 0) or one minus at x (answer 1+x). It omits
  other assignments, including three-minus assignments; the canonical
  projectors never produce them.
* **Type 2, cases 4–15.** Draw s uniformly from 01, 10, 11; choose j
  uniformly from the two generators in Jₛ = {i : s·i = 1 mod 2}.
  Measure Z(s) on Alice's half of the Bell pairs, retaining the parity bit
  t privately. Its two outcomes are equiprobable. Instead of introducing
  an intermediate gate into replay, the verifier declares the corresponding
  **normalized** state $\frac{1}{\sqrt{2}}\sum_{x:\,s\cdot x=t}|x\rangle_A|x\rangle_B$
  in each private case (dot product modulo 2).
  Alice receives question 4+s, not t; Bob receives j. Alice's two signs
  are encoded as an integer mask, bit 0 for the smaller member of Jₛ.
  Accept if their XOR equals t **and** the sign at j matches Bob's.
  Case order is (s, j, t), with the last coordinate varying fastest.
* **Type 3, cases 16–39.** Draw a frame g uniformly from I, SWAP, X₁,
  X₂, CNOT₁→₂, CNOT₂→₁ (qubit 1 is the high bit), then choose i uniformly.
  Prepare ½ Σₓ |x⟩A|g(x)⟩B. Alice gets generator i, Bob gets g(i); accept
  if their signs agree. Neither local table is keyed by g. The code stores
  these and all other states in the engine's **B ⊗ A** order, with a trivial
  retained reference.

The family priors are 1/3. Each individual case therefore has prior 1/12,
1/36 or 1/72 respectively. In particular, the two conditional states for
each Type-2 (s,j) do **not** each get the full mass of that question.

## Controls and what they distinguish

| Change to the supplied data | Type 1 | Type 2 | Type 3 | Overall |
| --- | ---: | ---: | ---: | ---: |
| Canonical projectors and matched verifier | 1 | 1 | 1 | 1 |
| `"all_plus"` replies from both provers | 0 | 1/2 | 1 | 1/2 |
| `flip_private_parity=True` (terminal score only) | 1 | 0 | 1 | 2/3 |
| `type3_frame="stale_state"` or `"stale_question"` | 1 | 1 | 17/24 | 65/72 |
| `dephase=True` (all prepared states diagonal) | 1 | 1 | 1 | 1 |

All-plus replies agree in every round. The first two constraints show why
agreement alone is insufficient. Flipping t **only in the acceptance test**
leaves even the case-resolved transcript probabilities unchanged.

In either stale-frame control, a moved index g(i) ≠ i couples the wrong
generator to the prepared state. Conditional on such a draw the (00,01,10,11)
answer probabilities are (1/2,1/4,1/4,0) instead of (3/4,0,0,1/4).
The six maps have 4, 2, 0, 0, 2, 2 fixed indices, respectively, explaining
the Type-3 mean (10 + 14/2)/24 = 17/24. Equal scores do not equate the
verifiers: on a moved index the first control delivers g(i), the second i.

Computational-basis dephasing preserves **all** the canonical answer laws:
this slice does not witness input coherence or entanglement. For a separate
experiment on the same two-bit Type 2 preparation, see the
[trusted Type 2 readouts](type2-diagnostics.md): Hadamard XOR statistics expose
changes in the preparation, and calibrated parity-preserving readouts recover
its target fidelity. These readouts do not enter the game score.

The sampled role, unrestricted answer sets, repetition and asymptotic regime
of the paper are not reproduced. There is no search over circuits, depth
bound, robustness result or soundness certificate. To rerun the full case/leaf
checks:

```sh
python -m pytest -q tests/protocols/interactive/test_hypercube.py
```
