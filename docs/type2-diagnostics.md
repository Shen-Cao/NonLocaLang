# Can a trusted readout see the Type 2 projection?

The [hypercube replay](hypercube-replay.md) cannot distinguish its ideal input
from a completely dephased input using the canonical answers alone. Here the
measurement, not the game's score, changes. The preparation is the two-bit,
fixed-role slice of [Eq. (4.2) of Hsieh et al.](https://arxiv.org/html/2606.16425v1#S4.SS1);
the extra readouts are **not** rounds of that protocol.

```python
from fractions import Fraction as F
from nonlocalgames.protocols.interactive.type2_diagnostics import diagnose_type2, type2_preparation

state = type2_preparation(1, 0)   # s=01, verifier-private t=0
r = diagnose_type2(state, mask=1, parity=0)
assert r.hadamard_xor == (F(1, 2), F(1, 2), 0, 0)
assert r.fidelity_interval == (1, 1)
wrong = diagnose_type2(type2_preparation(2, 0), mask=1, parity=0)
assert wrong.hadamard_xor == (F(1, 2), 0, F(1, 2), 0)
```

Each prover receives a register of dimension four. In the exact density matrix,
the joint index is `4*b+a` (Bob then Alice); in a reported probability table,
the first index is Alice's answer and the second is Bob's. The Z readout reports
00, 01, 10, 11 as integers 0, 1, 2, 3. H means applying a Hadamard on **both**
bits before reading them in Z. The four tables `r.readouts.zz`, `.hh`, `.zh`,
`.hz` are conditional on their respective local settings, not scaled by a prior.
Both calibrated instruments are trusted. The same normalized state is used in
each setting. Bob's label does not depend on Alice's answer.

## The XOR histogram, not just equality

Let D be the bitwise XOR of the H readouts. For target s=01, t=0, exact
probabilities in order D=00,01,10,11 are:

| Supplied state | D histogram | Computational pass p | Hadamard pass q |
| --- | --- | ---: | ---: |
| Projected on s, t | (1/2, 1/2, 0, 0) | 1 | 1 |
| Same state, dephased (`coherence=0`) | (1/4, 1/4, 1/4, 1/4) | 1 | 1/2 |
| Same state, `coherence=F(3,5)` | (2/5, 2/5, 1/10, 1/10) | 1 | 4/5 |
| No projection (`type2_preparation()`) | (1, 0, 0, 0) | 1/2 | 1 |
| Projected on 10 instead | (1/2, 0, 1/2, 0) | 1/2 | 1/2 |
| Correct mask, opposite parity | (1/2, 1/2, 0, 0) | 0 | 1 |

Merely counting D=0 does not distinguish the right mask from a wrong one.
Nor does the H table distinguish opposite outcomes of the same mask. The
verifier uses its retained t to define p: the two Z words must agree **and**
have parity t under s. The H pass q requires D in {0,s}. Neither player
receives t as classical data.

For any supplied density, these two tests bound the target overlap F by
`max(0,p+q-1) <= F <= min(p,q)`. Indeed let h be the nonzero displacement
between the two words in the target parity sector. The H-pass projector is
(I + X(h) ⊗ X(h))/2, where X(h) flips the bits indicated by h. The
simultaneous shift preserves the two-dimensional Z-pass subspace spanned by
the matching word pairs. Thus the projectors commute and their product is
the rank-one projector on the equal, plus-phase superposition of those two
pairs. Here F is the expectation of that projector, not its square root.

The replay accepts arbitrary exact rational-complex 16-by-16 densities, under
normal replay checks and limits. This is an exact point calculation, not a
statistical estimate, device-independent test, circuit-depth bound, or
implementation of the full paper. To run the regression checks:

```sh
python -m pytest -q tests/protocols/interactive/test_type2_diagnostics.py
```
