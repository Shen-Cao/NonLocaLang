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
bits before reading them in Z. All tables, including `r.readouts.zz`, `.hh`, `.zh` and `.hz`,
are conditional on their respective local settings, not scaled by a prior.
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

## Why even the full two-basis data can be inconclusive

Write S for the two target parity words u,v. On the equal-word span, the
plus/minus modes are (|u,u⟩ ± |v,v⟩)/√2. There are two more such modes on the
opposite parity sector. Consider diagonal mixtures in that ordered four-mode
basis, with weights (7,2,1,0)/10 and (8,1,0,1)/10. Their overlaps with the
target (the first mode) are different. Nevertheless **all 64 probabilities**
in ZZ, HH, ZH and HZ agree, not merely p and q.

```python
from fractions import Fraction as F
from nonlocalgames.protocols.interactive.type2_diagnostics import diagnose_type2, type2_ambiguity_pair

lo, hi = (diagnose_type2(rho, mask=1, parity=0) for rho in type2_ambiguity_pair(1, 0))
assert all(getattr(lo.readouts, basis) == getattr(hi.readouts, basis)
           for basis in ("zz", "hh", "zh", "hz"))
assert lo.fidelity_interval == hi.fidelity_interval == (F(7, 10), F(4, 5))
assert (lo.trusted_fidelity, hi.trusted_fidelity) == lo.fidelity_interval
```

These states attain both ends of the interval for the *same* full two-basis
behavior. This example does not claim the p,q interval is sharp for every
possible full table.

## Calibrated overlap for an arbitrary supplied state

For a known nonzero mask s, locally relabel the two words in **each** parity
sector, in ascending word order, as free bit 0 and 1. This permutation makes
each four-level register a parity qubit followed by a free qubit. Read parity
in Z. On both free qubits use X, Y or Z. The first two settings return
`r.readouts.parity_x` and `.parity_y`, with local answer
2 × (parity bit) + (free sign bit), where plus is 0. For the third, simply
relabel the original Z words from `.zz`. No extra ZZ experiment is needed.
The trusted apparatus uses s; it is not the original game's Bob generator
table. The private parity t remains a *scoring condition*, not a readout
setting.

Let k be the probability that both measured parity bits equal t. For j=X,Y,Z
let Cⱼ be the probability of matching free signs on such passes **minus** the
probability of opposite free signs on passes; parity failures contribute zero.
On the selected parity sectors the target is a free Bell pair, whose projector
is (I + XX − YY + ZZ)/4. Therefore, for any normalized two-register state
under these calibrated measurements,

```text
trusted_fidelity = (k + C_X - C_Y + C_Z) / 4
```

The common pass rate is `r.parity_pass`; `r.free_correlators` is in X,Y,Z
order. For the two controls k=C_Z=9/10, but C_X=−C_Y is 1/2 or 7/10.
No quantity is divided by k: a state entirely in another parity sector
returns overlap zero, not an undefined conditional score.

The replay accepts arbitrary exact rational-complex 16-by-16 densities, under
normal replay checks and limits. Six setting pairs give 96 exact leaves,
including zero-probability outcomes. The experiment is intentionally fixed at
two bits (joint dimension 16, realified PSD size 32); it does not silently
raise the caller's limits or scale to larger m. This is an exact point
calculation, not a
statistical estimate, device-independent test, circuit-depth bound, or
implementation of the full paper. To run the regression checks:

```sh
python -m pytest -q tests/protocols/interactive/test_type2_diagnostics.py
```
