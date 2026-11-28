# What the verifier can see beyond the two answers

Alice and Bob each measure X on one qubit and report a bit (0 for +1, 1 for
−1). Their four answer pairs are equally likely in each of the preparations
below. The verifier keeps a third qubit. By measuring it and comparing its
sign with the product of the reported signs, it can distinguish preparations
that the two answers alone cannot.

| Trusted preparation | Read (3X + 4Y)/5 | Read X | Read Y |
| --- | ---: | ---: | ---: |
| `matched`: phase (3 + 4i)/5 | 1 | 4/5 | 9/10 |
| `conjugate`: phase (3 − 4i)/5 | 9/25 | 4/5 | 1/10 |
| `dephased`: Z-dephase the verifier qubit | 1/2 | 1/2 | 1/2 |

Each cell is the exact acceptance probability for one fixed strategy.
Changing columns changes only the terminal verifier measurement. In
particular the X column cannot distinguish the conjugate phases; Y can.

```python
from fractions import Fraction as F
from nonlocalgames.protocols.interactive import TwoProverProgram, replay_two_prover
from nonlocalgames.protocols.interactive.retained_phase import retained_verifier_phase

for source, score in [("matched", 1), ("conjugate", F(9, 25)), ("dephased", F(1, 2))]:
    p, s = retained_verifier_phase(source)
    # One private case; Bob gets the same label 0 for either answer from Alice.
    program = TwoProverProgram.from_tables(p, s, bob_questions_by_case=(0,))
    report = replay_two_prover(program)
    assert report == replay_two_prover(p, s)
    assert report.acceptance_probability == score
    assert len(report.transcripts) == 4
    assert all(t.probability == F(1, 4) and t.accepted_mass == F(1, 4)*score
               for t in report.transcripts)
```

## Where the phase goes

In register order **R_keep ⊗ Q_B ⊗ Q_A**, the coherent state is
(|000⟩ + λ|111⟩)/√2 with the indicated unit phase λ. The dephased control
is the equal mixture of |000⟩ and |111⟩. Tracing out R_keep gives the same
two-qubit mixture in every row. Neither prover receives the other's answer
or any parity label: both classical questions are always zero.

For answers a, b let s = (−1)^(a+b). Project the last two qubits of the
coherent ket onto their X eigenstates. The unnormalized retained ket is
(|0⟩ + sλ|1⟩)/(2√2), so this pair has probability 1/4. For the dephased
control the same pair leaves R_keep in I/2 after normalization. The verifier
tests the effect **(I + s O)/2** on R_keep after both replies. If O = uX + vY,
with Y|0⟩ = i|1⟩, its conditional pass probability is
(1 + u Re(λ) + v Im(λ))/2 on the coherent input, or 1/2 after dephasing.
Each accepted transcript mass is one quarter of that conditional probability;
no branch is discarded.

This is [bounded replay](two-prover-events.md) with specified states and
measurements. It gives neither a device-independent certificate nor a
circuit-depth bound or a statistical test on experimental data.
