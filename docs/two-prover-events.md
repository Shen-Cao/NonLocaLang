# Typed events for Alice-then-Bob replay

A `TwoProverProgram` spells out which registers Alice, Bob and the verifier can
read. It evaluates the same [exact point score](two-prover-replay.md) as the
table API, not an optimum. There are two ways to declare Bob's question: choose
it after receiving Alice's answer, or commit to one label per private case.

```python
from fractions import Fraction
from nonlocalgames.protocols.interactive import TwoProverProgram, replay_two_prover
from nonlocalgames.protocols.interactive.examples import two_prover_bit_relay

hidden, strategy = two_prover_bit_relay()
coin = TwoProverProgram.from_tables(hidden, strategy, bob_questions_by_case=(0, 1, 0, 1))
assert replay_two_prover(coin) == replay_two_prover(hidden, strategy)  # all 16 leaves
assert replay_two_prover(coin).acceptance_probability == Fraction(1, 2)

forwarded, same_strategy = two_prover_bit_relay(forward_answer=True)
assert same_strategy == strategy
relay = TwoProverProgram.from_tables(forwarded, same_strategy)
assert replay_two_prover(relay).acceptance_probability == 1
```

Here the verifier draws two fair bits: Alice's x and a coin. Alice answers y=x
and Bob returns the received label v. The hidden verifier sends the coin. The
forwarding verifier instead sends v=y. In both designs Bob's question is
marginally fair; that marginal alone does not identify the channel.

## Direct authorship

```python
from nonlocalgames.protocols.interactive.two_prover_events import (
    AliceInstrument, AliceReply, BobMeasure, BobReply, CaseQuestion, ClassicalRegister,
    DeliverToAlice, DeliverToBob, PreparePair, QuantumRegister, Score,
)

c, x, y, v, z = map(ClassicalRegister, ("case", "x", "y", "v", "z"))
r, qb, qa = (QuantumRegister("R_keep", 1), QuantumRegister("Q_B", 1), QuantumRegister("Q_A", 1))
program = TwoProverProgram((
    PreparePair(c, x, r, qb, qa, hidden.cases),     # trusted preparation: r ⊗ qb ⊗ qa
    DeliverToAlice(x), DeliverToAlice(qa),
    AliceInstrument(x, qa, y, strategy.alice), AliceReply(y),
    CaseQuestion(c, v, (0, 1, 0, 1)),               # no y operand
    DeliverToBob(v), DeliverToBob(qb),
    BobMeasure(v, qb, z, strategy.bob), BobReply(z),
    Score(c, y, z, r),                              # y *is* available here
))
assert program.lower() == (hidden, strategy)
assert replay_two_prover(program) == replay_two_prover(coin)
```

Those eleven events are the whole schedule. The two deliveries *to the same
recipient at the same turn* may commute; all other order and role constraints
are fixed. Giving a wire another wire's dimension (even 1) does not grant
access. Use eight distinct register names; the role comes from the binding,
not its spelling. Register syntax and dimension rules are [shared with the
one-prover dialect](protocol-events.md#writing-the-events-directly).

- The verifier keeps the private case c and reference r. It transfers qa
  exactly once to Alice and the already prepared qb exactly once to Bob. A
  classical delivery discloses a value, not a pointer into the verifier table.
- Alice's instrument operates on qa and dispatches only on x. The residual
  quantum output is never accessed again; it cannot be made a Bob input.
  Bob's POVM acts on qb and dispatches only on v, not on c, x, y or a
  whole transcript. Equal v means the same Bob move **on every branch**.
- The verifier still scores with the effect at `cases[c].after_first[y].accept[z]`
  on its retained r. Unlike a Bob row, this private effect may vary with c and
  y even when v does not. The result includes every leaf with both its
  unconditional probability and accepted mass. In the [retained-qubit phase
  example](retained-verifier-phase.md), the entire answer distribution stays
  fixed while the terminal verifier measurement distinguishes conjugate phases.

## What each question declaration means

`ChooseContinuation(c, y, v)` is the general form. The delivered label is
`cases[c].after_first[y].question`. Setting those entries to y is an explicit
forwarding channel through the verifier. A local strategy cannot add that
channel by binding y as a Bob input.

`CaseQuestion(c, v, by_case)` instead declares v = `by_case[c]`. To lower this
form to the same tables without silently changing the verifier, the checker
requires the stored question at **every** y of case c to equal this label.
That includes impossible y and zero-prior cases. A disagreement is an error,
not a request to overwrite the table. Only the question is constrained: the
acceptance effects may still depend on y. Supplying `bob_questions_by_case=`
to `from_tables` selects this form; omitting it selects `ChooseContinuation`.
Neither form infers causality from observed frequencies.

In particular, a case-only v can be preselected to equal x. With y=x this
gives the same *realized* labels and perfect score as forwarding y, although
the two continuations differ on counterfactual y. A case-only declaration
rules out reading y to choose v for fixed c. It does **not** make v statistically
independent of Alice or her input. The trusted state on r ⊗ qb ⊗ qa may itself
contain correlations; conditioning on y may steer Bob's system without any
classical forwarding. The checker does not verify how that state was prepared
or certify source independence, absence of environmental communication, a
resource separation, or a circuit-depth lower bound.

## Lowering and limits

`program.lower()` returns a `(TwoProverProtocol, TwoProverStrategy)` pair and
preserves the case, Alice and Bob table tuples by reference. General
continuation lowering checks only the fixed syntax and tuple containers. The
case-only form also reads the bounded labels: at most `limits.exact.max_events`
cases and that many total continuations, using constant auxiliary space.
Pass `lower(limits=...)` for a different cap. It does not examine matrices.
`replay_two_prover(program, limits=...)` passes the same caller limits to
lowering and the existing exact backend. The eleven syntax events do not
consume eleven transcript leaves. All the original input-shape, row-completeness,
physicality and size checks still apply, including the two-party limit.

There is no callback, arbitrary scheduling, file decoder or CLI here. The
checks constrain this trusted Python data model, not its construction code.
