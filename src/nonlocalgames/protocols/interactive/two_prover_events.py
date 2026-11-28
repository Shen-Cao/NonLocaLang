"""A fixed, role-checked event language for Alice-then-Bob replay.

The verifier may select Bob's delivered label from a continuation, or commit
to one label per private case. Bob never dispatches on the verifier's view.
"""
from dataclasses import dataclass

from ._event_syntax import (
    ClassicalRegister, QuantumRegister, _check_bindings, _check_order, _check_tables, _deliveries,
    _reads, _table_dimension,
)
from ._plan import _bounded, _label, _table
from .events import ChooseContinuation, Score
from .model import (
    BobMove, Continuation, FirstMove, PrivateCase, ReplayLimits, TwoProverProtocol,
    TwoProverStrategy,
)


@dataclass(frozen=True, slots=True)
class PreparePair:
    """Verifier binds its draw, Alice's question, and R_keep ⊗ Q_B ⊗ Q_A."""
    private_case: ClassicalRegister
    alice_question: ClassicalRegister
    reference: QuantumRegister
    bob_wire: QuantumRegister
    alice_wire: QuantumRegister
    cases: tuple[PrivateCase, ...]


@dataclass(frozen=True, slots=True)
class DeliverToAlice:
    register: ClassicalRegister | QuantumRegister


@dataclass(frozen=True, slots=True)
class AliceInstrument:
    """Read x and act on Q_A; no residual quantum output is used in this dialect."""
    question: ClassicalRegister
    wire: QuantumRegister
    answer: ClassicalRegister
    moves: tuple[FirstMove, ...]


@dataclass(frozen=True, slots=True)
class AliceReply:
    answer: ClassicalRegister


@dataclass(frozen=True, slots=True)
class CaseQuestion:
    """Verifier uses v = by_case[private_case], with no input from Alice's reply.

    All declared continuation labels must agree, without constraining their
    terminal effects. The private case itself need not be independent of x or ρ.
    """
    private_case: ClassicalRegister
    question: ClassicalRegister
    by_case: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DeliverToBob:
    register: ClassicalRegister | QuantumRegister


@dataclass(frozen=True, slots=True)
class BobMeasure:
    """One POVM on Q_B per delivered v, even across distinct Alice transcripts."""
    question: ClassicalRegister
    wire: QuantumRegister
    answer: ClassicalRegister
    moves: tuple[BobMove, ...]


@dataclass(frozen=True, slots=True)
class BobReply:
    answer: ClassicalRegister


Event = (PreparePair | DeliverToAlice | AliceInstrument | AliceReply | ChooseContinuation
         | CaseQuestion | DeliverToBob | BobMeasure | BobReply | Score)
_ORDER = (PreparePair, DeliverToAlice, DeliverToAlice, AliceInstrument, AliceReply,
          (ChooseContinuation, CaseQuestion), DeliverToBob, DeliverToBob, BobMeasure, BobReply,
          Score)


def _check_case_questions(cases, by_case, cap):
    # A valid backend table has >= 1 leaf per continuation. Bound this optional
    # projection check by the same caller-supplied cap before each traversal.
    _table(cases, cap, "private cases")
    _table(by_case, cap, "case-only Bob questions")
    if len(by_case) != len(cases):
        raise ValueError("CaseQuestion needs one Bob question per private case")
    total = 0
    for c, (case, v) in enumerate(zip(cases, by_case, strict=True)):
        if not isinstance(case, PrivateCase):
            raise TypeError("Expected PrivateCase")
        expected = _label(v)
        follow = _table(case.after_first, cap, "verifier continuations")
        total += len(follow)
        _bounded(total, cap, "verifier continuations")
        for y, cont in enumerate(follow):
            if not isinstance(cont, Continuation):
                raise TypeError("Expected Continuation")
            if _label(cont.question) != expected:
                raise ValueError(f"CaseQuestion disagrees with the continuation's Bob question "
                                 f"for private case {c}, Alice answer {y}")


@dataclass(frozen=True, slots=True)
class TwoProverProgram:
    """A supplied verifier and separated local strategies. See docs/two-prover-events.md."""
    events: tuple[Event, ...]

    @classmethod
    def from_tables(cls, protocol: TwoProverProtocol, strategy: TwoProverStrategy, *,
                    bob_questions_by_case: tuple[int, ...] | None = None) -> "TwoProverProgram":
        """Spell out the schedule; an optional per-case label table is checked on lowering."""
        if not isinstance(protocol, TwoProverProtocol) or not isinstance(strategy, TwoProverStrategy):
            raise TypeError("Expected TwoProverProtocol and TwoProverStrategy")
        c, x, y, v, z = map(ClassicalRegister, ("case", "x", "y", "v", "z"))
        r = QuantumRegister("R_keep", _table_dimension(protocol.reference_dimension))
        qb = QuantumRegister("Q_B", _table_dimension(protocol.bob_dimension))
        qa = QuantumRegister("Q_A", _table_dimension(protocol.alice_dimension))
        select = (ChooseContinuation(c, y, v) if bob_questions_by_case is None
                  else CaseQuestion(c, v, bob_questions_by_case))
        return cls((
            PreparePair(c, x, r, qb, qa, protocol.cases),
            DeliverToAlice(x), DeliverToAlice(qa), AliceInstrument(x, qa, y, strategy.alice),
            AliceReply(y), select, DeliverToBob(v), DeliverToBob(qb),
            BobMeasure(v, qb, z, strategy.bob), BobReply(z), Score(c, y, z, r),
        ))

    def lower(
        self, *, limits: ReplayLimits = ReplayLimits(),
    ) -> tuple[TwoProverProtocol, TwoProverStrategy]:
        """Check register access; erase events without copying their tables.

        CaseQuestion additionally checks all continuation labels using the event
        cap. Replay, not lowering, checks the full tables, budgets and physics.
        """
        if not isinstance(limits, ReplayLimits):
            raise TypeError("Expected ReplayLimits")
        _check_order(self.events, _ORDER, "two-prover")
        p, da1, da2, alice, ra, select, db1, db2, bob, rb, score = self.events
        _check_bindings((p.private_case, p.alice_question, alice.answer, select.question, bob.answer),
                        (p.reference, p.bob_wire, p.alice_wire))

        _deliveries(da1, da2, p.alice_question, p.alice_wire, "Alice")
        _reads((alice.question, alice.wire), (p.alice_question, p.alice_wire), "Alice instrument")
        _reads((ra.answer,), (alice.answer,), "Alice reply")
        if type(select) is CaseQuestion:
            _reads((select.private_case,), (p.private_case,), "Case-only Bob question")
        else:
            _reads((select.private_case, select.first_answer), (p.private_case, alice.answer),
                   "Verifier continuation")
        _deliveries(db1, db2, select.question, p.bob_wire, "Bob")
        _reads((bob.question, bob.wire), (select.question, p.bob_wire), "Bob POVM")
        _reads((rb.answer,), (bob.answer,), "Bob reply")
        _reads((score.private_case, score.first_answer, score.final_answer, score.reference),
               (p.private_case, alice.answer, bob.answer, p.reference), "Verifier score")

        _check_tables(p.cases, alice.moves, bob.moves)
        if type(select) is CaseQuestion:
            _check_case_questions(p.cases, select.by_case, limits.exact.max_events)
        return (TwoProverProtocol(reference_dimension=p.reference.dimension,
                                  alice_dimension=p.alice_wire.dimension,
                                  bob_dimension=p.bob_wire.dimension, cases=p.cases),
                TwoProverStrategy(alice.moves, bob.moves))
