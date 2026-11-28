"""A closed event language for the one-prover, two-round replay dialect.

Register names are local binders, not dispatch keys. Only a checked event order
and the existing declarative tables lower; there are no executable event hooks.
"""
from dataclasses import dataclass

from ._event_syntax import (
    ClassicalRegister, QuantumRegister, _check_bindings, _check_order, _check_tables, _deliveries,
    _reads, _table_dimension,
)
from .model import FinalMove, FirstMove, LocalStrategy, PrivateCase, TwoRoundProtocol


@dataclass(frozen=True, slots=True)
class Prepare:
    """Verifier privately draws a case and prepares reference ⊗ second ⊗ first."""
    private_case: ClassicalRegister
    question: ClassicalRegister
    reference: QuantumRegister
    second: QuantumRegister
    first: QuantumRegister
    cases: tuple[PrivateCase, ...]


@dataclass(frozen=True, slots=True)
class Deliver:
    """Verifier to prover: disclose a classical question or transfer a quantum wire."""
    register: ClassicalRegister | QuantumRegister


@dataclass(frozen=True, slots=True)
class Instrument:
    """Read the delivered question and consume Q1; bind a fresh answer and memory."""
    question: ClassicalRegister
    message: QuantumRegister
    answer: ClassicalRegister
    memory: QuantumRegister
    moves: tuple[FirstMove, ...]


@dataclass(frozen=True, slots=True)
class Reply:
    """Prover to verifier: disclose this round's classical answer, keeping a copy."""
    answer: ClassicalRegister


@dataclass(frozen=True, slots=True)
class ChooseContinuation:
    """Bind the question in cases[private_case].after_first[first_answer]."""
    private_case: ClassicalRegister
    first_answer: ClassicalRegister
    question: ClassicalRegister


@dataclass(frozen=True, slots=True)
class Measure:
    """Apply this history's POVM to the ordered local wires and bind the final answer."""
    history: tuple[ClassicalRegister, ClassicalRegister, ClassicalRegister]
    wires: tuple[QuantumRegister, QuantumRegister]
    answer: ClassicalRegister
    moves: tuple[FinalMove, ...]


@dataclass(frozen=True, slots=True)
class Score:
    """Select the terminal effect by the verifier's case and both received replies."""
    private_case: ClassicalRegister
    first_answer: ClassicalRegister
    final_answer: ClassicalRegister
    reference: QuantumRegister


Event = Prepare | Deliver | Instrument | Reply | ChooseContinuation | Measure | Score
_ORDER = (Prepare, Deliver, Deliver, Instrument, Reply, ChooseContinuation,
          Deliver, Deliver, Measure, Reply, Score)


@dataclass(frozen=True, slots=True)
class TwoRoundProgram:
    """A supplied verifier/strategy in event form. See docs/protocol-events.md."""
    events: tuple[Event, ...]

    @classmethod
    def from_tables(cls, protocol: TwoRoundProtocol, strategy: LocalStrategy) -> "TwoRoundProgram":
        """Spell out the standard schedule without traversing the supplied tables."""
        if not isinstance(protocol, TwoRoundProtocol) or not isinstance(strategy, LocalStrategy):
            raise TypeError("Expected TwoRoundProtocol and LocalStrategy")
        c, x, y, v, z = map(ClassicalRegister, ("case", "x", "y", "v", "z"))
        r = QuantumRegister("R_keep", _table_dimension(protocol.reference_dimension))
        q1 = QuantumRegister("Q1", _table_dimension(protocol.message_dimension))
        q2 = QuantumRegister("Q2", _table_dimension(protocol.second_message_dimension))
        m = QuantumRegister("M", q1.dimension)
        return cls((
            Prepare(c, x, r, q2, q1, protocol.cases),
            Deliver(x), Deliver(q1), Instrument(x, q1, y, m, strategy.first),
            Reply(y), ChooseContinuation(c, y, v), Deliver(v), Deliver(q2),
            Measure((x, y, v), (q2, m), z, strategy.final), Reply(z), Score(c, y, z, r),
        ))

    def lower(self) -> tuple[TwoRoundProtocol, LocalStrategy]:
        """Check bindings, transfers and local reads; erase them to the existing dialect.

        This is structural admission, *not* validation of the mathematical data.
        replay applies its normal table, exact-physics and resource checks.
        """
        _check_order(self.events, _ORDER, "two-round")
        p, d1, d2, ins, reply1, follow, d3, d4, measure, reply2, score = self.events

        _check_bindings((p.private_case, p.question, ins.answer, follow.question, measure.answer),
                        (p.reference, p.second, p.first, ins.memory))
        if ins.memory.dimension != p.first.dimension:
            raise ValueError("Instrument memory must have the first message dimension")

        _deliveries(d1, d2, p.question, p.first, "First")
        _reads((ins.question, ins.message), (p.question, p.first), "First local instrument")
        _reads((reply1.answer,), (ins.answer,), "First reply")
        _reads((follow.private_case, follow.first_answer), (p.private_case, ins.answer),
               "Verifier continuation")
        _deliveries(d3, d4, follow.question, p.second, "Second")
        _reads(measure.history, (p.question, ins.answer, follow.question), "Final local history")
        _reads(measure.wires, (p.second, ins.memory), "Final local POVM")
        _reads((reply2.answer,), (measure.answer,), "Final reply")
        _reads((score.private_case, score.first_answer, score.final_answer, score.reference),
               (p.private_case, ins.answer, measure.answer, p.reference), "Verifier score")

        _check_tables(p.cases, ins.moves, measure.moves)
        return (TwoRoundProtocol(p.reference.dimension, p.first.dimension, p.cases,
                                 second_message_dimension=p.second.dimension),
                LocalStrategy(ins.moves, measure.moves))
