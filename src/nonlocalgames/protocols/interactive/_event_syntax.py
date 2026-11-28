"""Register bindings and fixed-schedule checks shared by the event dialects."""
from dataclasses import dataclass
from numbers import Integral
from operator import index


def _check_name(name):
    if (type(name) is not str or not 1 <= len(name) <= 64
            or not name.isascii() or not name.isidentifier()):
        raise ValueError("Register names must be ASCII identifiers of at most 64 characters")


def _table_dimension(value) -> int:
    # Match bounded_dimension's type admission without imposing a replay limit here.
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("Matrix dimensions must be positive integers")
    return index(value)


@dataclass(frozen=True, slots=True)
class ClassicalRegister:
    """A symbolic slot for a classical label, not the value of that label."""
    name: str

    def __post_init__(self):
        _check_name(self.name)


@dataclass(frozen=True, slots=True)
class QuantumRegister:
    """A symbolic wire with a fixed positive Hilbert-space dimension."""
    name: str
    dimension: int

    def __post_init__(self):
        _check_name(self.name)
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("Quantum register dimension must be a positive integer")


def _matches(operands, expected):
    # Type first: equality of arbitrary Python objects is not register identity.
    return len(operands) == len(expected) and all(
        type(actual) is type(bound) and actual == bound for actual, bound in zip(operands, expected)
    )


def _deliveries(left, right, question, wire, stage):
    pair = (left.register, right.register)
    if not (_matches(pair, (question, wire)) or _matches(pair, (wire, question))):
        raise ValueError(f"{stage} deliveries must disclose {question.name} and transfer "
                         f"{wire.name}, each exactly once")


def _reads(actual, expected, stage):
    if type(actual) is not tuple:
        raise TypeError(f"{stage} register operands must be a tuple")
    if not _matches(actual, expected):
        raise ValueError(f"{stage} must read exactly {', '.join(r.name for r in expected)} in order")


def _check_order(events, order, dialect):
    if type(events) is not tuple:
        raise TypeError("Program events must be a tuple")
    if len(events) != len(order):
        raise ValueError(f"A {dialect} program requires exactly {len(order)} events")
    for i, (event, kinds) in enumerate(zip(events, order, strict=True), 1):
        allowed = kinds if type(kinds) is tuple else (kinds,)
        if all(type(event) is not k for k in allowed):
            names = " or ".join(k.__name__ for k in allowed)
            raise ValueError(f"Event {i} must be {names} in a {dialect} program")


def _check_bindings(classical, quantum):
    # Roles bind slots, not their spelling. Names must be fresh across both kinds.
    if (any(type(b) is not ClassicalRegister for b in classical)
            or any(type(b) is not QuantumRegister for b in quantum)):
        raise TypeError("Bindings require classical and quantum registers of the declared kind")
    names = [r.name for r in (*classical, *quantum)]
    if len(set(names)) != len(names):
        raise ValueError("Each bound register name must be fresh")


def _check_tables(*tables):
    if any(type(t) is not tuple for t in tables):
        raise TypeError("The case and move tables must be tuples")
