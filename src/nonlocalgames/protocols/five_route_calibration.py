"""Decide full-table compatibility with a shared sign calibration of a fixed strategy."""
from dataclasses import dataclass
from itertools import product

from .compatibility import WiringMarginalConflict, _marginal_conflict
from .fermion_reference import (
    REFERENCE_STATISTICS, ReadoutContext, balanced_strategy_target, reference_arena, reference_target,
)
from .quadratic import Quadratic, scalar_to_pair
from .quadratic_behavior import QuadraticWiringTarget
from .quadratic_wire import target_id


_Triple = tuple[int, int, int]
_CONTEXTS = tuple(ReadoutContext(receiver=i, incoming_sender=j, question=x)
                  for i, j, x in product(range(3), range(3), range(2)))
_BIT = {v: 1 << i for i, v in enumerate(_CONTEXTS)}


@dataclass(frozen=True, slots=True)
class UnmatchedRow:
    """No choice of the three local swaps reproduces this entire 64-entry row."""

    route: _Triple
    questions: _Triple


@dataclass(frozen=True, slots=True)
class SwapParity:
    """This exact row requires XOR of the listed context bits to equal parity."""

    route: _Triple
    questions: _Triple
    contexts: tuple[ReadoutContext, ...]
    parity: int


@dataclass(frozen=True, slots=True)
class ParityConflict:
    """XOR of these row implications is the contradiction 0 = 1."""

    equations: tuple[SwapParity, ...]


@dataclass(frozen=True, slots=True)
class RouteCalibration:
    """One witness for this route alone, or None when even this route has no fit."""

    route: _Triple
    swap_sign_labels: tuple[ReadoutContext, ...] | None


@dataclass(frozen=True, slots=True)
class FiveRouteCalibration:
    """A decision only for fixed balanced sources/projectors and deterministic local swaps."""

    target_id: str
    statistics: str
    swap_sign_labels: tuple[ReadoutContext, ...] | None
    conflict: UnmatchedRow | ParityConflict | None
    by_route: tuple[RouteCalibration, ...]
    equal_view_conflict: WiringMarginalConflict[Quadratic] | None

    @property
    def compatible(self):
        # An empty tuple is the identity calibration, not a missing witness.
        return self.swap_sign_labels is not None

    def to_dict(self):
        """Portable report; contexts can be passed back to ReadoutContext by keyword."""
        def views(keys):
            return None if keys is None else [
                {"receiver": v.receiver, "incoming_sender": v.incoming_sender, "question": v.question}
                for v in keys]

        conflict = None
        if isinstance(self.conflict, UnmatchedRow):
            conflict = {"kind": "unmatched_row", "route": list(self.conflict.route),
                        "questions": list(self.conflict.questions)}
        elif isinstance(self.conflict, ParityConflict):
            conflict = {"kind": "inconsistent_parities", "equations": [
                {"route": list(eq.route), "questions": list(eq.questions),
                 "contexts": views(eq.contexts), "parity": eq.parity}
                for eq in self.conflict.equations]}

        c = self.equal_view_conflict
        marginal = None if c is None else {
            "receiver": c.party, "incoming_sender": c.sender, "question": c.question,
            "output": c.output, "first_route": list(c.first_route), "second_route": list(c.second_route),
            "first_probability": scalar_to_pair(c.first_probability),
            "second_probability": scalar_to_pair(c.second_probability)}
        return {
            "schema": "nonlocalgames.five_route_calibration.v1",
            "target_id": self.target_id, "statistics": self.statistics,
            "family": "fixed_balanced_sources_and_reference_projectors_with_local_sign_swaps",
            "compatible": self.compatible, "swap_sign_labels": views(self.swap_sign_labels),
            "conflict": conflict,
            "by_route": [{"route": list(r.route), "swap_sign_labels": views(r.swap_sign_labels)}
                         for r in self.by_route],
            "equal_view_marginal_conflict": marginal,
        }


def _permutations(scenario):
    """Output indices under each assignment to the three receiver bits."""
    return tuple(tuple(scenario.output_index(tuple(
        3-a if a in (1, 2) and mask & (1 << i) else a for i, a in enumerate(answers)
    )) for answers in scenario.outputs) for mask in range(8))


def _constraints(route, actual, expected, permutations):
    equations = []
    for xi, questions in enumerate(actual.scenario.inputs):
        start = 64 * xi
        row = actual.probabilities[start:start + 64]
        base = expected.probabilities[start:start + 64]
        matches = [m for m, perm in enumerate(permutations)
                   if all(p == base[j] for p, j in zip(row, perm, strict=True))]
        if not matches:
            equations.append(UnmatchedRow(route, questions))
            continue

        # Relabelings compose by XOR. Thus matches = one match + stabilizer(base),
        # so its affine hull is exact. Test each of the seven nonzero local normals.
        views = tuple(ReadoutContext(receiver=i, incoming_sender=j, question=x)
                      for i, (j, x) in enumerate(zip(route, questions, strict=True)))
        for normal in range(1, 8):
            parities = {(normal & m).bit_count() % 2 for m in matches}
            if len(parities) == 1:
                contexts = tuple(v for i, v in enumerate(views) if normal & (1 << i))
                equations.append(SwapParity(route, questions, contexts, parities.pop()))
    return equations


def _solve(equations):
    # Each pivot's proof mask records which original equations were XORed.
    basis = {}
    for i, eq in enumerate(equations):
        if isinstance(eq, UnmatchedRow):
            return None, eq
        mask = sum(_BIT[v] for v in eq.contexts)
        rhs, proof = eq.parity, 1 << i
        while mask:
            pivot = mask.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = mask, rhs, proof
                break
            other, value, origin = basis[pivot]
            mask, rhs, proof = mask ^ other, rhs ^ value, proof ^ origin
        else:
            if rhs:
                return None, ParityConflict(tuple(row for j, row in enumerate(equations[:i + 1])
                                                  if proof & (1 << j)))

    # Highest bit is the pivot. Solve upward with every free variable zero.
    assignment = 0
    for pivot, (mask, rhs, _) in sorted(basis.items()):
        if (assignment & mask).bit_count() % 2 != rhs:
            assignment |= 1 << pivot
    return tuple(v for v in _CONTEXTS if assignment & _BIT[v]), None


def assess_five_route_calibration(target: QuadraticWiringTarget, *,
                                  statistics="fermionic") -> FiveRouteCalibration:
    """Find one shared calibration matching all 5 × 8 × 64 entries, or rule it out.

    The model is exactly balanced_strategy_target(statistics=..., swap_sign_labels=...).
    Each bit depends only on receiver, incoming sender and local question. This is a
    complete finite decision without a search cutoff, NOT an arbitrary fermionic,
    ordinary-tensor, or even-packet strategy test. Per-route witnesses are not joint
    witnesses. Separately, an unequal marginal for identical local views obstructs
    any protocol requiring identical local marginal laws on those views; absence of
    that obstruction is inconclusive. Input/marginal validation errors propagate.
    """
    if not isinstance(target, QuadraticWiringTarget):
        raise TypeError("Expected a quadratic wiring target")
    if target.arena != reference_arena():
        raise ValueError("Calibration requires the reference five routes and question/answer alphabets")
    if statistics not in REFERENCE_STATISTICS:
        raise ValueError(f"statistics must be one of {REFERENCE_STATISTICS}")

    expected = reference_target(statistics=statistics)
    permutations = _permutations(target.arena.scenario)
    all_equations, by_route = [], []
    for route, actual, base in zip(target.arena.routes, target.behaviors,
                                   expected.behaviors, strict=True):
        equations = _constraints(route, actual, base, permutations)
        local_swaps, _ = _solve(equations)
        by_route.append(RouteCalibration(route, local_swaps))
        all_equations.extend(equations)
    swaps, conflict = _solve(all_equations)
    if swaps is not None:
        # Re-evaluate the physical strategy, not merely the inferred equations.
        replay = balanced_strategy_target(statistics=statistics, swap_sign_labels=swaps)
        if any(a.probabilities != b.probabilities
               for a, b in zip(replay.behaviors, target.behaviors, strict=True)):
            raise RuntimeError("Shared calibration disagrees with full strategy replay")
    return FiveRouteCalibration(target_id(target), statistics, swaps, conflict,
                                tuple(by_route), _marginal_conflict(target))
