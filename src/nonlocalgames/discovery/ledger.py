"""Cross-run evidence for the strict finite-quantum advantage over the local value.

The weighted CHSH manifests fix the two unrestricted resource contracts and a
zero gap threshold. A claim ID binds that query to the exact game verifier.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
import json
from math import isfinite
from operator import attrgetter
import os
from os import PathLike
from pathlib import Path

from ..claims import evidence_from_dict
from ..claims.types import ClaimIssue, EvidenceError, ExecutionStatus, TruthStatus, VerificationBudget
from ..core.scalar_wire import parse_rational, scalar_string
from . import _weighted_record
from ._checkpoint import MANIFEST_BYTES, MEMBER_BYTES, load_checkpoint
from .run_manifest import replay_budget, validate_manifest

__all__ = [
    'Ledger', 'Occurrence', 'QuestionRecord', 'QuestionStatus', 'RunArchive', 'VerifiedFact',
    'join_occurrences', 'ledger_to_dict', 'ledger_to_json', 'load_ledger', 'question_to_dict',
    'run_to_dict',
]


class QuestionStatus(StrEnum):
    """A resolution from completed replays, including disagreement and absent evidence."""

    PROVED = 'proved'
    DISPROVED = 'disproved'
    UNKNOWN = 'unknown'
    CONFLICT = 'conflict'
    UNVERIFIED = 'unverified'


@dataclass(frozen=True)
class RunArchive:
    """Identity and prefix coverage of one validated weighted CHSH manifest."""

    run_id: str
    family: str
    schema: str
    steps: int
    member_count: int

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError('A run must have a positive integer step count')
        if type(self.member_count) is not int or not 0 <= self.member_count <= self.steps + 1:
            raise ValueError('Member count must describe a prefix of the declared grid')

    @property
    def complete(self) -> bool:
        """Whether all scheduled members, including both endpoints, are present."""
        return self.member_count == self.steps + 1

    @property
    def missing_member_indices(self) -> tuple[int, ...]:
        """The unrecorded suffix after the contiguous prefix."""
        return tuple(range(self.member_count, self.steps + 1))


@dataclass(frozen=True)
class _MemberClaim:
    run_id: str
    member_id: str
    claim_id: str
    verifier_id: str

    @property
    def origin(self) -> tuple[str, str]:
        """Content-bound run and member identities, independent of filesystem location."""
        return self.run_id, self.member_id


@dataclass(frozen=True)
class Occurrence(_MemberClaim):
    """One archived observation. A numerical candidate and a receipt carry no proof.

    replay_execution is None when replay was skipped. A saved generation failure
    retains its execution status when reviewed and cannot produce a verified fact.
    replay_issues preserves the verifier's returned diagnostics in their original order.
    """

    k: int
    p: Fraction
    archived_truth: TruthStatus
    archived_execution: ExecutionStatus
    screen_status: str
    candidate_gap: float | None
    replay_execution: ExecutionStatus | None = None
    replay_issues: tuple[ClaimIssue, ...] = ()

    def __post_init__(self):
        if not isinstance(self.p, Fraction):
            raise TypeError('A grid parameter must be an exact Fraction')
        if self.candidate_gap is not None and (
            type(self.candidate_gap) is not float or not isfinite(self.candidate_gap)
        ):
            raise ValueError('A numerical candidate gap must be a finite float')
        object.__setattr__(self, 'archived_truth', TruthStatus(self.archived_truth))
        object.__setattr__(self, 'archived_execution', ExecutionStatus(self.archived_execution))
        if self.replay_execution is not None:
            object.__setattr__(self, 'replay_execution', ExecutionStatus(self.replay_execution))
        issues = tuple(self.replay_issues)
        if any(not isinstance(issue, ClaimIssue) for issue in issues):
            raise TypeError('Replay issues must be ClaimIssue records')
        object.__setattr__(self, 'replay_issues', issues)


@dataclass(frozen=True)
class VerifiedFact(_MemberClaim):
    """The exact bounds, outcome and evidence references from one completed replay."""

    truth: TruthStatus
    execution: ExecutionStatus
    local_value: Fraction | None
    quantum_lower: Fraction | None
    quantum_upper: Fraction | None
    certified_gap_lower: Fraction | None
    verified_evidence: tuple[str, ...]
    numerical_hints: tuple[str, ...]
    derivation: tuple[str, ...]

    def __post_init__(self):
        if self.execution != ExecutionStatus.COMPLETED:
            raise ValueError('A verified fact requires a completed replay')
        object.__setattr__(self, 'truth', TruthStatus(self.truth))
        object.__setattr__(self, 'execution', ExecutionStatus(self.execution))
        for value in (self.local_value, self.quantum_lower, self.quantum_upper, self.certified_gap_lower):
            if value is not None and not isinstance(value, Fraction):
                raise TypeError('Verified bounds must be exact Fractions')
        for name in ('verified_evidence', 'numerical_hints', 'derivation'):
            ids = getattr(self, name)
            if not isinstance(ids, tuple) or any(not isinstance(i, str) for i in ids):
                raise TypeError(f'{name} must be a tuple of identifiers')
        object.__setattr__(self, 'verified_evidence', tuple(sorted(self.verified_evidence)))
        object.__setattr__(self, 'numerical_hints', tuple(sorted(self.numerical_hints)))


@dataclass(frozen=True)
class QuestionRecord:
    """One exact claim and its resolution across the supplied archives.

    Opposing decisive facts produce CONFLICT and both sides retain their origins.
    Incompatible verifier IDs also produce CONFLICT, with verifier_id set to None.
    verified_evidence cites only supporting facts. numerical_hints spans all facts.
    Construction freezes sequences in canonical order. Direct callers must supply
    the consistent status, support, conflict and coverage computed by the join.
    """

    claim_id: str
    verifier_id: str | None
    status: QuestionStatus
    reason: str
    occurrences: tuple[Occurrence, ...]
    facts: tuple[VerifiedFact, ...]
    supporting_facts: tuple[VerifiedFact, ...]
    conflicting_facts: tuple[VerifiedFact, ...]
    verified_evidence: tuple[str, ...]
    numerical_hints: tuple[str, ...]
    coverage_runs: tuple[str, ...]
    missing_runs: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'status', QuestionStatus(self.status))
        for field in ('occurrences', 'facts', 'supporting_facts', 'conflicting_facts'):
            object.__setattr__(self, field, tuple(sorted(getattr(self, field), key=attrgetter('origin'))))
        for field in ('verified_evidence', 'numerical_hints', 'coverage_runs', 'missing_runs'):
            object.__setattr__(self, field, tuple(sorted(getattr(self, field))))


def _runs_by_id(runs):
    run_map = {}
    for run in runs:
        if run.run_id in run_map:
            raise ValueError(f'Duplicate run_id {run.run_id}')
        run_map[run.run_id] = run
    return run_map


def _check_grid_location(occurrence, runs):
    run = runs.get(occurrence.run_id)
    if run is None:
        raise ValueError(f'Unknown occurrence run_id {occurrence.run_id}')
    if (type(occurrence.k) is not int or not 0 <= occurrence.k < run.member_count
            or occurrence.p * run.steps != occurrence.k):
        raise ValueError(f'Occurrence outside recorded grid prefix at {occurrence.origin}, k={occurrence.k}')


def _missing_runs(occurrences, covered, runs):
    # Validated manifests in this family bind the same grid convention and query.
    points = defaultdict(set)
    for occurrence in occurrences:
        points[runs[occurrence.run_id].family].add(occurrence.p)

    missing = []
    for run in runs.values():
        if run.complete or run.run_id in covered:
            continue
        for p in points[run.family]:
            k = p * run.steps
            if k.denominator == 1 and run.member_count <= k <= run.steps:
                missing.append(run.run_id)
                break
    return tuple(sorted(missing))


def _resolution(verifier_ids, facts):
    if len(verifier_ids) != 1:
        return QuestionStatus.CONFLICT, 'verifier_id_mismatch', (), facts
    proved = tuple(f for f in facts if f.truth == TruthStatus.PROVED)
    disproved = tuple(f for f in facts if f.truth == TruthStatus.DISPROVED)
    if proved and disproved:
        opposing = tuple(f for f in facts if f.truth != TruthStatus.UNKNOWN)
        return QuestionStatus.CONFLICT, 'opposing_verified_verdicts', (), opposing
    if proved:
        return QuestionStatus.PROVED, 'verified_proof', proved, ()
    if disproved:
        return QuestionStatus.DISPROVED, 'verified_disproof', disproved, ()
    if facts:
        return QuestionStatus.UNKNOWN, 'only_unknown_facts', (), ()
    return QuestionStatus.UNVERIFIED, 'no_verified_facts', (), ()


def join_occurrences(
    occurrences: Iterable[Occurrence], facts: Iterable[VerifiedFact], runs: Iterable[RunArchive] = (),
) -> tuple[QuestionRecord, ...]:
    """Join by claim_id. This pure operation trusts callers to supply genuinely
    replayed facts. Use load_ledger to verify an archive's raw evidence.

    coverage_runs lists every observing run. missing_runs counts only supplied
    runs of the same weighted family whose grid schedules an observed parameter
    in their missing suffix. Empty prefixes count, off-grid parameters do not.
    Without run descriptors the join makes no missing-coverage inference.
    """
    run_map = _runs_by_id(runs)

    by_claim = defaultdict(dict)
    for occurrence in occurrences:
        observed = by_claim[occurrence.claim_id]
        if occurrence.origin in observed:
            raise ValueError(f'Duplicate occurrence at {occurrence.origin}')
        if run_map:
            _check_grid_location(occurrence, run_map)
        observed[occurrence.origin] = occurrence

    claim_facts = defaultdict(dict)
    for fact in facts:
        occurrence = by_claim.get(fact.claim_id, {}).get(fact.origin)
        if occurrence is None or occurrence.replay_execution != ExecutionStatus.COMPLETED:
            raise ValueError(f'Fact lacks a matching replayed occurrence at {fact.origin}')
        verified = claim_facts[fact.claim_id]
        if fact.origin in verified:
            raise ValueError(f'Duplicate fact at {fact.origin}')
        verified[fact.origin] = fact

    questions = []
    for claim_id in sorted(by_claim):
        observed = tuple(by_claim[claim_id].values())
        verified = tuple(claim_facts[claim_id].values())
        verifier_ids = {o.verifier_id for o in observed} | {f.verifier_id for f in verified}
        status, reason, support, conflicts = _resolution(verifier_ids, verified)
        covered = {o.run_id for o in observed}
        questions.append(QuestionRecord(
            claim_id=claim_id, verifier_id=next(iter(verifier_ids)) if len(verifier_ids) == 1 else None,
            status=status, reason=reason, occurrences=observed, facts=verified,
            supporting_facts=support, conflicting_facts=conflicts,
            verified_evidence=tuple(sorted({i for f in support for i in f.verified_evidence})),
            numerical_hints=tuple(sorted({i for f in verified for i in f.numerical_hints})),
            coverage_runs=tuple(sorted(covered)),
            missing_runs=_missing_runs(observed, covered, run_map) if run_map else (),
        ))
    return tuple(questions)


@dataclass(frozen=True)
class Ledger:
    """An immutable cross-run snapshot of archived observations and replayed facts.

    Direct callers supply the questions from joining these occurrences, facts and runs.
    Construction freezes all four sequences in the same canonical order as load_ledger.
    """

    runs: tuple[RunArchive, ...]
    occurrences: tuple[Occurrence, ...]
    facts: tuple[VerifiedFact, ...]
    questions: tuple[QuestionRecord, ...]

    def __post_init__(self):
        for field, key in (('runs', 'run_id'), ('occurrences', 'origin'), ('facts', 'origin'),
                           ('questions', 'claim_id')):
            object.__setattr__(self, field, tuple(sorted(getattr(self, field), key=attrgetter(key))))
        runs = _runs_by_id(self.runs)
        if runs:
            for occurrence in self.occurrences:
                _check_grid_location(occurrence, runs)

    def resolve(self, claim_id: str) -> QuestionRecord:
        """Look up an observed claim by exact identity. An unseen ID raises KeyError."""
        i = bisect_left(self.questions, claim_id, key=attrgetter('claim_id'))
        if i == len(self.questions) or self.questions[i].claim_id != claim_id:
            raise KeyError(claim_id)
        return self.questions[i]

    def search(
        self, *, claim_id: str | None = None, verifier_id: str | None = None,
        status: QuestionStatus | str | None = None, run_id: str | None = None,
        missing_from: str | None = None, min_runs: int = 1,
    ) -> tuple[QuestionRecord, ...]:
        """Select whole joined questions in claim-ID order; all filters are conjunctive.

        IDs match exactly. run_id selects an observing run, not necessarily a
        supporting proof. If also given, verifier_id must match an occurrence
        or fact from that run, including either side of a verifier-ID conflict.
        status is the resolution across *all* supplied runs. missing_from selects
        a scheduled but unrecorded point in that run, and min_runs counts distinct
        observing runs. An unseen ID gives no matches, not a mathematical verdict.
        """
        status = None if status is None else QuestionStatus(status)
        for name, value in (('claim_id', claim_id), ('verifier_id', verifier_id),
                            ('run_id', run_id), ('missing_from', missing_from)):
            if value is not None and not isinstance(value, str):
                raise TypeError(f'{name} must be a string')
        if type(min_runs) is not int or min_runs < 1:
            raise ValueError('min_runs must be a positive integer')
        candidates = self.questions
        if claim_id is not None:
            try:
                candidates = (self.resolve(claim_id),)
            except KeyError:
                return ()

        def matches(q):
            if status is not None and q.status != status:
                return False
            if len(q.coverage_runs) < min_runs or (run_id is not None and run_id not in q.coverage_runs):
                return False
            if missing_from is not None and missing_from not in q.missing_runs:
                return False
            if verifier_id is None or verifier_id == q.verifier_id:
                return True
            # A mismatched identity is a conflict, not a reason to hide the
            # question from a lookup by either constituent verifier.
            return q.verifier_id is None and any(
                entry.verifier_id == verifier_id and (run_id is None or entry.run_id == run_id)
                for group in (q.occurrences, q.facts) for entry in group)

        return tuple(q for q in candidates if matches(q))

    @property
    def summary(self) -> dict:
        """Count runs, origins, completed replays and every question status."""
        counts = Counter(q.status for q in self.questions)
        return {
            'runs': len(self.runs), 'questions': len(self.questions), 'occurrences': len(self.occurrences),
            'facts': len(self.facts), 'statuses': {s.value: counts[s] for s in QuestionStatus},
        }


def _origin_dict(member):
    return {'run_id': member.run_id, 'member_id': member.member_id}


def _occurrence_dict(o):
    row = {
        **_origin_dict(o), 'claim_id': o.claim_id, 'verifier_id': o.verifier_id,
        'k': o.k, 'p': scalar_string(o.p),
        'archived_truth': o.archived_truth.value, 'archived_execution': o.archived_execution.value,
        'screen_status': o.screen_status, 'candidate_gap': o.candidate_gap,
        'replay_execution': o.replay_execution.value if o.replay_execution is not None else None,
    }
    if o.replay_issues:
        row['replay_issues'] = [
            {'code': issue.code.value, 'message': issue.message, 'evidence_id': issue.evidence_id}
            for issue in o.replay_issues
        ]
    return row


def _fact_dict(f):
    bounds = {}
    for name in ('local_value', 'quantum_lower', 'quantum_upper', 'certified_gap_lower'):
        value = getattr(f, name)
        bounds[name] = None if value is None else scalar_string(value)
    return {
        **_origin_dict(f), 'claim_id': f.claim_id, 'verifier_id': f.verifier_id,
        'truth': f.truth.value, 'execution': f.execution.value, **bounds,
        'verified_evidence': list(f.verified_evidence), 'numerical_hints': list(f.numerical_hints),
        'derivation': list(f.derivation),
    }


def question_to_dict(question: QuestionRecord) -> dict:
    """Encode one v1 resolution with exact bounds and origins on every piece of support.

    An occurrence with verifier diagnostics includes replay_issues in return order.
    Each entry carries the issue code, message and optional evidence ID so a caller
    can audit an incomplete replay. Occurrences without diagnostics omit the field.
    """
    return {
        'schema': 'nonlocalgames.ledger_question.v1', 'claim_id': question.claim_id,
        'verifier_id': question.verifier_id, 'status': question.status.value, 'reason': question.reason,
        'occurrences': [_occurrence_dict(o) for o in question.occurrences],
        'facts': [_fact_dict(f) for f in question.facts],
        'supporting_facts': [_origin_dict(f) for f in question.supporting_facts],
        'conflicting_facts': [_origin_dict(f) for f in question.conflicting_facts],
        'verified_evidence': list(question.verified_evidence), 'numerical_hints': list(question.numerical_hints),
        'coverage_runs': list(question.coverage_runs), 'missing_runs': list(question.missing_runs),
    }


def run_to_dict(run: RunArchive) -> dict:
    """Encode the path-independent coverage of one input archive."""
    return {
        'run_id': run.run_id, 'family': run.family, 'schema': run.schema, 'steps': run.steps,
        'member_count': run.member_count, 'complete': run.complete,
        'missing_member_indices': list(run.missing_member_indices),
    }


def ledger_to_dict(ledger: Ledger) -> dict:
    """Encode a path-independent v1 ledger with occurrences and facts nested by claim."""
    return {
        'schema': 'nonlocalgames.evidence_ledger.v1', 'summary': ledger.summary,
        'runs': [run_to_dict(r) for r in ledger.runs],
        'questions': [question_to_dict(q) for q in ledger.questions],
    }


def ledger_to_json(ledger: Ledger) -> str:
    """Serialize canonical ledger JSON, rejecting non-finite numbers."""
    return json.dumps(ledger_to_dict(ledger), sort_keys=True, separators=(',', ':'), allow_nan=False)


_ARCHIVE_ERRORS = (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError)


def _archive_error(error, location):
    if isinstance(error, EvidenceError):
        return EvidenceError(error.issue.code, f'{location}: {error}', error.issue.evidence_id)
    return EvidenceError(ExecutionStatus.INVALID_EVIDENCE, f'{location}: {error}')


def _read_manifest(directory):
    location = f'archive {str(directory)!r}'
    try:
        if '..' in directory.parts:
            raise ValueError('Parent traversal in archive directory')
        if directory.is_symlink():
            raise ValueError('Selected archive directory is a symlink')
        if directory.is_file():
            raise ValueError('Selected archive is a file, expected a directory')
        manifest = load_checkpoint(directory / 'manifest.json', MANIFEST_BYTES)
        if isinstance(manifest, dict) and isinstance(manifest.get('run_id'), str):
            location = f"run_id={manifest['run_id']}"
        manifest = validate_manifest(manifest)
        required = {'manifest.json', 'members'}
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name not in required:
                    raise ValueError(f'Unexpected archive entry {entry.name!r}')
                if entry.name == 'members' and not entry.is_dir(follow_symlinks=False):
                    raise ValueError('Expected members to be a real directory')
                required.remove(entry.name)
        if required:
            raise ValueError(f'Missing archive entry {min(required)!r}')
        return manifest
    except _ARCHIVE_ERRORS as error:
        raise _archive_error(error, location) from error


def _member_count(members, steps):
    if members.is_symlink() or not members.is_dir():
        raise ValueError('Expected members to be a real directory')
    # The manifest bounds this table before we read any directory entries. Each
    # accepted name consumes one slot. An import has no temporary writer files.
    pending = {f'{k}.json': k for k in range(steps + 1)}
    with os.scandir(members) as entries:
        for entry in entries:
            k = pending.pop(entry.name, None)
            if k is None:
                raise ValueError(f'Unexpected member checkpoint {entry.name!r}')
            if not entry.is_file(follow_symlinks=False):
                raise ValueError(f'k={k}: expected a regular member checkpoint at {entry.name!r}')
    count = steps + 1 - len(pending)
    for k in range(count):
        if f'{k}.json' in pending:
            raise ValueError(f'k={k}: missing checkpoint inside member prefix')
    return count


def _replayed_scalar(value):
    if value is None:
        return None
    # This canonical text was produced by the verifier from exact arithmetic.
    # Products and differences can exceed the scalar limits on artifact inputs.
    return parse_rational(value, canonical=True, max_chars=len(value), max_bits=4 * len(value))


def _load_observation(manifest, k, record, limit):
    result, review = None, None
    if limit is None:
        game, _ = _weighted_record.validate_member_binding(manifest, k, record)
        if record['generation_error'] is None:
            budget = _weighted_record.admission_budget(manifest)
            artifacts = (evidence_from_dict(raw, max_bytes=budget.max_artifact_bytes) for raw in record['evidence'])
            _weighted_record.validate_observed_assessment(manifest, record, artifacts, game=game, budget=budget)
    else:
        result, review = _weighted_record.verify_member_assessment(
            manifest, k, record, limit, preserve_incomplete=True)
    if record['generation_error'] is None:
        truth, execution = record['assessment']['truth'], record['assessment']['execution']
    else:
        truth, execution = TruthStatus.UNKNOWN, record['generation_error']['status']
    occurrence = Occurrence(
        run_id=manifest['run_id'], member_id=record['member_id'], claim_id=record['claim_id'],
        verifier_id=record['verifier_id'], k=k, p=parse_rational(record['p'], canonical=True),
        archived_truth=truth, archived_execution=execution, screen_status=record['screen']['status'],
        candidate_gap=record['screen'].get('candidate_gap'),
        replay_execution=None if review is None else ExecutionStatus(review['execution']),
        replay_issues=() if result is None else result.issues,
    )
    if result is None or result.execution != ExecutionStatus.COMPLETED:
        return occurrence, None
    fact = VerifiedFact(
        run_id=manifest['run_id'], member_id=record['member_id'], claim_id=result.claim_id,
        verifier_id=result.game_id, truth=result.truth, execution=result.execution,
        local_value=_replayed_scalar(review['local_value']),
        quantum_lower=_replayed_scalar(review['quantum_lower']),
        quantum_upper=_replayed_scalar(review['quantum_upper']),
        certified_gap_lower=_replayed_scalar(review['certified_gap_lower']),
        verified_evidence=result.verified_evidence, numerical_hints=result.numerical_hints,
        derivation=result.derivation,
    )
    return occurrence, fact


def _read_member(directory, manifest, k, limit):
    location = f"run_id={manifest['run_id']} k={k}"
    try:
        record = load_checkpoint(directory / 'members' / f'{k}.json', MEMBER_BYTES)
        if isinstance(record, dict) and isinstance(record.get('member_id'), str):
            location += f" member_id={record['member_id']}"
        return _load_observation(manifest, k, record, limit)
    except _ARCHIVE_ERRORS as error:
        raise _archive_error(error, location) from error


def load_ledger(
    paths: Iterable[str | PathLike[str]] | str | PathLike[str],
    replay: bool = True, budget: VerificationBudget | None = None,
    *, max_members: int | None = None,
) -> Ledger:
    """Load weighted CHSH archives and replay each observed member by default.

    With replay disabled, check checkpoint identities, evidence envelopes and
    receipt/screen consistency, and keep the archived verdicts and screen
    observations. budget is only for replay and cannot be supplied in observation
    mode. Only completed verifier assessments supply facts. Each archive's
    recorded verification limits bound the caller's budget. Read stable archive
    directories with a complete manifest and zero or more consecutive member
    checkpoints.
    max_members optionally bounds the total recorded members across the supplied
    archives. Exceeding it rejects the request before opening a member file;
    it does not truncate evidence or produce a partial resolution.
    """
    if not isinstance(replay, bool):
        raise TypeError('replay must be a Boolean')
    if budget is not None and not isinstance(budget, VerificationBudget):
        raise TypeError('Expected VerificationBudget for replay')
    if budget is not None and not replay:
        raise ValueError('budget requires replay=True')
    if max_members is not None and (type(max_members) is not int or max_members < 0):
        raise ValueError('max_members must be a nonnegative integer')
    if isinstance(paths, (str, PathLike)):
        paths = (paths,)
    archives = {}
    for path in paths:
        directory = Path(path)
        manifest = _read_manifest(directory)
        run_id = manifest['run_id']
        if run_id in archives:
            raise EvidenceError(ExecutionStatus.INVALID_EVIDENCE, f'Duplicate run_id={run_id}')
        archives[run_id] = (directory, manifest)

    runs, occurrences, facts = [], [], []
    for run_id, (directory, manifest) in sorted(archives.items()):
        try:
            count = _member_count(directory / 'members', manifest['steps'])
        except _ARCHIVE_ERRORS as error:
            raise _archive_error(error, f'run_id={run_id}') from error
        runs.append(RunArchive(run_id, manifest['family'], manifest['schema'], manifest['steps'], count))
    total = sum(run.member_count for run in runs)
    if max_members is not None and total > max_members:
        raise EvidenceError(ExecutionStatus.BUDGET_EXCEEDED,
                            f'{total} recorded members exceed max_members={max_members}')

    for run in runs:
        directory, manifest = archives[run.run_id]
        limit = replay_budget(manifest, budget) if replay else None
        for k in range(run.member_count):
            occurrence, fact = _read_member(directory, manifest, k, limit)
            occurrences.append(occurrence)
            if fact is not None:
                facts.append(fact)
    return Ledger(tuple(runs), tuple(occurrences), tuple(facts), join_occurrences(occurrences, facts, runs))
