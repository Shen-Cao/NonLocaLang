"""Run, replay, or search archived weighted CHSH experiments."""
import argparse
import json
from pathlib import Path

from .claims import VerificationBudget
from .claims.types import EvidenceError
from .core.json_file import read_json
from .discovery.ledger import QuestionStatus, load_ledger, question_to_dict, run_to_dict


def _budget(path):
    if path is None:
        return None
    data = read_json(path, max_file_bytes=16_384)
    if not isinstance(data, dict):
        raise ValueError("Verification budget must be a JSON object")
    return VerificationBudget(**data)


def _nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def _search(args, budget):
    if args.min_runs < 1:
        raise ValueError("--min-runs must be positive")
    replay = not args.observations_only
    ledger = load_ledger(args.directories, replay=replay, budget=budget, max_members=args.max_members)
    filters = dict(claim_id=args.claim_id, verifier_id=args.verifier_id, run_id=args.run_id,
                   status=args.status, missing_from=args.missing_from, min_runs=args.min_runs)
    matches = ledger.search(**filters)
    stop = None if args.limit is None else args.offset + args.limit
    return {
        "schema": "nonlocalgames.weighted_chsh_search.v1", "replay": replay,
        "runs": [run_to_dict(r) for r in ledger.runs], "ledger_summary": ledger.summary,
        "filters": {k: v for k, v in filters.items() if v is not None},
        "matched_questions": len(matches), "offset": args.offset, "limit": args.limit,
        "questions": [question_to_dict(q) for q in matches[args.offset:stop]],
    }


def main(argv=None):
    from .discovery.weighted_run import replay_weighted_chsh, run_weighted_chsh

    parser = argparse.ArgumentParser(prog="nonlocalgames weighted-chsh", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="create a run or resume one with matching parameters")
    run.add_argument("directory", type=Path)
    run.add_argument("--steps", type=int, default=20, help="sample p=k/steps, including both endpoints")
    run.add_argument("--grid-denominator", type=int, default=16, help="denominator of the rational witness grid")
    run.add_argument("--no-screen", dest="screen", action="store_false", help="skip the numerical XOR screen")
    run.add_argument("--reuse-screen", action="store_true",
                     help="reuse a parameterized XOR program within this invocation, with cold solver state")
    run.add_argument("--solver", default="SCS", help="requested numerical screen solver")
    run.add_argument("--eps", type=float, default=1e-8, help="SCS accuracy setting")
    run.add_argument("--max-new", type=int, help="stop after this many new member records")
    run.add_argument("--budget", type=Path, help="JSON object of VerificationBudget overrides")
    replay = commands.add_parser("replay", help="recompute verdicts from the checkpointed raw evidence")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--budget", type=Path, help="local verification policy for archived evidence")
    replay.add_argument("--members", action="store_true", help="include a checked result for each recorded point")
    search = commands.add_parser("search", help="join and query exact claims across stable run directories")
    search.add_argument("directories", nargs="+", type=Path, metavar="DIRECTORY")
    mode = search.add_mutually_exclusive_group()
    mode.add_argument("--observations-only", action="store_true",
                      help="validate archive bindings without replay; receipts do not establish facts")
    mode.add_argument("--budget", type=Path, help="local VerificationBudget JSON for each member replay")
    search.add_argument("--max-members", type=_nonnegative, help="reject larger totals before reading member files")
    search.add_argument("--claim-id", help="exact claim ID")
    search.add_argument("--verifier-id", help="exact verifier ID")
    search.add_argument("--status", choices=[s.value for s in QuestionStatus],
                        help="resolution across all input runs (not an archived verdict)")
    search.add_argument("--run-id", help="require an observation in this run, not necessarily a proof")
    search.add_argument("--missing-from", metavar="RUN_ID", help="require a scheduled but unrecorded occurrence")
    search.add_argument("--min-runs", type=int, default=1, help="minimum number of distinct observing runs")
    search.add_argument("--offset", type=_nonnegative, default=0, help="skip this many matching questions")
    search.add_argument("--limit", type=_nonnegative, help="display at most this many whole questions; replay is unchanged")
    args = parser.parse_args(argv)
    try:
        budget = _budget(args.budget)
        if args.command == "run":
            result = run_weighted_chsh(args.directory, steps=args.steps, grid_denominator=args.grid_denominator,
                                       screen=args.screen, reuse_screen=args.reuse_screen,
                                       solver=args.solver, eps=args.eps, max_new=args.max_new,
                                       verification_budget=budget)
        elif args.command == "replay":
            result = replay_weighted_chsh(args.directory, budget=budget, include_members=args.members)
        else:
            result = _search(args, budget)
    except EvidenceError as error:
        parser.error(f"{error.issue.code.value}: {error}")
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
