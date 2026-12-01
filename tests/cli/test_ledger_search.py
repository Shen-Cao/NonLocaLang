from hashlib import sha256
import json
import shutil

import pytest

from nonlocalgames.cli import main
from nonlocalgames.core.identity import canonical_json
from nonlocalgames.discovery.weighted_run import run_weighted_chsh


@pytest.fixture(scope="module")
def grids(tmp_path_factory):
    full = tmp_path_factory.mktemp("full-grid")
    partial = tmp_path_factory.mktemp("partial-grid")
    run_weighted_chsh(full, steps=4, grid_denominator=2, screen=False)
    # Different schemas and screen policies share exact claim/verifier IDs.
    # The optional numerical generation path can record "unavailable".
    run_weighted_chsh(partial, steps=8, grid_denominator=1, reuse_screen=True, max_new=3)
    return full, partial


def _read(path):
    return json.loads(path.read_bytes())


def _search(capsys, directories, *options):
    main(["weighted-chsh", "search", *map(str, directories), *options])
    return json.loads(capsys.readouterr().out)


def test_overlapping_partial_grids_keep_exact_support_and_provenance(grids, capsys, monkeypatch):
    import cvxpy
    from nonlocalgames.discovery import _weighted_record

    def forbid(*args, **kwargs):
        pytest.fail("search must never generate evidence or call a numerical solver")

    monkeypatch.setattr(cvxpy.Problem, "solve", forbid)
    monkeypatch.setattr(_weighted_record, "xor_quantum_value", forbid)
    full, partial = grids
    result = _search(capsys, grids)
    assert result == _search(capsys, reversed(grids))
    assert result["schema"] == "nonlocalgames.weighted_chsh_search.v1" and result["replay"]
    assert result["matched_questions"] == result["ledger_summary"]["questions"] == 6
    assert result["ledger_summary"]["occurrences"] == result["ledger_summary"]["facts"] == 8
    assert result["questions"] == sorted(result["questions"], key=lambda q: q["claim_id"])
    assert [r["run_id"] for r in result["runs"]] == sorted(_read(d / "manifest.json")["run_id"] for d in grids)
    assert {r["schema"] for r in result["runs"]} == {
        "nonlocalgames.weighted_chsh_run.v1", "nonlocalgames.weighted_chsh_run.v2"}
    pending, = (r for r in result["runs"] if not r["complete"])
    assert pending["member_count"] == 3 and pending["missing_member_indices"] == [3, 4, 5, 6, 7, 8]

    fine_row = _read(full / "members/1.json")
    coarse_row = _read(partial / "members/2.json")
    assert fine_row["p"] == coarse_row["p"] == "1/4"
    opts = ["--run-id", coarse_row["run_id"], "--status", "proved", "--min-runs", "2",
            "--claim-id", fine_row["claim_id"], "--verifier-id", fine_row["verifier_id"]]
    match = _search(capsys, grids, *opts)
    q, = match["questions"]
    assert q == next(q for q in result["questions"] if q["claim_id"] == fine_row["claim_id"])
    assert match["matched_questions"] == 1 and q["reason"] == "verified_proof"
    assert q["supporting_facts"] == [{"run_id": fine_row["run_id"], "member_id": fine_row["member_id"]}]
    assert {f["run_id"]: f["truth"] for f in q["facts"]} == {
        fine_row["run_id"]: "proved", coarse_row["run_id"]: "unknown"}
    assert q["coverage_runs"] == sorted([fine_row["run_id"], coarse_row["run_id"]])
    assert q["verified_evidence"] == sorted(fine_row["assessment"]["verified_evidence"])
    for fact in q["facts"]:
        origin = next(o for o in q["occurrences"] if o["run_id"] == fact["run_id"])
        directory = full if fact["run_id"] == fine_row["run_id"] else partial
        source = _read(directory / "members" / f"{origin['k']}.json")
        assert fact["member_id"] == origin["member_id"] == source["member_id"]
        assert origin["candidate_gap"] == source["screen"].get("candidate_gap")
        assert set(fact["verified_evidence"]) == {e["artifact_id"] for e in source["evidence"]}
        assert all(c["checker"] for c in source["assessment"]["checks"])
    assert all(not f["numerical_hints"] for f in q["facts"])
    partial_id = coarse_row["run_id"]
    missing = _search(capsys, grids, "--missing-from", partial_id)
    assert {o["p"] for q in missing["questions"] for o in q["occurrences"]} == {"1/2", "3/4", "1"}
    assert all(q["missing_runs"] == [partial_id] for q in missing["questions"])


def test_observations_limits_and_empty_results_are_not_disproofs(grids, tmp_path, capsys):
    rows = _search(capsys, grids, "--observations-only", "--status", "unverified")
    assert rows["replay"] is False and rows["matched_questions"] == 6
    assert any(o["archived_truth"] == "proved" for q in rows["questions"] for o in q["occurrences"])
    assert all(o["replay_execution"] is None for q in rows["questions"] for o in q["occurrences"])
    assert all(not q["facts"] and not q["verified_evidence"] for q in rows["questions"])

    budget = tmp_path / "limited.json"
    budget.write_text(json.dumps({"max_strategies": 1}))
    limited = _search(capsys, grids, "--budget", str(budget), "--limit", "1", "--offset", "2")
    assert limited["matched_questions"] == 6 and limited["ledger_summary"]["facts"] == 0
    q, = limited["questions"]
    assert limited["replay"] and q["claim_id"] == rows["questions"][2]["claim_id"]
    assert q["status"] == "unverified" and not q["facts"] and not q["supporting_facts"]
    assert all(o["replay_execution"] == o["replay_issues"][0]["code"] == "budget_exceeded"
               for o in q["occurrences"])
    overview = _search(capsys, grids, "--limit", "0")
    assert overview["matched_questions"] == 6 and not overview["questions"]
    absent = _search(capsys, grids, "--claim-id", "absent")
    assert absent["matched_questions"] == 0 and not absent["questions"]
    assert absent["ledger_summary"] == overview["ledger_summary"]


@pytest.mark.parametrize("mode", ["observations-only", "limited-replay"])
@pytest.mark.parametrize("change", ["wrong-value", "null", "missing"])
def test_search_rejects_inconsistent_candidate_even_without_completed_replay(
        grids, tmp_path, capsys, mode, change):
    archive = shutil.copytree(grids[1], tmp_path / "mutated")
    member = archive / "members/2.json"
    row = _read(member)
    screen = row["screen"]
    assert row["p"] == "1/4" and screen["status"] == "completed"
    assert row["assessment"]["intervals"][1]["lower"] == "3/4"
    assert screen["candidate_gap"] == screen["value"] - 0.75

    if mode == "observations-only":
        options = ["--observations-only"]
    else:
        budget = tmp_path / "strict.json"
        budget.write_text('{"max_strategies": 1}')
        options = ["--budget", str(budget)]
    result = _search(capsys, [archive], "--claim-id", row["claim_id"], *options)
    q, = result["questions"]
    origin, = q["occurrences"]
    assert q["status"] == "unverified" and q["facts"] == []
    assert origin["candidate_gap"] == screen["candidate_gap"]
    assert origin["replay_execution"] == (None if mode == "observations-only" else "budget_exceeded")

    if change == "missing":
        del screen["candidate_gap"]
    else:
        screen["candidate_gap"] = 0.25 if change == "wrong-value" else None
    del row["member_id"]
    row["member_id"] = row["schema"] + ":" + sha256(canonical_json(row).encode()).hexdigest()
    member.write_text(json.dumps(row))

    with pytest.raises(SystemExit) as err:
        _search(capsys, [archive], *options)
    assert err.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "invalid_evidence" in captured.err
    assert all(s in captured.err for s in (row["run_id"], "k=2", row["member_id"]))
    message = "Invalid numerical screen" if change == "missing" else "Numerical candidate gap differs"
    assert message in captured.err


def test_empty_run_keeps_its_pending_coverage_without_inventing_questions(tmp_path, capsys):
    run_weighted_chsh(tmp_path, steps=2, screen=False, max_new=0)
    report = _search(capsys, [tmp_path], "--max-members", "0")
    run, = report["runs"]
    assert run["missing_member_indices"] == [0, 1, 2] and not run["complete"]
    assert report["matched_questions"] == 0 and not report["questions"]


@pytest.mark.parametrize("flags, message", [
    (["--status", "completed"], "invalid choice"),
    (["--observations-only", "--budget", "budget.json"], "not allowed"),
    (["--min-runs", "0"], "--min-runs must be positive"),
    (["--limit", "-1"], "nonnegative"),
    (["--offset", "-1"], "nonnegative"),
    (["--max-members", "7", "--limit", "0"], "budget_exceeded"),
])
def test_invalid_queries_do_not_print_partial_answers(grids, capsys, flags, message):
    with pytest.raises(SystemExit) as err:
        _search(capsys, grids, *flags)
    assert err.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and message in captured.err


def test_filters_do_not_bypass_validation_of_other_members(grids, tmp_path, capsys):
    full, partial = grids
    damaged = shutil.copytree(partial, tmp_path / "damaged")
    (damaged / "members/2.json").write_text("{}")
    run_id = _read(full / "manifest.json")["run_id"]
    with pytest.raises(SystemExit):
        _search(capsys, (full, damaged), "--run-id", run_id, "--limit", "0")
    captured = capsys.readouterr()
    assert not captured.out and "invalid_evidence" in captured.err
    assert _read(partial / "manifest.json")["run_id"] in captured.err and "k=2" in captured.err
