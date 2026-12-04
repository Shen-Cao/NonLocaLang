"""Replay exported fixtures with the public CLI in distinct interpreters."""
import json
import os
from pathlib import Path
import subprocess
import sys

from nonlocalgames.core.identity import verifier_id
from nonlocalgames.core.serialization import load


ROOT = Path(__file__).resolve().parents[2]


def test_paired_fixture_fresh_process(tmp_path):
    # Use the checkout under test, not an editable install pointing to another tree.
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = tmp_path / "archive"
    export = [sys.executable, str(ROOT / "scripts" / "coupled_tilted_fixtures.py"), str(out)]
    subprocess.run(export, check=True, cwd=tmp_path, env=env, capture_output=True)
    expected = (("98-99", "24599/29598", "24601/29598", "24797/29598", "proved"),
                ("999-1000", "5001995/6003994", "5001999/6003994", "5005995/6003994", "unknown"))
    for slug, local, quantum, ns, micro_verdict in expected:
        case = out / slug
        for claim, truth in (("gap", "proved"), ("microgap", micro_verdict)):
            args = [sys.executable, "-m", "nonlocalgames", "claim", case/"game.json",
                    case/f"{claim}.json", case/"evidence.json"]
            receipt = json.loads(subprocess.check_output(args, cwd=tmp_path, env=env))
            assert receipt["truth"] == truth and receipt["execution"] == "completed"
            assert receipt["game_id"] == verifier_id(load(case/"game.json"))
            assert len(receipt["verified_evidence"]) == 3 and not receipt["numerical_hints"]
            checks = {c["resource"]: c for c in receipt["checks"]}
            assert {(k, v["lower"], v["upper"]) for k, v in checks.items()} == {
                ("local", local, local), ("quantum_finite", quantum, None), ("nonsignalling", ns, ns)}
            assert checks["quantum_finite"]["actual_dimensions"] == [4, 4]
            intervals = {c["resource"]: (c["lower"], c["upper"]) for c in receipt["intervals"]}
            assert intervals == {"quantum_finite": (quantum, ns), "local": (local, local)}

    # Do not clobber an existing evidence archive.
    repeat = subprocess.run(export, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert repeat.returncode != 0 and "output path already exists" in repeat.stderr
