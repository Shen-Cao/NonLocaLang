"""Export two small exact Bell fixtures for fresh-process replay by the claim CLI."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

from nonlocalgames.certificates.coupled_tilted import coupled_tilted_evidence
from nonlocalgames.claims import GapClaim, claim_to_dict, evidence_to_dict
from nonlocalgames.core.resources import ResourceSpec
from nonlocalgames.core.serialization import to_dict as game_to_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory (existing paths are not overwritten)")
    root = parser.parse_args().output
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output path already exists: {root}")

    for slope in ("98/99", "999/1000"):
        game, artifacts = coupled_tilted_evidence(slope)
        case = root / slope.replace("/", "-")
        case.mkdir()
        files = {"game": game_to_dict(game), "evidence": [evidence_to_dict(a) for a in artifacts]}
        for name, threshold in (("gap", 0), ("microgap", Fraction(1, 1_000_000))):
            claim = GapClaim(ResourceSpec("quantum_finite"), ResourceSpec("local"), threshold)
            files[name] = claim_to_dict(game, claim)
        for name, document in files.items():
            (case / f"{name}.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {case}")


if __name__ == "__main__":
    main()
