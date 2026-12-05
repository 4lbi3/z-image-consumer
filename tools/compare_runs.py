"""Gate a run directory against a reference run: every expected item, bitwise.

``--expect`` lists the ids the run had to produce, ``--expect-refused`` the ids the planner
had to refuse (``tools/capture.py`` records a refusal as ``<id>/refused.json``). Each
produced item is compared with the reference item of the same id by ``compare.check``:
the same tensors except the ones the candidate may lack by design, the same RGB image and
the same PNG. Exit status 0 only if every expected item is there and equal, every expected
refusal is a refusal, and nothing else is in the run. ``comparison.json`` goes in the
candidate directory.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import check, load  # noqa: E402


def gate(reference, candidate, expect, expect_refused=(), allow_missing=()):
    rows = []
    expected = list(dict.fromkeys(expect))
    refused = list(dict.fromkeys(expect_refused))
    produced = {p.parent.name for p in candidate.glob("*/manifest.json")}
    refusals = {p.parent.name for p in candidate.glob("*/refused.json")}
    for item in expected:
        row = {"id": item, "expected": "image"}
        if item not in produced:
            reason = "refused by the planner" if item in refusals else "no manifest"
            row.update(ok=False, problems=[reason])
        elif not (reference / item / "manifest.json").exists():
            row.update(ok=False, problems=["no reference"])
        else:
            result = check(load(reference / item), load(candidate / item), allow_missing)
            row.update(ok=result["ok"], problems=result["problems"], compared=result["compared"],
                       equal=result["equal"], first_difference=result["first_difference"])
        rows.append(row)
    for item in refused:
        ok = item in refusals and item not in produced
        rows.append({"id": item, "expected": "refusal", "ok": ok,
                     "problems": [] if ok else ["produced an image" if item in produced else "no refusal recorded"]})
    for item in sorted((produced | refusals) - set(expected) - set(refused)):
        rows.append({"id": item, "expected": None, "ok": False, "problems": ["not expected in this run"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--expect", nargs="*", required=True, metavar="ID", help="ids the run must have produced")
    parser.add_argument("--expect-refused", nargs="*", default=[], metavar="ID",
                        help="ids the planner must have refused")
    parser.add_argument("--allow-missing", nargs="*", default=[], metavar="PATTERN",
                        help="more reference tensors the candidate may lack (see compare.py)")
    args = parser.parse_args()
    rows = gate(args.reference, args.candidate, args.expect, args.expect_refused, args.allow_missing)
    for row in rows:
        detail = "" if row["ok"] else " " + "; ".join(row["problems"])
        counts = f" {row['equal']}/{row['compared']}" if "compared" in row else ""
        print(f"{row['id']}: {'ok' if row['ok'] else 'FAILED'} ({row['expected'] or 'unexpected'}){counts}{detail}")
    (args.candidate / "comparison.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    failed = sum(not row["ok"] for row in rows)
    print(f"{len(rows) - failed}/{len(rows)} expected outcomes in {args.candidate} against {args.reference}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
