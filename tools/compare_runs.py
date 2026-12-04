"""Compare every item of a run directory with the same item of a reference run.

For each ``<id>/manifest.json`` in the candidate directory, the reference manifest
with the same id is compared with ``compare.compare``. Tensors listed with
``--allow-missing`` (shell-style patterns) may be absent from the candidate: the
consumer runtime does not compute the last Qwen3 hidden state, and on a prompt
cache hit it returns only the state the pipeline uses. Writes ``comparison.json`` in the
candidate directory and exits with status 1 unless every item is bitwise equal.
"""

import argparse
import fnmatch
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare, load  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--allow-missing", nargs="*", default=["text.hidden_states.36"])
    args = parser.parse_args()
    rows, failed = [], 0
    for path in sorted(args.candidate.glob("*/manifest.json")):
        item = path.parent.name
        reference = args.reference / item
        if not (reference / "manifest.json").exists():
            rows.append({"id": item, "ok": False, "error": "no reference"})
            failed += 1
            continue
        result = compare(load(reference), load(path))
        unexpected = [k for k in result["only_a"]
                      if not any(fnmatch.fnmatchcase(k, pattern) for pattern in args.allow_missing)]
        unexpected += result["only_b"]
        ok = not result["differing"] and not unexpected and result["png_equal"]
        rows.append({"id": item, "ok": ok, "compared": result["compared"], "equal": result["equal"],
                     "first_difference": result["first_difference"], "unexpected_keys": unexpected,
                     "png_equal": result["png_equal"]})
        failed += not ok
        print(f"{item}: {'equal' if ok else 'DIFFERENT'} {result['equal']}/{result['compared']}"
              + ("" if ok else f" first={result['first_difference']} unexpected={unexpected}"))
    (args.candidate / "comparison.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(rows) - failed}/{len(rows)} items bitwise equal to {args.reference}")
    sys.exit(1 if failed or not rows else 0)


if __name__ == "__main__":
    main()
