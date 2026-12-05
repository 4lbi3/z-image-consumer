"""Compare a candidate capture manifest with a reference one, tensor by tensor (shape, dtype, SHA-256).

The gate: exit status 0 only if the candidate is bitwise the reference.

- Every tensor of the reference is in the candidate, with the same signature, except the
  ones the candidate may lack by design: ``text.hidden_states.36`` (the consumer runtime
  does not compute the last Qwen3 state, which the pipeline does not use), and the other
  text encoder states when the candidate's text encoder did not run because the prompt
  cache had its output (``runtime_report`` says so). ``--allow-missing`` adds patterns.
- The candidate has no tensor the reference lacks.
- Both have the 8-bit RGB image (``image.rgb8``), with the same signature, and the PNG
  files have the same SHA-256.

Tensors are listed in recording order, which follows the computation, so the first
mismatch is the earliest observed divergence. ``--subset`` is the exploratory comparison
of the tensors both have, which says nothing about the ones only one of them has. With
``--tensors``, numeric distances are reported for differing tensors whose values were
saved by both runs.
"""

import argparse
import fnmatch
import json
from pathlib import Path
import sys

ALWAYS_ALLOWED_MISSING = ("text.hidden_states.36",)
PROMPT_CACHE_MISSING = ("text.hidden_states.*",)
REQUIRED = ("image.rgb8",)


def load(path):
    path = Path(path)
    return json.loads((path / "manifest.json" if path.is_dir() else path).read_text(encoding="utf-8"))


def numeric(a_dir, b_dir, names):
    import torch
    a = torch.load(Path(a_dir) / "tensors.pt")
    b = torch.load(Path(b_dir) / "tensors.pt")
    out = {}
    for name in names:
        if name in a and name in b and a[name].is_floating_point():
            x, y = a[name].double(), b[name].double()
            diff = (x - y).abs()
            out[name] = {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
                         "differing_fraction": (diff > 0).double().mean().item()}
    return out


def compare(a, b):
    """The raw comparison of two manifests: what is common, equal, and only in one of them."""
    ta, tb = a["tensors"], b["tensors"]
    common = [k for k in ta if k in tb]
    differing = [k for k in common if ta[k] != tb[k]]
    return {
        "compared": len(common),
        "equal": len(common) - len(differing),
        "first_difference": differing[0] if differing else None,
        "differing": differing,
        "only_a": [k for k in ta if k not in tb],
        "only_b": [k for k in tb if k not in ta],
        "png_equal": a.get("png_sha256") is not None and a.get("png_sha256") == b.get("png_sha256"),
    }


def prompt_cache_hit(manifest):
    phases = (manifest.get("runtime_report") or {}).get("phases") or []
    return any(p.get("phase") == "text" and p.get("prompt_cache") in ("memory", "disk") for p in phases)


def allowed_missing(candidate, extra=()):
    return ALWAYS_ALLOWED_MISSING + (PROMPT_CACHE_MISSING if prompt_cache_hit(candidate) else ()) + tuple(extra)


def check(reference, candidate, allow_missing=(), subset=False):
    """``compare`` with the verdict of the gate: ``result["ok"]`` and the ``problems``."""
    result = compare(reference, candidate)
    problems = []
    if result["differing"]:
        problems.append(f"{len(result['differing'])} tensors differ, the first {result['first_difference']}")
    if result["compared"] == 0:
        problems.append("no tensor in common")
    for name in REQUIRED:
        for side, manifest in (("reference", reference), ("candidate", candidate)):
            if name not in manifest["tensors"]:
                problems.append(f"the {side} has no {name}")
    if not result["png_equal"]:
        problems.append("the PNG files differ")
    if not subset:
        patterns = allowed_missing(candidate, allow_missing)
        missing = [k for k in result["only_a"] if not any(fnmatch.fnmatchcase(k, p) for p in patterns)]
        if missing:
            problems.append(f"{len(missing)} reference tensors missing from the candidate: {missing[:5]}")
        if result["only_b"]:
            problems.append(f"{len(result['only_b'])} candidate tensors not in the reference: {result['only_b'][:5]}")
    result["ok"] = not problems
    result["problems"] = problems
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--allow-missing", nargs="*", default=[], metavar="PATTERN",
                        help="more reference tensors the candidate may lack (shell-style patterns)")
    parser.add_argument("--subset", action="store_true",
                        help="exploratory: only the tensors both have (the RGB image and the PNG still count)")
    parser.add_argument("--tensors", action="store_true", help="Numeric distances from saved tensors.pt")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    result = check(load(args.reference), load(args.candidate), args.allow_missing, args.subset)
    if args.tensors and result["differing"]:
        result["numeric"] = numeric(args.reference, args.candidate, result["differing"])
    if args.quiet:
        result.pop("differing")
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
