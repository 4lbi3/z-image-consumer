"""Compare two capture manifests tensor by tensor (shape, dtype, SHA-256).

Tensors are compared in recording order, which follows the computation, so the
first mismatch is the earliest observed divergence. Exits with status 1 on any
difference in the tensors both manifests contain, or if --require-same-keys and
the sets differ. With --tensors, numeric distances are reported for differing
tensors whose values were saved by both runs.
"""

import argparse
import json
from pathlib import Path
import sys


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
        "png_equal": a.get("png_sha256") == b.get("png_sha256"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--require-same-keys", action="store_true")
    parser.add_argument("--tensors", action="store_true", help="Numeric distances from saved tensors.pt")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    result = compare(load(args.a), load(args.b))
    if args.tensors and result["differing"]:
        result["numeric"] = numeric(args.a, args.b, result["differing"])
    if args.quiet:
        result.pop("differing")
    print(json.dumps(result, indent=1))
    failed = bool(result["first_difference"]) or (
        args.require_same_keys and (result["only_a"] or result["only_b"]))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
