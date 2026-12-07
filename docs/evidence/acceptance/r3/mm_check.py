"""r3: the exact mode through the model manager's paths, on the VAST (see README.md).

usage (from the clone's root):
  mm_check.py gating MM_ROOT MACHINE      the registry, the engine and the planner on three
                                          models directories made of symlinks: exact (bf16
                                          originals only), exact-df11 (the same and the
                                          lossless transformer), fp8 (the base files and FP8)
  mm_check.py pixels REFERENCE ITEM PNG   the PNG's pixels against the reference's image.rgb8

Prints one line per check ("ok" or "FAIL") and exits 1 if any check failed.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))

from zimage_consumer import budget, models  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def kinds_of(result):
    """The (dit, text) weights of a plan's profile and of every alternative it weighed."""
    chosen = (result["profile"]["dit"], result["profile"]["text"])
    others = {(a["dit"], a["text"]) for a in result.get("alternatives", [])}
    return chosen, others


def registry_state(root):
    summary = models.Registry(root).summary()
    installed = sorted(c["id"] for c in summary["components"] if c["state"] == "available")
    ready = {name: pack["ready"] for name, pack in summary["packs"].items()}
    return installed, ready, summary


def gating(mm_root, machine):
    from zimage_consumer.engine import Engine, Request
    mm_root = Path(mm_root)
    report = {}
    sizes = [(512, 512, 5.5, 8.0), (1024, 1024, 3.0, 12.0), (1024, 1024, 5.5, 4.0)]

    # 1. Only the exact pack, bf16 originals.
    root = mm_root / "exact"
    installed, ready, summary = registry_state(root)
    report["exact"] = {"installed": installed, "packs_ready": ready}
    check("exact dir: the registry finds the exact pack (bf16) and nothing else",
          installed == ["base", "text-encoder-bf16", "transformer-bf16"], installed)
    check("exact dir: the exact pack is ready", ready["exact"], ready)
    engine = Engine(root / models.SNAPSHOT, machine)
    allowed = {role: sorted(kinds) for role, kinds in engine.allowed.items()}
    report["exact"]["engine_allowed"] = allowed
    check("exact dir: the engine allows bf16 only", allowed == {"dit": ["bf16"], "text": ["bf16"]}, allowed)
    check("exact dir: the engine's exact mode is ready", engine.mode_ready("exact"))
    report["exact"]["plans"] = []
    for width, height, vram, ram in sizes:
        for mode in ("exact", "performance"):
            result = engine.plan(Request("a cat", width, height, 42, vram, ram, mode))
            chosen, others = kinds_of(result)
            report["exact"]["plans"].append({"mode": mode, "size": f"{width}x{height}", "vram": vram, "ram": ram,
                                             "chosen": chosen, "weighed": sorted(others),
                                             "exact": result["exact"], "seconds": result["seconds"]["total"]})
            where = f"{mode} {width}x{height} VRAM {vram} RAM {ram}"
            kinds = {chosen, *others}
            check(f"exact dir, {where}: only bf16 weights planned", kinds == {("bf16", "bf16")}, sorted(kinds))
            if mode == "exact":
                check(f"exact dir, {where}: the plan is exact", result["exact"] is True)
    del engine

    # 2. The exact pack with the lossless transformer beside the originals.
    root = mm_root / "exact-df11"
    installed, ready, summary = registry_state(root)
    report["exact-df11"] = {"installed": installed, "packs_ready": ready}
    check("exact-df11 dir: the registry finds bf16 and the lossless transformer",
          installed == ["base", "text-encoder-bf16", "transformer-bf16", "transformer-df11"], installed)
    engine = Engine(root / models.SNAPSHOT, machine)
    allowed = {role: sorted(kinds) for role, kinds in engine.allowed.items()}
    report["exact-df11"]["engine_allowed"] = allowed
    check("exact-df11 dir: the engine allows bf16 and lossless",
          allowed == {"dit": ["bf16", "lossless"], "text": ["bf16"]}, allowed)
    report["exact-df11"]["plans"] = []
    for width, height, vram, ram in sizes:
        result = engine.plan(Request("a cat", width, height, 42, vram, ram, "exact"))
        chosen, others = kinds_of(result)
        report["exact-df11"]["plans"].append({"mode": "exact", "size": f"{width}x{height}", "vram": vram,
                                              "ram": ram, "chosen": chosen, "weighed": sorted(others),
                                              "exact": result["exact"]})
        where = f"exact {width}x{height} VRAM {vram} RAM {ram}"
        kinds = {chosen, *others}
        check(f"exact-df11 dir, {where}: only exact kinds planned",
              all(d in models.EXACT_KINDS and t in models.EXACT_KINDS for d, t in kinds), sorted(kinds))
        check(f"exact-df11 dir, {where}: the plan is exact", result["exact"] is True)
    del engine

    # 3. No exact weights: the base files and the FP8 weights only.
    root = mm_root / "fp8"
    installed, ready, summary = registry_state(root)
    report["fp8"] = {"installed": installed, "packs_ready": ready}
    check("fp8 dir: no exact weights found", not {"transformer-bf16", "transformer-df11", "text-encoder-bf16"}
          & set(installed), installed)
    check("fp8 dir: the exact pack is not ready", ready["exact"] is False, ready)
    plan = summary["packs"]["exact"]["plan"]
    check("fp8 dir: the exact pack's download is offered", "text-encoder-bf16" in plan and
          any(t in plan for t in ("transformer-df11", "transformer-bf16")), plan)
    engine = Engine(root / models.SNAPSHOT, machine)
    allowed = {role: sorted(kinds) for role, kinds in engine.allowed.items()}
    report["fp8"]["engine_allowed"] = allowed
    check("fp8 dir: the engine's exact mode is not ready", engine.mode_ready("exact") is False, allowed)
    try:
        engine.plan(Request("a cat", 1024, 1024, 42, 5.5, 8.0, "exact"))
        check("fp8 dir: an exact request is refused", False, "planned")
    except budget.Infeasible as refused:
        report["fp8"]["exact_refusal"] = {"reason": refused.reason, "needs": refused.needs}
        check("fp8 dir: an exact request is refused with the download",
              refused.needs.get("models") == "exact" and "download" in refused.reason, refused.reason)
    if engine.mode_ready("performance"):
        result = engine.plan(Request("a cat", 1024, 1024, 42, 5.5, 8.0, "performance"))
        chosen, others = kinds_of(result)
        report["fp8"]["performance_plan"] = {"chosen": chosen, "weighed": sorted(others), "exact": result["exact"]}
        check("fp8 dir: the performance mode plans FP8 only", {chosen, *others} == {("fp8", "fp8")},
              sorted({chosen, *others}))
    else:
        report["fp8"]["performance_plan"] = None
        check("fp8 dir: the performance mode runs on the FP8 pack", False, allowed)
    del engine
    (mm_root / "gating.json").write_text(json.dumps(report, indent=1, default=list) + "\n", encoding="utf-8")


def pixels(reference, item, png):
    from PIL import Image
    from zimage_consumer.engine import pixels_sha256
    expected = json.loads((Path(reference) / item / "manifest.json").read_text(encoding="utf-8"))
    expected = expected["tensors"]["image.rgb8"]["sha256"]
    with Image.open(png) as image:
        actual = pixels_sha256(image.convert("RGB"))
    check(f"{item}: {Path(png).name} pixels equal the reference", actual == expected,
          f"{actual[:16]} vs {expected[:16]}")


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {"gating": gating, "pixels": pixels}[command](*rest)
    sys.exit(1 if FAILED else 0)
