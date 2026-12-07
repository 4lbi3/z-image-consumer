"""The external review's runtime checks on the GPU, in one process (docs/evidence/external-fixes).

1. Exact mode with the DF11 transformer: a read error injected while the transformer
   phase starts (on its base block, then on a later resident block). After each, the
   weight-loader threads and this process's CUDA memory are back where they were.
2. Then hanfu-1024-s42 in exact mode in the same process: with DF11, then with bf16.
3. Performance mode with ConvRot and another transformer installed (bf16): a failure
   injected into ConvRot's compiled function when it first runs. The engine turns ConvRot
   off and makes the image again without it (progress phase ``retry``).

Usage: gpu_check.py MODELS PROFILE PERF_MODELS PERF_PROFILE
       gpu_check.py --errors-only MODELS PROFILE   (check 1 alone)
  MODELS: the models directory with Z-Image-Turbo and its -lossless copy (read only)
  PERF_MODELS: a models directory with Z-Image-Turbo, Z-Image-Turbo-convrot and a
  passing Triton check (the manager's record), PERF_PROFILE a profile with ConvRot measured.
Prints one JSON object per check; paths are not printed."""

import gc
import json
from pathlib import Path
import sys
import threading

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from zimage_consumer import compiled, streaming  # noqa: E402
from zimage_consumer.engine import Engine, Request  # noqa: E402

PROMPT = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))["prompts"]["hanfu"]
EXACT = "1f2f553fe7cf69128a5dd052f19d19cbc65e2040adac5d201efe77f14222778a"
GiB = 2**30


def say(**fields):
    print(json.dumps(fields), flush=True)


def loaders():
    return sum(t.name == "weight-loader" and t.is_alive() for t in threading.enumerate())


def cuda():
    return {"allocated_MiB": torch.cuda.memory_allocated() // 2**20, "reserved_MiB": torch.cuda.memory_reserved() // 2**20}


def hanfu(mode):
    return Request(PROMPT, 1024, 1024, 42, 5.5, 8.0, mode)


def summary(result, events=()):
    return {"dit": result.plan["profile"]["dit"], "profile": result.plan["profile"], "exact": result.exact,
            "pixels": result.pixels_sha256[:16], "pixels_exact": result.pixels_sha256 == EXACT,
            "seconds": result.seconds["total"], "memory": result.memory,
            "phases": [e["phase"] for e in events if e["phase"] == "retry"],
            "convrot_fallback": result.plan.get("convrot_fallback")}


class Injected(OSError):
    pass


def inject_start_error(which):
    """streaming.Engine.load_resident fails on the transformer's base (``base``) or on its
    third resident block (``resident``), once."""
    real = streaming.Engine.load_resident
    seen = {"residents": 0, "done": False}

    def load_resident(self, unit, *args, **kwargs):
        if not seen["done"]:
            if which == "base" and unit.name == "dit.base":
                seen["done"] = True
                raise Injected(5, "read error on dit.base (injected)")
            if which == "resident" and unit.name.startswith(("dit.layers.", "dit.noise_refiner.")):
                seen["residents"] += 1
                if seen["residents"] == 3:
                    seen["done"] = True
                    raise Injected(5, f"read error on {unit.name} (injected)")
        return real(self, unit, *args, **kwargs)

    streaming.Engine.load_resident = load_resident
    return lambda: setattr(streaming.Engine, "load_resident", real)


def exact_checks(models, profile, errors_only=False):
    snapshot = Path(models) / "Z-Image-Turbo"
    start = {"loaders": loaders(), **cuda()}
    say(check="start", **start)
    engine = Engine(snapshot, profile)
    for which in ("base", "resident"):
        restore = inject_start_error(which)
        events, failure = [], None
        try:
            engine.generate(hanfu("exact"), events.append)
        except Injected as error:
            failure = str(error)  # the traceback, which holds the pipeline's tensors, ends here
        finally:
            restore()
        gc.collect()
        plan = next((e["plan"] for e in events if e["phase"] == "plan"), {})
        say(check=f"df11 start error on {which}", error=failure, planned_dit=plan.get("profile", {}).get("dit"),
            loaders=loaders(), loaders_at_start=start["loaders"], runtime_dropped=engine.runtime is None, **cuda())
    if errors_only:
        return
    result = engine.generate(hanfu("exact"))
    say(check="exact after the errors, DF11", loaders=loaders(), **summary(result))
    engine.drop_runtime()
    say(check="DF11 runtime dropped", loaders=loaders(), **cuda())
    engine = Engine(snapshot, profile, lossless=False)
    result = engine.generate(hanfu("exact"))
    say(check="exact after the errors, bf16", loaders=loaders(), **summary(result))
    engine.drop_runtime()
    say(check="bf16 runtime dropped", loaders=loaders(), **cuda())


def convrot_retry(perf_models, perf_profile):
    snapshot = Path(perf_models) / "Z-Image-Turbo"
    engine = Engine(snapshot, perf_profile)
    say(check="performance engine", allowed_dit=sorted(engine.allowed["dit"]))
    real = compiled.CompiledBlocks._compile
    state = {"failed": False}

    def compile_then_fail_once(self, block):
        real(self, block)
        function = self.function

        def first_call_fails(*args, **kwargs):
            if not state["failed"]:
                state["failed"] = True
                raise RuntimeError("triton: launch failed (injected)")
            return function(*args, **kwargs)

        self.function = first_call_fails

    compiled.CompiledBlocks._compile = compile_then_fail_once
    events = []
    try:
        result = engine.generate(hanfu("performance"), events.append)
    finally:
        compiled.CompiledBlocks._compile = real
    plans = [e["plan"]["profile"] for e in events if e["phase"] == "plan"]
    say(check="ConvRot failure with bf16 installed", planned=plans, convrot_error=engine.convrot_error,
        allowed_dit_after=sorted(engine.allowed["dit"]), loaders=loaders(), **summary(result, events))
    engine.drop_runtime()


if __name__ == "__main__":
    if sys.argv[1] == "--errors-only":  # the start errors alone (to run on the code before the fix)
        exact_checks(sys.argv[2], sys.argv[3], errors_only=True)
        sys.exit()
    models, profile, perf_models, perf_profile = sys.argv[1:5]
    exact_checks(models, profile)
    convrot_retry(perf_models, perf_profile)
