"""ConvRot's compiles across prompts of many caption lengths, through the engine
(docs/performance.md, "The first image pays the compile").

    python tools/prompt_graphs_check.py SNAPSHOT PROFILE OUT.jsonl [--sequence SPEC] [--vram 4] [--ram 6]

``--sequence``: comma-separated images, each ``TOKENS[@WIDTHxHEIGHT][sSEED]``: a prompt of
about TOKENS caption tokens (the chat template included, before the transformer's padding
to 32), made of the corpus's prompt words, each image a new prompt unless the same
TOKENS repeats with ``=`` (``54=`` reuses the last prompt of 54 tokens). Default: the
sequence of caption lengths of the user's report (0.2.0), then lengths up to 512.

``--thread``: every image on one worker thread, as the web server makes them.

``--warm``: the server's warm-up at start first (``Engine.warm_compiled``, on its own
thread), its state and dynamo's graphs on a first line; ``--overlap``: the first image is
asked for while the warm-up runs, and waits for it, as a request made then does.

One JSON line per image: the caption tokens (raw and padded), the planned compile keys
and seconds, the measured seconds, phases and steps, the graphs dynamo compiled during
the image (``torch._dynamo.utils.counters``: ``dynamo_graphs``; its ``recompiles`` counter
is not filled by PyTorch 2.15, so ``dynamo_recompiles`` stays 0 there), the compiled
blocks' compiles and their seconds, the streaming's disk and wait seconds, and the peak VRAM.
Prompts are not written: only their token counts. Run with
``TORCH_LOGS=recompiles,graph_breaks`` to see why dynamo compiled."""

import argparse
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# The user's report (0.2.0, laptop, 1024², 4 / 6 GiB): raw caption tokens in order;
# ``=`` repeats the previous prompt of that length.
REPORT = ("54,46,54,54=,54=,43s7,64s7,19,20,23,25,73,45,52,283,39,42,41,37,138,206,126,126=,224,226,56")
SPREAD = "300,17,500,90,200,33,450,128,64,256"


def words():
    data = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    prompts = data["prompts"]
    order = ["long_scene", "portrait", "landscape", "neon_sign", "product", "anime", "interior", "macro", "food"]
    return " ".join(prompts[name] for name in order).split()


def raw_tokens(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return len(tokenizer(text, max_length=512, truncation=True)["input_ids"])


def prompt_of(tokenizer, tokens, start, pool):
    """Words of ``pool`` from ``start`` (cyclically) until the caption has ``tokens``
    tokens (or the last count below it)."""
    chosen, best = [], None
    i = start
    while True:
        chosen.append(pool[i % len(pool)])
        i += 1
        n = raw_tokens(tokenizer, " ".join(chosen))
        if n > tokens:
            return best or " ".join(chosen)
        best = " ".join(chosen)
        if n == tokens:
            return best


def parse(spec):
    items = []
    for part in filter(None, spec.split(",")):
        repeat = part.endswith("=") or "=" in part
        part = part.replace("=", "")
        seed = 42
        if "s" in part:
            part, seed = part.split("s")
            seed = int(seed)
        size = (1024, 1024)
        if "@" in part:
            part, dims = part.split("@")
            size = tuple(int(v) for v in dims.split("x"))
        items.append({"tokens": int(part), "width": size[0], "height": size[1], "seed": seed, "repeat": repeat})
    return items


def counters():
    from torch._dynamo.utils import counters as c
    return {"unique_graphs": c["stats"]["unique_graphs"], "recompiles": sum(c["recompiles"].values())
            if "recompiles" in c else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sequence", default=REPORT + "," + SPREAD)
    parser.add_argument("--vram", type=float, default=4.0)
    parser.add_argument("--ram", type=float, default=6.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--thread", action="store_true",
                        help="make every image on one worker thread, as the web server does")
    parser.add_argument("--warm", action="store_true", help="the server's warm-up at start first")
    parser.add_argument("--overlap", action="store_true", help="the first image asked for during the warm-up")
    args = parser.parse_args()

    import torch
    from zimage_consumer import budget
    from zimage_consumer.engine import Engine, Request
    from zimage_consumer.runtime import ConsumerRuntime
    taken = {}
    take_report = ConsumerRuntime.take_report

    def keep_report(runtime):  # the runtime's own report of the image (its streaming, its compiles)
        taken["report"] = take_report(runtime)
        return taken["report"]

    ConsumerRuntime.take_report = keep_report
    engine = Engine(args.snapshot, args.profile)
    machine = engine.machine
    pool = words()
    worker = None
    if args.thread:
        from concurrent.futures import ThreadPoolExecutor
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="images")
    last = {}
    start = 0
    warming = None
    if args.warm:
        import threading
        warm_before = counters()
        warm_started = time.monotonic()
        warm_done = {}

        def warm():
            engine.warm_compiled()
            warm_done["s"] = time.monotonic() - warm_started

        warming = threading.Thread(target=warm, name="warm-up")
        warming.start()
        if args.overlap:
            while engine.warm_state.get("state") != "warming" and warming.is_alive():
                time.sleep(0.01)
        else:
            warming.join()
    with open(args.out, "a", encoding="utf-8") as out:
        def warm_line():
            warming.join()
            record = {"label": args.label, "warm": engine.warm_state, "warm_wall_s": round(warm_done["s"], 2),
                      "dynamo_graphs": counters()["unique_graphs"] - warm_before["unique_graphs"],
                      "overlap": args.overlap}
            out.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)

        if warming is not None and not args.overlap:
            warm_line()
        for index, item in enumerate(parse(args.sequence)):
            if item["repeat"] and item["tokens"] in last:
                prompt = last[item["tokens"]]
            else:
                prompt = prompt_of(engine.tokenizer, item["tokens"], start, pool)
                start += 7
            last[item["tokens"]] = prompt
            raw = raw_tokens(engine.tokenizer, prompt)
            request = Request(prompt, item["width"], item["height"], item["seed"], args.vram, args.ram, "performance")
            before = counters()
            blocks_before = engine.blocks.compiles if engine.blocks is not None else 0
            seconds_before = engine.blocks.seconds if engine.blocks is not None else 0.0
            torch.cuda.reset_peak_memory_stats()
            steps = []

            def progress(event):
                if event.get("phase") == "step":
                    steps.append(time.monotonic())

            started = time.monotonic()
            if worker is None:
                result = engine.generate(request, progress)
            else:
                result = worker.submit(engine.generate, request, progress).result()
            measured = time.monotonic() - started
            plan = result.plan
            after = counters()
            peak = torch.cuda.max_memory_reserved() + machine.context_bytes
            record = {"label": args.label, "index": index, "raw_tokens": raw, "caption_tokens": engine.caption_tokens(prompt),
                      "width": item["width"], "height": item["height"], "seed": item["seed"],
                      "new_prompt": not item["repeat"], "vram_gib": args.vram, "ram_gib": args.ram,
                      "profile": budget.profile_code(plan["profile"]),
                      "planned_compile": plan.get("compile", []), "predicted_compile_s": plan["seconds"].get("compile", 0.0),
                      "predicted_s": plan["seconds"]["total"], "measured_s": round(measured, 2),
                      "phases_s": result.seconds,
                      # Each step's seconds (from the transformer's start), to see where time goes.
                      "steps_s": [round(b - a, 2) for a, b in zip(steps, steps[1:])],
                      "dynamo_graphs": after["unique_graphs"] - before["unique_graphs"],
                      "dynamo_recompiles": after["recompiles"] - before["recompiles"],
                      "inductor_compiles": (engine.blocks.compiles if engine.blocks is not None else 0) - blocks_before,
                      "compile_s": round((engine.blocks.seconds if engine.blocks is not None else 0.0)
                                         - seconds_before, 2),
                      "io": {k: v for k, v in taken.get("report", {}).get("io", {}).items()
                             if k in ("disk_bytes", "disk_seconds", "wait_seconds", "units_synchronous")},
                      "vram_peak_gib": round(peak / 2**30, 2), "within_vram": peak <= args.vram * 2**30,
                      "rss_peak_gib": result.memory.get("process_rss_peak_GiB"),
                      "pixels_sha256": result.pixels_sha256}
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(json.dumps(record), flush=True)
            if warming is not None and args.overlap and index == 0:
                warm_line()


if __name__ == "__main__":
    main()
