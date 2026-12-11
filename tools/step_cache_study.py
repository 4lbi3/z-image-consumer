"""Quality of a fixed-schedule step cache (docs/step-cache.md).

``run``: images of corpus items under schedules, one runtime for all of them:
- ``full``: the 8 steps (exact; its images must equal the reference's);
- ``n7``, ``n6``: the scheduler's own 7- and 6-step schedules, the controls;
- ``skip:3`` or ``skip:3,5``: 8 steps, the main layers skipped at those (1-based)
  steps and their residual from the last full step reused (``StepCache``);
- ``nrskip:3``: the same, the two noise refiners skipped too.
Each schedule writes ``<out>/<schedule>/<item>/image.png``, and every image a line of
``<out>/runs.jsonl`` (its pixels' SHA-256, the bytes read, the stacks skipped).
A schedule may be repeated in the list (warm against cold): the later images go only
to ``runs.jsonl``.

``--drift``: with ``full``, the residual R of the main layers at every step, kept in
memory and reduced to numbers (``<out>/drift.jsonl``): its norm, its change from the
step before, and the teacher-forced error of reusing it: the final layer run on this
step's stack input + the residual of 1 or 2 steps before, against its real output
(the relative L2 of the velocity), for the main layers alone and with the noise
refiners' residual reused too.

``planner``: what a skipped step saves in the planner's time model (``budget``), and
the bytes it does not read, for a machine profile.

    python tools/step_cache_study.py run --items hanfu-512-s42 --schedules full skip:4 n7 --drift
    python tools/step_cache_study.py planner --machine logs/df11-laptop/profile.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

STEPS = 8


def corpus_items():
    corpus = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    seeds = {name: list(corpus["seeds"]) + corpus["extra_seeds"].get(name, []) for name in corpus["prompts"]}
    items = {}
    for name, prompt in corpus["prompts"].items():
        for resolution, (width, height) in corpus["resolutions"].items():
            for seed in seeds[name]:
                items[f"{name}-{resolution}-s{seed}"] = {"prompt": prompt, "width": width, "height": height,
                                                         "seed": seed}
    return items


def parse_schedule(text):
    """(steps, skipped 1-based steps, noise refiners skipped too)."""
    if text == "full":
        return STEPS, (), False
    if text.startswith("n") and text[1:].isdigit():
        return int(text[1:]), (), False
    kind, _, steps = text.partition(":")
    if kind not in ("skip", "nrskip") or not steps:
        raise ValueError(f"unknown schedule {text!r}")
    return STEPS, tuple(int(s) for s in steps.split(",")), kind == "nrskip"


def directory_name(text):
    return text.replace(":", "-").replace(",", "+")


class Drift:
    """The residual of the main layers at each step, reduced to numbers."""

    def __init__(self, runtime):
        model = runtime.transformer
        self.final = model.all_final_layer["2-1"]
        self.rows = []
        self.state = {}
        model.layers[0].register_forward_pre_hook(self.layers_in)
        model.noise_refiner[0].register_forward_pre_hook(self.refiners_in)
        model.noise_refiner[-1].register_forward_hook(self.refiners_out)
        self.final.register_forward_pre_hook(self.final_in, with_kwargs=True)
        self.history = []  # per step: (stack residual, noise refiner residual), float32 on the GPU
        self.active = False  # only for the full 8 steps, without a step cache

    def begin(self, item, active):
        self.item, self.history, self.state, self.active = item, [], {"step": 0}, active

    def refiners_in(self, module, args):
        if self.active:
            self.state["nr_in"] = args[0]

    def refiners_out(self, module, args, output):
        if self.active:
            self.state["nr_residual"] = output.float() - self.state.pop("nr_in").float()

    def layers_in(self, module, args):
        if self.active:
            self.state["in"] = args[0]

    def final_in(self, module, args, kwargs):
        if not self.active:
            return
        from diffusers.models.transformers.transformer_z_image import FinalLayer
        from zimage_consumer.runtime import apply_residual
        stack_in, out = self.state.pop("in"), args[0]
        c = kwargs["c"]
        residual = out.float() - stack_in.float()
        nr_residual = self.state.pop("nr_residual")
        tokens = nr_residual.shape[1]
        assert stack_in.shape[0] == 1 and tokens <= stack_in.shape[1]

        def velocity(x):
            return FinalLayer.forward(module, x, c=c).float()

        real = velocity(out)
        self.state["step"] = step = self.state.get("step", 0) + 1
        row = {"item": self.item, "step": step, "tokens": stack_in.shape[1], "image_tokens": tokens,
               "residual_over_input": (residual.norm() / stack_in.float().norm()).item(),
               "nr_residual_over_input": (nr_residual.norm() / (stack_in[:, :tokens].float() - nr_residual).norm()).item()}
        for lag in (1, 2):
            if len(self.history) < lag:
                continue
            old, old_nr = self.history[-lag]
            row[f"residual_change_lag{lag}"] = ((residual - old).norm() / old.norm()).item()
            row[f"residual_cosine_lag{lag}"] = torch.nn.functional.cosine_similarity(
                residual.flatten(), old.flatten(), dim=0).item()
            # Teacher-forced: this step's own input, an old residual.
            reused = velocity(apply_residual(stack_in, old))
            row[f"velocity_error_lag{lag}"] = ((reused - real).norm() / real.norm()).item()
            # Noise refiners skipped too: their input this step plus their old residual.
            shifted = stack_in.float().clone()
            shifted[:, :tokens] += old_nr - nr_residual
            reused = velocity(apply_residual(shifted.to(stack_in.dtype), old))
            row[f"velocity_error_nr_lag{lag}"] = ((reused - real).norm() / real.norm()).item()
        self.history.append((residual, nr_residual))
        self.history = self.history[-2:]
        self.rows.append(row)


def build(args):
    from zimage_consumer.runtime import ConsumerRuntime
    runtime = ConsumerRuntime(args.snapshot, vram_budget_gib=args.vram, io="direct", ram_cache_gib=args.ram_cache,
                              prompt_cache_entries=args.prompt_cache_entries, vae_tiling="exact",
                              cache_policy="dit-first", context_bytes=None)
    runtime.pipeline.set_progress_bar_config(disable=True)
    return runtime


def generate(runtime, item, steps):
    with torch.inference_mode():
        return runtime.pipeline(prompt=item["prompt"], height=item["height"], width=item["width"],
                                num_inference_steps=steps, guidance_scale=0.0,
                                generator=torch.Generator("cuda").manual_seed(item["seed"])).images[0]


def run(args):
    items = corpus_items()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runtime = build(args)
    drift = Drift(runtime) if args.drift else None
    seen = set()
    with open(out / "runs.jsonl", "a", encoding="utf-8") as log:
        for schedule in args.schedules:
            steps, skipped, noise_refiners = parse_schedule(schedule)
            runtime.set_step_cache(skipped, noise_refiners=noise_refiners)
            for item_id in args.items:
                item = items[item_id]
                if drift is not None:
                    drift.begin(item_id, schedule == "full")
                started = time.perf_counter()
                image = generate(runtime, item, steps)
                seconds = time.perf_counter() - started
                report = runtime.take_report()
                pixels = np.asarray(image.convert("RGB"))
                key = (schedule, item_id)
                occurrence = sum(1 for k in seen if k[:2] == key)
                seen.add(key + (occurrence,))
                if occurrence == 0:
                    target = out / directory_name(schedule) / item_id
                    target.mkdir(parents=True, exist_ok=True)
                    image.save(target / "image.png")
                transformer = next((p for p in report["phases"] if p["phase"] == "transformer"), {})
                record = {"schedule": schedule, "item": item_id, "occurrence": occurrence, "steps": steps,
                          "skipped": list(skipped), "noise_refiners": noise_refiners,
                          "seconds": round(seconds, 2),
                          "pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                          "io": report["io"], "prompt_cache": [p.get("prompt_cache") for p in report["phases"]
                                                               if p["phase"] == "text"],
                          "ram_cache_MiB": report["ram_cache_MiB"],
                          "resident_blocks": transformer.get("resident_blocks"),
                          "slots": transformer.get("slots"), "step_cache": transformer.get("step_cache"),
                          "refiner_hits": transformer.get("refiner_hits")}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(f"{schedule} {item_id}#{occurrence}: {seconds:.1f} s, "
                      f"h2d {report['io']['h2d_bytes'] / 1e9:.2f} GB, disk {report['io']['disk_bytes'] / 1e9:.2f} GB, "
                      f"units {report['io']['units_streamed']}, sha {record['pixels_sha256'][:12]}", flush=True)
    if drift is not None:
        with open(out / "drift.jsonl", "a", encoding="utf-8") as handle:
            for row in drift.rows:
                handle.write(json.dumps(row) + "\n")
    runtime.close()


def planner(args):
    """Per size and budget, in the planner's model (``budget``): the steps 2 to 8 through
    the streaming simulation with and without skipped steps, and the bytes not read."""
    from zimage_consumer import budget
    sys.path.insert(0, str(REPO / "tests"))
    import synthetic
    inventory = synthetic.inventory()
    machine = budget.Machine.load(args.machine)
    rows = []
    for width, height, vram, ram in args.cases:
        result = budget.plan(inventory, machine, width, height, vram, ram)
        layout, runtime = result["layout"], result["runtime"]
        count = len(inventory.dit)
        resident = {inventory.dit[i].name for i in budget.spread_order(count)[:layout["resident_blocks"]]}
        priority = budget.cache_priority(inventory.dit, inventory.refiners, inventory.vae, inventory.base,
                                         inventory.text, runtime["dit_cache_blocks"])
        cached = {u.name for u in budget.fill_cache(priority, runtime["ram_cache_gib"] * 2**30)}
        block = machine.block_seconds(layout["tokens"])

        def step(skip, noise_refiners):
            units = []
            for index, item in enumerate(inventory.dit):
                refiner = item.name.startswith("dit.noise_refiner.")
                if skip and (not refiner or noise_refiners):
                    continue
                kind = "resident" if item.name in resident else ("cache" if item.name in cached else "disk")
                units.append((kind, item.host_bytes, block + machine.dequant_seconds(item), index == 1))
            return units

        def steps(skipped, noise_refiners=False):
            units = []
            for number in range(2, STEPS + 1):
                units += step(number in skipped, noise_refiners)
            extra = (STEPS - 1) * machine.step_extra_s
            return budget.simulate(units, layout["slots"], machine)[-1] + extra

        full = steps(())
        streamed = [u for u in inventory.dit if u.name not in resident]
        layers = [u for u in streamed if not u.name.startswith("dit.noise_refiner.")]
        row = {"size": f"{width}x{height}", "vram_gib": vram, "ram_gib": ram,
               "plan_total_s": result["seconds"]["total"], "plan_step_s": result["seconds"]["step"],
               "bound": result["bound"], "resident_blocks": layout["resident_blocks"], "slots": layout["slots"],
               "cached_dit_blocks": layout["cached_dit_blocks"], "block_compute_s": round(block, 4),
               "steps_2_to_8_s": round(full, 2),
               "h2d_bytes_not_read_per_skip": sum(u.host_bytes for u in layers),
               "disk_bytes_not_read_per_skip": sum(u.host_bytes for u in layers if u.name not in cached),
               "saving_s": {}}
        for skipped in ((5,), (6,), (7,), (5, 7), (6, 7), (4, 6), (4, 6, 7)):
            for noise_refiners in (False, True):
                name = ("nrskip:" if noise_refiners else "skip:") + ",".join(map(str, skipped))
                row["saving_s"][name] = round(full - steps(skipped, noise_refiners), 3)
        rows.append(row)
        print(json.dumps(row))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def report(args):
    """PSNR, SSIM and pixels > 16 of every schedule's images against the reference, the
    drift rows reduced per step, and the per-image records of ``runs.jsonl``."""
    import quality
    reference = Path(args.reference)
    rows = []
    sources = [(d.name, d) for root in map(Path, args.roots) for d in sorted(root.iterdir())
               if d.is_dir() and any(d.glob("*/image.png"))]
    sources += [(f"fp8:{Path(d).name}", Path(d)) for d in args.fp8]
    for name, directory in sources:
        for path in sorted(directory.glob("*/image.png")):
            if args.items and path.parent.name not in args.items:
                continue
            ref = reference / path.parent.name / "image.png"
            if not ref.exists():
                continue
            a, b = quality.load(ref), quality.load(path)
            rows.append({"schedule": name, "item": path.parent.name, "size": f"{a.shape[1]}x{a.shape[0]}",
                         "identical": a.shape == b.shape and bool((a == b).all()), **quality.measure(a, b)})
    drift = []
    for root in map(Path, args.roots):
        if (root / "drift.jsonl").exists():
            drift += [json.loads(line) for line in (root / "drift.jsonl").read_text(encoding="utf-8").splitlines()]
    runs = []
    for root in map(Path, args.roots):
        if (root / "runs.jsonl").exists():
            runs += [json.loads(line) for line in (root / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    Path(args.json).write_text(json.dumps({"quality": rows, "drift": drift, "runs": runs}, indent=1),
                               encoding="utf-8")
    by = {}
    for row in rows:
        by.setdefault(row["schedule"], []).append(row)
    for name, group in by.items():
        finite = [r["psnr_db"] for r in group if r["psnr_db"] != float("inf")]
        print(f"{name:>14}: n={len(group):2d} PSNR {sum(finite) / max(1, len(finite)):6.2f} "
              f"SSIM {sum(r['ssim'] for r in group) / len(group):.4f} "
              f">16 {sum(r['share_over_16'] for r in group) / len(group):.4f} identical {sum(r['identical'] for r in group)}")


def sheet(args):
    """Columns of images (label=directory), one row per item, scaled to ``--height``;
    with ``--crop`` (item:fx:fy:size) a native-resolution crop of each instead."""
    from PIL import Image, ImageDraw
    columns = [c.split("=", 1) for c in args.columns]
    crops = {c.split(":")[0]: tuple(float(v) for v in c.split(":")[1:]) for c in args.crop or []}
    tiles = []
    for item in args.items:
        row = []
        for label, directory in columns:
            image = Image.open(Path(directory) / item / "image.png").convert("RGB")
            if item in crops:
                fx, fy, size = crops[item]
                x, y = int(fx * image.width), int(fy * image.height)
                image = image.crop((x, y, x + int(size), y + int(size)))
            image = image.resize((round(image.width * args.height / image.height), args.height), Image.LANCZOS)
            row.append(image)
        tiles.append(row)
    width = max(sum(t.width for t in row) + 8 * (len(row) - 1) for row in tiles)
    sheet = Image.new("RGB", (width, 24 + sum(args.height + 8 for _ in tiles)), "white")
    draw = ImageDraw.Draw(sheet)
    x = 0
    for (label, _), tile in zip(columns, tiles[0]):
        draw.text((x + 4, 6), label, fill="black")
        x += tile.width + 8
    y = 24
    for row in tiles:
        x = 0
        for tile in row:
            sheet.paste(tile, (x, y))
            x += tile.width + 8
        y += args.height + 8
    sheet.save(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--snapshot", default="models/Z-Image-Turbo")
    r.add_argument("--out", default="runs/step-cache")
    r.add_argument("--items", nargs="+", required=True)
    r.add_argument("--schedules", nargs="+", required=True)
    r.add_argument("--drift", action="store_true")
    r.add_argument("--vram", type=float, default=11.0)
    r.add_argument("--ram-cache", type=float, default=24.0)
    r.add_argument("--prompt-cache-entries", type=int, default=64)
    p = sub.add_parser("planner")
    p.add_argument("--machine", required=True)
    p.add_argument("--json")
    p.add_argument("--cases", type=lambda s: tuple(float(v) if "." in v else int(v) for v in s.split(",")),
                   nargs="+", default=[(512, 512, 5.5, 8.0), (1024, 1024, 5.5, 8.0), (1024, 1024, 5.5, 4.0)])
    q = sub.add_parser("report")
    q.add_argument("roots", nargs="+")
    q.add_argument("--reference", default="runs/reference-group")
    q.add_argument("--fp8", nargs="*", default=[])
    q.add_argument("--items", nargs="*")
    q.add_argument("--json", required=True)
    g = sub.add_parser("sheet")
    g.add_argument("--items", nargs="+", required=True)
    g.add_argument("--columns", nargs="+", required=True, help="label=directory")
    g.add_argument("--crop", nargs="*", help="item:fx:fy:size")
    g.add_argument("--height", type=int, default=320)
    g.add_argument("--out", required=True)
    args = parser.parse_args()
    {"run": run, "planner": planner, "report": report, "sheet": sheet}[args.command](args)


if __name__ == "__main__":
    main()
