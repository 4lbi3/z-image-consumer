"""Command line: ``python -m zimage_consumer check|generate|serve``.

    check             can this computer run it (GPU architecture, bf16, disk)? Before the download.
    generate PROMPT   plan and run images, save them as PNG (several prompts and seeds:
                      run in groups that read the weights once, docs/multi-image.md)
    serve             the local web UI (http://127.0.0.1:7860); it also downloads the models
    models            the models: list, install, verify, compile (docs/models.md)

``generate`` needs the weights and a profile of this machine (``tools/calibrate.py``);
``serve`` starts without them and installs them from the page. Without ``--vram`` and
``--ram`` the budgets are what the GPU and the RAM have free now, less a margin.
"""

import argparse
import contextlib
from pathlib import Path
import sys
import time

from . import img2img


def _common(parser):
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"), help="the weights")
    parser.add_argument("--machine", type=Path, default=Path("profile.json"),
                        help="machine profile from tools/calibrate.py")
    parser.add_argument("--fp8-dir", type=Path, help="FP8 weights for the performance mode (default: SNAPSHOT-fp8)")
    parser.add_argument("--lossless-dir", type=Path,
                        help="compressed weights, exact (tools/convert_lossless.py; default: SNAPSHOT-lossless): "
                             "the planner uses them for an image when they are faster")
    parser.add_argument("--no-lossless", action="store_true", help="use the bf16 weights only")
    parser.add_argument("--convrot-dir", type=Path,
                        help="ConvRot int8 transformer for the performance mode, run compiled once Triton is "
                             "checked (default: SNAPSHOT-convrot)")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="where the PNGs go")
    parser.add_argument("--prompt-cache-entries", type=int, default=16,
                        help="text encoder outputs kept in memory (exact; 0: off)")


def _size(text):
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}")
    return width, height


def _engine(args):
    from .engine import Engine
    for path, what in ((args.snapshot, "weights (tools/fetch_weights.py)"),
                       (args.machine, "machine profile (tools/calibrate.py)")):
        if not path.exists():
            sys.exit(f"{path} not found: the {what}")
    return Engine(args.snapshot, args.machine, fp8_dir=args.fp8_dir, prompt_cache_entries=args.prompt_cache_entries,
                  lossless_dir=args.lossless_dir, lossless=not args.no_lossless, convrot_dir=args.convrot_dir)


def performance_note(engine):
    """What to say when the performance mode has no lossy transformer here (no FP8 one,
    and no ConvRot that Triton lets it use); None when it has one."""
    if engine.allowed is not None:
        lossy = engine.allowed.get("dit", set()) & {"fp8", "convrot"}
    else:
        lossy = {kind for kind, weights in (("fp8", engine.fp8), ("convrot", engine.convrot)) if weights is not None}
    if lossy:
        return None
    why = ("ConvRot is installed but cannot run here yet (install and check Triton in the Models panel, then "
           "restart)" if engine.convrot is not None else "neither ConvRot nor the FP8 transformer is installed")
    return (f"{why}: the performance mode can only choose the step cache and the tiled decode, with the exact "
            "weights (docs/performance.md)")


def generate(args):
    from . import budget
    from .engine import Cancelled, Request
    prompts = list(args.prompt or [])
    for path in args.prompt_file or []:
        prompts.append(path.read_text(encoding="utf-8").strip())
    if not prompts or not all(prompts):
        sys.exit("give a prompt, or --prompt-file")
    engine = _engine(args)
    defaults = engine.defaults()
    vram = args.vram if args.vram is not None else defaults["vram_gib"]
    ram = args.ram if args.ram is not None else defaults["ram_gib"]
    note = performance_note(engine) if args.mode == "performance" else None
    if note:
        print(note, flush=True)
    try:
        source = img2img.open_image(args.image) if args.image else None
        width, height = args.size or (img2img.fit_size(*source.size) if source else (1024, 1024))
        # The size is checked before the image is made to it.
        Request(prompts[0], width, height, args.seed[0], vram, ram, args.mode, strength=args.strength).check()
        image = img2img.prepare(source, width, height) if source else None
        # Every prompt with every seed.
        requests = [Request(prompt, width, height, seed, vram, ram, args.mode, image, args.strength).check()
                    for prompt in prompts for seed in args.seed]
    except (ValueError, OSError) as error:
        sys.exit(str(error))
    try:
        # The admission (Engine._admitted) chooses the group and plans it, as each image
        # is admitted again when it starts: what --plan-only prints is what would run.
        size = engine.group_size(requests, args.group or budget.MAX_GROUP)
        if args.plan_only:
            groups = budget.group_sizes(len(requests), size)  # the run's own chunks (below)
            print(budget.format_plan(engine.plan_group(requests[:groups[0]])))
            if len(requests) > 1:
                print(f"  {len(requests)} images in groups of {', '.join(str(g) for g in groups)}")
            return
    except budget.Infeasible as error:
        sys.exit(f"does not fit: {error.reason}")
    remaining = requests
    while remaining:
        chunk = remaining[:budget.group_sizes(len(remaining), size)[0]]
        started = time.monotonic()

        def progress(event, chunk=chunk, started=started):
            phase = event["phase"]
            if phase == "plan":
                print(budget.format_plan(event["plan"]), flush=True)
            elif phase == "step" and event.get("image", 0) == event.get("images", 1) - 1:
                what = f" of {len(chunk)} images" if len(chunk) > 1 else ""
                print(f"\r  step {event['step']}/{event['steps']}{what}  {time.monotonic() - started:6.1f} s",
                      end="", flush=True)
            elif phase == "decode":
                print("\n  decoding", flush=True)
            elif phase == "retry":
                print(f"\n  ConvRot failed here ({event['reason']}): planned again without it", flush=True)
            elif phase in ("load", "encode"):
                what = "the prompt" if len(chunk) == 1 else "the prompts"
                print(f"  {'building the runtime' if phase == 'load' else 'encoding ' + what}", flush=True)

        try:
            if len(chunk) == 1:
                results = [engine.generate(chunk[0], progress)]
            else:
                results = engine.generate_group(chunk, progress)
        except budget.Infeasible as error:
            if len(chunk) == 1:
                sys.exit(f"does not fit: {error.reason}")
            # The memory free changed since the group was chosen (RAM held by the process,
            # VRAM taken by another program): choose again among smaller groups.
            try:
                size = engine.group_size(remaining, len(chunk) - 1)
            except budget.Infeasible as again:
                sys.exit(f"does not fit: {again.reason}")
            print(f"  a group of {len(chunk)} no longer fits ({error.reason}): groups of {size}", flush=True)
            continue
        except Cancelled:
            sys.exit("cancelled")
        remaining = remaining[len(chunk):]
        for result in results:
            path = result.save(args.out)
            s = result.seconds
            group = f" (group of {s['images']}, {s['per_image']:.1f} s per image)" if s.get("images", 1) > 1 else ""
            print(f"{path}  {s['total']:.1f} s (predicted {result.plan['seconds']['total']:.0f} s){group}  "
                  f"{'exact' if result.exact else 'not exact'}  pixels {result.pixels_sha256[:16]}", flush=True)


def check(args):
    from . import check as checks
    found = checks.run(args.snapshot, disk=not args.no_disk)
    print(checks.report(found))
    sys.exit(0 if found.ok else 1)


def custom_layout(args):
    """The options that point the engine outside the model manager's layout: the manager
    installs into SNAPSHOT's directory as ``models.SNAPSHOT`` and its -fp8, -lossless and
    -convrot siblings (docs/models.md), and nowhere else."""
    from . import models

    def same(a, b):
        return Path(a).resolve() == Path(b).resolve()

    found = []
    if args.snapshot.name != models.SNAPSHOT:
        found.append(f"--snapshot {args.snapshot}")
    for option, suffix in (("fp8_dir", "-fp8"), ("lossless_dir", "-lossless"), ("convrot_dir", "-convrot")):
        value = getattr(args, option, None)
        if value is not None and not same(value, str(args.snapshot) + suffix):
            found.append(f"--{option.replace('_', '-')} {value}")
    return found


def serve(args):
    from .downloads import Manager
    from .models import base_ready
    from .server import serve as run

    def can_build():
        return base_ready(args.snapshot) and args.machine.exists()

    custom = custom_layout(args)
    if custom:
        # The downloads would go where the engine does not look, and the page would wait
        # in setup mode for ever: without the manager, the weights must be where told.
        print(f"z-image-consumer: the Models panel is off: {', '.join(custom)} point outside the layout the "
              f"model manager installs into ({args.snapshot.parent / 'Z-Image-Turbo'} and its -fp8, -lossless "
              "and -convrot siblings, docs/models.md)", flush=True)
        if not can_build():
            sys.exit(f"the base files ({args.snapshot}) or the machine profile ({args.machine}) are missing, and "
                     "the page cannot install them with these options: start without them, or install the models "
                     "where they point (docs/models.md)")
        manager = None
    else:
        manager = Manager(args.snapshot.parent, profile=args.machine)
    run(lambda: _engine(args), args.host, args.port, args.out, open_browser=args.open, manager=manager,
        can_build=can_build)


def models_command(args):
    from .downloads import Manager
    from .downloads import stopped_on_exit
    manager = Manager(args.models, profile=args.machine)
    # Whatever ends the command (its end, an error, sys.exit, Ctrl+C, SIGTERM, the window
    # closed): the manager's task and every process it started stopped, as the server's.
    try:
        with stopped_on_exit(manager.shutdown):
            _models_command(manager, args)
    except KeyboardInterrupt:  # Ctrl+C, SIGTERM, SIGHUP: the task cancelled, nothing after it run
        sys.exit(130)


def _models_command(manager, args):
    from . import models
    if args.action == "list":
        summary = manager.registry.summary()
        for state in summary["components"]:
            print(f"{state['id']:22} {state['state']:10} {state['disk_bytes'] / models.GB:5.1f} GB  "
                  f"{state['source']}")
        for name, pack in summary["packs"].items():
            todo = ", ".join(pack["plan"]) or "nothing"
            print(f"{name} mode: {'ready' if pack['ready'] else 'not ready'}; to install: {todo} "
                  f"({pack['download_bytes'] / models.GB:.1f} GB to download)")
        return
    if args.action == "compile":
        failed = _run_task(manager, manager.precompile)
        if failed:
            sys.exit(failed)
        return
    performance = args.action == "install" and args.target in ("pack:performance", "transformer-convrot")
    # Every install or verify ends in the compile's readiness, whatever its result: done,
    # failed, refused, or nothing to do (installed before: ``NothingToDo``). The component
    # installed last, now or before, may be the compile's last need (the text encoder,
    # 0.2.0's external review 6), and a failed install may have installed it before its own
    # failure (the FP8 conversion after the bf16 encoder). A repeated install exited at
    # "already installed" and never asked (external review 7).
    failed = _run_task(manager, manager.install if args.action == "install" else manager.verify, args.target)
    if manager.compile_ready():
        # Always asked when it can run: this process has not initialised CUDA, so its
        # reading of the record cannot see another GPU (precompile.device); the
        # compile's subprocess can, and answers "already" when there is nothing to do
        # (0.2.0's external review 5). The one the install queued is the same task.
        print("Compiling ConvRot's blocks for this GPU, so that the first image does not (about a minute):")
        compile_failed = _run_task(manager, manager.precompile)
        failed = failed or compile_failed
    elif performance and manager.registry.available("transformer-convrot"):
        print("ConvRot is installed, not compiled yet: " + "; ".join(manager.compile_blockers()) + ". The page's "
              "Models panel compiles it once it can; or then run: python -m zimage_consumer models compile")
    if failed:
        sys.exit(failed)


def _run_task(manager, ask, *arguments):
    """Ask for a task and show its progress until it ends. Returns None when it is done or
    had nothing to do (``NothingToDo``), else what went wrong: refused (an OSError asking
    included), failed or cancelled. Exits at once on an argument that names no target
    (ValueError). Ctrl+C,
    SIGTERM or SIGHUP cancel the task, wait for its end and are raised again: the command
    stops there, nothing after the task runs (stopped_on_exit)."""
    from . import models
    from .downloads import NothingToDo, Refused
    try:
        task = ask(*arguments)
    except NothingToDo as nothing:
        print(nothing)
        return None
    except Refused as error:
        print(error)
        return str(error)
    except OSError as error:  # the disk not readable (its free space, a file's size): failed, not stopped
        print(error)
        return f"{type(error).__name__}: {error}"
    except ValueError as error:
        sys.exit(str(error))
    try:
        while not manager.wait(task, timeout=1.0):
            state = task.state()
            done, total = state["done_bytes"], state["total_bytes"]
            speed = f"  {state['speed_Bps'] / 1e6:.0f} MB/s" if state["speed_Bps"] else ""
            if state["phase"] == "compile":
                estimate = f" of about {state['estimate_s']:.0f} s" if state["estimate_s"] else ""
                print(f"\r  compiling {state['compile_elapsed'] or 0:.0f} s{estimate}   ", end="", flush=True)
                continue
            print(f"\r  {state['component'] or ''} {state['phase'] or ''} "
                  f"{done / models.GB:.2f}/{total / models.GB:.2f} GB{speed}   ", end="", flush=True)
    except KeyboardInterrupt:
        manager.cancel(task.id)
        manager.wait(task)
        with contextlib.suppress(OSError):  # the terminal closed (SIGHUP)
            print(f"\n{task.status}")
        raise
    print()
    if task.status != "done":
        return f"{task.status}: {task.error or ''}"
    print(task.note or "done")
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zimage_consumer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    c = commands.add_parser("check", help="can this computer run it? (before downloading the weights)")
    c.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"),
                   help="where the weights go (its disk is checked)")
    c.add_argument("--no-disk", action="store_true",
                   help="the GPU only: the page checks the disk before each download (docs/models.md)")
    c.set_defaults(run=check)

    g = commands.add_parser("generate", help="plan and run images")
    g.add_argument("prompt", nargs="*", help="the prompt (or --prompt-file); several: one image per prompt and seed")
    g.add_argument("--prompt-file", type=Path, nargs="+", help="read a prompt from each of these UTF-8 files")
    g.add_argument("--size", type=_size, help="WIDTHxHEIGHT, multiples of 16 (default 1024x1024; "
                   "with --image, the image's proportions and its size up to one megapixel)")
    g.add_argument("--image", type=Path, help="image to image: start from this image (cropped to the size's proportions)")
    g.add_argument("--strength", type=float, default=img2img.STRENGTH,
                   help="with --image, how much may change: above 0, at most 1 (default %(default)s); the steps that "
                        "run are strength x 8, rounded up")
    g.add_argument("--seed", type=int, nargs="+", default=[42], help="one image per seed (and prompt)")
    g.add_argument("--group", type=int, default=0,
                   help="most images run together, reading the weights once (0: the planner chooses, up to "
                        "8; 1: one at a time). See docs/multi-image.md")
    g.add_argument("--vram", type=float, help="GiB of VRAM for the whole process, CUDA context included")
    g.add_argument("--ram", type=float, help="GiB of RAM for the whole process")
    g.add_argument("--mode", choices=["exact", "performance"], default="exact",
                   help="exact: the original's bits; performance: ConvRot (with Triton) or FP8 weights, the step "
                        "cache and the tiled decode, when they save time (docs/performance.md)")
    g.add_argument("--plan-only", action="store_true", help="print the plan of the first group and stop")
    _common(g)
    g.set_defaults(run=generate)

    s = commands.add_parser("serve", help="the local web UI")
    s.add_argument("--host", default="127.0.0.1",
                   help="address to listen on (default: this computer only)")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--open", action="store_true", help="open the page in the browser")
    _common(s)
    s.set_defaults(run=serve)

    m = commands.add_parser("models", help="the models: list, install, verify or compile (docs/models.md)")
    m.add_argument("action", choices=["list", "install", "verify", "compile"])
    m.add_argument("target", nargs="?", help="a component id, or pack:exact / pack:performance")
    m.add_argument("--models", type=Path, default=Path("models"), help="the models directory")
    m.add_argument("--machine", type=Path, default=Path("profile.json"),
                   help="machine profile from tools/calibrate.py (the one serve uses: the compile plans with it)")
    m.set_defaults(run=models_command)

    args = parser.parse_args(argv)
    if args.command == "models" and args.action not in ("list", "compile") and not args.target:
        parser.error("install and verify need a target")
    args.run(args)


if __name__ == "__main__":
    main()
