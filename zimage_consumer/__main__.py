"""Command line: ``python -m zimage_consumer check|generate|serve``.

    check             can this computer run it (GPU architecture, bf16, disk)? Before the download.
    generate PROMPT   plan and run images, save them as PNG
    serve             the local web UI (http://127.0.0.1:7860)

Both need the weights (``tools/fetch_weights.py``) and a profile of this machine
(``tools/calibrate.py``). Without ``--vram`` and ``--ram`` the budgets are what the
GPU and the RAM have free now, less a margin.
"""

import argparse
from pathlib import Path
import sys
import time


def _common(parser):
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"), help="the weights")
    parser.add_argument("--machine", type=Path, default=Path("profile.json"),
                        help="machine profile from tools/calibrate.py")
    parser.add_argument("--fp8-dir", type=Path, help="FP8 weights for the performance mode (default: SNAPSHOT-fp8)")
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
    return Engine(args.snapshot, args.machine, fp8_dir=args.fp8_dir, prompt_cache_entries=args.prompt_cache_entries)


def generate(args):
    from . import budget
    from .engine import Cancelled, Request
    if args.prompt_file is not None:
        args.prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not args.prompt:
        sys.exit("give a prompt, or --prompt-file")
    engine = _engine(args)
    defaults = engine.defaults()
    vram = args.vram if args.vram is not None else defaults["vram_gib"]
    ram = args.ram if args.ram is not None else defaults["ram_gib"]
    if args.mode == "performance" and engine.fp8 is None:
        print(f"no FP8 weights in {engine.fp8_dir}: the performance mode can only choose the tiled decode "
              f"(tools/convert_fp8.py makes them)", flush=True)
    width, height = args.size
    for seed in args.seed:
        try:
            request = Request(args.prompt, width, height, seed, vram, ram, args.mode).check()
        except ValueError as error:
            sys.exit(str(error))
        if args.plan_only:
            try:
                print(budget.format_plan(engine.plan(request)))
            except budget.Infeasible as error:
                sys.exit(f"does not fit: {error.reason}")
            return
        started = time.monotonic()

        def progress(event):
            phase = event["phase"]
            if phase == "plan":
                print(budget.format_plan(event["plan"]), flush=True)
            elif phase == "step":
                print(f"\r  step {event['step']}/{event['steps']}  {time.monotonic() - started:6.1f} s",
                      end="", flush=True)
            elif phase == "decode":
                print("\n  decoding", flush=True)
            elif phase in ("load", "encode"):
                print(f"  {'building the runtime' if phase == 'load' else 'encoding the prompt'}", flush=True)

        try:
            result = engine.generate(request, progress)
        except budget.Infeasible as error:
            sys.exit(f"does not fit: {error.reason}")
        except Cancelled:
            sys.exit("cancelled")
        path = result.save(args.out)
        s = result.seconds
        print(f"{path}  {s['total']:.1f} s (predicted {result.plan['seconds']['total']:.0f} s)  "
              f"{'exact' if result.exact else 'not exact'}  pixels {result.pixels_sha256[:16]}", flush=True)


def check(args):
    from . import check as checks
    found = checks.run(args.snapshot)
    print(checks.report(found))
    sys.exit(0 if found.ok else 1)


def serve(args):
    from .server import serve as run
    run(lambda: _engine(args), args.host, args.port, args.out, open_browser=args.open)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zimage_consumer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    c = commands.add_parser("check", help="can this computer run it? (before downloading the weights)")
    c.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"),
                   help="where the weights go (its disk is checked)")
    c.set_defaults(run=check)

    g = commands.add_parser("generate", help="plan and run images")
    g.add_argument("prompt", nargs="?", help="the prompt (or --prompt-file)")
    g.add_argument("--prompt-file", type=Path, help="read the prompt from this UTF-8 file")
    g.add_argument("--size", type=_size, default=(1024, 1024), help="WIDTHxHEIGHT, multiples of 16 (default 1024x1024)")
    g.add_argument("--seed", type=int, nargs="+", default=[42], help="one image per seed")
    g.add_argument("--vram", type=float, help="GiB of VRAM for the whole process, CUDA context included")
    g.add_argument("--ram", type=float, help="GiB of RAM for the whole process")
    g.add_argument("--mode", choices=["exact", "performance"], default="exact",
                   help="exact: the original's bits; performance: FP8 and tiled decode when they save time")
    g.add_argument("--plan-only", action="store_true", help="print the plan of the first seed and stop")
    _common(g)
    g.set_defaults(run=generate)

    s = commands.add_parser("serve", help="the local web UI")
    s.add_argument("--host", default="127.0.0.1",
                   help="address to listen on (default: this computer only)")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--open", action="store_true", help="open the page in the browser")
    _common(s)
    s.set_defaults(run=serve)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
