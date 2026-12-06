"""GPU check of compressed weights, through the runtime's own loading path.

For every streamed unit of a component (transformer blocks or text encoder layers),
loads the bf16 unit from the snapshot and the compressed unit from the conversion of
``tools/convert_lossless.py``, the compressed one twice: into a streaming slot
(decoded in place, ``streaming.copy_unit``) and as a resident block
(``Engine.load_resident``, decoded from a scratch buffer). Every tensor must be
byte for byte the bf16 one. Then times, for one unit, the decode alone and the
host-to-device copies of both forms.

Usage: lossless_check.py SNAPSHOT [LOSSLESS] [--component transformer|text_encoder]
       [--units all|N] [--timing layers.15] [--flip UNIT] [--json out.json]
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer import compress  # noqa: E402
from zimage_consumer.streaming import Engine, Unit, copy_unit  # noqa: E402
from zimage_consumer.weights import index_directory  # noqa: E402

PREFIXES = {"transformer": ("noise_refiner.", "context_refiner.", "layers."), "text_encoder": ("model.layers.",)}


def module_for(names):
    """A module tree with meta parameters of the given shapes and dtypes (``Unit`` binds views)."""
    root = torch.nn.Module()
    for name, ref in names.items():
        *path, attribute = name.split(".")
        module = root
        for element in path:
            if not hasattr(module, element):
                module.add_module(element, torch.nn.Module())
            module = getattr(module, element)
        module.register_parameter(attribute, torch.nn.Parameter(torch.empty(ref.shape, dtype=ref.dtype,
                                                                            device="meta"), requires_grad=False))
    return root


def units_of(refs, prefixes):
    groups = {}
    for name, ref in refs.items():
        for prefix in prefixes:
            if name.startswith(prefix):
                index = name[len(prefix):].split(".")[0]
                groups.setdefault(prefix + index, {})[name[len(prefix) + len(index) + 1:]] = ref
    return dict(sorted(groups.items(), key=lambda kv: (kv[0].rsplit(".", 1)[0], int(kv[0].rsplit(".", 1)[1]))))


def same(unit, a, b):
    """Names of the tensors whose bytes differ between buffers a and b (same layout)."""
    return [ref.name for _, _, ref, _, _ in unit.entries
            if not torch.equal(a[unit.device_offsets[ref.name]:unit.device_offsets[ref.name] + ref.nbytes],
                               b[unit.device_offsets[ref.name]:unit.device_offsets[ref.name] + ref.nbytes])]


def timed(fn, repeat):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000 / repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("lossless", type=Path, nargs="?")
    parser.add_argument("--component", choices=sorted(PREFIXES), default="transformer")
    parser.add_argument("--units", default="all", help="all, or the first N units")
    parser.add_argument("--timing", default="layers.15", help="the unit timed (transformer default)")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--io", default="direct", choices=("direct", "buffered"))
    parser.add_argument("--flip", metavar="UNIT",
                        help="negative control: flip one bit of UNIT's compressed bytes as read, before its "
                             "load into the slot; the check must then fail for that unit")
    parser.add_argument("--json")
    args = parser.parse_args()
    lossless = args.lossless or Path(str(args.snapshot) + "-lossless")
    plain_refs = units_of(index_directory(args.snapshot / args.component), PREFIXES[args.component])
    packed_refs = units_of(index_directory(lossless / args.component), PREFIXES[args.component])
    # The units the conversion holds whole (all of them, unless only some shards were converted).
    names = [name for name in plain_refs if set(packed_refs.get(name, ())) == set(plain_refs[name])]
    names = names if args.units == "all" else names[:int(args.units)]
    if args.component == "text_encoder" and args.timing == "layers.15":
        args.timing = "model.layers.15"

    started = time.perf_counter()
    compress.kernel()
    compile_seconds = time.perf_counter() - started
    pairs = {}
    for name in names:
        module = module_for(plain_refs[name])
        # The same parameter order for both, as the runtime takes it from the module.
        packed = {parameter: packed_refs[name][parameter] for parameter in plain_refs[name]}
        pairs[name] = (Unit(name, module, plain_refs[name]), Unit(name, module, packed))
    engine = Engine(max(max(p.host_bytes, c.host_bytes) for p, c in pairs.values()), io=args.io)
    slot = torch.empty(max(c.slot_bytes for _, c in pairs.values()), dtype=torch.uint8, device="cuda")
    rows, failures = [], 0
    for name, (plain, packed) in pairs.items():
        reference = engine.load_resident(plain, bind=False)
        with engine.lock:
            host, index = engine.fetch(packed)
            if name == args.flip:  # one bit in the middle of the first compressed tensor's streams
                ref, host_offset, _ = next(c for c in packed.packed_copies if c[0].name.endswith(".words"))
                host[host_offset + ref.nbytes // 2] ^= 1
            with torch.cuda.stream(engine.copy_stream):
                engine.copy_stream.wait_stream(torch.cuda.current_stream())
                copy_unit(packed, host, slot)
                event = torch.cuda.Event()
                event.record(engine.copy_stream)
            if index is not None:
                engine.host.events[index] = event
        torch.cuda.current_stream().wait_event(event)
        in_slot = same(packed, slot, reference)
        resident = engine.load_resident(packed, bind=False)
        as_resident = same(packed, resident, reference)
        torch.cuda.synchronize()
        failures += bool(in_slot or as_resident)
        rows.append({"unit": name, "tensors": len(packed.entries), "compressed": len(packed.decodes),
                     "bf16_bytes": plain.weight_bytes, "stored_bytes": packed.weight_bytes,
                     "ratio": round(packed.weight_bytes / plain.weight_bytes, 4),
                     "slot_extra_bytes": packed.slot_bytes - packed.device_bytes,
                     "packed_bytes": packed.packed_bytes, "slot_differs": in_slot, "resident_differs": as_resident})
        print(f"{name:24s} {len(packed.entries):3d} tensors  ratio {rows[-1]['ratio']:.4f}  "
              f"slot +{rows[-1]['slot_extra_bytes'] / 2**20:5.1f} MiB  "
              f"{'IDENTICAL' if not (in_slot or as_resident) else 'DIFFERS ' + str(in_slot + as_resident)}",
              flush=True)
        del reference, resident

    timing = {}
    if args.timing in pairs:
        plain, packed = pairs[args.timing]
        host_plain = engine.load_resident(plain, bind=False)
        packed_region = slot[packed.slot_bytes - packed.packed_bytes:packed.slot_bytes]

        host_c, _ = engine.fetch(packed)
        cached_c = host_c[:packed.host_bytes].clone().pin_memory()
        cached = engine.fetch(plain)[0][:plain.host_bytes].clone().pin_memory()
        device = torch.empty(max(slot.numel(), plain.host_bytes), dtype=torch.uint8, device="cuda")
        for ref, host_offset, offset in packed.packed_copies:  # the parts, once
            packed_region[offset:offset + ref.nbytes].copy_(cached_c[host_offset:host_offset + ref.nbytes])

        def decode():  # into another buffer: in place, a second decode would read overwritten parts
            for ref, out, offsets in packed.decodes:
                parts = {part: packed_region[at:at + size] for part, (at, size) in offsets.items()}
                compress.decode_into(device[out:out + ref.nbytes], parts)
        seconds = timed(decode, args.repeat)
        h2d_plain = timed(lambda: device[:plain.host_bytes].copy_(cached, non_blocking=True), args.repeat)
        h2d_packed = timed(lambda: device[:packed.host_bytes].copy_(cached_c, non_blocking=True), args.repeat)
        d2d = timed(lambda: device[:plain.device_bytes].copy_(host_plain), args.repeat)
        timing = {"unit": args.timing, "decode_ms": round(seconds * 1e3, 3),
                  "decode_GBps_out": round(plain.device_bytes / seconds / 1e9, 1),
                  "h2d_bf16_ms": round(h2d_plain * 1e3, 3), "h2d_compressed_ms": round(h2d_packed * 1e3, 3),
                  "device_copy_ms": round(d2d * 1e3, 3)}
        print(json.dumps(timing))
    engine.close()
    result = {"component": args.component, "lossless": str(lossless), "units": len(rows), "differing_units": failures,
              "bf16_bytes": sum(r["bf16_bytes"] for r in rows), "stored_bytes": sum(r["stored_bytes"] for r in rows),
              "max_slot_extra_bytes": max(r["slot_extra_bytes"] for r in rows),
              "nvrtc_compile_and_check_s": round(compile_seconds, 3), "timing": timing,
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": rows}
    result["ratio"] = round(result["stored_bytes"] / result["bf16_bytes"], 4)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
