"""Cast one float32 shard of the original transformer to bf16, in a process of its own.

    python tools/cast_bf16.py SOURCE TARGET RECORD

The model manager (zimage_consumer/downloads.py) runs it for each shard of the exact
pack, so that a Cancel stops it at once and its memory goes back to the system when it
ends. The cast is tools/fetch_weights.py's (``convert_shard``, one tensor at a time):
TARGET is written under a temporary name and renamed when complete. RECORD receives the
shard's entries of CONVERSION.json's ``transformer_tensors`` (shape and the SHA-256 of
each tensor's float32 and bf16 bytes), written last.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_weights import convert_shard, write_json_atomic  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the float32 shard")
    parser.add_argument("target", type=Path, help="the bf16 shard to write")
    parser.add_argument("record", type=Path, help="JSON file for the shard's tensor records")
    args = parser.parse_args(argv)
    manifest = {"transformer_tensors": {}}
    convert_shard(args.source, args.target, manifest)
    write_json_atomic(args.record, manifest["transformer_tensors"])
    print(f"{args.target.name}: {len(manifest['transformer_tensors'])} tensors cast to bf16", flush=True)


if __name__ == "__main__":
    main()
