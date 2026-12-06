"""The README's pictures: the equivalence with the original, exact against performance, a gallery.

    python tools/readme_figures.py [--outputs outputs] [--gallery NAME.png ...]

Reads the runs of the laptop (``runs/oracle-laptop``: the original diffusers pipeline with its
offload to disk; ``runs/oracle-consumer``: this runtime; ``runs/fp8l-*``: exact and FP8 on the
same prompt) and PNGs of the web UI, whose metadata gives the request, the plan and the times.
Writes JPEGs and ``figures.json`` (the numbers the README quotes) in ``docs/images``. The
comparisons are computed on the PNGs' pixels; only the copies shown are JPEG.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zimage_consumer.engine import PNG_KEY  # noqa: E402

OUT = ROOT / "docs" / "images"
SIDE = 512  # the shown size
EQUIVALENCE = ("hanfu-1024-s42", "neon_sign-wide-s42", "cat-1024-s42", "chinese_poster-512-s42")
SHOWN = ("hanfu-1024-s42", "neon_sign-wide-s42")  # the others: numbers only
FP8_PAIR = ("runs/fp8l-exact-v5.8-r9/hanfu-1024-s42", "runs/fp8l-fp8-v5.8-r9/hanfu-1024-s42")


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def shown(array_or_image, side=SIDE):
    image = array_or_image if isinstance(array_or_image, Image.Image) else Image.fromarray(array_or_image)
    image = image.convert("RGB")
    image.thumbnail((side, side), Image.LANCZOS)
    return image


def save(image, name, quality=84):
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / name, quality=quality, optimize=True, progressive=True)
    return f"docs/images/{name}"


def difference_map(a, b, gain):
    """|a - b| per pixel (the largest of the three channels), times ``gain``, on black."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return np.clip(d * gain, 0, 255).astype(np.uint8)


def zero_tile(a, b, size):
    """The difference of two equal images: black, and the count said in words."""
    tile = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(tile)
    differ = int(np.count_nonzero(a != b))
    lines = [f"{differ} of {a.size:,}", "values differ"]
    big = font(max(18, size[0] // 14))
    y = size[1] // 2 - big.size * len(lines) // 2 - 4
    for line in lines:
        width = draw.textlength(line, font=big)
        draw.text(((size[0] - width) / 2, y), line, fill=(255, 255, 255), font=big)
        y += big.size + 8
    return tile, differ


def manifest(directory):
    return json.loads((ROOT / directory / "manifest.json").read_text(encoding="utf-8"))


def equivalence(numbers):
    rows = []
    for item in EQUIVALENCE:
        original_dir, ours_dir = f"runs/oracle-laptop/{item}", f"runs/oracle-consumer/{item}"
        a, b = pixels(ROOT / original_dir / "image.png"), pixels(ROOT / ours_dir / "image.png")
        assert a.shape == b.shape, item
        original, ours = manifest(original_dir), manifest(ours_dir)
        left, right = shown(a), shown(b)
        tile, differ = zero_tile(a, b, left.size)
        assert differ == 0, f"{item}: the images differ"
        show = item in SHOWN
        rows.append({
            "id": item, "size": f"{a.shape[1]}x{a.shape[0]}",
            "pixels_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "original": {"image": show and save(left, f"eq-{item}-original.jpg"),
                         "seconds": original["seconds"]["total"]},
            "ours": {"image": show and save(right, f"eq-{item}-ours.jpg"), "seconds": ours["seconds"]["total"],
                     "vram_budget_gib": ours["plan"]["runtime"]["vram_budget_gib"]},
            "difference": {"image": show and save(tile, f"eq-{item}-difference.jpg"), "values_differ": differ},
        })
    numbers["equivalence"] = rows


def exact_against_fp8(numbers):
    exact_dir, fp8_dir = FP8_PAIR
    a, b = pixels(ROOT / exact_dir / "image.png"), pixels(ROOT / fp8_dir / "image.png")
    oracle = pixels(ROOT / "runs/oracle-laptop/hanfu-1024-s42/image.png")
    numbers["fp8_pair"] = {
        "exact_equals_original": bool(np.array_equal(a, oracle)),
        "psnr_db": round(psnr(a, b), 1),
        "pixels_over_16": round(float(np.mean(np.abs(a.astype(int) - b.astype(int)).max(axis=2) > 16)), 3),
        "exact": {"image": save(shown(a), "fp8-exact.jpg"), "seconds": manifest(exact_dir)["seconds"]["total"]},
        "fp8": {"image": save(shown(b), "fp8-fp8.jpg"), "seconds": manifest(fp8_dir)["seconds"]["total"]},
        "difference": save(shown(difference_map(a, b, 4)), "fp8-difference.jpg"),
        "crop": None,
    }
    # A detail at full size: the headdress, where FP8 changes the most.
    y, x, s = 120, 330, 300
    crop = Image.new("RGB", (2 * s + 8, s), (255, 255, 255))
    crop.paste(Image.fromarray(a[y:y + s, x:x + s]), (0, 0))
    crop.paste(Image.fromarray(b[y:y + s, x:x + s]), (s + 8, 0))
    numbers["fp8_pair"]["crop"] = save(crop, "fp8-detail.jpg", quality=90)


def ui_metadata(path):
    image = Image.open(path)
    return image, json.loads(image.info[PNG_KEY])


def ui_pairs(numbers, outputs, pairs):
    """The same prompt, size and seed in the two modes, from the web UI's PNGs."""
    rows = []
    for exact_name, performance_name in pairs:
        (ia, ma), (ib, mb) = ui_metadata(outputs / exact_name), ui_metadata(outputs / performance_name)
        same = ("prompt", "width", "height", "seed")
        assert all(ma["request"][k] == mb["request"][k] for k in same), (exact_name, performance_name)
        assert ma["exact"] and not mb["exact"]
        a, b = np.asarray(ia.convert("RGB")), np.asarray(ib.convert("RGB"))
        stem = Path(exact_name).stem
        rows.append({
            "size": f"{a.shape[1]}x{a.shape[0]}", "psnr_db": round(psnr(a, b), 1),
            "exact": {"image": save(shown(a, 384), f"pair-{stem}-exact.jpg"), "seconds": ma["seconds"]["total"],
                      "load_seconds": ma["seconds"].get("load"), "profile": ma["profile"],
                      "vram_gib": ma["request"]["vram_gib"], "ram_gib": ma["request"]["ram_gib"]},
            "performance": {"image": save(shown(b, 384), f"pair-{stem}-performance.jpg"),
                            "seconds": mb["seconds"]["total"], "load_seconds": mb["seconds"].get("load"),
                            "profile": mb["profile"],
                            "vram_gib": mb["request"]["vram_gib"], "ram_gib": mb["request"]["ram_gib"]},
            "difference": save(shown(difference_map(a, b, 4), 384), f"pair-{stem}-difference.jpg"),
        })
    numbers["ui_pairs"] = rows


def gallery(numbers, outputs, names):
    rows = []
    for name in names:
        image, meta = ui_metadata(outputs / name)
        request = meta["request"]
        rows.append({
            "image": save(shown(image, 384), f"gallery-{Path(name).stem}.jpg"),
            "prompt": request["prompt"], "size": f"{request['width']}x{request['height']}",
            "mode": request["mode"], "vram_gib": request["vram_gib"], "ram_gib": request["ram_gib"],
            "profile": meta["profile"], "exact": meta["exact"], "seconds": meta["seconds"],
            "predicted_seconds": meta["predicted_seconds"], "memory": meta["memory"],
        })
    numbers["gallery"] = rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs", help="the web UI's PNGs")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("EXACT", "PERFORMANCE"),
                        help="two PNGs of the web UI: the same request in the two modes")
    parser.add_argument("--gallery", nargs="*", default=[], help="PNGs of the web UI for the gallery")
    args = parser.parse_args()
    numbers = {}
    equivalence(numbers)
    exact_against_fp8(numbers)
    ui_pairs(numbers, args.outputs, args.pair)
    gallery(numbers, args.outputs, args.gallery)
    (OUT / "figures.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.glob("*.jpg"))
    print(f"{len(list(OUT.glob('*.jpg')))} pictures, {total / 2**20:.1f} MiB, in {OUT}")


if __name__ == "__main__":
    main()
