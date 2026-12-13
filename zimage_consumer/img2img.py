"""Image to image: the input image and the strength (docs/img2img.md).

The pipeline is diffusers' ``ZImageImg2ImgPipeline`` (``ConsumerRuntime.img2img_pipeline``);
here is only what comes before it.
"""

from contextlib import nullcontext
import math
from pathlib import Path

STRENGTH = 0.75  # diffusers' 0.6 changes little with these 8 steps (docs/img2img.md)
FORMATS = ("JPEG", "PNG", "WEBP", "BMP")
# A larger picture is reduced to this as it is read: enough for every result (2048 x 2048 at
# most) of a picture up to 2:1, and a bound on what the server keeps of it.
KEPT_PIXELS = 2 * 2048 * 2048
MAX_PIXELS = 50_000_000  # decoded at once (a JPEG's decoder reduces a larger one by itself)
TEXT_BYTES = 2 * 2**20  # of text in a PNG (a workflow, a prompt); more is refused
HEADER_BYTES = 12 * 2**20  # the most that text takes once expanded, as Python keeps it
SMALL_BYTES = 6 * 2**20  # the most that making a small copy of the picture takes (server.InputImage)


def steps_of(strength, steps):
    """The denoising steps diffusers runs of ``steps`` (its ``get_timesteps``): the first
    ones are dropped, so with 8 steps only 8 strengths differ, the multiples of 1/8; one
    in between is the next multiple above."""
    return steps - int(max(steps - min(steps * strength, steps), 0))


def _flat(image):
    """A new RGB image of ``image``, transparency over white: plain pixels, with nothing of the
    file (its decoder, its metadata). Every input image passes here before it is resized."""
    from PIL import Image
    if image.mode.startswith("I"):  # 16 bits a pixel, one channel: convert() would clip it to white
        import numpy as np
        key, image = image.info.get("transparency"), np.asarray(image)
        grey = (image >> 8).astype(np.uint8)
        if key is not None:
            grey[image == key] = 255
        image = Image.fromarray(grey)
    flat = Image.new("RGB", image.size, "white")
    if image.has_transparency_data:
        image = image.convert("RGBA")
        flat.paste(image, mask=image)
    else:
        flat.paste(image)
    return flat


def fit(image, width, height):
    """An upright RGB ``image`` cropped at the center to the proportions of ``width`` x
    ``height`` and resized; one of that size is returned as it is."""
    from PIL import Image, ImageOps
    if image.size == (width, height):
        return image
    return ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)


def fit_bytes(size, width, height):
    """The most RAM ``fit`` takes on an image of ``size`` (Pillow holds 4 bytes a pixel): the
    result and the rows resized first."""
    return 0 if tuple(size) == (width, height) else 4 * width * (height + size[1])


def prepare(image, width, height):
    """Any PIL ``image`` as the pipeline gets it: upright, RGB (transparency over white),
    cropped and resized (``fit``). ``image`` itself is not changed."""
    from PIL import ImageOps
    return fit(_flat(ImageOps.exif_transpose(image)), width, height)


def _reduced(width, height):
    scale = (KEPT_PIXELS / (width * height)) ** 0.5
    return (width, height) if scale >= 1 else (max(1, int(width * scale)), max(1, int(height * scale)))


def kept_bytes(size):
    """What the server keeps of an input image of ``size``: its pixels and their small copy."""
    return 4 * size[0] * size[1] + 2**17


def _webp_size(head):
    """The size in the first 30 bytes of a WebP file, or None: opening one allocates its
    decoder's canvases, and no other format read here takes its pixels' RAM so early."""
    def number(start, end):
        return int.from_bytes(head[start:end], "little")
    if head[:4] != b"RIFF" or head[8:12] != b"WEBP":
        return None
    kind = head[12:16]
    if kind == b"VP8X":
        return number(24, 27) + 1, number(27, 30) + 1
    if kind == b"VP8L":
        return (number(21, 25) & 0x3FFF) + 1, (number(21, 25) >> 14 & 0x3FFF) + 1
    return number(26, 28) & 0x3FFF, number(28, 30) & 0x3FFF


def _opened(file):
    """The PIL image of ``file``, its pixels not read yet, and its full size: a large JPEG is
    then decoded at 1/2, 1/4 or 1/8 where that still covers what is kept of it."""
    from PIL import Image, PngImagePlugin
    PngImagePlugin.MAX_TEXT_MEMORY = TEXT_BYTES
    file.seek(0)
    image = Image.open(file, formats=FORMATS)
    full = image.size
    image.draft(None, _reduced(*full))
    return image, full


def _needs(file):
    """``(full size, pixels to decode, the most RAM _read takes for them)``, from the header."""
    file.seek(0)
    full = _webp_size(file.read(30))
    if full is not None:
        pixels = full[0] * full[1]
        if not pixels:
            raise ValueError("its header is damaged")
        width, height = full
        read, held, converted = 16 * pixels, 12 * pixels, False  # the decoder's two canvases, a copy, the image
    else:
        image, full = _opened(file)
        with image:
            width, height = image.size
            pixels = width * height
            read = held = {"1": 1, "L": 1, "P": 1, "I;16": 4}.get(image.mode, 4) * pixels
            if image.mode == "P":
                read = 3 * pixels  # a BMP's runs are expanded in Python
            elif image.info.get("progressive"):  # a JPEG's coefficients, 2 bytes each, at its full size
                layers = [h * v for _, h, v, _ in image.layer]
                read += 2 * full[0] * full[1] * sum(layers) // max(layers)
            converted = image.mode != ("RGBA" if image.has_transparency_data else "RGB")
    size = _reduced(*full)
    made = 4 * size[0] * size[1]
    flat = held + (8 if converted else 4) * pixels
    resized = 4 * pixels + 4 * size[0] * height + made if size != (width, height) else 0
    return full, pixels, max(read, flat, resized, made + max(made, SMALL_BYTES))


def _read(file, size):
    """The picture of ``file``: flat, then at ``size``, then upright. When it returns, its
    pixels are all that is left."""
    from PIL import Image
    turns = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
             5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
             8: Image.Transpose.ROTATE_90}
    image, _ = _opened(file)
    with image:
        image.load()
        turn = turns.get(image.getexif().get(274))
        made = _flat(image)
    del image
    if made.size != size:
        made = made.resize(size, Image.Resampling.LANCZOS)
    return made if turn is None else made.transpose(turn)


def open_image(source, room=lambda need, keeps=0: nullcontext(), keep=lambda image: image):
    """``keep`` of the image of a path or a binary file: upright, RGB, transparency over white,
    at most ``KEPT_PIXELS``. ValueError when it is not one this program reads.

    ``room(need, keeps)`` is entered before the file's header is read (its metadata may be as
    large as the file) and again before its pixels are, whose size the header says: ``need``,
    the most RAM taken inside, what is not freed before the end included; ``keeps``, what stays
    after (``kept_bytes``). ``keep`` runs inside the second; nothing is held in between."""
    from PIL import Image, UnidentifiedImageError
    if not hasattr(source, "seek"):
        try:
            file = open(source, "rb")
        except FileNotFoundError:
            raise
        except OSError as error:
            raise ValueError(f"cannot read the input image: {error}") from None
        with file:
            return open_image(file, room, keep)

    def tried(step, *args):
        """``step``'s answer and None, or None and why not: an error holds what was read until
        it is gone, which is here, inside the room."""
        try:
            return step(*args), None
        except UnidentifiedImageError:
            return None, f"the input is not an image this program can read ({', '.join(FORMATS)})"
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            return None, f"cannot read the input image: {error}"

    header = 3 * source.seek(0, 2) + HEADER_BYTES
    with room(header):
        found, reason = tried(_needs, source)
    if reason is not None:
        raise ValueError(reason)
    full, pixels, need = found
    if pixels > MAX_PIXELS:
        raise ValueError(f"the input image has {pixels / 1e6:.0f} megapixels, {MAX_PIXELS / 1e6:.0f} at most: "
                         f"reduce it first")
    size = _reduced(*full)
    with room(header + need, kept_bytes(size)):
        image, reason = tried(_read, source, size)
        if reason is not None:
            raise ValueError(reason)
        return keep(image)


def fit_size(width, height, pixels=1024 * 1024, multiple=16, least=256, most=2048):
    """The size proposed for an input image: its own up to ``pixels``, both sides within the
    limits, and of the four sizes on the grid around it the one nearest its proportions (the
    larger of two as near), so that the crop to it takes as little as can be."""
    scale = max(min(1.0, (pixels / (width * height)) ** 0.5), least / min(width, height))
    scale = min(scale, most / max(width, height))

    def around(side):
        steps = side * scale / multiple
        return {min(most, max(least, whole * multiple)) for whole in (math.floor(steps + 1e-9), math.ceil(steps - 1e-9))}

    sizes = [(w, h) for w in around(width) for h in around(height)]
    within = [size for size in sizes if size[0] * size[1] <= pixels] or [min(sizes)]
    return min(within, key=lambda size: (round(abs(math.log(size[0] * height / (size[1] * width))), 9),
                                         -size[0] * size[1]))
