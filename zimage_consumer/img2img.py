"""Image to image: the input image and the strength (docs/img2img.md).

The pipeline is diffusers' ``ZImageImg2ImgPipeline`` (``ConsumerRuntime.img2img_pipeline``);
here is only what comes before it.
"""

from contextlib import nullcontext
import math
from pathlib import Path

STRENGTH = 0.75  # diffusers' 0.6 changes little with these 8 steps (docs/img2img.md)
FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF")
# A larger picture is reduced to this as it is read: enough for every result (2048 x 2048 at
# most) of a picture up to 2:1, and a bound on what the server keeps of it.
KEPT_PIXELS = 2 * 2048 * 2048
MAX_PIXELS = 50_000_000  # decoded at once (a JPEG's decoder reduces a larger one by itself)


def steps_of(strength, steps):
    """The denoising steps diffusers runs of ``steps`` (its ``get_timesteps``): the first
    ones are dropped, so with 8 steps only 8 strengths differ, the multiples of 1/8; one
    in between is the next multiple above."""
    return steps - int(max(steps - min(steps * strength, steps), 0))


def _flat(image):
    """RGB, transparency over white."""
    from PIL import Image
    if image.mode.startswith("I"):  # 16 bits a pixel, one channel: convert() would clip it to white
        import numpy as np
        image = Image.fromarray((np.asarray(image) // 256).astype(np.uint8))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image if image.mode == "RGB" else image.convert("RGB")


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


def _open_bytes(image, full, size, file_bytes):
    """The most RAM ``open_image`` takes to read ``image`` (opened, its pixels not read yet;
    ``full``: its size before a JPEG's reduction) and make it ``size``, from the steps it
    runs: at most two of them hold memory at a time."""
    width, height = image.size
    alpha = image.has_transparency_data
    whole, made = 4 * width * height, 4 * size[0] * size[1]
    read = whole
    if image.format == "WEBP":  # its decoder holds the file, two canvases and the frame beside the image
        read = 5 * whole + 2 * file_bytes
    elif image.mode == "P":
        read = 2 * whole
    elif image.info.get("progressive"):  # a JPEG's coefficients, 2 bytes each, at its full size
        layers = [h * v for _, h, v, _ in image.layer]
        read += 2 * full[0] * full[1] * sum(layers) // max(layers)
    resize = whole * (2 if alpha else 1) + 4 * size[0] * height + made if tuple(size) != (width, height) else 0
    return max(read, resize, (5 if alpha else 3 if image.mode.startswith("I") else 2) * made)


def open_image(source, room=lambda need, keeps=0: nullcontext()):
    """The image of a path or a binary file: upright, RGB, transparency over white, at most
    ``KEPT_PIXELS``. ValueError when it is not one this program reads.

    ``room(need, keeps)`` is entered before the file's header is read (a decoder may read the
    whole file there) and again before its pixels are, whose size the header says: ``need``,
    the most RAM taken inside; ``keeps``, what stays after. Nothing is held in between."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        if hasattr(source, "seek"):
            file_bytes = source.seek(0, 2)
        else:
            file_bytes = Path(source).stat().st_size

        def opened():
            if hasattr(source, "seek"):
                source.seek(0)
            image = Image.open(source, formats=FORMATS)
            full, size = image.size, _reduced(*image.size)
            image.draft(None, size)  # a JPEG: decoded at 1/2, 1/4 or 1/8 where that still covers it
            return image, full, size

        with room(file_bytes):
            image, full, size = opened()
            with image:
                pixels = image.width * image.height
                need = _open_bytes(image, full, size, file_bytes)
            del image
        if pixels > MAX_PIXELS:
            raise ValueError(f"the input image has {pixels / 1e6:.0f} megapixels, {MAX_PIXELS / 1e6:.0f} at most: "
                             f"reduce it first")
        with room(need, 4 * size[0] * size[1]):
            image, full, size = opened()
            with image:
                image.load()
                made = image
                if image.size != size:
                    if made.mode in ("1", "P"):  # resized as colours, not as a palette's numbers
                        made = made.convert("RGBA" if made.has_transparency_data else "RGB")
                    made = made.resize(size, Image.Resampling.LANCZOS)
                    image.close()  # its pixels, before the copies below
                ImageOps.exif_transpose(made, in_place=True)
                return _flat(made)
    except FileNotFoundError:
        raise
    except UnidentifiedImageError:
        raise ValueError(f"the input is not an image this program can read ({', '.join(FORMATS)})") from None
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"cannot read the input image: {error}") from None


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
