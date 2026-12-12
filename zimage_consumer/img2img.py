"""Image to image: the input image and the strength (docs/img2img.md).

The pipeline is diffusers' ``ZImageImg2ImgPipeline`` (``ConsumerRuntime.img2img_pipeline``);
here is only what comes before it.
"""

from contextlib import nullcontext
import math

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


def _open_bytes(image, size):
    """The most RAM ``open_image`` takes to read ``image`` (opened, its pixels not read yet)
    and make it ``size``, from the steps it runs: at most two of them hold memory at a time."""
    width, height = image.size
    alpha = image.has_transparency_data
    whole, made = 4 * width * height, 4 * size[0] * size[1]
    # WebP's decoder holds the file, its two canvases and the frame beside the image.
    read = 5 * whole if image.format == "WEBP" else 2 * whole if image.mode == "P" else whole
    resize = whole * (2 if alpha else 1) + 4 * size[0] * height + made if tuple(size) != (width, height) else 0
    return max(read, resize, (5 if alpha else 2) * made)


def open_image(source, room=lambda nbytes: nullcontext()):
    """The image of a path or a binary file: upright, RGB, transparency over white, at most
    ``KEPT_PIXELS``. ValueError when it is not one this program reads. ``room(nbytes)`` is
    entered, with the most RAM the pixels take, before any is read: the size comes from the
    file's header."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(source, formats=FORMATS) as image:
            size = _reduced(*image.size)
            image.draft(None, size)  # a JPEG: decoded at 1/2, 1/4 or 1/8 where that still covers it
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"the input image has {image.width * image.height / 1e6:.0f} megapixels, "
                                 f"{MAX_PIXELS / 1e6:.0f} at most: reduce it first")
            with room(_open_bytes(image, size)):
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
