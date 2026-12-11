"""Image to image: the input image and the strength (docs/img2img.md).

The pipeline is diffusers' ``ZImageImg2ImgPipeline`` (``ConsumerRuntime.img2img_pipeline``);
here is only what comes before it.
"""

STRENGTH = 0.75  # diffusers' 0.6 changes little with these 8 steps (docs/img2img.md)


def steps_of(strength, steps):
    """The denoising steps diffusers runs of ``steps`` (its ``get_timesteps``): the first
    ones are dropped, so with 8 steps only 8 strengths differ, the multiples of 1/8; one
    in between is the next multiple above."""
    return steps - int(max(steps - min(steps * strength, steps), 0))


def prepare(image, width, height):
    """``image`` (a PIL image) as the pipeline gets it: upright, RGB (transparency over
    white), cropped at the center to the proportions of ``width`` x ``height``, resized."""
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(image)
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("RGB")
    if image.size == (width, height):
        return image
    return ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)


def open_image(source):
    """The image of a path or a binary file, upright and loaded; ValueError when it is not one."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(source) as image:
            return ImageOps.exif_transpose(image)
    except FileNotFoundError:
        raise
    except UnidentifiedImageError:
        raise ValueError("the input is not an image this program can read") from None
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"cannot read the input image: {error}") from None


def fit_size(width, height, pixels=1024 * 1024, multiple=16, least=256, most=2048):
    """The size proposed for an input image: its proportions, its own size up to ``pixels``."""
    scale = min(1.0, (pixels / (width * height)) ** 0.5)
    return tuple(min(most, max(least, round(side * scale / multiple) * multiple)) for side in (width, height))
