"""Local photographic and contour treatments derived from source luminance."""

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def _bands(width, height):
    step = max(1, 230400 // width)
    for y in range(0, height, step):
        yield y, min(height, y + step)


def contours(image, paper, ink, accent, scale, seed):
    """Draw iso-luminance curves. Estimate spatial distance to avoid filled plateaus."""
    width, height = image.size
    field = ImageOps.grayscale(image).filter(ImageFilter.GaussianBlur(max(1, scale * 0.52)))
    # Use floating-point upsampling to avoid visible 8-bit stair steps in soft gradients.
    short = min(width, height)
    factor = min(1, 640 / max(1, short), 1400 / max(width, height))
    small = field.resize((max(1, round(width * factor)), max(1, round(height * factor))),
                         Image.Resampling.BOX).convert("F")
    field = small.resize(image.size, Image.Resampling.BICUBIC)
    result = Image.new("RGB", image.size)
    levels = min(28, max(7, round(short / (max(scale, 1) * 6))))
    interval = 255.0 / levels
    colors = [np.array(c, dtype=np.float32) for c in (paper, ink, accent)]
    ground, line, index_line = colors
    for top, bottom in _bands(width, height):
        z = np.asarray(field.crop((0, max(0, top - 1), width, min(height, bottom + 1))))
        start = int(top > 0)
        middle = z[start:start + bottom - top]
        pad = np.pad(z, ((1, 1), (1, 1)), mode="edge")
        gx = (pad[1:-1, 2:] - pad[1:-1, :-2]) * 0.5
        gy = (pad[2:, 1:-1] - pad[:-2, 1:-1]) * 0.5
        slope = np.hypot(gx, gy)[start:start + bottom - top]
        idx = np.rint(middle / interval - 0.5)
        distance = np.abs(middle - (idx + 0.5) * interval) / np.maximum(0.0001, slope)
        major = (idx.astype(int) % 4 == 0)
        weight = (0.45 + 0.20 * major) * max(1.15, scale * 0.34)
        coverage = np.clip(weight + 0.5 - distance, 0, 1) * np.clip(slope * 25, 0, 1)
        base = ground + ((1 - middle / 255) * 0.12)[..., None] * (line - ground)
        stroke = np.where(major[..., None], index_line, line)
        rgb = base + coverage[..., None] * (stroke - base)
        result.paste(Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")), (0, top))
    return result


def film(image, paper, ink, accent, scale, seed):
    """Warm highlight bloom, print curve and exposure-dependent clumped film grain."""
    width, height = image.size
    gray = ImageOps.grayscale(image)
    lights = gray.point(lambda v: round(255 * (max(0, v - 166) / 89) ** 1.7))
    bloom = lights.filter(ImageFilter.GaussianBlur(max(1.5, scale * 2.5)))
    rng = np.random.default_rng(seed)
    grain_cell = max(1.5, scale * 0.48)
    grain_size = (max(1, round(width / grain_cell)), max(1, round(height / grain_cell)))
    grain_source = Image.fromarray(rng.integers(0, 256, grain_size[::-1], dtype=np.uint8))
    grain = grain_source.resize((width, height), Image.Resampling.BILINEAR)
    result = Image.new("RGB", image.size)
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    highlight = np.array(accent, dtype=np.float32) / 255 * 0.24 + np.array([0.76, 0.24, 0.06])
    floor = np.array(ink, dtype=np.float32) * 0.12 + np.array([10, 11, 15])
    ceiling = np.array(paper, dtype=np.float32) * 0.18 + np.array([202, 200, 194])
    for top, bottom in _bands(width, height):
        box = (0, top, width, bottom)
        rgb = np.asarray(image.crop(box), dtype=np.float32) / 255
        lum = np.asarray(gray.crop(box), dtype=np.float32) / 255
        # Weight color development toward warm highlights and cool lifted shadows.
        rgb = np.clip((rgb * 0.9 + lum[..., None] * 0.1) * np.array([1.07, 1.008, 0.935]), 0, 1)
        curve = rgb * 0.45 + rgb * rgb * (3 - 2 * rgb) * 0.55
        y = (np.arange(top, bottom, dtype=np.float32)[:, None] + 0.5) * 2 / height - 1
        vignette = np.clip((x * x + y * y - 0.16) * 0.085, 0, 0.17)
        rgb = floor + (ceiling - floor) * curve * (1 - vignette[..., None])
        halo = np.maximum(0, np.asarray(bloom.crop(box), dtype=np.float32)
                          - np.asarray(lights.crop(box), dtype=np.float32))
        rgb += halo[..., None] * highlight * 0.42
        clump = (np.asarray(grain.crop(box), dtype=np.float32) - 127.5) / 40
        fine = rng.standard_normal(lum.shape, dtype=np.float32)
        rgb += ((clump * 0.75 + fine * 0.80) * (1.8 + 5.9 * np.sin(np.pi * lum)))[..., None]
        result.paste(Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")), (0, top))
    return result
