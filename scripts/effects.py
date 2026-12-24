"""Local, deterministic print effects for RGB artwork. All colors are sRGB bytes."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from craft import cut_paper, woodcut
from digital import ascii_art, low_poly
from optics import chrome, reeded_glass
from photographic import contours, film


EXTRA_STYLES = {
    "reeded-glass": reeded_glass,
    "chrome": chrome,
    "cut-paper": cut_paper,
    "woodcut": woodcut,
    "low-poly": low_poly,
    "ascii": ascii_art,
    "contours": contours,
    "film": film,
}


BAYER = np.array(
    [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ], dtype=np.float32,
)


def _palette_image(gray, colors):
    """Use a smooth palette ramp between equally spaced tone stops."""
    stops = np.linspace(0, 255, len(colors))
    lookup = np.stack(
        [np.interp(np.arange(256), stops, channel) for channel in zip(*colors)],
        axis=1,
    )
    indexed = gray.copy()
    indexed.putpalette(lookup.round().astype(np.uint8).tobytes())
    return indexed.convert("RGB")


def _stripes(size):
    width, height = size
    step = max(1, min(height, 262144 // width))
    for top in range(0, height, step):
        yield top, min(top + step, height)


def _ordered(gray, paper, ink, scale):
    width, height = gray.size
    pixel = max(1, round(scale / 4))
    small_size = ((width + pixel - 1) // pixel, (height + pixel - 1) // pixel)
    small = gray.resize(small_size, Image.Resampling.BOX)
    mask = Image.new("L", small_size)
    x = np.arange(small.width) % 8
    for top, bottom in _stripes(small_size):
        y = np.arange(top, bottom)[:, None] % 8
        threshold = (BAYER[y, x] + 0.5) * (255.0 / 64)
        tones = np.asarray(small.crop((0, top, small.width, bottom)))
        mask.paste(Image.fromarray((tones >= threshold).astype(np.uint8) * 255), (0, top))
    result = _palette_image(mask, [ink, paper])
    return result.resize(gray.size, Image.Resampling.NEAREST)


@lru_cache(maxsize=1)
def _spot_thresholds():
    # Equalize the spot function over one cell. A requested 30% ink tone then
    # covers roughly 30% of the cell, including where adjacent dots join.
    phase = np.cos((np.arange(256) + 0.5) * (2 * np.pi / 256))
    scores = (phase[:, None] + phase[None, :]).ravel()
    quantiles = np.linspace(0, 1, 4097)
    return np.quantile(scores, quantiles).astype(np.float32)


def _screen(coverage, x, y, period, angle):
    theta = np.deg2rad(angle)
    kx = np.float32(2 * np.pi * np.cos(theta) / period)
    ky = np.float32(2 * np.pi * np.sin(theta) / period)
    score = np.cos(kx * x + ky * y) + np.cos(kx * y - ky * x)
    cut = _spot_thresholds()[np.rint((1 - coverage) * 4096).astype(np.int32)]
    softness = min(1.0, 3.2 / period)
    dots = np.clip(0.5 + (score - cut) / (2 * softness), 0, 1)
    # A white or black patch is a genuinely clear or solid plate.
    return np.where(coverage <= 0, 0, np.where(coverage >= 1, 1, dots))


def _print_layers(gray, style, paper, ink, accent, scale, seed):
    width, height = gray.size
    result = Image.new("RGB", gray.size)
    x = np.arange(width, dtype=np.float32) + 0.5
    paper, ink, accent = [np.asarray(color, dtype=np.float32) for color in (paper, ink, accent)]
    # On pale stock overlapping translucent inks absorb additional light. On
    # dark stock the brighter pigments read like a more opaque screenprint.
    absorption = np.minimum(255, ink * accent / np.maximum(paper, 1))
    opacity = np.clip((150 - paper.mean()) / 100, 0, 1)
    overlap = absorption * (1 - opacity) + (ink * 0.7 + accent * 0.3) * opacity
    period = max(2, scale)
    rng = np.random.default_rng(seed)
    dx = max(1, round(scale * 0.38)) * rng.choice([-1, 1])
    dy = max(1, round(scale * 0.19)) * rng.choice([-1, 1])
    shifted_x = np.clip(np.arange(width) - dx, 0, width - 1)
    for top, bottom in _stripes(gray.size):
        tone = np.asarray(gray.crop((0, top, width, bottom)), dtype=np.float32) / 255
        y = np.arange(top, bottom, dtype=np.float32)[:, None] + 0.5
        if style == "halftone":
            dot = _screen(1 - tone, x, y, period, 25)[..., None]
            rgb = paper + dot * (ink - paper)
        else:
            rows = np.clip(np.arange(top, bottom) - dy, 0, height - 1)
            first, last = int(rows[0]), int(rows[-1])
            neighboring = np.asarray(gray.crop((0, first, width, last + 1)), dtype=np.float32)
            shifted = neighboring[(rows - first)[:, None], shifted_x] / 255
            warm = _screen(np.minimum(0.91, (1 - shifted) * 1.65), x - dx, y - dy, period, 18)
            dark = _screen(np.clip((0.78 - tone) / 0.76, 0, 1), x, y, period, 54)
            warm, dark = warm[..., None], dark[..., None]
            under = paper + (accent - paper) * warm
            over = ink + (overlap - ink) * warm
            rgb = under + (over - under) * dark
            # Fine paper tooth has more impact where an ink deposit is thick.
            grain = rng.standard_normal(tone.shape, dtype=np.float32)[..., None]
            rgb += grain * (1.3 + 2.5 * np.maximum(warm, dark))
        tile = Image.fromarray(np.clip(rgb, 0, 255).round().astype(np.uint8))
        result.paste(tile, (0, top))
    return result


def _gradient(gray, paper, ink, accent, scale):
    # A heavily simplified luminance field retains the direction and placement
    # of major light masses while dissolving lettering and product details.
    longest = max(gray.size)
    samples = max(4, min(20, round(72 / max(scale, 1))))
    low_size = tuple(max(1, round(n * samples / longest)) for n in gray.size)
    small = gray.resize(low_size, Image.Resampling.BOX)
    small = small.filter(ImageFilter.GaussianBlur(max(0.8, samples * 0.14)))
    lo, hi = small.getextrema()
    if hi - lo > 8:
        # Preserve some original tonal scale even in a mostly pale photograph.
        small = small.point(lambda n: round(0.35 * n + 0.65 * (n - lo) * 255 / (hi - lo)))
    ramp = _palette_image(small, [ink, accent, paper])
    return ramp.resize(gray.size, Image.Resampling.BICUBIC)


def paint(image, style, paper, ink, accent, scale, seed):
    """Render one RGB image, preserving dimensions. Caller owns alpha handling."""
    scale = max(1, min(64, int(scale)))
    if style in EXTRA_STYLES:
        return EXTRA_STYLES[style](image, paper, ink, accent, scale, seed)
    gray = ImageOps.grayscale(image)
    if style == "duotone":
        return _palette_image(gray, [ink, paper])
    if style == "dither":
        return _ordered(gray, paper, ink, scale)
    if style in {"halftone", "riso"}:
        return _print_layers(gray, style, paper, ink, accent, scale, seed)
    if style == "gradient":
        return _gradient(gray, paper, ink, accent, scale)
    raise ValueError(f"Unknown effect: {style}")
