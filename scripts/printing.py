"""Procedural printmaking plates and shared raster utilities for the craft effects."""

from functools import cached_property
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def unit(image):
    return np.asarray(image, dtype=np.float32) / 255


def bitmap(values):
    return Image.fromarray(np.uint8(np.clip(values, 0.0, 1.0) * 255 + 0.5))


def mix(first, second, coverage):
    if isinstance(coverage, np.ndarray) and coverage.ndim == 2:
        coverage = coverage[..., None]
    return first + (second - first) * coverage


def delta(field):
    """Finite differences with edge replication, including one-pixel dimensions."""
    padded = np.pad(field, 1, mode="edge")
    return (padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5, (padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5


class Surface:
    def __init__(self, image, paper, ink, accent, scale, seed):
        self.image = image
        self.w, self.h = image.size
        self.paper, self.ink, self.accent = [np.asarray(c, dtype=np.float32) / 255 for c in (paper, ink, accent)]
        self.pitch = max(1, scale)
        self.rng = np.random.default_rng(seed)
        self.gray = ImageOps.grayscale(image)

    @cached_property
    def luma(self):
        return unit(self.gray)

    @cached_property
    def color(self):
        return unit(self.image)

    @cached_property
    def xy(self):
        return np.arange(self.w, dtype=np.float32)[None, :], np.arange(self.h, dtype=np.float32)[:, None]

    def grain(self):
        return self.rng.standard_normal((self.h, self.w), dtype=np.float32)

    def cloud(self, pitch):
        """Bicubic interpolation of random values, constant in a one-pixel direction."""
        size = tuple(max(1, math.ceil(n / max(pitch, 1))) for n in self.image.size)
        noise = self.rng.integers(0, 256, (size[1], size[0]), dtype=np.uint8)
        return unit(Image.fromarray(noise).resize(self.image.size, Image.Resampling.BICUBIC))

    def blur(self, radius):
        return unit(self.gray.filter(ImageFilter.GaussianBlur(radius)))

    def ramp(self, light):
        dark_half = mix(self.ink, self.accent, np.clip(light * 2, 0, 1))
        return mix(dark_half, self.paper, np.clip(2 * light - 1, 0, 1))

    def sample(self, field, dx, dy):
        x, y = self.xy
        xs = np.clip(np.rint(x + dx).astype(np.intp), 0, self.w - 1)
        ys = np.clip(np.rint(y + dy).astype(np.intp), 0, self.h - 1)
        return field[ys, xs]


def plate(algorithm):
    def render(image, paper, ink, accent, scale, seed):
        # Bound memory for local tone, displacement, and colour fields at poster sizes.
        size = image.size
        ratio = min(1.0, 1792 / max(size))
        if ratio != 1:
            image = image.resize(tuple(max(1, round(n * ratio)) for n in size), Image.Resampling.LANCZOS)
        surface = Surface(image.convert("RGB"), paper, ink, accent, scale * ratio, seed)
        output = algorithm(surface)
        if not isinstance(output, Image.Image):
            output = bitmap(output)
        if output.size != size:
            output = output.resize(size, Image.Resampling.LANCZOS)
        return output.convert("RGB")
    render.__name__ = algorithm.__name__
    return render


@plate
def photocopy(s):
    # The drum carries a soft continuous toner image with faint horizontal roller bands.
    x, y = s.xy
    detail = s.luma - s.blur(1 + s.pitch * 0.17)
    density = np.clip((0.83 - s.luma) * 1.4 - detail * 0.95, 0, 1)
    band = np.sin(y * (1.3 / max(1.4, s.pitch * 0.34)) + 0.2 * np.sin(x / 91))
    toner = density + (s.grain() * 0.064 + 0.034 * band) * (0.2 + density * 0.8)
    return mix(s.paper, s.ink, np.clip(toner, 0, 1))


@plate
def xerox(s):
    # Several uneven generations harden the blacks and leave specks of lost toner.
    x, y = s.xy
    stray = (s.cloud(s.pitch * 10) - 0.5) * 0.09
    warped = s.sample(s.luma, np.sin(y / (s.pitch * 2.7)) * s.pitch * 0.25, 0)
    toner = 1 - np.clip((warped + stray + s.grain() * 0.055 - 0.48) * 16, 0, 1)
    crease = np.abs(y - (s.h * 0.72 + np.sin(x / max(1, s.w) * 3.2) * s.pitch * 0.7))
    toner *= 1 - 0.35 * np.exp(-crease / max(0.8, s.pitch * 0.15))
    toner *= 1 - 0.8 * (s.grain() > 2.0)
    return mix(s.paper, s.ink, toner)


@plate
def ink_bleed(s):
    radius = max(1, min(5, round(s.pitch * 0.16)))
    pool = 1 - unit(s.gray.filter(ImageFilter.MinFilter(radius * 2 + 1)))
    fiber = s.cloud(max(1.7, s.pitch * 0.34)) - 0.5
    halo = s.sample(pool, fiber * s.pitch * 0.95, (s.cloud(2.8) - 0.5) * s.pitch * 0.7)
    rim = np.clip((halo - (1 - s.luma)) * 2.8, 0, 0.8)
    density = np.clip((halo - 0.15 + fiber * 0.12) * 1.36, 0, 1)
    return mix(mix(s.paper, s.accent, rim), s.ink, density ** 1.24)


@plate
def scatter(s):
    """Scatter displaced printed fragments, keeping a quieter intact base impression."""
    base = bitmap(mix(s.paper, s.ink, (1 - s.luma) * 0.58))
    printed = bitmap(s.ramp(s.luma))
    step = max(4, round(s.pitch * 1.55))
    for y in range(0, s.h, step):
        for x in range(0, s.w, step):
            if s.rng.random() > 0.66:
                continue
            w = int(s.rng.integers(max(2, step // 3), step * 2))
            h = int(s.rng.integers(1, max(2, round(step * 0.77))))
            box = (x, y, min(x + w, s.w), min(y + h, s.h))
            dist = s.rng.normal(0, step * 0.92, 2).astype(int)
            base.paste(printed.crop(box), (x + int(dist[0]), y + int(dist[1])))
    return base


@plate
def moire(s):
    x, y = s.xy
    period = max(3.3, s.pitch * 1.37)
    wave = np.sin((x * 0.55 + y * 0.83) / max(60, min(s.w, s.h)) * 3.5)
    phase = (x * 0.95 + y * 0.30) * (2 * math.pi / period)
    secondary = (x * 0.91 + y * 0.42) * (2 * math.pi / (period * 1.035)) + 1.6 * wave
    threshold_value = 0.82 - (1 - s.luma) * 1.66
    first = np.clip((np.sin(phase) - threshold_value) * (period / 4) + 0.5, 0, 1)
    second = np.clip((np.sin(secondary) - threshold_value - 0.05) * (period / 4) + 0.5, 0, 1)
    return mix(mix(s.paper, s.accent, first * 0.92), s.ink, second * 0.93)


@plate
def misregistration(s):
    shift = max(1, round(s.pitch * 0.86))
    dark = np.clip((0.78 - s.luma) * 1.57, 0, 1)
    base = np.clip((0.94 - s.sample(s.luma, -shift, shift * 0.45)) * 1.55, 0, 1)
    # Two independently positioned spot plates. An ink overlap gets its own rich tone.
    substrate = mix(s.paper, s.accent, base)
    overprint = mix(s.ink, s.ink * s.accent, 0.45 * base)
    return mix(substrate, overprint, dark)


@plate
def threshold(s):
    # Otsu's threshold keeps a meaningful silhouette across pale and dark stock.
    hist = np.asarray(s.gray.histogram(), dtype=np.float64)
    mass = np.cumsum(hist)
    moment = np.cumsum(hist * np.arange(256))
    variance = (moment[-1] * mass - moment * mass[-1]) ** 2 / np.maximum(mass * (mass[-1] - mass), 1)
    level = np.argmax(variance) / 255 if np.any(variance) else 0.5
    return mix(s.paper, s.ink, np.float32(s.luma <= level))


@plate
def bleach_stain(s):
    x, y = s.xy
    field = s.cloud(max(25, min(s.w, s.h) / 4.5)) * 0.68 + s.cloud(s.pitch * 3.4) * 0.32
    stain = np.clip((field - 0.57) * 4.8, 0, 1)
    crust = np.exp(-((field - 0.62) / 0.043) ** 2)
    developed = mix(s.ramp(s.luma), s.color, 0.28)
    developed = mix(developed, s.accent, crust * 0.46)
    bleach = mix(s.paper, np.ones(3, dtype=np.float32), 0.31)
    return mix(developed, bleach, stain * 0.86) + s.grain()[..., None] * 0.016


@plate
def linocut(s):
    # Short gouge marks, individually placed and rotated by the local contour.
    pitch = max(3.7, s.pitch * 1.16, min(s.w, s.h) / 245)
    tone = s.blur(max(0.8, pitch * 0.32))
    gx, gy = delta(tone)
    support = np.clip((tone - 0.66) * 3.5, 0, 1)
    canvas = bitmap(mix(s.ink, s.paper, support))
    draw = ImageDraw.Draw(canvas)
    light = tuple((s.paper * 255).astype(int))
    tint = tuple((mix(s.paper, s.accent, 0.35) * 255).astype(int))
    for row in range(math.ceil(s.h / pitch)):
        for col in range(math.ceil(s.w / pitch)):
            x = (col + ((row % 2) * 0.5) + s.rng.uniform(-0.17, 0.17)) * pitch
            y = (row + s.rng.uniform(-0.13, 0.13)) * pitch
            j, i = min(s.h - 1, max(0, round(y))), min(s.w - 1, max(0, round(x)))
            t = float(tone[j, i])
            if t < 0.075 or s.rng.random() < (1 - t) ** 3:
                continue
            angle = math.atan2(40 * gx[j, i] - 0.33, 1 - 40 * gy[j, i]) + s.rng.uniform(-0.11, 0.11)
            length, width = pitch * (0.48 + t * 0.58), pitch * (0.05 + 0.34 * t)
            ux, uy = math.cos(angle), math.sin(angle)
            draw.polygon([(x - length*ux, y - length*uy), (x-width*uy, y+width*ux),
                          (x + length*ux, y + length*uy), (x+width*uy, y-width*ux)],
                         fill=tint if s.rng.random() < 0.13 else light)
    return canvas


STYLES = {
    "photocopy": ("复印机", photocopy), "xerox": ("重曝复印", xerox),
    "ink-bleed": ("油墨洇边", ink_bleed), "scatter": ("碎片散落", scatter),
    "moire": ("摩尔纹", moire), "misregistration": ("套印偏移", misregistration),
    "threshold": ("阈值黑白", threshold), "bleach-stain": ("漂白斑痕", bleach_stain),
    "linocut": ("胶版刻印", linocut),
}
