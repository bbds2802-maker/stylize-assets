"""Drawing and painting interpretations of a supplied image."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from printing import bitmap, delta, mix, plate, unit


@plate
def watercolor(s):
    pitch = s.pitch
    fiber = s.cloud(max(2, pitch * 0.52))
    distance = (fiber - 0.5) * max(1.4, pitch * 0.68)
    wet = unit(s.image.filter(ImageFilter.GaussianBlur(max(0.8, pitch * 0.22))))
    pigment = s.sample(wet, distance, (s.cloud(pitch * 0.64) - 0.5) * pitch * 0.55)
    tint = mix(s.ramp(s.blur(pitch * 0.24)), pigment, 0.71)
    tone = 1 - s.luma
    pools = np.clip((s.blur(max(1, pitch * 0.64)) - s.luma) * 4, 0, 1)
    wash = 0.25 + 0.62 * tone ** 0.58 + 0.14 * pools
    scattering = s.cloud(max(8, pitch * 2.8)) * 0.13 + fiber * 0.06
    wash = np.clip(wash + scattering - 0.08, 0, 1)
    result = mix(s.paper, tint, wash)
    result = mix(result, s.ink, pools * 0.20)
    return result + s.grain()[..., None] * (0.01 + tone[..., None] * 0.006)


def _working_brush(s, spacing, length, jitter, kind):
    """Lay discrete, contour-oriented paint strokes in broad-to-fine passes."""
    softened = s.image.filter(ImageFilter.GaussianBlur(max(1, spacing * 0.26)))
    original = np.asarray(s.image)
    canvas = softened.copy()
    tones = s.blur(max(1, spacing * 0.26))
    dx, dy = delta(tones)
    draw = ImageDraw.Draw(canvas)
    for factor in (1.65, 0.8):
        step = max(2, round(spacing * factor))
        for y in range(0, s.h, step):
            for x in range(0, s.w, step):
                ix = min(s.w - 1, max(0, x + int(s.rng.integers(-step // 2, step // 2 + 1))))
                iy = min(s.h - 1, max(0, y + int(s.rng.integers(-step // 2, step // 2 + 1))))
                vx, vy = 1 - 55 * dy[iy, ix], 55 * dx[iy, ix] - 0.37
                theta = math.atan2(vy, vx) + s.rng.uniform(-jitter, jitter)
                cx, cy = math.cos(theta), math.sin(theta)
                radius = step * s.rng.uniform(length * 0.65, length)
                thick = max(1, round(step * s.rng.uniform(0.4, 0.9)))
                head = (ix - radius * cx, iy - radius * cy)
                tail = (ix + radius * cx, iy + radius * cy)
                color = original[iy, ix].astype(np.float32) / 255
                color = 0.86 * color + 0.14 * mix(s.ink, s.paper, tones[iy, ix])
                color += s.rng.normal(0, 0.018)
                body = tuple((color.clip(0, 1) * 255).astype(int))
                if kind == "oil":
                    draw.line((head, tail), fill=body, width=thick)
                    lip = tuple(((color + 0.055).clip(0, 1) * 255).astype(int))
                    offset = (cy * thick * 0.22, -cx * thick * 0.22)
                    draw.line((head[0]+offset[0], head[1]+offset[1], ix+offset[0], iy+offset[1]),
                              width=max(1, thick // 6), fill=lip)
                else:
                    w = thick * 0.59
                    draw.polygon([head, (ix - w*cy, iy + w*cx), tail, (ix + w*cy, iy - w*cx)], fill=body)
    return canvas


@plate
def oil_paint(s):
    spacing = max(3.8, s.pitch * 0.92, min(s.w, s.h) / 130)
    return _working_brush(s, spacing, length=1.15, jitter=0.27, kind="oil")


@plate
def charcoal(s):
    blurred = s.blur(max(1, s.pitch * 0.75))
    local = np.clip((blurred - s.luma) * 5.2, 0, 0.8)
    mass = np.clip((0.92 - s.luma) * 1.14 + local * 0.81, 0, 1)
    fragments = s.cloud(max(1, s.pitch * 0.34))
    ash = np.clip(0.8 + s.grain() * 0.16 + (fragments - 0.5) * 0.36, 0.15, 1.0)
    smudge = np.clip((1 - blurred) * 0.33, 0, 1)
    return mix(mix(s.paper, s.ink, smudge), s.ink, ash * (mass ** 1.42))


@plate
def chalk_pastel(s):
    x, y = s.xy
    field = s.cloud(max(2, s.pitch * 0.42))
    pastel = np.sqrt(s.color) * 0.73 + s.ramp(s.luma) * 0.27
    direction = x * 0.91 + y * 0.42 + field * 2.8
    scratch = 0.5 + 0.5 * np.sin(direction * (2 * math.pi / max(2.8, s.pitch * 0.42)))
    coverage = np.clip(0.84 + field * 0.14 - 0.21 * scratch + 0.135 * s.grain(), 0.25, 1)
    backing = mix(s.paper, s.accent, 0.15)
    return mix(backing, pastel, coverage)


@plate
def pen_ink(s):
    tone = s.blur(max(0.65, s.pitch * 0.09))
    gx, gy = delta(tone)
    fine = np.sqrt(gx * gx + gy * gy)
    bold = np.clip((s.blur(max(1.8, s.pitch * 0.63)) - tone) * 8, 0, 1)
    pen = np.clip((fine - 0.004) * 17 + bold * 0.68, 0, 1)
    pen = np.maximum(pen, np.clip((0.23 - tone) * 4.4, 0, 1))
    return mix(s.paper, s.ink, pen)


@plate
def gouache(s):
    """Opaque finite-palette pigment with dry brush tooth and matte highlights."""
    soft = s.image.filter(ImageFilter.GaussianBlur(max(0.65, s.pitch * 0.24)))
    chips = unit(soft.quantize(colors=15, method=Image.Quantize.MEDIANCUT).convert("RGB"))
    pigment = mix(chips, s.ramp(s.luma), 0.29)
    pigment = mix(pigment, s.paper, np.clip((s.luma - 0.58) * 0.42, 0, 0.22))
    dry = (s.cloud(max(2.5, s.pitch * 0.44)) - 0.5) * 0.029 + s.grain() * 0.012
    return pigment + dry[..., None]


@plate
def blueprint(s):
    x, y = s.xy
    gx, gy = delta(s.blur(max(0.5, s.pitch * 0.12)))
    outlines = np.clip(np.hypot(gx, gy) * 30 + np.abs(s.luma - s.blur(s.pitch * 0.7)) * 2, 0, 1)
    navy = mix(np.array([0.035, 0.15, 0.36]), s.ink, 0.28)
    cyan = mix(np.array([0.53, 0.85, 0.92]), s.paper, 0.23)
    pitch = max(7, round(s.pitch * 3))
    grid = (np.minimum(x % pitch, y % pitch) < 0.8).astype(np.float32) * 0.14
    major = (np.minimum(x % (pitch * 4), y % (pitch * 4)) < 1).astype(np.float32) * 0.13
    base = mix(navy, cyan, 0.08 * (1 - s.luma) + grid + major)
    return mix(base, mix(s.paper, np.ones(3), 0.48), outlines ** 0.69)


@plate
def double_exposure(s):
    x, y = s.xy
    mirror = ImageOps.mirror(s.image)
    angle = float(s.rng.uniform(-8, -4))
    mirror = mirror.rotate(angle, Image.Resampling.BICUBIC, fillcolor=(248, 248, 248))
    second = s.sample(unit(ImageOps.grayscale(mirror)), s.w * 0.13, -s.h * 0.045)
    silhouette = np.clip((0.88 - s.luma) * 1.83, 0, 1)
    primary = mix(s.paper, s.ink, (1 - s.luma) * 0.75)
    ghost = mix(s.paper, s.accent, (1 - second) ** 0.8)
    # The second exposure emerges in the shadows and leaves a weaker outward ghost.
    reverse = mix(s.ink, ghost, 0.15 + 0.83 * second)
    return mix(mix(primary, ghost, (1 - second) * 0.22), reverse, silhouette * 0.86)


@plate
def edge_trace(s):
    # Threshold Gaussian derivative ridges at two scales, using a second ink on broad edges.
    gx, gy = delta(s.blur(max(0.55, s.pitch * 0.12)))
    dx, dy = delta(s.blur(max(1.2, s.pitch * 0.56)))
    fine = np.clip((np.hypot(gx, gy) - 0.012) * 78, 0, 1)
    broad = np.clip((np.hypot(dx, dy) - 0.007) * 55, 0, 1)
    under = mix(s.paper, s.accent, s.sample(broad, -max(1, s.pitch * 0.35), 0) * 0.85)
    return mix(under, s.ink, fine)


@plate
def cross_hatch(s):
    x, y = s.xy
    period = max(3.8, s.pitch * 0.98)
    bend = (s.blur(period * 1.3) - 0.5) * period * 0.7
    darkness = 1 - s.luma
    result = mix(s.paper, s.accent, darkness * 0.16)
    for angle, start, spacing in ((-0.85, 0.05, 1), (0.67, 0.29, 1.27), (0.13, 0.56, 0.91)):
        phase = (x * math.cos(angle) + y * math.sin(angle) + bend) / (period * spacing)
        dist = np.abs((phase + 0.5) % 1 - 0.5) * period * spacing
        width = np.clip((darkness - start) * 0.31, 0, 0.29) * period
        coverage = np.where(darkness > start, np.clip(width + 0.48 - dist, 0, 1), 0)
        result = mix(result, s.ink, coverage)
    return result


@plate
def emboss(s):
    field = s.blur(max(0.7, s.pitch * 0.2))
    gx, gy = delta(field)
    light = np.tanh((gx * 0.78 + gy * 0.62) * max(9, s.pitch * 2.1))
    stock = mix(s.paper, s.accent, 0.32)
    shade = mix(stock, s.ink, np.maximum(0, -light) * 0.86)
    return mix(shade, np.ones(3), np.maximum(0, light) * 0.95) + s.grain()[..., None] * 0.007


@plate
def painterly(s):
    spacing = max(4.5, s.pitch * 1.25, min(s.w, s.h) / 125)
    wash = _working_brush(s, spacing, length=1.04, jitter=1, kind="facet")
    tone = ImageOps.posterize(wash, 5)
    return Image.blend(wash, tone, 0.42)


STYLES = {
    "watercolor": ("水彩", watercolor), "oil-paint": ("油画笔触", oil_paint),
    "charcoal": ("炭笔", charcoal), "chalk-pastel": ("粉彩", chalk_pastel),
    "pen-ink": ("钢笔墨绘", pen_ink), "gouache": ("水粉", gouache),
    "blueprint": ("工程蓝图", blueprint), "double-exposure": ("双重曝光", double_exposure),
    "edge-trace": ("轮廓描摹", edge_trace), "cross-hatch": ("交叉排线", cross_hatch),
    "emboss": ("压纹浮雕", emboss), "painterly": ("绘画色块", painterly),
}
