"""Paper collage and relief-print effects generated from a supplied RGB image."""

import math

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps


def _mix(left, right, amount):
    return tuple(round(a + amount * (b - a)) for a, b in zip(left, right))


def _strips(image):
    rows = max(1, 220000 // image.width)
    for top in range(0, image.height, rows):
        yield (0, top, image.width, min(top + rows, image.height))


def _soft_field(gray, sample_pitch, blur):
    size = tuple(max(1, round(side / sample_pitch)) for side in gray.size)
    field = gray.resize(size, Image.Resampling.BOX)
    return field.filter(ImageFilter.GaussianBlur(blur)).resize(gray.size, Image.Resampling.BICUBIC)


def _shift_mask(mask, dx, dy):
    """Translate towards bottom right, extending edge pixels out of the frame."""
    shifted = ImageChops.offset(mask, dx, dy)
    w, h = mask.size
    if dx:
        sample = shifted.crop((dx, 0, dx + 1, h))
        shifted.paste(sample.resize((dx, h)), (0, 0))
    if dy:
        sample = shifted.crop((0, dy, w, dy + 1))
        shifted.paste(sample.resize((w, dy)), (0, 0))
    return shifted


def cut_paper(image, paper, ink, accent, scale, seed):
    """Build nested colored paper shapes and cast a shadow from each raised edge."""
    pitch = max(1, min(64, int(scale)))
    gray = ImageOps.grayscale(image)
    # A broad contour smooths away film grain while the native image preserves eyes and type.
    fine = gray.filter(ImageFilter.GaussianBlur(max(0.55, pitch * 0.14)))
    gray = Image.blend(fine, _soft_field(gray, max(1, pitch / 2), 0.85), 0.72)
    gray = Image.blend(gray, ImageOps.autocontrast(gray, cutoff=(0.6, 0.6)), 0.45)
    canvas = Image.new("RGB", image.size, paper)
    rng = np.random.default_rng(seed)
    shift = float(rng.uniform(0.78, 1.12))
    dx = min(image.width - 1, max(1, round(pitch * 0.42 * shift)))
    dy = min(image.height - 1, max(1, round(pitch * 0.67 / shift)))

    # Each mask is nested inside the preceding sheet; shadows land on its actual colour.
    layers = (
        (222, _mix(paper, accent, 0.23)),
        (185, _mix(paper, accent, 0.56)),
        (145, accent),
        (99, _mix(accent, ink, 0.54)),
        (53, ink),
    )
    for boundary, color in layers:
        threshold = gray.point(lambda v: round(255 * max(0, min(1, (boundary + 1.5 - v) / 3))))
        shadow = _shift_mask(threshold, dx, dy).filter(ImageFilter.GaussianBlur(max(0.45, pitch * 0.22)))
        canvas.paste(_mix(ink, (0, 0, 0), 0.27), (0, 0), shadow.point(lambda v: round(v * 0.42)))
        canvas.paste(color, (0, 0), threshold)

    for box in _strips(canvas):
        rgb = np.array(canvas.crop(box), dtype=np.float32)
        tooth = rng.normal(0, 1.55, rgb.shape[:2]).astype(np.float32)
        rgb += tooth[:, :, None]
        canvas.paste(Image.fromarray(rgb.clip(0, 255).round().astype(np.uint8)), box[:2])
    return canvas


def _furrow(phase, duty, pitch):
    """Soft-pixel width coverage of an incised periodic groove."""
    half_dist = np.abs((phase + 0.5) % 1 - 0.5)
    line = np.clip(0.5 + (0.5 * duty - half_dist) * pitch, 0, 1)
    return np.where(duty <= 0, 0, np.where(duty >= 1, 1, line))


def woodcut(image, paper, ink, accent, scale, seed):
    """Carve tapering, flowing lines into dark ink; cross the cuts in deep shadows."""
    pitch = max(3.2, min(64, float(scale)) * 1.17)
    gray = ImageOps.grayscale(image)
    gray = Image.blend(gray, ImageOps.autocontrast(gray, cutoff=0.3), 0.42)
    detail = gray.filter(ImageFilter.UnsharpMask(radius=max(1, pitch * 0.3), percent=115, threshold=4))
    broad = _soft_field(gray, max(1, pitch), 2.0)
    rng = np.random.default_rng(seed)
    phi, psi = rng.uniform(0, 2 * math.pi, 2)
    slope = rng.uniform(-0.35, -0.18)
    height, width = image.height, image.width
    span = max(1, min(height, width))
    x = np.arange(width, dtype=np.float32)[None, :] + 0.5
    sweep = 0.043 * span * np.sin(x * (5.0 / span) + phi)
    dark = np.asarray(ink, dtype=np.float32)
    light = np.asarray(paper, dtype=np.float32)
    warm = np.asarray(accent, dtype=np.float32)
    canvas = Image.new("RGB", image.size)
    for box in _strips(gray):
        y = np.arange(box[1], box[3], dtype=np.float32)[:, None] + 0.5
        tone = np.asarray(detail.crop(box), dtype=np.float32) / 255
        field = np.asarray(broad.crop(box), dtype=np.float32) / 255
        # Bend the marks along broad light masses so strokes describe the source.
        curl = (field - 0.5) * min(0.082 * span, pitch * 7)
        drift = 0.016 * span * np.sin((x + 0.48 * y) * (8.4 / span) + psi)
        phase = (y + x * slope + curl + sweep + drift) / pitch
        cross = (0.75 * x + 0.58 * y - curl * 0.71 + 0.56 * sweep) / (pitch * 1.31)
        density = np.clip((0.96 - tone) / 0.91, 0, 1)
        main = _furrow(phase, density**1.2, pitch)
        other = _furrow(cross, np.clip((density - 0.52) * 1.52, 0, 0.77), pitch)
        mark = 1 - (1 - main) * (1 - other)
        tint = np.clip((0.94 - field) * 1.48, 0, 0.72)[:, :, None]
        stock = light + (warm - light) * tint
        rgb = stock + (dark - stock) * mark[:, :, None]
        tile = Image.fromarray(rgb.clip(0, 255).round().astype(np.uint8))
        canvas.paste(tile, box[:2])
    return canvas
