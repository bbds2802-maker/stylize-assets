"""Fluted-glass refraction and environment-mapped metallic relief."""

import math

import numpy as np
from PIL import Image


def _rows(width, height):
    count = max(1, min(96, 160000 // width))
    for start in range(0, height, count):
        yield start, min(start + count, height)


def _layer(rgb):
    return Image.fromarray(np.clip(rgb, 0, 255).round().astype(np.uint8))


def _sample(source, x, y):
    """Bilinear pixel-center sampling with clamped image edges."""
    height, width = source.shape[:2]
    x, y = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (x - x0).astype(np.float32)[..., None], (y - y0).astype(np.float32)[..., None]
    top = source[y0, x0] * (1 - fx) + source[y0, x1] * fx
    bottom = source[y1, x0] * (1 - fx) + source[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def reeded_glass(image, paper, ink, accent, scale, seed):
    """Bend the source through parallel convex flutes, preserving source hue."""
    width, height = image.size
    source = np.asarray(image.convert("RGB"), dtype=np.uint8)
    paper, ink, accent = [np.asarray(c, dtype=np.float32) for c in (paper, ink, accent)]
    pitch = max(3.0, float(scale) * 3.7)
    rng = np.random.default_rng(seed)
    angle = math.radians(rng.uniform(-4.5, 4.5))
    nx, ny = np.float32(math.cos(angle)), np.float32(math.sin(angle))
    phase = np.float32(rng.uniform(0, 1))
    x = np.arange(width, dtype=np.float32)[None, :]
    result = Image.new("RGB", image.size)
    for top, bottom in _rows(width, height):
        y = np.arange(top, bottom, dtype=np.float32)[:, None]
        cell = ((x * nx + y * ny) / pitch + phase) % 1
        axis = cell * 2 - 1
        # Slope increases toward each ridge; the reset at the joint splits
        # contours crossing adjacent lenses like actual fluted glass.
        offset = pitch * (0.38 * axis + 0.55 * axis**3)
        rgb = _sample(source, x + offset * nx, y + offset * ny)
        bright = (0.045 + 0.42 * np.exp(-((cell - 0.15) / 0.065)**2))[..., None]
        shadow = (0.04 + 0.19 * np.exp(-((cell - 0.91) / 0.095)**2))[..., None]
        tint = (0.055 * (1 - axis**2))[..., None]
        rgb += (accent - rgb) * tint
        rgb += (ink - rgb) * shadow
        rgb += (0.4 * paper + 0.6 * 255 - rgb) * bright
        result.paste(_layer(rgb), (0, top))
    return result


def _box_mean(values, radius, axis):
    pads = [(0, 0), (0, 0)]
    pads[axis] = (radius + 1, radius)
    sums = np.pad(values, pads, mode="edge").cumsum(axis=axis, dtype=np.float32)
    length = 2 * radius + 1
    if axis == 0:
        return (sums[length:] - sums[:-length]) / length
    return (sums[:, length:] - sums[:, :-length]) / length


def _gradients(gray, top, bottom, radius):
    """Take gradients from a smoothly varying, floating-point relief map."""
    width, height = gray.size
    margin = 3 * radius + 1
    start, end = max(0, top - margin), min(height, bottom + margin)
    slab = np.asarray(gray.crop((0, start, width, end)), dtype=np.float32) / 255
    # Three running boxes closely approximate a Gaussian. Retaining decimals
    # avoids the etched contour steps that 8-bit blur produces in reflections.
    for _ in range(3):
        slab = _box_mean(_box_mean(slab, radius, 0), radius, 1)
    iy = np.arange(top - start, bottom - start)
    center = slab[iy]
    dx = np.zeros_like(center)
    if width > 1:
        dx[:, 1:-1] = (center[:, 2:] - center[:, :-2]) * 0.5
        dx[:, 0] = center[:, 1] - center[:, 0]
        dx[:, -1] = center[:, -1] - center[:, -2]
    dy = (slab[np.minimum(iy + 1, len(slab) - 1)] - slab[np.maximum(iy - 1, 0)]) * 0.5
    return center, dx, dy


def _reflection_palette(paper, ink, accent):
    """Vertical cross section of a studio: softboxes, flags and colored floor."""
    pale = 0.62 * paper + 0.38 * 255
    steel = 0.48 * paper + 0.22 * ink + 0.30 * np.array([152, 169, 182])
    deep = 0.70 * ink + 0.30 * np.array([13, 21, 30])
    color = accent * 0.54 + steel * 0.46
    stops = [0, .13, .19, .27, .34, .42, .47, .50, .53, .59, .68, .75, .82, .90, 1]
    shades = [deep, steel, pale, steel, color, deep, deep, steel, pale, pale, steel,
              color, deep, steel, pale]
    return np.asarray([np.interp(np.linspace(0, 1, 2048), stops, channel)
                       for channel in np.array(shades).T], dtype=np.float32).T


def chrome(image, paper, ink, accent, scale, seed):
    """Infer rounded relief from luminance and reflect striped studio lights."""
    width, height = image.size
    scale = max(1, min(64, int(scale)))
    radius = max(1.0, scale * 0.92)
    gray = image.convert("L")
    paper, ink, accent = [np.asarray(c, dtype=np.float32) for c in (paper, ink, accent)]
    environment = _reflection_palette(paper, ink, accent)
    rng = np.random.default_rng(seed)
    tilt = np.float32(rng.uniform(-0.08, 0.08))
    x = np.arange(width, dtype=np.float32)[None, :] / max(1, width - 1)
    result = Image.new("RGB", image.size)
    for top, bottom in _rows(width, height):
        y = np.arange(top, bottom, dtype=np.float32)[:, None] / max(1, height - 1)
        z, bx, by = _gradients(gray, top, bottom, max(1, round(radius)))
        detail, fx, fy = _gradients(gray, top, bottom, max(1, round(radius * 0.23)))
        nx = -(bx * radius * 3.1 + fx * radius * 0.32)
        ny = -(by * radius * 3.1 + fy * radius * 0.32)
        # Project reflected view rays onto a studio-light strip; the smoothed
        # height tilts the apparent surface around large light/dark masses.
        normal_length_sq = 1 + nx**2 + ny**2
        reflected = 2 * (ny * 0.84 + nx * 0.54) / normal_length_sq
        view = 0.21 + z * 0.49 + (0.5 - y) * 0.21 + tilt * (x - 0.5) + reflected * 0.39
        idx = np.rint(np.clip(view, 0, 1) * (len(environment) - 1)).astype(np.int32)
        rgb = environment[idx] * (0.77 + detail[..., None] * 0.23)
        # Keep high-frequency features visible where bright reflections cross.
        rgb += ((detail - z) * 85)[..., None]
        result.paste(_layer(rgb), (0, top))
    return result
