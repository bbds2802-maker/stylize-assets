"""Character screens and adaptive triangular facets for static images."""
from functools import lru_cache
from math import ceil

import numpy as np
from PIL import Image, ImageDraw

# Five columns by seven rows. Sorting by coverage keeps the tonal ramp smooth.
_GLYPHS = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 0, 4),
    ":": (0, 0, 4, 0, 0, 4, 0),
    "-": (0, 0, 0, 14, 0, 0, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "*": (0, 17, 10, 31, 10, 17, 0),
    "=": (0, 31, 31, 0, 31, 0, 0),
    "X": (17, 27, 10, 4, 10, 27, 17),
    "#": (10, 10, 31, 10, 31, 10, 10),
    "@": (14, 17, 23, 21, 23, 16, 15),
    "M": (27, 31, 31, 21, 21, 17, 17),
    "B": (30, 27, 27, 30, 27, 27, 30),
}


@lru_cache(maxsize=1)
def _glyph_atlas():
    masks = []
    for rows in _GLYPHS.values():
        bits = np.asarray(rows, dtype=np.uint8)[:, None] >> np.arange(4, -1, -1)
        masks.append(np.pad(bits & 1, ((0, 1), (0, 1))))
    return np.asarray(sorted(masks, key=np.sum), dtype=np.uint8) * 255


def ascii_art(image, paper, ink, accent, scale, seed):
    """Convert each cell's average lightness to a bitmap character."""
    cell_width = max(6, int(scale) + 3)
    cols = max(1, round(image.width / cell_width))
    rows = max(1, round(image.height / (cell_width * 8 / 6)))
    values = np.asarray(image.convert("L").resize((cols, rows), Image.Resampling.BOX))
    coverage = (255.0 - values.astype(np.float32)) / 255
    atlas = _glyph_atlas()
    indices = np.rint(coverage ** 1.17 * (len(atlas) - 1)).astype(np.uint8)
    # Tint the ground behind dense characters to retain shadow depth at thumbnail size.
    paper, ink, accent = [np.asarray(c, dtype=np.float32) for c in (paper, ink, accent)]
    shadow = (coverage ** 2 * 0.54)[..., None]
    ground = paper * (1 - shadow) + ink * shadow
    warm = (0.36 * (1 - coverage))[..., None]
    letters = ink * (1 - warm) + accent * warm
    grid_size = cols * 6, rows * 8
    ground = Image.fromarray(ground.round().astype(np.uint8)).resize(grid_size, Image.Resampling.NEAREST)
    letters = Image.fromarray(letters.round().astype(np.uint8)).resize(grid_size, Image.Resampling.NEAREST)
    glyphs = atlas[indices].transpose(0, 2, 1, 3).reshape(grid_size[::-1])
    print_image = Image.composite(letters, ground, Image.fromarray(glyphs))
    return print_image.resize(image.size, Image.Resampling.BOX if min(image.size) < 6 else Image.Resampling.NEAREST)


def _guide(image):
    reduced = image.convert("RGB")
    reduced.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    data = np.asarray(reduced).astype(np.float32)
    # Color derivatives also locate boundaries with similar luminance.
    strength = np.zeros(data.shape[:2], dtype=np.float32)
    strength[:, 1:] += np.abs(np.diff(data, axis=1)).mean(axis=2)
    strength[1:, :] += np.abs(np.diff(data, axis=0)).mean(axis=2)
    return data, strength


def _vertices(image, cols, rows, rng, strength):
    u, v = np.meshgrid(np.arange(cols + 1), np.arange(rows + 1))
    dx, dy = (image.width - 1) / cols, (image.height - 1) / rows
    x = (u + rng.uniform(-0.24, 0.24, u.shape) * ((u > 0) & (u < cols))) * dx
    y = (v + rng.uniform(-0.24, 0.24, v.shape) * ((v > 0) & (v < rows))) * dy
    sx = (strength.shape[1] - 1) / (image.width - 1)
    sy = (strength.shape[0] - 1) / (image.height - 1)
    # Move high-gradient vertices toward the nearest visible contour, preserving
    # order on each axis to keep adjacent cells from folding over one another.
    for j in range(1, rows):
        for i in range(1, cols):
            gx, gy = x[j, i] * sx, y[j, i] * sy
            if sx == 0 or sy == 0:
                continue
            left = max(0, int(gx - dx * sx * 0.23))
            top = max(0, int(gy - dy * sy * 0.23))
            area = strength[top:int(gy + dy * sy * 0.23) + 1,
                            left:int(gx + dx * sx * 0.23) + 1]
            if area.size and area.max() > max(11, area.mean() * 1.7):
                ey, ex = np.unravel_index(area.argmax(), area.shape)
                x[j, i] = np.clip((left + ex) / sx, (i - 0.35) * dx, (i + 0.35) * dx)
                y[j, i] = np.clip((top + ey) / sy, (j - 0.35) * dy, (j + 0.35) * dy)
    return np.stack([x, y], axis=-1)


def _sample(data, normalized_points):
    height, width = data.shape[:2]
    points = np.rint(normalized_points * (width - 1, height - 1)).astype(np.intp)
    return data[points[..., 1], points[..., 0]]


def _triangle_colors(samples, paper, ink, accent):
    luma = samples @ np.array([0.299, 0.587, 0.114])
    ink, accent, paper = np.array([ink, accent, paper])
    # Keep the photograph's local hues; marry them to the series' ink and paper.
    midpoint = (ink + paper) * 0.36 + accent * 0.28
    tones = np.stack([np.interp(luma, [0, 128, 255], channel)
                      for channel in zip(ink, midpoint, paper)], axis=-1)
    return (0.58 * samples + 0.42 * tones).round().astype(np.uint8)


def low_poly(image, paper, ink, accent, scale, seed):
    """Build an edge-sensitive triangular mesh and sample colors inside each face."""
    width, height = image.size
    if min(width, height) < 2:
        pixels = np.asarray(image.convert("RGB")).reshape(-1, 3)
        return Image.fromarray(_triangle_colors(pixels, paper, ink, accent).reshape(height, width, 3))
    data, strength = _guide(image)
    rng = np.random.default_rng(seed)
    spacing = max(6, scale * 4.0, max(width, height) / 112)
    cols = max(1, ceil((width - 1) / spacing))
    rows = max(1, ceil((height - 1) / spacing))
    grid = _vertices(image, cols, rows, rng, strength)
    corners = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=2)
    corners = corners.reshape(-1, 4, 2)
    extent = width - 1, height - 1
    colors = _sample(data, corners / extent)
    # Favor the diagonal whose endpoints belong to one color region.
    ac = np.linalg.norm(colors[:, 0] - colors[:, 2], axis=1)
    bd = np.linalg.norm(colors[:, 1] - colors[:, 3], axis=1)
    use_ac = ac + rng.uniform(-8, 8, ac.shape) < bd
    split_ac = corners[:, [0, 1, 2, 0, 2, 3]]
    split_bd = corners[:, [0, 1, 3, 1, 2, 3]]
    faces = np.where(use_ac[:, None, None], split_ac, split_bd).reshape(-1, 3, 2)
    weights = np.array([[0.34, 0.33, 0.33], [0.64, 0.18, 0.18],
                        [0.18, 0.64, 0.18], [0.18, 0.18, 0.64]])
    inside = weights @ (faces / extent)
    samples = _sample(data, inside).mean(axis=1)
    fills = _triangle_colors(samples, paper, ink, accent)
    antialias = 2 if max(width, height) <= 1800 else 1
    canvas = Image.new("RGB", (width * antialias, height * antialias), tuple(paper))
    draw = ImageDraw.Draw(canvas)
    # Keep the outermost polygons flush with the last sample of the larger canvas.
    enlarged = np.rint(faces / extent * (canvas.width - 1, canvas.height - 1)).astype(int)
    for face, color in zip(enlarged, fills):
        draw.polygon(face.ravel().tolist(), fill=tuple(color))
    return canvas.resize(image.size, Image.Resampling.LANCZOS) if antialias > 1 else canvas
