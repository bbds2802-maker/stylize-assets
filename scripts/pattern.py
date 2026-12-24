"""Build a seamless half-drop repeat from one image, using only Pillow."""

import random

from PIL import Image, ImageDraw, ImageOps


def _blend(first, second, fraction):
    return tuple(round(a + (b - a) * fraction) for a, b in zip(first, second))


def _fit(image, bounds):
    factor = min(bounds[0] / image.width, bounds[1] / image.height)
    size = tuple(max(1, round(length * factor)) for length in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


def _make_stamp(source, cutout, bounds, paper, pigment, trim):
    """Preserve cutout contours; give a full-frame photo a narrow ink keyline."""
    source = _fit(source, bounds)
    alpha = source.getchannel("A")
    lightness = source.convert("L")
    visible = alpha.point(lambda value: 255 if value > 32 else 0)
    histogram = lightness.histogram(mask=visible)
    occupied = [index for index, count in enumerate(histogram) if count]
    if cutout and occupied and occupied[-1] - occupied[0] < 14:
        color = Image.new("RGB", source.size, pigment)
    else:
        tones = ImageOps.autocontrast(lightness, cutoff=0.6, mask=visible)
        highlight = _blend(paper, pigment, 0.20 if cutout else 0.06)
        color = ImageOps.colorize(tones, black=pigment, white=highlight)
    if cutout:
        color.putalpha(alpha)
        return color

    width, height = color.size
    radius = round(min(width, height) * 0.09)
    keyline = max(1, round(min(width, height) * 0.012))
    mask = Image.new("L", color.size)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius, fill=255)
    ImageDraw.Draw(color).rounded_rectangle(
        (0, 0, width - 1, height - 1), radius, outline=trim, width=keyline
    )
    color.putalpha(mask)
    return color


def _wrapped_paste(canvas, stamp, center):
    left = round(center[0] - stamp.width / 2) % canvas.width
    top = round(center[1] - stamp.height / 2) % canvas.height
    offsets_x = (left, left - canvas.width) if left + stamp.width > canvas.width else (left,)
    offsets_y = (top, top - canvas.height) if top + stamp.height > canvas.height else (top,)
    for y in offsets_y:
        for x in offsets_x:
            canvas.paste(stamp, (x, y), stamp.getchannel("A"))


def make_tile(motif, size, paper, ink, accent, seed):
    """Return an RGB tile. Repeating the exported image preserves cut-off motifs."""
    width, height = size
    if min(width, height) < 1:
        raise ValueError("Tile dimensions must be positive.")
    motif = motif.convert("RGBA")
    alpha = motif.getchannel("A")
    bbox = alpha.getbbox()
    if bbox is None:
        raise ValueError("The motif is completely transparent.")
    cutout = alpha.getextrema()[0] < 250
    motif = motif.crop(bbox)

    # An even row count closes the stagger at the vertical repeat boundary.
    pitch = min(width, height) / 2
    columns = max(2, round(width / pitch))
    rows = max(2, 2 * round(height / pitch / 2))
    step_x, step_y = width / columns, height / rows
    bounds = (max(1, round(step_x * 0.76)), max(1, round(step_y * 0.71)))
    rng = random.Random(seed)
    tilt = rng.choice((-1, 1)) * rng.uniform(5, 11)
    stamps = []
    for pigment, angle in ((ink, tilt), (accent, tilt * 0.55)):
        stamp = _make_stamp(motif, cutout, bounds, paper, pigment, _blend(pigment, ink, 0.55))
        stamp = stamp.rotate(angle, Image.Resampling.BICUBIC, expand=True)
        # Rotation can expand a very small stamp beyond the tile.
        if stamp.width > width or stamp.height > height:
            stamp = _fit(stamp, size)
        stamps.append(stamp)

    phase_x, phase_y = rng.random(), rng.random()
    canvas = Image.new("RGB", size, paper)
    for row in range(rows):
        for col in range(columns):
            center = ((col + phase_x + 0.5 * (row % 2)) * step_x, (row + phase_y) * step_y)
            # Same graphic mark recurs in a quieter second ink; no added symbols.
            stamp = stamps[(row + col) % 2]
            _wrapped_paste(canvas, stamp, center)
    return canvas
