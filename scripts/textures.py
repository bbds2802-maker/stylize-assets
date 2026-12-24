"""Surface and tool-inspired graphic treatments for the companion asset renderer."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from printing import bitmap, delta, mix, plate, unit


@plate
def border_frame(s):
    w, h = s.w, s.h
    pad = max(1, min(round(min(w, h) * 0.072 + s.pitch * 0.15), max(1, (min(w, h) - 1) // 3)))
    inner = (max(1, w - 2 * pad), max(1, h - 2 * pad))
    frame = bitmap(s.paper[None, None, :] + s.grain()[..., None] * 0.012)
    # Print an inset register rule, laid over a paper mat around the entire source.
    draw = ImageDraw.Draw(frame)
    rule = max(1, round(pad * 0.034))
    outline = tuple(np.uint8(mix(s.accent, s.ink, 0.24) * 255))
    rule_pad = min(pad // 2, (w - 1) // 2, (h - 1) // 2)
    draw.rectangle((rule_pad, rule_pad, w - rule_pad - 1, h - rule_pad - 1), outline=outline, width=rule)
    fit = min(inner[0] / w, inner[1] / h)
    photo = s.image.resize((max(1, round(w * fit)), max(1, round(h * fit))), Image.Resampling.LANCZOS)
    inset = Image.blend(photo, ImageOps.colorize(ImageOps.grayscale(photo),
                                                black=tuple((s.ink * 255).astype(int)),
                                                white=tuple((s.paper * 255).astype(int))), 0.19)
    frame.paste(inset, ((w - inset.width) // 2, (h - inset.height) // 2))
    return frame


@plate
def plastic_wrap(s):
    x, y = s.xy
    spacing = max(18, s.pitch * 6.2)
    field = (0.3 * x + y) / spacing + np.sin(x / max(13, s.w / 2.8) + 0.6) * 1.8
    field += (s.cloud(spacing * 1.3) - 0.5) * 1.45
    dist = np.abs((field + 0.5) % 1 - 0.5)
    gloss = np.exp(-dist / 0.027) + np.exp(-((dist - 0.095) / 0.034) ** 2) * 0.34
    shade = np.exp(-((dist - 0.05) / 0.032) ** 2)
    warp = np.sin(2 * math.pi * field) * np.exp(-dist / 0.16) * s.pitch * 0.53
    underlying = mix(s.sample(s.color, warp * 0.29, warp), s.paper, 0.055)
    film = mix(underlying, s.ink, shade * 0.26)
    return mix(film, np.ones(3), np.minimum(1, gloss) * (0.55 + 0.17 * (1 - s.luma)))


@plate
def woven(s):
    x, y = s.xy
    pitch = max(3.4, s.pitch * 0.80)
    small_size = tuple(max(1, math.ceil(n / pitch)) for n in s.image.size)
    yarn = unit(s.image.resize(small_size, Image.Resampling.BOX).resize(s.image.size, Image.Resampling.NEAREST))
    warp_over = ((np.floor(x / pitch) + np.floor(y / pitch)).astype(np.int32) % 2) == 0
    relief_x = 0.5 - 0.5 * np.cos(2 * math.pi * ((x + 0.5) / pitch))
    relief_y = 0.5 - 0.5 * np.cos(2 * math.pi * ((y + 0.5) / pitch))
    raised = np.where(warp_over, relief_x, relief_y)
    angle = np.where(warp_over, x, y)
    nap = np.sin(2 * math.pi * angle / max(2.1, pitch / 3.0)) * 0.045
    dyed = mix(yarn, s.ramp(s.luma), 0.41)
    canvas = mix(s.ink, dyed, 0.55 + 0.45 * np.sqrt(raised))
    return mix(canvas, s.paper, np.clip(raised * 0.25 + nap, 0, 1))


@plate
def crumpled_paper(s):
    x, y = s.xy
    spacing = max(24, min(s.w, s.h) / 5.4, s.pitch * 3.2)
    # Nearest-two distances in a jittered cell lattice give irregular paper ridges.
    nx, ny = math.ceil(s.w / spacing) + 4, math.ceil(s.h / spacing) + 4
    anchors = s.rng.uniform(0.1, 0.9, (ny, nx, 2)).astype(np.float32)
    col = (x / spacing).astype(np.intp) + 1
    row = (y / spacing).astype(np.intp) + 1
    first = np.full((s.h, s.w), np.inf, dtype=np.float32)
    second = first.copy()
    for v in (-1, 0, 1):
        for u in (-1, 0, 1):
            offset = anchors[row + v, col + u]
            ax = (col - 1 + u + offset[..., 0]) * spacing
            ay = (row - 1 + v + offset[..., 1]) * spacing
            distance = ((x - ax) ** 2 + (y - ay) ** 2).astype(np.float32)
            second = np.minimum(second, np.maximum(first, distance))
            first = np.minimum(first, distance)
    fold = (np.sqrt(second) - np.sqrt(first)) / spacing
    # Individual folds vary in height, with fine broken creases in larger facets.
    pressure = s.cloud(spacing * 1.13)
    relief = (np.exp(-fold * 17) + np.exp(-fold * 3) * 0.26) * (0.3 + 0.7 * pressure)
    fine = np.abs(s.cloud(spacing * 0.48) - 0.58)
    relief += np.exp(-fine * 25) * (0.055 + 0.14 * pressure)
    gx, gy = delta(relief)
    lighting = np.tanh((gx * 0.7 + gy * 0.6) * spacing * 0.26)
    paper_image = mix(s.color, s.ramp(s.luma), 0.29)
    base = mix(paper_image, s.paper, 0.13 + relief * 0.045)
    return base + lighting[..., None] * 0.18 + s.grain()[..., None] * 0.014


@plate
def meander(s):
    # Quarter-circle paths meet their neighbours at the midpoint of every tile edge.
    x, y = s.xy
    pitch = max(8, s.pitch * 2.5)
    col, row = (x / pitch).astype(np.intp), (y / pitch).astype(np.intp)
    u, v = x % pitch / pitch, y % pitch / pitch
    grid = s.rng.integers(0, 2, (row.max() + 1, col.max() + 1), dtype=np.uint8)
    u = np.where(grid[row, col], 1 - u, u)
    radius = np.minimum(np.abs(np.hypot(u, v) - 0.5), np.abs(np.hypot(1-u, 1-v) - 0.5))
    thickness = 0.039 + (1 - s.luma) ** 1.12 * 0.23
    line = np.clip(0.5 + (thickness - radius) * pitch, 0, 1)
    substrate = mix(s.paper, s.accent, (1 - s.luma) * 0.58)
    return mix(substrate, s.ink, line)


@plate
def stippling(s):
    # One jittered candidate per cell avoids the clumps of independent random points.
    pitch = max(2.7, s.pitch * 0.57, min(s.w, s.h) / 380)
    cols, rows = math.ceil(s.w / pitch), math.ceil(s.h / pitch)
    yy, xx = np.indices((rows, cols), dtype=np.float32)
    xs = np.minimum(s.w - 1, ((xx + s.rng.uniform(0.06, 0.94, xx.shape)) * pitch).astype(np.intp))
    ys = np.minimum(s.h - 1, ((yy + s.rng.uniform(0.06, 0.94, yy.shape)) * pitch).astype(np.intp))
    tones = s.luma[ys, xs]
    selected = s.rng.random(xs.shape) < (1 - tones) ** 0.51
    dark = tuple((s.ink * 255).astype(int))
    subtle = tuple((mix(s.accent, s.ink, 0.46) * 255).astype(int))
    tinted = bitmap(mix(s.paper, s.accent, (1 - s.luma) ** 1.2 * 0.22))
    draw = ImageDraw.Draw(tinted)
    for x, y, tone in zip(xs[selected], ys[selected], tones[selected]):
        radius = max(0.49, pitch * (0.16 + 0.43 * (1 - float(tone)) ** 1.8))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=subtle if tone > 0.70 else dark)
    return tinted


@plate
def bevel(s):
    broad = s.blur(max(1, s.pitch * 0.5))
    steps = np.round(broad * 5) / 5
    polished = bitmap(steps)
    gx, gy = delta(unit(polished.filter(ImageFilter.GaussianBlur(max(1.1, s.pitch * 0.24)))))
    strength = max(11, s.pitch * 3.25)
    nx, ny = -gx * strength, -gy * strength
    invnorm = 1 / np.sqrt(1 + nx * nx + ny * ny)
    reflection = ((-0.57 * nx - 0.49 * ny + 0.66) * invnorm).clip(0, 1)
    highlight = reflection ** 8
    material = mix(s.ramp(s.luma), s.color, 0.33)
    lit = material * (0.45 + reflection[..., None] * 0.79)
    return mix(lit, np.ones(3), highlight * 0.67)


@plate
def cellular_automata(s):
    step = max(1, round(s.pitch * 0.35))
    grid_size = tuple(max(1, math.ceil(n / step)) for n in s.image.size)
    tones = unit(s.gray.resize(grid_size, Image.Resampling.BOX))
    height, width = tones.shape
    # Evolve a Rule-30 row, admitting live cells from dark source features.
    state = s.rng.random(width) > 0.51
    cells = np.empty((height, width), dtype=np.uint8)
    for y in range(height):
        light = tones[y]
        neighborhood = np.roll(state, 1) ^ (state | np.roll(state, -1))
        inherited = s.rng.random(width) < 0.60
        target = s.rng.random(width) < np.clip((0.80 - light) * 1.6, 0.025, 0.98)
        born = np.where(inherited, neighborhood, target)
        state = np.where(light > 0.72, born & (s.rng.random(width) > (light-0.72)*2.9), born)
        state |= (light < 0.31) & (s.rng.random(width) < (0.31 - light) * 2.75)
        cells[y] = state.astype(np.uint8) * 255
    field = unit(Image.fromarray(cells).resize(s.image.size, Image.Resampling.NEAREST))
    stock = mix(s.paper, s.accent, (1-s.luma) ** 1.15 * 0.68)
    return mix(stock, s.ink, field)


STYLES = {
    "border-frame": ("套色画框", border_frame), "plastic-wrap": ("塑料薄膜", plastic_wrap),
    "woven": ("织物经纬", woven), "crumpled-paper": ("褶皱纸", crumpled_paper),
    "meander": ("回旋纹", meander), "stippling": ("点描", stippling),
    "bevel": ("倒角高光", bevel), "cellular-automata": ("细胞自动机", cellular_automata),
}
