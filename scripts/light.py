"""Procedural lens, lighting and spectral effects for a single exposure."""
from functools import partial
import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from grades import gaussian, glow
from optics import _layer, _rows


def flare_points(image, count, seed):
    """Choose separated local highlights on a luminance grid."""
    w, h = image.size
    rng = np.random.default_rng(seed)
    grid = ImageOps.grayscale(image).resize((35, 26), Image.Resampling.BOX)
    lum = np.asarray(grid, dtype=np.float32)
    score = lum + rng.random(lum.shape) * 46
    for _ in range(count):
        y, x = np.unravel_index(score.argmax(), score.shape)
        score[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = -1
        yield (x + .5) * w / 35, (y + .5) * h / 26, float(lum[y, x] / 255)


def highlights(image, name, scale, seed):
    w, h = image.size
    rng = np.random.default_rng(seed)
    layer = Image.new("RGB", image.size)
    draw = ImageDraw.Draw(layer)
    short = min(w, h)
    points = list(flare_points(image, 30, seed))
    for i, (x, y, value) in enumerate(points):
        radius = rng.uniform(.02, .11) * short
        color = tuple(int(v * value) for v in (255, rng.integers(174, 255), rng.integers(150, 245)))
        if name == "bokeh":
            intensity = rng.uniform(.06, .4)
            draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                         tuple(round(v*intensity) for v in color),
                         tuple(round(v*intensity*1.7) for v in color), max(1, scale // 3))
        elif name == "lens-flare":
            u, v, _ = points[0]
            t = i / 7.5 - .85
            x, y = w/2 + (w/2-u)*t, h/2 + (h/2-v)*t
            box = x-radius, y-radius, x+radius, y+radius
            draw.ellipse(box, tuple(int(v * .12) for v in color), (65, 49, 38), max(1, scale // 3))
        else:
            if name == "starlace" and i:
                a, b, _ = min(points[:i], key=lambda point: math.hypot(x-point[0], y-point[1]))
                draw.line((x, y, a, b), (142, 159, 176), max(1, scale // 5))
            length = radius * (.45 if name == "starlace" else 1)
            for angle in np.arange(4) * np.pi / 2 + (0.7 if name == "starlace" else 0.12):
                for step in (1, .45, .17):
                    draw.line((x, y, x+length*step*np.cos(angle), y+length*step*np.sin(angle)),
                              color, max(1, round(scale / (5 * step))))
    if name == "lens-flare":
        x, y, _ = points[0]
        draw.ellipse((x-short*.065, y-short*.065, x+short*.065, y+short*.065), (255, 216, 162))
        draw.line((0, y+h*.015, w, y-h*.015), (255, 196, 112), max(1, scale // 2))
    if name == "starlace":
        image = Image.blend(image, Image.new("RGB", image.size, (9, 24, 56)), .55)
    diffuse = gaussian(layer, max(1, scale))
    if name in ("lens-flare", "bokeh"):
        layer = gaussian(layer, max(1, scale * .43))
    return ImageChops.screen(image, ImageChops.add(layer, diffuse))


def spectral(phase):
    return np.stack([np.cos(phase + offset) * .5 + .5 for offset in (0, -2.0944, 2.0944)], axis=-1)


def light(name, image, paper, ink, accent, scale, seed):
    if name in ("bokeh", "lens-flare", "sparkle", "starlace"):
        return highlights(image, name, scale, seed)
    if name == "orton":
        soft = ImageChops.screen(image, image)
        return ImageChops.multiply(soft, gaussian(soft, scale * 3))
    if name == "halation":
        edge = ImageChops.subtract(glow(image, scale, 160).convert("L"),
                                   image.convert("L").point(lambda x: max(0, (x - 170) * 3)))
        orange = ImageOps.colorize(edge, "#000000", "#ff4c14")
        return ImageChops.screen(image, ImageChops.add(orange, orange))
    if name == "dreamy-aura":
        blur = gaussian(image, scale * 2.4)
        tint = ImageOps.colorize(blur.convert("L"), ink, paper, mid=accent)
        return Image.blend(ImageChops.screen(tint, blur), image, .33)
    w, h = image.size
    result = Image.new("RGB", image.size)
    phase = np.random.default_rng(seed).uniform(0, 6.28)
    x = (np.arange(w, dtype=np.float32)[None, :] + .5) / w
    k = min(w, h) / max(1, scale)
    for top, bottom in _rows(w, h):
        y = (np.arange(top, bottom, dtype=np.float32)[:, None] + .5) / h
        rgb = np.asarray(image.crop((0, top, w, bottom)), dtype=np.float32) / 255
        lum = rgb.mean(axis=-1)
        if name == "light-leak":
            field = np.exp(-((x - .055 + .045 * np.cos(y * 4 + phase)) / .165) ** 2)
            heat = np.stack([field, field**2 * .57, field**4 * .19], -1)
            rgb = 1 - (1 - rgb) * (1 - heat)
        elif name == "holographic-foil":
            band = (x + y * .43 + .12 * np.sin(y * 7 + phase)) * k * .18 + 8 * lum
            foil = spectral(band) * .74 + .21
            rgb = (rgb * .5 + foil * (.35 + .42 * lum[..., None]))
        elif name == "aurora":
            ridge = y - .33 - .19*np.sin(5*x + phase) - .04*np.cos(15*x)
            curtain = np.exp(-np.abs(ridge) * 6) * (.78 + .22*np.cos(x*k*2))
            colors = spectral(x * 5 + y * 3 + phase)
            rgb = rgb * [.32, .41, .57] + colors * curtain[..., None] * .86
        elif name == "prism-light":
            distance = y * .65 + x - .75 + .04 * np.sin(6*y + phase)
            light_field = np.exp(-(distance/.16)**2)[..., None] * spectral(distance * 24 + phase)
            rgb = 1 - (1 - rgb * .8) * (1 - light_field * .91)
        elif name == "caustics":
            u = x * k * .15 + phase
            v = y * k * .15
            f = np.sin(u + 1.4*np.sin(v)) + np.sin(v + 1.7*np.cos(u)) + .48*np.sin(u * 1.7 + v * 1.1)
            rays = 1 / (1 + 66 * f**2)
            rgb = rgb * [.68, .89, .95] + rays[..., None] * [.43, .63, .62]
        elif name == "lenticular":
            slice_ = np.mod(x*w / max(scale * 2, 2) + y * 1.4, 1)
            alternate = rgb[:, ::-1, :] * [.9, .82, 1.1]
            rgb = np.where((slice_ < .45)[..., None], alternate, rgb) * (.82 + .18*np.sin(slice_*3.14))[..., None]
        else:
            raise ValueError(name)
        result.paste(_layer(rgb * 255), (0, top))
    return result


STYLES = {slug: (title, partial(light, slug)) for slug, title in [
    ("light-leak", "暖色漏光"), ("dreamy-aura", "柔光雾晕"), ("bokeh", "散景光斑"),
    ("orton", "奥顿柔光"), ("lens-flare", "镜头炫光"), ("halation", "红色晕光"),
    ("holographic-foil", "全息镭射箔"), ("aurora", "极光光幕"), ("prism-light", "棱镜色散"),
    ("sparkle", "星芒闪光"), ("starlace", "星座连线"), ("caustics", "水光焦散"), ("lenticular", "光栅变图")]}
