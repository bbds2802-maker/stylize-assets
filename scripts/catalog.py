"""Canonical effect names, bilingual selection, and persistent style IDs."""
from dataclasses import dataclass
from functools import partial
from typing import Callable
from pathlib import Path

import artistic
import dimensional
import fields
import glitch
import grades
import light
import pixels
import printing
import retro
import screen
import specials
import textures
import warps
from effects import paint


@dataclass(frozen=True)
class Style:
    slug: str
    title: str
    group: str
    apply: Callable


def legacy(slug, image, paper, ink, accent, scale, seed):
    return paint(image, slug, paper, ink, accent, scale, seed)


ORIGINALS = [
    ("duotone", "双色映射", "印刷"),
    ("dither", "有序抖色", "网屏与字符"),
    ("halftone", "半调网点", "网屏与字符"),
    ("riso", "双色孔版", "印刷"),
    ("gradient", "配套渐变", "生成背景"),
    ("pattern", "平铺纹样", "生成背景"),
    ("reeded-glass", "长虹玻璃", "变形"),
    ("chrome", "液态铬", "材质"),
    ("cut-paper", "层叠剪纸", "绘画"),
    ("woodcut", "木刻排线", "印刷"),
    ("low-poly", "低多边形", "像素与几何"),
    ("ascii", "ASCII 字符画", "网屏与字符"),
    ("contours", "等明度线", "绘画"),
    ("film", "暖调胶片", "色调"),
]

GROUPS = [
    ("绘画", artistic.STYLES),
    ("印刷", printing.STYLES),
    ("材质", textures.STYLES),
    ("光效", light.STYLES),
    ("色调", grades.STYLES),
    ("变形", warps.STYLES),
    ("实验影像", specials.STYLES),
    ("立体", dimensional.STYLES),
    ("网屏与字符", screen.STYLES),
    ("像素与几何", pixels.STYLES),
    ("信号故障", glitch.STYLES),
    ("复古", retro.STYLES),
    ("材质", fields.MATERIALS),
    ("生成背景", fields.STYLES),
    ("基础调整", grades.BASIC),
]
STYLES = {key: Style(key, title, group, partial(legacy, key)) for key, title, group in ORIGINALS}
for group, entries in GROUPS:
    for key, (title, function) in entries.items():
        if key in STYLES:
            raise RuntimeError(f"Duplicate style: {key}")
        STYLES[key] = Style(key, title, group, function)

BACKGROUNDS = {"pattern", "gradient", *fields.STYLES}
ALPHA_EFFECTS = {*warps.STYLES, *glitch.STYLES}
# Store the public numbering separately from module registration order.
INDEX = Path(__file__).with_name("style-ids.txt")
SLUGS = INDEX.read_text(encoding="utf-8").split()
if len(SLUGS) != len(STYLES) or set(SLUGS) != set(STYLES):
    raise RuntimeError("The style index does not match the renderers")
IDS = {slug: f"{index:03d}" for index, slug in enumerate(SLUGS, 1)}

# Public site terminology where the original 14 styles already had a local name.
ALIASES = {
    "fluted-glass": "reeded-glass", "halftone-dots": "halftone", "liquid-metal": "chrome",
    "image-dithering": "dither", "ditther-ascii": "ascii", "ditther-pixel-art": "pixel-art",
    "risograph": "riso", "liquid-chrome": "chrome", "cutout": "cut-paper", "topographic": "contours",
    "lego": "brick", "anaglyph-3d": "anaglyph", "orton-effect": "orton", "pen-&-ink": "pen-ink",
    "displace": "liquid-warp", "distort": "warp", "edge": "edge-trace", "recolor": "gradient-map",
    "pixelate": "mosaic", "crossstitch": "cross-stitch", "xray": "x-ray", "dreamy-grade": "dreamy",
    "neon-grade": "neon", "colorama": "color-map", "thermal-grade": "thermal-glow", "prism": "prism-light",
    "starburst": "sparkle", "scatter-lofi": "scatter", "misregister": "misregistration", "crosshatch": "cross-hatch",
    "kuwahara": "painterly", "turbulent-displace": "liquid-warp", "tile-crush": "broken-tiles",
    "motion-tile": "mirror-tiles", "optics-comp": "lens-distort", "kaleidoscope": "symmetry",
    "chromatic": "chromatic-shift", "datamosh": "data-mosh", "lens-chroma": "lens-fringing",
    "sticker": "border-frame", "weave": "woven", "crumple": "crumpled-paper",
    "pixel-circle": "circle", "pixel-diamond": "diamond", "pixel-triangle": "triangle",
    "pixel-minus": "minus", "pixel-beads": "beads", "pixel-dice": "dice",
    "gradients": "gradient", "patterns": "pattern", "ridgeline": "opaline",
}
FLUXPIC = (
    "color-panels dithering ditther-ascii ditther-pixel-art dot-circles dot-grid dot-orbit "
    "faulty-terminal fluted-glass gem-smoke god-rays grain-gradient halftone-cmyk halftone-dots "
    "heatmap image-dithering letter-glitch liquid-metal mesh-gradient metaballs neuro-noise "
    "paper-texture perlin-noise pulsing-border simplex-noise smoke-ring spiral static-mesh-gradient "
    "static-radial-gradient swirl voronoi warp water waves"
).split()


DITTHER = (
    "afterglow magpie tremor codeveil opaline curve color-adjust sharpen blur noise vignette bloom "
    "tilt-shift duotone dither palette-dither block-fault ascii-blur ascii-glow ascii-tiles "
    "pixel-menagerie pixelate pixel-art dots pixel-circle pixel-diamond pixel-triangle pixel-minus "
    "pixel-beads pixel-dice pixel-tracker ceramic-tile crossstitch led hex-grid crystallize facets lego "
    "lattice halftone comic-halftone hive-screen noir posterize xray solarize cinematic night-vision "
    "infrared dreamy-grade golden-hour moonlight neon-grade colorama gradient-map heatmap thermal-grade "
    "light-leak dreamy-aura bokeh orton lens-flare halation holographic-foil aurora prism starburst "
    "starlace caustics lenticular photocopy xerox risograph ink-bleed scatter-lofi moire misregister "
    "threshold bleach-stain linocut watercolor oil-paint charcoal chalk-pastel cutout pen-ink gouache "
    "blueprint double-exposure edge-trace crosshatch emboss contours kuwahara polar-coords mirror twirl "
    "bulge fisheye turbulent-displace warp tile-crush glass-warp motion-blur fractal repeater "
    "motion-tile optics-comp reeded-glass motion-trails wave ripple kaleidoscope frosted-glass "
    "bubble-wrap flow-warp melt silk liquid-glass loupe voxel voxel-relief blinds flip-panels point-cloud "
    "pin-art droste hypnotic pixel-sort jpeg-corrupt rgb-glitch chromatic blob-tracker datamosh "
    "pixel-stretch pixel-drift echo slit-scan lens-chroma shatter smear retro-gaming camcorder game-boy "
    "scanlines crt vhs anaglyph split-flap marquee sticker plastic-wrap chrome weave crumple meander "
    "slipstream nacre disintegrate dome-tiles "
).split()
COLLECTIONS = {
    "fluxpic": FLUXPIC,
    "ditther": DITTHER,
    "tooooools": "stippling dots pattern edge warp displace dither bevel recolor scatter cellular-automata gradient crt ascii".split(),
}


def resolve(value):
    if not isinstance(value, str):
        raise ValueError("Supply a style name or number")
    key = "-".join(value.strip().lower().replace("_", "-").split())
    if key.isdecimal() and 1 <= int(key) <= len(SLUGS):
        return SLUGS[int(key)-1]
    key = ALIASES.get(key, key)
    if key in STYLES:
        return key
    for style in STYLES.values():
        if value.casefold() == style.title.casefold():
            return style.slug
    raise ValueError(f"Unknown style {value!r}. Try --list.")


def select(values):
    if not values or values == ["all"]:
        return SLUGS
    keys = []
    for value in values:
        if value.lower() in COLLECTIONS:
            keys.extend(resolve(name) for name in COLLECTIONS[value.lower()])
            continue
        group = [slug for slug in SLUGS if STYLES[slug].group == value]
        keys.extend(group or [resolve(value)])
    return list(dict.fromkeys(keys))
