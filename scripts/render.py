"""Render graphic assets locally and record a reusable series recipe."""
import argparse
import colorsys
import json
import math
import re
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from catalog import ALPHA_EFFECTS, BACKGROUNDS, COLLECTIONS, IDS, SLUGS, STYLES, resolve, select
from pattern import make_tile


DEFAULT = {
    "version": 2,
    "layers": [],
    "strength": 1.0,
    "mode": "series",
    "style": "duotone",
    "paper": None,
    "ink": None,
    "accent": None,
    "size": None,
    "focus": [0.5, 0.5],
    "scale": None,
    "seed": 17,
    "transparent": False,
}
MAX_EDGE = 4096


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, help="New or empty output directory")
    parser.add_argument("--recipe", type=Path, help="Load settings from a previous render")
    parser.add_argument("--mode", choices=("series", "single"))
    parser.add_argument("--style", help="Effect number, Chinese name or English slug")
    parser.add_argument("--layers", nargs="*", help="Apply more styles in order; pass empty to clear")
    parser.add_argument("--strength", type=float, help="Mix photo effects with source, 0..1 (not backgrounds)")
    parser.add_argument("--list", action="store_true", help="Print all style numbers, names and groups")
    parser.add_argument("--gallery", nargs="*", help="Generate standalone HTML for all, fluxpic, ditther, tooooools, a group or IDs")
    for name in ("paper", "ink", "accent"):
        parser.add_argument("--" + name, help="Quoted 6-digit hex color, e.g. '#F6F0E8'")
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--focus", nargs=2, type=float, metavar=("X", "Y"),
                        help="Detail / background crop center, 0..1 from left and top")
    parser.add_argument("--scale", type=int, help="Texture cell size in pixels (1..64)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--transparent", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep source alpha on main/detail; tile and gradient are opaque")
    return parser.parse_args()


def in_range(value, low, high):
    return type(value) is int and low <= value <= high


def valid_pair(value, predicate):
    return isinstance(value, list) and len(value) == 2 and all(predicate(x) for x in value)


def settings(args):
    config = DEFAULT.copy()
    if args.recipe:
        saved = json.loads(args.recipe.read_text(encoding="utf-8"))
        if isinstance(saved, dict) and saved.get("version") == 1 and set(saved) == set(DEFAULT) - {"layers", "strength"}:
            saved.update(version=2, layers=[], strength=1.0)
        if not isinstance(saved, dict) or saved.get("version") != 2 or set(saved) != set(DEFAULT):
            raise ValueError("Unsupported or incomplete recipe; use a recipe.json produced by this tool")
        config.update(saved)
    for key in DEFAULT:
        override = getattr(args, key, None)
        if override is not None:
            config[key] = override
    config["style"] = resolve(config["style"])
    if config["mode"] not in ("single", "series"):
        raise ValueError("Unknown mode")
    if not isinstance(config["layers"], list):
        raise ValueError("Layers must be a list")
    config["layers"] = [resolve(key) for key in config["layers"]]
    if any(key in BACKGROUNDS for key in config["layers"]):
        raise ValueError("Use a standalone background as the first style only")
    strength = config["strength"]
    if type(strength) not in (float, int) or not 0 <= strength <= 1:
        raise ValueError("Strength must be in 0..1")
    if config["style"] in BACKGROUNDS:
        if args.mode == "series" and args.gallery is None:
            raise ValueError("Choose a photo effect for a series; backgrounds use --mode single")
        if strength != 1:
            raise ValueError("Backgrounds use full strength; omit --strength or pass 1")
        config["mode"] = "single"
    for name in ("ink", "accent", "paper"):
        if config[name] is None and not args.recipe:
            continue
        if not isinstance(config[name], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", config[name]):
            raise ValueError(f"{name} must be a color such as '#CE577E'")
        config[name] = config[name].upper()
    if config["size"] is not None and not valid_pair(config["size"], lambda v: in_range(v, 1, MAX_EDGE)):
        raise ValueError(f"Width and height must each be 1..{MAX_EDGE}")
    if not valid_pair(config["focus"], lambda v: type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1):
        raise ValueError("Focus coordinates must each be a number in 0..1")
    if config["scale"] is not None and not in_range(config["scale"], 1, 64):
        raise ValueError("Scale must be 1..64")
    if not in_range(config["seed"], 0, 2**32 - 1) or type(config["transparent"]) is not bool:
        raise ValueError("Invalid seed or transparency in settings")
    return config


def crop_to_focus(source, size, focus, zoom):
    w, h = source.size
    factor = min(w / size[0], h / size[1]) / zoom
    cw, ch = min(w, max(1, round(size[0] * factor))), min(h, max(1, round(size[1] * factor)))
    left = max(0, min(w - cw, round(focus[0] * w - cw / 2)))
    top = max(0, min(h - ch, round(focus[1] * h - ch / 2)))
    return source.crop((left, top, left + cw, top + ch)).resize(size, Image.Resampling.LANCZOS)


def hex_rgb(s):
    return tuple(bytes.fromhex(s[1:]))


def palette_from_art(source):
    # Ignore invisible pixels and use a lightly saturated representative color.
    sample = source.copy()
    sample.thumbnail((160, 160), Image.Resampling.BOX)
    pixels = sample.get_flattened_data() if hasattr(sample, "get_flattened_data") else sample.getdata()
    colors = [pixel[:3] for pixel in pixels if pixel[3] >= 20]
    if not colors:
        colors = [(88, 88, 88)]
    strip = Image.new("RGB", (len(colors), 1))
    strip.putdata(colors)
    indexed = strip.quantize(colors=10)
    palette = indexed.getpalette()
    candidates = []
    for count, index in indexed.getcolors():
        rgb = palette[index * 3:index * 3 + 3]
        hue, light, sat = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
        chroma = (max(rgb) - min(rgb)) / 255
        weight = math.sqrt(count) * (0.03 + chroma) * (0.4 + 1 - abs(2 * light - 1))
        candidates.append((weight, hue, sat, chroma))
    _, hue, sat, chroma = max(candidates)
    if chroma < 0.08:
        sat = 0.0

    def mix(h, l, s):
        return "#" + "".join(f"{round(v * 255):02X}" for v in colorsys.hls_to_rgb(h % 1, l, s))

    return {"paper": mix(hue, 0.95, sat * 0.32), "ink": mix(hue - 0.045, 0.15, sat * 0.44),
            "accent": mix(hue, 0.53, min(0.78, sat))}


def apply_style(frame, key, config):
    paper, ink, accent = (hex_rgb(config[k]) for k in ("paper", "ink", "accent"))
    scale, seed = config["scale"], config["seed"]
    if key == "pattern":
        raise ValueError("Use make_tile directly for repeating patterns")
    alpha = frame.getchannel("A")
    if key in ALPHA_EFFECTS and alpha.getextrema()[0] < 255:
        return STYLES[key].apply(frame, paper, ink, accent, scale, seed)
    rgb = frame.convert("RGB")
    if alpha.getextrema()[0] < 255:
        if key in BACKGROUNDS:
            rgb = Image.new("RGB", frame.size, paper)
            rgb.paste(frame.convert("RGB"), mask=alpha)
        else:
            # Give a monochrome transparent mark enough contrast on light stock.
            tones = rgb.convert("L").histogram(mask=alpha.point(lambda a: 255 if a > 32 else 0))
            visible = [i for i, count in enumerate(tones) if count]
            if visible and visible[-1] - visible[0] < 10:
                rgb = Image.new("RGB", frame.size, (0, 0, 0))
            rgb.paste((255, 255, 255), mask=alpha.point(lambda a: 255 if a == 0 else 0))
    result = STYLES[key].apply(rgb, paper, ink, accent, scale, seed).convert("RGBA")
    if key not in BACKGROUNDS:
        result.putalpha(alpha)
    return result


def render_variant(source, config, size, role, style):
    paper, ink, accent = (hex_rgb(config[k]) for k in ("paper", "ink", "accent"))
    if style == "pattern":
        frame = make_tile(source, size, paper, ink, accent, config["seed"]).convert("RGBA")
        processed = frame
    else:
        if role == "detail" or style in BACKGROUNDS:
            frame = crop_to_focus(source, size, config["focus"], 1.8 if role == "detail" else 1)
        else:
            # ImageOps.contain may round a very narrow image to zero on older Pillow.
            ratio = min(size[0] / source.width, size[1] / source.height)
            fitted = tuple(max(1, round(dim * ratio)) for dim in source.size)
            frame = source.resize(fitted, Image.Resampling.LANCZOS)
        processed = apply_style(frame, style, config)
    if role != "background":
        for key in config["layers"]:
            processed = apply_style(processed, key, config)
        if config["strength"] == 0:
            processed = frame
        elif config["strength"] != 1 and style not in BACKGROUNDS:
            processed = Image.blend(frame.convert("RGBa"), processed.convert("RGBa"),
                                    config["strength"]).convert("RGBA")
    keep_alpha = config["transparent"] and style not in BACKGROUNDS
    canvas = Image.new("RGBA", size, (*paper, 0 if keep_alpha else 255))
    canvas.alpha_composite(processed, ((size[0]-processed.width)//2, (size[1]-processed.height)//2))
    return canvas if keep_alpha else canvas.convert("RGB")


def gallery(source, config, keys, path):
    """Build a portable, searchable HTML gallery with true local previews."""
    from base64 import b64encode
    from io import BytesIO

    def preview(image):
        preview_rgb = Image.new("RGB", image.size, hex_rgb(config["paper"]))
        preview_rgb.paste(image, mask=image.getchannel("A") if image.mode == "RGBA" else None)
        preview_rgb.thumbnail((720, 720), Image.Resampling.LANCZOS)
        buf = BytesIO()
        preview_rgb.save(buf, "JPEG", quality=90, subsampling=0)
        return "data:image/jpeg;base64," + b64encode(buf.getvalue()).decode("ascii")

    if config["layers"] or config["strength"] != 1:
        raise ValueError("Use --gallery with individual full-strength effects")
    size = tuple(config["size"])
    factor = min(1, 960 / max(size))
    small_size = tuple(max(1, round(dim * factor)) for dim in size)
    swatches = "、".join(config[k] for k in ("paper", "ink", "accent"))
    recipe = f"纸色、墨色、强调色依次用 {swatches}，随机种子 {config['seed']}，纹理尺度 {config['scale']}。"
    collections = {key: set(select([key])) for key in COLLECTIONS}
    config = dict(config, scale=max(1, round(config["scale"] * factor)))
    entries = [dict(id="000", slug="original", title="原图", group="原图", image=preview(source))]
    for slug in keys:
        item = STYLES[slug]
        variant = render_variant(source, config, small_size, "main", slug)
        entries.append(dict(id=IDS[slug], slug=slug, title=item.title, group=item.group,
                            sources=[name for name, items in collections.items() if slug in items],
                            recipe=recipe, image=preview(variant)))
    template = Path(__file__).with_name("lookbook.html").read_text(encoding="utf-8")
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (path / "index.html").write_text(template.replace("__GALLERY_DATA__", payload), encoding="utf-8")


def run(args):
    if args.list:
        for key in SLUGS:
            print(f"{IDS[key]}  {STYLES[key].group}  {STYLES[key].title}  {key}")
        return
    if not args.source or not args.out:
        raise ValueError("Provide an input image and --out, or use --list")
    config = settings(args)
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    with Image.open(args.source) as opened:
        if getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Select a still frame before supplying an animated or multipage file")
        source = ImageOps.exif_transpose(opened).convert("RGBA")
    if not source.getchannel("A").getbbox():
        raise ValueError("This input is fully transparent; choose a visible source image")
    if any(config[k] is None for k in ("paper", "ink", "accent")):
        for key, value in palette_from_art(source).items():
            config[key] = config[key] or value
    style = config["style"]
    if config["size"]:
        size = tuple(config["size"])
    elif style == "pattern":
        size = (1024, 1024)
    else:
        ratio = min(1, 1800 / max(source.size))
        size = tuple(max(1, round(dim * ratio)) for dim in source.size)
    config["size"] = list(size)
    config["scale"] = config["scale"] or max(2, round(min(size) / 130))
    variants = [(style, style, "main")]
    if config["mode"] == "series":
        detail = style
        if not config["layers"] and style in {"duotone", "dither", "riso", "halftone"}:
            detail = "duotone" if style == "halftone" else "halftone"
        variants = [("01-main", style, "main"), ("02-detail", detail, "detail"),
                    ("03-background", "gradient", "background")]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp)
        if args.gallery is not None:
            gallery(source, config, select(args.gallery), stage)
        else:
            for filename, effect, role in variants:
                result = render_variant(source, config, size, role, effect)
                result.save(stage / (filename + ".png"))
            (stage / "recipe.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if args.out.exists():
            args.out.rmdir()  # Fails safely if another process filled it.
        stage.rename(args.out)
    print(args.out.resolve())


if __name__ == "__main__":
    try:
        run(arguments())
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        sys.exit(f"Render failed: {error}")
