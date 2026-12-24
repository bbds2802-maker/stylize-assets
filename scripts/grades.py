"""Photographic development, basic adjustments and false-color palettes."""
from functools import partial

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps


def ramp(gray, stops):
    """Interpolate RGB stops across the full 8-bit luminance range."""
    tones = np.arange(256)
    values = np.linspace(0, 255, len(stops))
    colors = np.column_stack([np.interp(tones, values, channel) for channel in zip(*stops)])
    indexed = gray.copy()
    indexed.putpalette(colors.round().astype("uint8").tobytes())
    return indexed.convert("RGB")


def gaussian(image, radius):
    return image.filter(ImageFilter.GaussianBlur(radius))


def glow(image, scale, threshold=162):
    masked = image.point(lambda n: max(0, (n - threshold) * 255 / (255 - threshold)))
    return Image.blend(gaussian(masked, scale * 0.85), gaussian(masked, scale * 4), 0.62)


def grain(image, amount, seed):
    rng = np.random.default_rng(seed)
    result = Image.new("RGB", image.size)
    for y in range(0, image.height, 128):
        band = (0, y, image.width, min(y + 128, image.height))
        src = np.asarray(image.crop(band), dtype=np.float32)
        src += rng.normal(0, amount, (*src.shape[:2], 1)).astype(np.float32)
        result.paste(Image.fromarray(np.clip(src, 0, 255).astype("uint8")), (0, y))
    return result


def adjust(name, image, paper, ink, accent, scale, seed):
    if name == "curve":
        lut = np.interp(np.arange(256), [0, 48, 120, 198, 255], [9, 21, 126, 226, 250])
        return image.point(lut.round().astype(int).tolist() * 3)
    if name == "color-adjust":
        tinted = ImageEnhance.Color(image).enhance(1.55)
        return ImageEnhance.Contrast(tinted).enhance(1.13)
    if name == "sharpen":
        return image.filter(ImageFilter.UnsharpMask(max(1, scale * .35), 230, 2))
    if name == "blur":
        return gaussian(image, scale * 1.5)
    if name == "noise":
        return grain(image, 10 + min(16, scale), seed)
    if name == "vignette":
        mask = Image.radial_gradient("L").point(lambda v: min(178, 0.0033 * v ** 2))
        return Image.composite(Image.new("RGB", image.size, ink), image,
                               mask.resize(image.size, Image.Resampling.BICUBIC))
    if name == "bloom":
        return ImageChops.screen(image, glow(image, scale, 128))
    if name == "tilt-shift":
        gradient = Image.linear_gradient("L").point(lambda n: max(0, min(255, (abs(n - 110) - 19) * 5)))
        return Image.composite(gaussian(image, scale * 2.6), ImageEnhance.Color(image).enhance(1.3),
                               gradient.resize(image.size, Image.Resampling.BILINEAR))
    raise ValueError(name)


def grade(name, image, paper, ink, accent, scale, seed):
    gray = ImageOps.grayscale(image)
    if name == "noir":
        return ImageEnhance.Contrast(ImageOps.autocontrast(gray, cutoff=2)).enhance(1.34).convert("RGB")
    if name == "posterize":
        return ImageOps.posterize(gaussian(image, max(0.5, scale / 4)), 3)
    if name == "x-ray":
        negative = ramp(gray, [(243, 252, 249), (138, 219, 240), (39, 81, 131), (7, 14, 25)])
        edge = ImageChops.difference(gray, gaussian(gray, scale))
        return ImageChops.screen(negative, edge.point(lambda n: min(255, n * 3)).convert("RGB"))
    if name == "solarize":
        return ImageOps.solarize(image, 154)
    if name == "night-vision":
        green = ramp(gray, [(3, 19, 6), (48, 168, 70), (194, 253, 175)])
        return grain(adjust("vignette", green, paper, (2, 5, 2), accent, scale, seed), 12, seed)
    if name == "infrared":
        red, green, blue = image.split()
        return Image.merge("RGB", (ImageOps.autocontrast(green), blue, red.point(lambda n: n * .68 + 60)))
    if name == "dreamy":
        soft = ImageChops.screen(image, gaussian(image, scale * 2))
        return Image.blend(Image.blend(image, soft, .53), Image.new("RGB", image.size, (255, 202, 222)), .17)
    if name == "thermal-glow":
        gray = gaussian(gray, max(1, scale / 2))
        base = ramp(gray, [(12, 8, 28), (65, 4, 120), (228, 31, 114), (255, 97, 37), (255, 238, 152)])
        return ImageChops.screen(base, glow(base, scale, 194))
    choices = {
        "cinematic": ([(4, 29, 40), (19, 82, 92), (205, 142, 95), (255, 237, 203)], .61),
        "golden-hour": ([(43, 24, 42), (175, 78, 42), (245, 167, 71), (255, 246, 207)], .57),
        "moonlight": ([(4, 11, 28), (26, 48, 94), (70, 119, 167), (198, 238, 245)], .83),
        "neon": ([(12, 1, 34), (164, 0, 185), (255, 37, 133), (24, 220, 239), (233, 249, 255)], .83),
        "color-map": ([ink, (63, 72, 186), accent, (253, 179, 64), paper, ink], 1),
        "gradient-map": ([ink, accent, paper], 1),
        "heatmap": ([(7, 6, 48), (54, 45, 225), (8, 201, 238), (126, 249, 99),
                     (255, 227, 26), (251, 60, 11), (112, 3, 16)], 1),
    }
    stops, mix = choices[name]
    return Image.blend(image, ramp(gray, stops), mix)


BASIC = {key: (label, partial(adjust, key)) for key, label in [
    ("curve", "对比曲线"), ("color-adjust", "鲜亮调色"), ("sharpen", "锐化"), ("blur", "柔焦虚化"),
    ("noise", "银盐噪点"), ("vignette", "暗角"), ("bloom", "泛光"), ("tilt-shift", "移轴微缩")]}
STYLES = {key: (label, partial(grade, key)) for key, label in [
    ("noir", "黑白电影"), ("posterize", "色阶海报"), ("x-ray", "透视负片"), ("solarize", "局部反转"),
    ("cinematic", "青橙电影"), ("night-vision", "绿色夜视"), ("infrared", "红外假色"), ("dreamy", "梦幻粉雾"),
    ("golden-hour", "日落金调"), ("moonlight", "月光蓝调"), ("neon", "霓虹色谱"), ("color-map", "循环色谱"),
    ("gradient-map", "三色映射"), ("heatmap", "热力色谱"), ("thermal-glow", "热成像辉光")]}
