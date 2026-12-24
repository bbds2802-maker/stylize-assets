"""Raster display, magnetic tape, phosphor and electromechanical sign treatments."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from printing import bitmap, mix, plate, unit


def _pixelate(s, pitch):
    size = tuple(max(1, math.ceil(n / pitch)) for n in s.image.size)
    return s.image.resize(size, Image.Resampling.BOX)


@plate
def retro_gaming(s):
    # A handheld-style action-game palette with outlines at strong luminance steps.
    small = _pixelate(s, max(1.5, s.pitch * 0.55))
    pixels = unit(small)
    colors = np.array([[23, 24, 42], [57, 43, 80], [56, 69, 114], [46, 119, 128],
                       [94, 163, 134], [188, 80, 102], [220, 124, 107], [221, 174, 115],
                       [137, 154, 185], [208, 196, 204], [247, 228, 180], [254, 251, 214]],
                      dtype=np.float32) / 255
    colors[1] = mix(colors[1], s.ink, 0.23)
    colors[6] = mix(colors[6], s.accent, 0.42)
    light = unit(small.convert("L"))
    yy, xx = np.indices(light.shape, dtype=np.int32)
    dither = ((xx + yy) % 2 - 0.5)[..., None] * 0.062
    colored = np.clip((pixels - 0.5) * 1.15 + 0.52 + dither, 0, 1)
    # Update nearest entry per colour to keep memory independent of palette length.
    best = np.full(light.shape, np.inf, dtype=np.float32)
    indices = np.zeros(light.shape, dtype=np.uint8)
    for index, swatch in enumerate(colors):
        dist = ((colored-swatch)**2 * [0.27, 0.54, 0.19]).sum(axis=2)
        match = dist < best
        best[match] = dist[match]
        indices[match] = index
    outline = unit(small.convert("L").filter(ImageFilter.MaxFilter(3))) - light
    mapped = colors[indices]
    mapped = mix(mapped, colors[0], np.clip((outline - 0.12) * 4, 0, 0.83))
    return bitmap(mapped).resize(s.image.size, Image.Resampling.NEAREST)


@plate
def game_boy(s):
    small = _pixelate(s, max(2, s.pitch * 0.8))
    tone = unit(ImageOps.autocontrast(small.convert("L"), cutoff=0.6))
    # Four LCD levels, each reproducible on the original monochrome display palette.
    cells = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32)
    yy, xx = np.indices(tone.shape, dtype=np.intp)
    level = np.uint8(np.clip(np.floor(tone * 3.85 + (cells[yy % 4, xx % 4] - 7.5) / 18), 0, 3))
    palette = np.array([[18, 43, 26], [53, 83, 42], [127, 151, 62], [186, 199, 104]], np.uint8)
    return Image.fromarray(palette[level]).resize(s.image.size, Image.Resampling.NEAREST)


@lru_cache(maxsize=32)
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@plate
def camcorder(s):
    x, y = s.xy
    softened = unit(s.image.filter(ImageFilter.GaussianBlur(max(0.6, s.pitch * 0.12))))
    # CCD colour bleed travels horizontally, luminance stays near its original position.
    chroma = softened - s.blur(max(0.6, s.pitch * 0.12))[..., None]
    base = s.luma[..., None] + 0.66 * s.sample(chroma, -max(1, s.pitch * 0.42), 0)
    exposure = (base - 0.5) * 0.88 + np.array([0.53, 0.525, 0.502])
    rows = (1 - 0.068 * (np.mod(y, 3) == 0))[..., None]
    frame = bitmap(exposure * rows + s.grain()[..., None] * 0.015)
    if min(s.w, s.h) < 30:
        return frame
    # Red tally, tape speed and viewfinder corners are deliberately period UI lettering.
    draw = ImageDraw.Draw(frame)
    pad = max(3, round(min(s.w, s.h) * 0.053))
    font_size = max(9, round(min(s.w, s.h) * 0.05))
    font = _font(font_size)
    width = max(1, font_size // 10)
    dot = max(2, round(font_size * 0.41))
    draw.ellipse((pad, pad+dot//2, pad+dot, pad+dot+dot//2), fill=(238, 55, 61))
    draw.text((pad+dot*1.7, pad), "REC", font=font, fill=(244, 244, 229),
              stroke_width=width, stroke_fill=(49, 49, 46))
    draw.text((pad, s.h-pad-font_size), "SP", font=font, fill=(248, 248, 237),
              stroke_width=width, stroke_fill=(49, 49, 46))
    length = max(3, round(dot * 1.65))
    corner = (s.w-pad-1, s.h-pad-1)
    draw.line((corner[0]-length, corner[1], *corner, corner[0], corner[1]-length),
              fill=(234,232,224),width=width)
    return frame


@plate
def scanlines(s):
    x, y = s.xy
    pitch = max(2.7, s.pitch * 0.77)
    row = np.minimum((y + 0.5) % pitch, pitch - (y + 0.5) % pitch)
    slit = np.clip((pitch * 0.23 - row) + 0.5, 0, 1)
    processed = np.clip((s.color-0.45)*1.12+0.45, 0, 1)
    return mix(processed, s.ink, slit * 0.67)


@plate
def crt(s):
    x, y = s.xy
    xx, yy = 2 * (x+0.5) / s.w - 1, 2 * (y+0.5) / s.h - 1
    px = xx * (1 + yy * yy * 0.075)
    py = yy * (1 + xx * xx * 0.085)
    displacement_x = (px - xx) * s.w / 2
    displacement_y = (py - yy) * s.h / 2
    rgb = s.sample(s.color, displacement_x, displacement_y)
    pitch = max(2.8, s.pitch * 0.69)
    red = np.cos(x * (math.tau / pitch))
    green = np.cos(x * (math.tau / pitch) - math.tau/3)
    blue = np.cos(x * (math.tau / pitch) + math.tau/3)
    stripes = 0.80 + 0.20 * np.stack((red, green, blue), axis=2)
    scan = 0.84 + 0.16 * np.cos(y * math.tau / max(2.1, pitch * 0.61))
    vignette = np.clip(1.12-0.28*(xx*xx+yy*yy), 0.45, 1)
    glass = np.clip((1 - np.maximum(np.abs(px), np.abs(py))) * min(s.w,s.h) * 0.70 + 0.5, 0, 1)
    return np.power(rgb, 0.85) * stripes * (scan*vignette*glass)[...,None] + 0.018


@plate
def vhs(s):
    x, y = s.xy
    pitch = s.pitch
    p = s.rng.uniform(0.61, 0.84)
    band = np.exp(-((y / s.h - p) / 0.035) ** 2)
    # Tape sync loss affects complete scan rows, strongest near a tracking error.
    line_noise = s.rng.normal(0, 1, (s.h,1)).astype(np.float32)
    drift = 0.13*pitch*np.sin(y/max(2,pitch)) + band*(line_noise*pitch*0.55 + pitch*1.36)
    rgb = s.sample(s.color, drift, 0)
    base = rgb.copy()
    base[...,0] = s.sample(s.color[...,0], drift + max(1,pitch*0.47), 0)
    base[...,2] = s.sample(s.color[...,2], drift - max(1,pitch*0.59), 0)
    gray = s.sample(s.luma, drift, 0)
    base = mix(gray[...,None], base, 0.74)
    dropout = (line_noise > 1.4) * band * (0.26 + s.cloud(max(2,pitch*1.7))*0.39)
    return mix(base, s.paper, dropout) + s.grain()[...,None]*(0.022 + band[..., None]*0.095)


@plate
def anaglyph(s):
    offset = max(1, s.pitch * 0.94)
    # Simulated disparity changes with luminance, as if the brighter subject sat closer.
    disparity = offset * (0.45 + 0.90 * (1-s.blur(max(0.6,s.pitch*0.4))))
    left = s.sample(s.luma, -disparity, -offset*0.06)
    right = s.sample(s.luma, disparity, offset*0.06)
    return np.stack((left, right, 0.15*left+0.85*right), axis=2)


@lru_cache(maxsize=32)
def _glyphs(alphabet, width, height):
    glyphs=[]
    font = _font(max(8,round(height*0.92)))
    for symbol in alphabet:
        image=Image.new("L",(width,height))
        draw=ImageDraw.Draw(image)
        x0,y0,x1,y1=draw.textbbox((0,0),symbol,font=font)
        draw.text(((width-x1+x0)//2-x0,(height-y1+y0)//2-y0),symbol,font=font,fill=255)
        glyphs.append(unit(image))
    return np.stack(glyphs)


def _characters(s, width, height, alphabet):
    x, y = np.indices((1,s.w),dtype=np.intp)[1], np.arange(s.h,dtype=np.intp)[:,None]
    col, row = x//width, y//height
    grid = unit(s.gray.resize((int(col.max()+1),int(row.max()+1)),Image.Resampling.BOX))
    atlas = _glyphs(alphabet,width,height)
    return col,row,x%width,y%height,grid,atlas


@plate
def split_flap(s):
    width = max(8, round(s.pitch * 1.65))
    height = max(13, round(width * 1.51))
    alphabet=" ABCDEFGHJKLMNPRSTUVWXYZ23456789"
    col,row,xx,yy,grid,atlas = _characters(s,width,height,alphabet)
    # Low-frequency tone belongs to the card; independent high-contrast letters sit on top.
    tone = grid[row,col]
    warm = mix(s.ink, s.paper, np.clip((tone-0.14)*0.84,0,0.76))
    top = (yy < height//2)
    card = np.clip(warm * np.where(top,1.07,0.85)[...,None],0,1)
    index = (np.floor((1-grid)*24).astype(int) + s.rng.integers(0,7,size=grid.shape)) % len(alphabet)
    letter = atlas[index[row,col], yy, xx]
    text_color = mix(s.paper, s.ink, (tone > 0.62).astype(np.float32))
    painted = mix(card, text_color, letter * 0.90)
    border = (xx==0)|(yy==0)|(yy==height//2)
    return mix(painted, s.ink*0.54, border.astype(np.float32)*0.96)


@plate
def marquee(s):
    x, y = s.xy
    pitch = max(4.0, s.pitch*1.04)
    sample = _pixelate(s,pitch)
    lamp = unit(sample.resize(s.image.size,Image.Resampling.NEAREST))
    tone = unit(sample.convert("L").resize(s.image.size,Image.Resampling.NEAREST))
    dx,dy = ((x+0.5)%pitch)/pitch-0.5, ((y+0.5)%pitch)/pitch-0.5
    radius=np.hypot(dx,dy)
    bulb=np.clip((0.36-radius)*pitch+0.5,0,1)
    halo=np.exp(-radius*radius*10)
    hot=np.exp(-((dx+0.07)**2+(dy+0.08)**2)*58)
    amber=np.array([1,0.64,0.22],dtype=np.float32)
    hue=mix(amber, s.accent, 0.29)
    color=mix(hue, lamp, 0.24)
    glow=np.clip((tone-0.13)*1.25,0,1)**1.3
    board=mix(s.ink*0.32,color,glow*halo*0.30)
    lamps=mix(board,color,bulb*(0.08+0.92*glow))
    return mix(lamps, np.array([1.,0.96,0.78]), hot*glow*0.90)


@plate
def faulty_terminal(s):
    width=max(5,round(s.pitch*0.88)); height=max(8,round(width*1.48))
    alphabet=" .:-=+*x%#@"
    col,row,xx,yy,grid,atlas=_characters(s,width,height,alphabet)
    level=np.clip((grid-0.09)*1.2,0,1)
    index=np.uint8(np.round(level*(len(alphabet)-1)))
    broken_row=s.rng.random((grid.shape[0],1))<0.075
    shift=s.rng.integers(-3,4,(grid.shape[0],1))*broken_row
    letter=atlas[index[row,(col+shift[row,0])%grid.shape[1]],yy,xx]
    phosphor=np.array([0.29,0.98,0.60],dtype=np.float32)
    base=np.array([0.024,0.072,0.058],dtype=np.float32)
    lit=letter*(0.28+0.72*level[row,col])*(0.73 + 0.27*(yy%3!=0))
    return mix(base,phosphor,lit)+s.grain()[...,None]*0.006


@plate
def letter_glitch(s):
    width=max(7,round(s.pitch*1.41)); height=max(11,round(width*1.47))
    alphabet=" .:+*xZEX8M@"
    col,row,xx,yy,grid,atlas=_characters(s,width,height,alphabet)
    index=np.uint8(np.round((1-grid)*(len(alphabet)-1)))
    # Corrupted bands substitute glyphs and offset the accent-channel print.
    damage=s.rng.random((grid.shape[0],1))<0.22
    corrupt=damage&(s.rng.random(grid.shape)<0.41)
    replacements=s.rng.integers(1,len(alphabet),grid.shape)
    index=np.where(corrupt,replacements,index)
    letters=atlas[index[row,col],yy,xx]
    offset=max(1,round(width*0.22))
    ghost=s.sample(letters, np.where(damage[row,0],offset*1.7,offset), -1)
    stock=mix(s.paper,s.accent,(1-s.luma)*0.18)
    stock=mix(stock,s.accent,ghost*0.91)
    return mix(stock,s.ink,letters)


STYLES = {
    "retro-gaming": ("复古游戏",retro_gaming), "camcorder": ("手持摄录机",camcorder),
    "game-boy": ("掌机四色",game_boy), "scanlines": ("扫描线",scanlines),
    "crt": ("显像管屏幕",crt), "vhs": ("录像带",vhs), "anaglyph": ("红青立体",anaglyph),
    "split-flap": ("翻页显示牌",split_flap), "marquee": ("灯泡点阵",marquee),
    "faulty-terminal": ("故障终端",faulty_terminal), "letter-glitch": ("字符错码",letter_glitch),
}
