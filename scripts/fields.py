"""Still snapshots of procedural fields colored by the source palette."""
from functools import partial
import math

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from grades import grain, ramp
from optics import _layer, _rows, _sample


def _fade(v):
    return v ** 3 * (v * (v * 6 - 15) + 10)


def _perlin(x, y, vectors):
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - x0, y - y0
    a, b = _fade(dx), _fade(dy)
    out = 0.
    for i in (0, 1):
        for j in (0, 1):
            vx, vy = vectors[(y0+j) % 64, (x0+i) % 64].transpose(2, 0, 1)
            out += ((dx-i)*vx + (dy-j)*vy) * (a if i else 1-a) * (b if j else 1-b)
    return out


def _simplex(x, y, vectors):
    skew = (math.sqrt(3)-1)/2
    unskew = (3-math.sqrt(3))/6
    uv = (x+y)*skew
    i, j = np.floor(x+uv).astype(int), np.floor(y+uv).astype(int)
    u, v = x-i+(i+j)*unskew, y-j+(i+j)*unskew
    total = 0.
    for di, dj in [(0, 0), ((u>v).astype(int), (u<=v).astype(int)), (1, 1)]:
        dx, dy = u-di+(di+dj)*unskew, v-dj+(di+dj)*unskew
        gx, gy = vectors[(j+dj)%64, (i+di)%64].transpose(2, 0, 1)
        total += np.maximum(0, .5-dx**2-dy**2)**4 * (gx*dx+gy*dy)
    return total * 64


def field(name, image, paper, ink, accent, scale, seed):
    w, h = image.size
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2*math.pi)
    angles = rng.uniform(0, np.pi*2, (64, 64))
    vectors = np.stack((np.cos(angles), np.sin(angles)), -1).astype(np.float32)
    centers = rng.uniform(-.82, .82, (10, 2))
    if name == "voronoi":
        centers = rng.uniform(-1.25, 1.25, (42, 2))
    k = np.clip(min(w,h) / scale / 120, .36, 2.1)
    gray = Image.new("L", image.size)
    x = (np.arange(w, dtype=np.float32)[None, :]+.5)*2/w-1
    guide = image.convert("L").filter(ImageFilter.GaussianBlur(max(1, min(image.size)/24)))
    for top, bottom in _rows(w, h):
        y = (np.arange(top, bottom, dtype=np.float32)[:, None]+.5)*2/h-1
        z = np.asarray(guide.crop((0, top, w, bottom)), dtype=np.float32)/255
        u, v = x*w/max(w,h), y*h/max(w,h)
        radius = np.hypot(u, v)
        angle = np.arctan2(v, u)
        if name == "static-radial-gradient":
            t = 1 - np.hypot(x-.22, y+.25)*.66
        elif name == "static-mesh-gradient":
            t = .53 + .24*np.sin(3*x+phase) + .23*np.cos(2.7*y+x) - .12*x*y
        elif name == "mesh-gradient":
            t = .48 + .26*np.sin(4*x + 2.1*np.sin(y*2.7+phase)) + .22*np.cos(4*y-2*x) + .16*z
        elif name == "grain-gradient":
            t = .43 + .37*y + .23*np.sin(2.6*x+1.2*y) + rng.normal(0, .075, z.shape)
        elif name == "dithering":
            t = .5 + .36*np.cos(u*4-v*5+phase) + .18*np.sin(4*y+3*x)
            t = (t > rng.uniform(0, 1, z.shape)).astype(np.float32)
        elif name in ("dot-grid", "dot-circles", "dot-orbit"):
            if name == "dot-grid":
                a, b = u*18*k, v*18*k
                r = .08 + .36*(1-z)
            elif name == "dot-circles":
                a = radius*18*k
                count = np.maximum(1, np.rint(np.rint(a)*np.pi*2))
                b, r = angle*count/(np.pi*2), .31
            else:
                a = radius*11*k
                b = angle * (6 + np.rint(a)*2)/np.pi + .42*np.rint(a)**1.4
                r = .15+.2*(.5+.5*np.sin(angle*4+radius*13))
            d = np.hypot(a-np.rint(a), b-np.rint(b))
            t = 1 - np.clip(.5 + (r-d)*12, 0, 1)*(.82 + .15*np.sin(radius*5))
        elif name in ("spiral", "swirl"):
            a = angle*3 + radius*32*k if name == "spiral" else angle*5 - 12*k*np.exp(-radius*2.2)
            t = .5 + .49*np.tanh(3*np.cos(a)) if name == "spiral" else .53 + .46*np.sin(a+z)
        elif name == "waves":
            a = (v + .12*np.sin(5*u+phase) + .15*np.cos(3*v+u))*44*k
            t = .25 + .65*np.abs(np.sin(a/2))**6 + .1*z
        elif name == "neuro-noise":
            a, b = u*4, v*4
            for i in range(5):
                a, b = a+np.cos(b*1.46+phase), b+np.sin(a*1.41+i)
            t = .09 + .9*np.exp(-np.abs(np.sin(a*b)+np.sin(a-b))*3.5)
        elif name in ("perlin-noise", "simplex-noise"):
            algorithm = _perlin if name == "perlin-noise" else _simplex
            t = .5 + sum(algorithm(u*2.45*k*2**i, v*2.45*k*2**i, vectors)*.9/(2**i) for i in range(4))
        elif name == "voronoi":
            distances = np.full_like(z, np.inf)
            second = distances.copy()
            for a, b in centers:
                d = (x-a)**2 + (y-b)**2
                second = np.minimum(second, np.maximum(distances,d))
                distances = np.minimum(distances, d)
            t = np.clip(np.sqrt(second)-np.sqrt(distances), 0, .18)*3.7+.2*z
        elif name == "metaballs":
            f = sum(.036/((x-a)**2+(y-b)**2+.006) for a,b in centers[:7])
            t = .1 + .9*np.clip((f-.48)*3, 0, 1) - .32*np.exp(-((f-1)/.13)**2)
        elif name == "color-panels":
            a = (x+y*.34+z*.16)*6*k
            t = .17 + .55*(a%1) + .24*np.sin(np.floor(a)*1.67+phase)
        elif name == "smoke-ring":
            a = .45 + .036*np.sin(angle*6+phase) + .022*np.sin(angle*11+radius*8)
            dist = radius - a + .012*np.sin(38*angle+24*radius)
            t = .04 + .83*np.exp(-abs(dist)*12) * (.82 + .17*np.sin(160*dist+phase))
        elif name == "pulsing-border":
            dist = np.minimum(1-abs(x), 1-abs(y))
            t = .04 + np.exp(-dist*7)*(.72+.28*np.cos(angle*5+phase)) + .25*(1-z)
        elif name == "god-rays":
            a = np.arctan2(y+1.3, x+.43)
            rays = np.sin(a*29+phase) + .57*np.sin(94*a) + .45*np.sin(166*a)
            t = .4+.17*rays+.21*z-.21*y
        else:
            raise ValueError(name)
        gray.paste(Image.fromarray(np.uint8(np.clip(t*255, 0, 255))), (0,top))
    return ramp(gray, [ink, accent, paper])


def material(name, image, paper, ink, accent, scale, seed):
    if name == "paper-texture":
        texture = grain(Image.new("RGB", image.size, paper), 22, seed)
        blurred = texture.filter(ImageFilter.GaussianBlur(max(1, scale*.3)))
        return ImageChops.multiply(image, Image.blend(texture, blurred, .28))
    if name == "halftone-cmyk":
        out = []
        x = np.arange(image.width, dtype=np.float32)[None,:]
        for plane, degrees in zip(image.convert("CMYK").split(), (15, 75, 0, 45)):
            a = math.radians(degrees)
            dx, dy = math.cos(a)*6.283/max(3,scale), math.sin(a)*6.283/max(3,scale)
            screened = Image.new("L", image.size)
            for top,bottom in _rows(*image.size):
                y = np.arange(top,bottom,dtype=np.float32)[:,None]
                d = np.cos(dx*x+dy*y)+np.cos(dy*x-dx*y)
                cov = np.asarray(plane.crop((0,top,image.width,bottom)),dtype=np.float32)/255
                plate = np.clip((cov*4-2+d)*1.65+.5, 0, 1)
                screened.paste(Image.fromarray(np.uint8(255*plate)),(0,top))
            out.append(screened)
        return Image.merge("CMYK", out).convert("RGB")
    w, h = image.size
    out = Image.new("RGB", (w,h))
    src = np.asarray(image)
    phase = np.random.default_rng(seed).uniform(-np.pi,np.pi)
    x = np.arange(w,dtype=np.float32)[None,:]
    pitch = max(2, scale)
    for top,bottom in _rows(w,h):
        y = np.arange(top,bottom,dtype=np.float32)[:,None]
        a = np.sin(x/(3*pitch)+phase + np.sin(y/(2*pitch)))
        b = np.sin(y/(1.7*pitch) + np.sin(x/(4*pitch))+phase)
        if name == "water":
            color = _sample(src,x+pitch*(1.5*a+.52*b), y+pitch*(1.24*b+.53*a))
            color += (255-color) * (.31 * np.maximum(0, np.cos(3*a+b))**9)[...,None]
        else:
            lum = _sample(src,x+pitch*(3*a+b), y+pitch*(3*b+a)).mean(axis=2)/255
            veil = (.5+.5*np.sin(5*lum+3*a-2*b))[...,None]
            color = (1-lum[...,None])*((1-veil)*np.array(accent)+veil*np.array(paper)) + lum[...,None]*np.array(ink)
        out.paste(_layer(color),(0,top))
    return out


STYLES = {key:(name,partial(field,key)) for key,name in [
    ("mesh-gradient","流动网格渐变"), ("static-mesh-gradient","网格渐变"), ("static-radial-gradient","径向光晕"),
    ("grain-gradient","颗粒渐变"), ("dithering","抖色波带"), ("dot-orbit","轨道点阵"),
    ("dot-grid","明暗点阵"), ("dot-circles","同心圆点阵"), ("spiral","螺旋曲线"),
    ("swirl","旋转色涡"), ("waves","层叠波纹"), ("neuro-noise","神经脉络"),
    ("perlin-noise","柏林噪声"), ("simplex-noise","单纯形噪声"), ("voronoi","泰森多边形"),
    ("metaballs","融合液滴"), ("color-panels","斜切色板"), ("pulsing-border","呼吸光边"),
    ("smoke-ring","烟雾光环"), ("god-rays","放射光束")]}
MATERIALS = {key:(name,partial(material,key)) for key,name in [
    ("water","水面折射"), ("paper-texture","纤维纸张"), ("halftone-cmyk","彩印网屏"), ("gem-smoke","宝石烟雾")]}
