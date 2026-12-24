"""Static optical distortions, sampled in premultiplied color when alpha is present."""
import math
from types import SimpleNamespace

import numpy as np
from PIL import Image

TAU = 2 * np.pi


def _reflect(v, last):
    if last <= 0:
        return v * 0
    return last - np.abs(v % (2 * last) - last)


def _bilinear(data, x, y):
    h, w = data.shape[:2]
    x, y = _reflect(x, w - 1), _reflect(y, h - 1)
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    dx, dy = (x - ix).astype(np.float32)[..., None], (y - iy).astype(np.float32)[..., None]
    ix1, iy1 = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    a = data[iy, ix] * (1 - dx) + data[iy, ix1] * dx
    b = data[iy1, ix] * (1 - dx) + data[iy1, ix1] * dx
    return (1 - dy) * a + dy * b


def _source(im):
    return np.asarray(im.convert("RGBa" if im.mode == "RGBA" else "RGB"))


def _out_tile(raw, mode):
    raw = np.clip(raw, 0, 255).round().astype(np.uint8)
    if mode == "RGBA":
        # Unpremultiply using Pillow's native conversion.
        return Image.frombytes("RGBa", (raw.shape[1], raw.shape[0]), raw.tobytes()).convert("RGBA")
    return Image.fromarray(raw)


def _rows(w, h):
    step = max(1, min(128, 96000 // w))
    for y in range(0, h, step):
        yield y, min(y + step, h)


def _state(image, scale, seed):
    w, h = image.size
    scale = np.clip(scale, 1, 64)
    rng = np.random.default_rng(seed)
    return SimpleNamespace(w=w, h=h, d=max(1, min(w, h)), cx=(w-1)/2, cy=(h-1)/2,
                           scale=scale, phase=rng.uniform(0, TAU, size=6),
                           rng=rng, strength=0.78 + 0.44 * scale / (scale + 10))


def _geometry(mapper):
    def render(image, paper, ink, accent, scale, seed):
        state = _state(image, scale, seed)
        mode = "RGBA" if image.mode == "RGBA" else "RGB"
        data = _source(image)
        state.edge = np.asarray(paper, dtype=np.float32) * 0.26 + 255 * 0.74
        output = Image.new(mode, image.size)
        x = np.arange(state.w, dtype=np.float32)[None, :]
        for top, bottom in _rows(state.w, state.h):
            y = np.arange(top, bottom, dtype=np.float32)[:, None]
            params = mapper(x, y, state)
            raw = _bilinear(data, *params[:2])
            if len(params) == 3:
                intensity = np.broadcast_to(params[2], raw.shape[:2])[..., None]
                # Highlights approach the reflected light; shadows absorb light.
                limit = state.edge if mode == "RGB" else state.edge * raw[..., 3:4] / 255
                raw[..., :3] += np.maximum(0, intensity) * (limit - raw[..., :3])
                raw[..., :3] *= 1 + np.minimum(0, intensity)
            output.paste(_out_tile(raw, mode), (0, top))
        return output
    render.__name__ = mapper.__name__
    return render


def _disc(x, y, s):
    dx, dy = (x-s.cx) / s.d, (y-s.cy) / s.d
    return dx, dy, np.hypot(dx, dy)


def _radial(x, y, s, factor):
    return s.cx + (x-s.cx)*factor, s.cy + (y-s.cy)*factor


def _spin(x, y, s, angle):
    dx, dy = x-s.cx, y-s.cy
    return s.cx + dx*np.cos(angle)-dy*np.sin(angle), s.cy + dx*np.sin(angle)+dy*np.cos(angle)


@_geometry
def polar_coords(x, y, s):
    dx, dy, r = _disc(x, y, s)
    angle = (np.arctan2(dy, dx)/TAU + .5 + .13*s.strength) % 1
    return angle*(s.w-1), (r/.64)*(s.h-1)


@_geometry
def mirror(x, y, s):
    seam = s.cx + np.sin(s.phase[0]) * s.w*.08
    return seam + np.abs(x-seam), y


@_geometry
def twirl(x, y, s):
    _, _, r = _disc(x, y, s)
    return _spin(x, y, s, -2.55*s.strength*np.maximum(0, 1-r/.72)**2)


@_geometry
def bulge(x, y, s):
    _, _, r = _disc(x, y, s)
    return _radial(x,y,s,1 - .66*s.strength*np.maximum(0, 1-(r/.50)**2)**2)


@_geometry
def fisheye(x, y, s):
    # Rectilinear source to an equidistant wide-angle circular projection.
    nx, ny = (x-s.cx)/max(1,s.w*.5), (y-s.cy)/max(1,s.h*.5)
    r = np.hypot(nx, ny)
    k = 1.02 + .14*s.strength
    clipped = np.minimum(r, 1.15)
    factor = np.tan(clipped*k) / np.maximum(clipped, 1e-6) / np.tan(k)
    sx, sy = _radial(x,y,s,factor)
    vignette = -.64*np.clip((r-.83)/.22,0,1)**2
    return sx,sy,vignette


@_geometry
def liquid_warp(x,y,s):
    u, v = x/s.d, y/s.d
    a = s.phase
    wave = np.sin(5.7*v + 2.3*np.sin(3.5*u+a[0]) + a[1])
    cross = np.cos(4.1*u + 1.8*np.sin(4.6*v+a[2]))
    return x+s.d*.105*s.strength*wave, y+s.d*.085*s.strength*cross


@_geometry
def warp(x,y,s):
    # A four-sided curved patch, anchored at the borders of the artwork.
    u,v=x/max(1,s.w-1), y/max(1,s.h-1)
    inside = np.sin(np.pi*u)*np.sin(np.pi*v)
    return x+s.w*.20*s.strength*inside*(1.1-2*v), y-s.h*.25*inside*(.45+u)


@_geometry
def broken_tiles(x,y,s):
    pitch = max(3,s.d*.075 + s.scale*1.5)
    col,row=np.floor(x/pitch),np.floor(y/pitch)
    rand = _tile_hash(col,row,s.phase[0])
    cx,cy=(col+.5)*pitch,(row+.5)*pitch
    angle = (rand-.5)*.62*s.strength
    dx,dy = x-cx,y-cy
    px = cx + np.cos(angle)*dx - np.sin(angle)*dy + (rand-.5)*pitch*.81
    py = cy + np.sin(angle)*dx + np.cos(angle)*dy + (_tile_hash(col,row,1.4+s.phase[1])-.5)*pitch*.74
    crack=np.minimum(x%pitch,y%pitch)
    shade = -.32*np.exp(-crack/max(.6,pitch*.017)) + (rand-.5)*.12
    return px,py,shade


def _tile_hash(i,j,phase):
    # Integer-cell hashing, stable across strip boundaries and input sizes.
    ix = i.astype(np.int32).view(np.uint32)
    iy = j.astype(np.int32).view(np.uint32)
    n = ix*np.uint32(374761393) + iy*np.uint32(668265263)
    n = n + np.uint32(int(phase * 1000000) % (2**32))
    n = (n ^ (n >> 13)) * np.uint32(1274126177)
    return ((n ^ (n >> 16)) & 65535).astype(np.float32)/65535


@_geometry
def glass_warp(x,y,s):
    # Intersecting waves on a pane of rolled glass.
    wave = TAU/max(5, s.d*.085+s.scale)
    u,v=x*wave,y*wave
    bend=np.sin(u+.55*np.sin(v*.67+s.phase[0]))
    cross=np.cos(v+.6*np.cos(u*.83))
    disp=.29/wave*TAU
    return x+disp*bend, y+disp*cross, .16*(bend*cross)**6-.055


@_geometry
def fractal(x,y,s):
    # Spiral the plane into successively smaller echoes of its own quadrants.
    dx,dy,r = _disc(x,y,s)
    log_radius=np.log2(np.maximum(.012,r)/.52)
    shell=np.floor(log_radius)
    factor=2**(-shell-1)
    angle=np.arctan2(dy,dx) - shell*np.pi*.5 + .45*log_radius
    return s.cx+s.d*r*factor*np.cos(angle),s.cy+s.d*r*factor*np.sin(angle)


@_geometry
def repeater(x,y,s):
    u,v=x/max(1,s.w-1),y/max(1,s.h-1)
    n = min(7, 2+int(round(s.scale/7)))
    row=np.floor(v*n)
    return ((u*n+.48*row)%1)*(s.w-1), ((v*n)%1)*(s.h-1)


@_geometry
def mirror_tiles(x,y,s):
    n = min(8, 2.65+s.scale*.055)
    return _reflect(x*n+s.cx*.43,s.w-1),_reflect(y*n+s.cy*.36,s.h-1)


@_geometry
def lens_distort(x,y,s):
    dx, dy = (x-s.cx)/max(1,s.w/2), (y-s.cy)/max(1,s.h/2)
    r2=dx**2+dy**2
    # Pincushion curvature of straight lines, strongest toward the corners.
    return _radial(x,y,s,1.35*s.strength/(1+.49*r2))


@_geometry
def wave(x,y,s):
    wavelength=max(4,s.d*.33+s.scale*2)
    return x+s.d*.077*s.strength*np.sin(TAU*y/wavelength+s.phase[0]), y


@_geometry
def ripple(x,y,s):
    dx,dy,r = _disc(x,y,s)
    radius=np.maximum(r,.0001)
    dist=.030*s.strength*np.sin(r*TAU/(.085+.0007*s.scale))*np.exp(-.9*r)
    return x+s.d*dist*dx/radius,y+s.d*dist*dy/radius


@_geometry
def symmetry(x,y,s):
    dx,dy,r = _disc(x,y,s)
    n = min(12,5+int(s.scale/7))
    sector=TAU/n
    a=np.abs((np.arctan2(dy,dx)+sector*.5)%sector-sector*.5)
    a+=s.phase[0]*.17-1
    return s.cx+s.d*r*np.cos(a),s.cy+s.d*r*np.sin(a)


@_geometry
def frosted_glass(x,y,s):
    # Stable per-pixel scattering, with a longer-wave irregular surface below it.
    spread=max(1.4,s.d*.009 + s.scale*.50)
    a=_tile_hash(x,y,s.phase[0])*TAU
    radius=np.sqrt(_tile_hash(x,y,s.phase[1]))*spread
    dx=np.sin(y/max(2,spread*1.8)+s.phase[2])*spread*.46
    return x+radius*np.cos(a)+dx,y+radius*np.sin(a),.10+.15*_tile_hash(x,y,s.phase[3])


@_geometry
def bubble_wrap(x,y,s):
    pitch=max(4,s.d*.045+s.scale*1.7)
    row=np.floor(y/pitch)
    u=((x/pitch+.5*(row%2))%1-.5)*2
    v=(y/pitch%1-.5)*2
    r2=u*u+v*v
    dome=np.maximum(0,1-r2)
    bulge=dome*pitch*.29
    shine=.52*np.exp(-((u+.33)**2+(v+.40)**2)/.035)*dome
    rim=.25*np.exp(-((r2-.91)/.115)**2) - .23*np.exp(-((r2-1.03)/.09)**2)
    return x-u*bulge,y-v*bulge,shine+rim


@_geometry
def flow_warp(x,y,s):
    # Follow a continuous vector field in several short advection steps.
    u,v=x/s.d,y/s.d
    for _ in range(4):
        direction=2.6*np.sin(4.4*u+1.6*v+s.phase[0])+1.5*np.cos(3.1*v+s.phase[1])
        u, v = u+.047*s.strength*np.cos(direction), v+.047*s.strength*np.sin(direction)
    return u*s.d,v*s.d


@_geometry
def melt(x,y,s):
    pitch=max(3,s.d*.022+s.scale*.70)
    k=np.floor(x/pitch)
    t=x/pitch%1
    t=t*t*(3-2*t)
    drop=(1-t)*_tile_hash(k, np.asarray(0),s.phase[0]) + t*_tile_hash(k+1,np.asarray(0),s.phase[0])
    level=(.27+.15*np.sin(x/s.d*4+s.phase[1]))*s.h
    front=np.clip((y-level)/max(1,s.h*.25),0,1)
    return x, y-s.h*.45*drop**2*front


@_geometry
def silk(x,y,s):
    u,v=x/s.d,y/s.d
    phase=(u+v*.31+.065*np.sin(v*7+s.phase[0])+.070*np.sin(u*4+v*2))*TAU/(.085+s.scale*.001)
    fold=np.sin(phase)
    bend=s.d*.035*s.strength*fold
    return x+bend,y-bend*.32,.24*np.maximum(0,fold)**4-.19*np.maximum(0,-fold)**2


@_geometry
def liquid_glass(x,y,s):
    # A rounded rectangular slab with a rolled bevel and a clear interior.
    nx,ny=(x-s.cx)/max(1,s.w*.5), (y-s.cy)/max(1,s.h*.5)
    u,v=np.abs(nx)-.62,np.abs(ny)-.53
    sd=np.hypot(np.maximum(0,u),np.maximum(0,v))+np.minimum(np.maximum(u,v),0)-.19
    inside=np.clip(-sd/.18,0,1)
    rim=np.exp(-((sd+.048)/.072)**2)
    disp=rim*.12 + inside*.075
    spec=.63*np.exp(-((sd+.014)/.019)**2)*(.64-.25*ny) - .19*np.exp(-((sd-.025)/.025)**2)
    return x-(x-s.cx)*disp,y-(y-s.cy)*disp, spec+.035*inside


@_geometry
def loupe(x,y,s):
    cx=s.w*.57; cy=s.h*.44; radius=max(1,s.d*.33)
    dx,dy=x-cx,y-cy
    r=np.hypot(dx,dy)/radius
    blend=np.clip((1-r)*max(2,radius*.6),0,1)
    z=1-.53*s.strength*blend
    edge=.75*np.exp(-((r-.995)/.010)**2)-.50*np.exp(-((r-1.014)/.017)**2)
    return cx+dx*z,cy+dy*z,edge


def _exposure(image, scale, seed, trails):
    s=_state(image,scale,seed)
    data=_source(image)
    mode="RGBA" if image.mode=="RGBA" else "RGB"
    out=Image.new(mode,image.size)
    x=np.arange(s.w,dtype=np.float32)[None,:]
    angle=s.phase[0]*.13-.43
    length=s.d*(.078+.0006*s.scale)
    taps=5 if trails else 15
    weights=np.geomspace(1,.25,taps) if trails else np.ones(taps)
    weights=(weights/weights.sum()).astype(np.float32)
    for top,bottom in _rows(s.w,s.h):
        y=np.arange(top,bottom,dtype=np.float32)[:,None]
        acc=np.zeros((bottom-top,s.w,data.shape[2]),dtype=np.float32)
        for i,weight in enumerate(weights):
            if trails:
                t=i/(taps-1)
                zoom=1+t*.45*s.strength
                sx=s.cx+(x-s.cx)/zoom+t*length*.55
                sy=s.cy+(y-s.cy)/zoom+t*length*.38
            else:
                t=i/(taps-1)-.5
                sx=x+length*t*math.cos(angle)
                sy=y+length*t*math.sin(angle)
            acc+=weight*_bilinear(data,sx,sy)
        out.paste(_out_tile(acc,mode),(0,top))
    return out


def motion_blur(image,paper,ink,accent,scale,seed):
    return _exposure(image,scale,seed,False)


def motion_trails(image,paper,ink,accent,scale,seed):
    return _exposure(image,scale,seed,True)


STYLES = {
    "polar-coords": ("极坐标卷曲", polar_coords),
    "mirror": ("镜面反射", mirror),
    "twirl": ("涡旋扭转", twirl),
    "bulge": ("局部膨胀", bulge),
    "fisheye": ("鱼眼投影", fisheye),
    "liquid-warp": ("液体扭曲", liquid_warp),
    "warp": ("曲面扭曲", warp),
    "broken-tiles": ("碎裂拼砖", broken_tiles),
    "glass-warp": ("压花玻璃", glass_warp),
    "motion-blur": ("方向动态模糊", motion_blur),
    "fractal": ("分形回环", fractal),
    "repeater": ("错列重复", repeater),
    "mirror-tiles": ("镜像拼贴", mirror_tiles),
    "lens-distort": ("镜头畸变", lens_distort),
    "motion-trails": ("变焦拖影", motion_trails),
    "wave": ("横向波浪", wave),
    "ripple": ("同心水波", ripple),
    "symmetry": ("万花对称", symmetry),
    "frosted-glass": ("磨砂玻璃", frosted_glass),
    "bubble-wrap": ("气泡膜", bubble_wrap),
    "flow-warp": ("流场变形", flow_warp),
    "melt": ("垂直熔融", melt),
    "silk": ("丝绸褶光", silk),
    "liquid-glass": ("液态玻璃", liquid_glass),
    "loupe": ("局部放大镜", loupe),
}
