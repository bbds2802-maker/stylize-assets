"""Pixel and craft mosaics drawn with independent, locally sampled cells."""
from functools import partial

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def _work(image, scale, limit=1500):
    ratio = min(1.0, limit / max(image.size))
    size = tuple(max(1, round(dim * ratio)) for dim in image.size)
    im = image.convert("RGB")
    if size != image.size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return im, max(1.0, scale * ratio)


def _output(array, size):
    result = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    return result if result.size == size else result.resize(size, Image.Resampling.LANCZOS)


def _chips(image, count, paper, ink, accent, source_weight=0.69):
    rgb = np.asarray(image.resize(count, Image.Resampling.BOX), dtype=np.float32)
    luma = rgb @ np.float32([.299, .587, .114]) / 255
    stops = np.asarray([ink, accent, paper], dtype=np.float32)
    section = np.minimum((luma * 2).astype(int), 1)
    weight = ((luma * 2 - section)[..., None]).astype(np.float32)
    toned = stops[section] * (1-weight) + stops[section+1] * weight
    return rgb * source_weight + toned * (1-source_weight), luma


def _mix(a, b, t):
    t = np.asarray(t, dtype=np.float32)[..., None]
    return a * (1-t) + b * t


def _mask(distance, softness):
    return np.clip(0.5 - distance / softness, 0, 1)


def _mosaic(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale)
    w, h = im.size
    step = max(3, round(s * 2.4))
    shape = (max(1, round(w/step)), max(1, round(h/step)))
    chips, _ = _chips(im, shape, paper, ink, accent, .77)
    rng = np.random.default_rng(seed)
    chips += rng.uniform(-4, 4, size=(*chips.shape[:2], 1))
    tiny = _output(chips, shape)
    return tiny.resize(image.size, Image.Resampling.NEAREST)


def _pixel_art(image, paper, ink, accent, scale, seed):
    # A small sprite palette and hard neighboring-color transitions.
    w, h = image.size
    step = max(2, scale, max(w, h) / 550)
    shape = max(1, round(w/step)), max(1, round(h/step))
    chips, _ = _chips(image, shape, paper, ink, accent, .67)
    tiny = _output(chips, shape)
    pal = tiny.quantize(colors=12, method=Image.Quantize.MEDIANCUT,
                        dither=Image.Dither.NONE).convert("RGB")
    return pal.resize(image.size, Image.Resampling.NEAREST)


def _tracker(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale)
    w, h = im.size
    step = max(10, round(s * 5))
    cols, rows = max(1, round(w/step)), max(1, round(h/step))
    sample = np.asarray(im.convert("L").resize((cols, rows), Image.Resampling.BOX), dtype=float)
    delta = np.zeros_like(sample)
    delta[:, 1:] += np.abs(np.diff(sample, axis=1))
    delta[1:, :] += np.abs(np.diff(sample, axis=0))
    plate = ImageOps.colorize(im.convert("L"), ink, paper)
    plate = Image.blend(plate, im, .30)
    draw = ImageDraw.Draw(plate)
    dx, dy = w/cols, h/rows
    rng = np.random.default_rng(seed)
    # Suppression around chosen cells keeps fiducials readable in busy regions.
    scores = delta + rng.uniform(0, 1, delta.shape)
    for _ in range(max(1, min(100, rows*cols//19))):
        j, i = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[j, i] < 5:
            break
        x, y = round((i+.5)*dx), round((j+.5)*dy)
        a = max(2, round(step*.47))
        draw.rectangle((x-a,y-a,x+a,y+a), outline=accent, width=max(1, round(s*.18)))
        draw.line((x-2,y,x+2,y), fill=accent)
        draw.line((x,y-2,x,y+2), fill=accent)
        scores[max(0,j-1):j+2, max(0,i-1):i+2] = 0
    return plate.resize(image.size, Image.Resampling.LANCZOS)


def _pip_mask(u, v, number, softness):
    pips = np.zeros(np.broadcast_shapes(u.shape, v.shape), dtype=np.float32)
    for x, y, levels in [(0, 0, (1,3,5)), (-.23,-.23,(2,3,4,5,6)),
                         (.23,.23,(2,3,4,5,6)), (-.23,.23,(4,5,6)),
                         (.23,-.23,(4,5,6)),(-.23,0,(6,)),(.23,0,(6,))]:
        dot = _mask(np.hypot(u-x,v-y)-.071, softness)
        pips = np.maximum(pips, dot * np.isin(number, levels))
    return pips


def _cells(image, paper, ink, accent, scale, seed, kind):
    im, s = _work(image, scale)
    w, h = im.size
    factor = {"dice":3.8, "cross-stitch":2.0, "brick":2.9, "hex-grid":3.1}.get(kind, 2.7)
    period = max(5, s * factor)
    if kind in ("dice", "brick", "beads"):
        period = max(9, period)
    cols, rows = max(1, round(w/period)), max(1, round(h/period))
    chips, tones = _chips(im, (cols,rows), paper, ink, accent)
    paper, ink, accent = [np.asarray(c, dtype=np.float32) for c in (paper,ink,accent)]
    output = np.empty((h,w,3), dtype=np.uint8)
    x = (np.arange(w, dtype=np.float32)[None,:]+.5)*cols/w
    aa = min(.18, max(cols/w, rows/h))
    for top in range(0,h,96):
        y = (np.arange(top,min(h,top+96), dtype=np.float32)[:,None]+.5)*rows/h
        iy = np.floor(y).astype(np.intp)
        shifted = x + .5*(iy % 2) if kind in ("hex-grid","brick","lattice") else x
        ix = np.floor(shifted).astype(np.intp)
        u = shifted-ix-.5
        v = y-iy-.5
        c = chips[np.minimum(iy,rows-1), np.minimum(ix,cols-1)]
        tone = tones[np.minimum(iy,rows-1), np.minimum(ix,cols-1)]
        r = np.hypot(u,v)
        square = np.maximum(np.abs(u), np.abs(v))
        if kind == "dots":
            # Dots leave a generous margin, their radius carries tone.
            m = _mask(r-(.11+.34*np.sqrt(1-tone)), aa)
            rgb = _mix(paper,c*.65+ink*.35,m)
        elif kind == "circle":
            # Concentric printed rings, darker regions add an inner disk.
            ring = _mask(np.abs(r-.335)-(.036+.069*(1-tone)), aa)
            disk = _mask(r-.16*(1-tone)**1.7, aa)
            rgb = _mix(_mix(paper, c, ring), ink, disk*.88)
        elif kind == "diamond":
            m = _mask(np.abs(u)+np.abs(v)-(.33+.39*(1-tone)),aa)
            rgb = _mix(paper,c,m)
        elif kind == "triangle":
            sign = np.where((ix+iy)%2, -1, 1)
            edge = np.abs(u)*2 + v*sign - .42
            rgb = _mix(paper, c, _mask(edge,aa))
        elif kind == "minus":
            dist = np.maximum(np.abs(u)-(.08+.40*(1-tone)), np.abs(v)-(.05+.14*(1-tone)))
            rgb = _mix(paper,c*.58+ink*.42,_mask(dist,aa))
        elif kind == "beads":
            body = _mask(r-.455,aa)
            nz = np.sqrt(np.maximum(0,1-(r/.455)**2))
            lighting = np.clip(.45+.53*nz-.55*u-.64*v,.22,1.35)
            sphere = c*lighting[...,None]+25*np.exp(-((u+.17)**2+(v+.19)**2)/.007)[...,None]
            rgb = _mix(ink*.72,sphere,body)
        elif kind == "dice":
            number = 1+np.minimum(5,((1-tone)*6).astype(np.intp))
            rounded = np.hypot(np.maximum(0,np.abs(u)-.34),np.maximum(0,np.abs(v)-.34))-.12
            face = _mix(ink*.80,paper*.69+c*.31,_mask(rounded,aa))
            rgb = _mix(face,ink,_pip_mask(u,v,number,aa*.75))
        elif kind == "ceramic-tile":
            surface = _mask(square-.448,aa)
            bevel = np.clip(np.minimum(.44-np.abs(u),.44-np.abs(v))/.10,0,1)
            side = np.where(np.abs(u)>np.abs(v), -u,-v)
            glaze = c*(1+(1-bevel)*side*.50)[...,None]
            glaze += (17*np.exp(-((v+.29+.24*u)/.055)**2))[...,None]
            rgb = _mix(.64*paper+.36*ink,glaze,surface)
        elif kind == "cross-stitch":
            # Top stitch overlays the darker bobbin return, small periodic highlights twist along the yarn.
            weave = np.cos(u*4*np.pi)*np.cos(v*4*np.pi)
            cloth = paper - 5*(1+weave)[...,None]
            thickness = .045 + .085*(1-tone)
            diagonal = np.abs(u+v)/1.414
            under = _mask(np.maximum(diagonal-thickness,square-.44),aa)
            over = _mask(np.maximum(np.abs(u-v)/1.414-thickness,square-.44),aa)
            thread = c*(.92+.10*np.cos(v*23))[...,None]
            rgb = _mix(_mix(cloth,c*.67,under),thread,over)
        elif kind == "led":
            channel = np.minimum(2, ((u+.5)*3).astype(np.intp))
            slot = (u+.5)*3%1-.5
            dist = np.maximum(np.abs(slot)-.36,np.abs(v)-.35)
            mask = _mask(dist,aa*1.3)
            emission = (c+25)*np.eye(3,dtype=np.float32)[channel] + c*.26
            rgb = _mix(ink*.20,emission,mask)
        elif kind == "hex-grid":
            hx = np.abs(u)
            bound = np.maximum(np.abs(v)-.454, hx + np.abs(v)*.54-.475)
            rgb = _mix(ink*.78,c,_mask(bound,aa))
        elif kind == "brick":
            stud = np.hypot(u,v)/.295
            stud_light = np.clip(.98-u*.42-v*.62,.65,1.28)
            face = _mix(c*.77, c, _mask(square-.46,aa))
            rgb = _mix(face,c*stud_light[...,None]+4,_mask(stud-1,aa*2))
            rgb -= (12*np.exp(-((stud-1.04)/.11)**2))[...,None]
        elif kind == "lattice":
            warp = np.abs(u+v-.5*np.sign(u+v))
            weft = np.abs(u-v-.5*np.sign(u-v))
            thickness = .035+.095*(1-tone)
            rgb = _mix(paper,c*.78,_mask(warp-thickness,aa))
            rgb = _mix(rgb,c*.55+accent*.45,_mask(weft-thickness,aa))
        else:
            raise ValueError(kind)
        output[top:top+rgb.shape[0]] = np.clip(rgb,0,255).astype(np.uint8)
    return _output(output,image.size)


def _crystals(image, paper, ink, accent, scale, seed, facets):
    im, s = _work(image,scale,1120)
    w,h = im.size
    period = max(5,s*(3.7 if facets else 2.9))
    cols,rows = max(1,round(w/period)),max(1,round(h/period))
    rng = np.random.default_rng(seed)
    gy,gx = np.mgrid[:rows,:cols].astype(np.float32)
    sx = gx + rng.uniform(.08,.92,(rows,cols)).astype(np.float32)
    sy = gy + rng.uniform(.08,.92,(rows,cols)).astype(np.float32)
    smooth = np.asarray(im.filter(ImageFilter.BoxBlur(max(0,period*.20))),dtype=np.float32)
    chip = smooth[np.minimum(h-1,(sy*h/rows).astype(int)),np.minimum(w-1,(sx*w/cols).astype(int))]
    chip = chip*.78 + _chips(im,(cols,rows),paper,ink,accent,0)[0]*.22
    x = (np.arange(w,dtype=np.float32)[None,:]+.5)*cols/w
    out = np.empty((h,w,3),dtype=np.uint8)
    for top in range(0,h,80):
        y=(np.arange(top,min(top+80,h),dtype=np.float32)[:,None]+.5)*rows/h
        nearest = np.full((len(y),w),np.inf,dtype=np.float32)
        second = nearest.copy()
        chosen = np.zeros(nearest.shape,dtype=np.intp)
        for dj in range(-2,3):
            yy=np.clip(np.floor(y).astype(np.intp)+dj,0,rows-1)
            for di in range(-2,3):
                xx=np.clip(np.floor(x).astype(np.intp)+di,0,cols-1)
                idx=yy*cols+xx
                distance=(x-sx[yy,xx])**2+(y-sy[yy,xx])**2
                new=distance<nearest
                second=np.where(new,nearest,np.where(idx!=chosen,np.minimum(second,distance),second))
                nearest=np.where(new,distance,nearest)
                chosen=np.where(new,idx,chosen)
        cy,cx=np.divmod(chosen,cols)
        color=chip[cy,cx]
        if facets:
            # Inside each Voronoi cell use radial sectors as gemstone cutting planes.
            angle=np.arctan2(y-sy[cy,cx],x-sx[cy,cx])
            sector=np.floor((angle+np.pi)*3/np.pi)*np.pi/3
            relief=.90+.17*np.cos(sector+.78)
            ridge=np.exp(-np.maximum(0,second-nearest)*max(1,period*.62))
            color=color*relief[...,None]+(ridge*11)[...,None]
        out[top:top+len(y)] = np.clip(color,0,255).astype(np.uint8)
    return _output(out,image.size)


STYLES = {
    "mosaic": ("色块马赛克", _mosaic),
    "pixel-art": ("像素插画", _pixel_art),
    "pixel-tracker": ("像素追踪框", _tracker),
    "crystallize": ("结晶拼片", partial(_crystals, facets=False)),
    "facets": ("宝石切面", partial(_crystals, facets=True)),
}
for _key,_label in (("dots","色点阵列"),("circle","同心圆片"),("diamond","菱形色块"),
                    ("triangle","三角拼片"),("minus","短横阵列"),("beads","珠粒浮光"),
                    ("dice","骰子拼画"),("ceramic-tile","釉面瓷砖"),("cross-stitch","十字绣"),
                    ("led","LED 灯阵"),("hex-grid","六角格"),("brick","积木颗粒"),("lattice","菱格编网")):
    STYLES[_key] = (_label, partial(_cells,kind=_key))
