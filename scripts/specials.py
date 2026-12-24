"""Spatial, analog and optical treatments rendered from a single static image."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from pixels import _work, _output, _mask
from digital import _glyph_atlas


def _colorize(image, paper, ink, strength):
    toned = ImageOps.colorize(image.convert("L"), ink, paper)
    return Image.blend(image, toned, strength)


def _gray(image):
    return np.asarray(image.convert("L"), dtype=np.float32) / 255


def _rgb(image):
    return np.asarray(image.convert("RGB"), dtype=np.float32)


def _xy(image):
    return (
        np.arange(image.width, dtype=np.float32)[None, :],
        np.arange(image.height, dtype=np.float32)[:, None],
    )


def _indices(x, y, size):
    w, h = size
    return (np.clip(np.rint(y), 0, h - 1).astype(np.intp),
            np.clip(np.rint(x), 0, w - 1).astype(np.intp))


def _smooth_rgb(array, x, y):
    """Bilinear sample with edges held at the nearest source pixel."""
    height, width = array.shape[:2]
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    first = array[y0, x0] * (1 - fx) + array[y0, x1] * fx
    second = array[y1, x0] * (1 - fx) + array[y1, x1] * fx
    return first * (1 - fy) + second * fy


def _edge(image):
    luminance = _gray(image)
    dx = np.zeros_like(luminance)
    dy = np.zeros_like(luminance)
    dx[:, 1:] = np.diff(luminance, axis=1)
    dy[1:, :] = np.diff(luminance, axis=0)
    return dx, dy


def _magpie(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1440)
    w, h = im.size
    canvas = _colorize(im, paper, ink, .42)
    if min(im.size) < 12:
        return canvas.resize(image.size, Image.Resampling.LANCZOS)
    # Non-max-suppressed local contrast selects a sparse cluster of features.
    cols = max(3, min(48, round(w / max(7, s * 2.5))))
    rows = max(3, min(48, round(h / max(7, s * 2.5))))
    mini = im.resize((cols, rows), Image.Resampling.BOX)
    dx, dy = _edge(mini)
    scores = np.hypot(dx, dy)
    rng = np.random.default_rng(seed)
    scores += rng.uniform(0, .001, size=scores.shape)
    points = []
    distance = max(1, min(cols, rows) // 7)
    for _ in range(min(12, max(3, cols * rows // 90))):
        j, i = np.unravel_index(np.argmax(scores), scores.shape)
        strength = scores[j, i]
        if strength < .035:
            break
        x = (i + .5) * w / cols
        y = (j + .5) * h / rows
        points.append((x, y, strength))
        scores[max(j-distance, 0):j+distance+1, max(i-distance, 0):i+distance+1] = 0
    overlay = Image.new("RGBA", im.size)
    draw = ImageDraw.Draw(overlay)
    stroke = max(1, round(max(w, h) / 850))
    # Each detection links to its nearest earlier neighbor on a quadratic arc.
    for pos, (x, y, power) in enumerate(points):
        if pos:
            xx, yy, _ = min(points[:pos], key=lambda p: (p[0]-x)**2 + (p[1]-y)**2)
            bend = .24 if pos % 2 else -.24
            mx = (x + xx) / 2 - bend * (yy-y)
            my = (y + yy) / 2 + bend * (xx-x)
            line = []
            for t in np.linspace(0, 1, 35):
                xx1 = (1-t)**2 * x + 2*(1-t)*t*mx + t**2 * xx
                yy1 = (1-t)**2 * y + 2*(1-t)*t*my + t**2 * yy
                line.append((xx1, yy1))
            draw.line(line, fill=(*accent, 190), width=stroke)
        r = max(3, min(w, h) * (.022 + min(.035, power * .045)))
        draw.rectangle((x-r,y-r,x+r,y+r), outline=(*ink,170), width=stroke)
        for px, py, hx, hy in ((x-r,y-r,1,1), (x+r,y-r,-1,1),
                              (x-r,y+r,1,-1), (x+r,y+r,-1,-1)):
            draw.line((px+r*.48*hx,py,px,py,px,py+r*.48*hy), fill=(*paper,250), width=stroke+1)
        draw.ellipse((x-stroke-1,y-stroke-1,x+stroke+1,y+stroke+1), fill=(*accent,255))
    return Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB").resize(
        image.size, Image.Resampling.LANCZOS)


def _afterglow(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1300)
    radius = max(1.0, min(im.size) * .004 + s * .44)
    soft = im.convert("L").filter(ImageFilter.GaussianBlur(radius))
    medium = im.convert("L").filter(ImageFilter.GaussianBlur(radius * 3.8))
    tone = _gray(soft)
    wash = _gray(medium)
    # Pool luminous pigment in a molten band where the soft subject changes tone.
    contour = np.exp(-((tone - .45) / .145) ** 2)
    glow = np.clip(.70 * contour + 2.2 * np.abs(tone - wash) + .19 * (1-tone), 0, 1)
    ramp = np.array([np.asarray(ink)*.14, np.asarray(ink)*.78,
                     np.asarray(accent)*.82, (250,95,31), (255,206,108), paper])
    knots = (0, .23, .48, .67, .82, 1)
    arr = np.stack([np.interp(glow, knots, ch) for ch in ramp.T], axis=-1)
    return _output(arr, image.size)


def _slipstream(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1150)
    w, h = im.size
    rgb = _rgb(_colorize(im, paper, ink, .23))
    x, y = _xy(im)
    rng = np.random.default_rng(seed)
    tone = _gray(im)
    # Bright edges seed the streaks. Restrict their frequency angularly so they
    # separate as slim light trails from the common vanishing point.
    cx, cy = w*.51, h*.48
    dx, dy = x-cx, y-cy
    freq = max(170, min(1200, round(min(w, h) / max(1, s*.28))))
    rays = rng.random(freq).astype(np.float32)**3
    theta = (np.arctan2(dy, dx) / (2*np.pi) + 1) * freq
    lower = np.floor(theta).astype(np.intp)
    frac = theta-lower
    mask = (1-frac)*rays[lower % freq] + frac*rays[(lower+1) % freq]
    gx, gy = _edge(im)
    source = np.clip((tone-.55)*1.1 + np.hypot(gx, gy)*4, 0, 1)
    streak = np.zeros((h, w), dtype=np.float32)
    for lag in np.linspace(.018,.49,21):
        sy, sx = _indices(cx+dx*(1-lag), cy+dy*(1-lag), im.size)
        streak = np.maximum(streak, source[sy, sx] * (1-lag*1.5))
    length = np.minimum(1, np.hypot(dx/w,dy/h)*2.3)
    flare = (streak * mask * length * .90)[..., None]
    beam = np.asarray(paper)*.82+np.asarray(accent)*.18
    return _output(rgb*(.68-flare*.38)+beam*flare*1.05, image.size)


def _nacre(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1280)
    smooth = im.convert("L").filter(ImageFilter.GaussianBlur(max(1.2, s*.52)))
    swath = _gray(smooth)
    dx, dy = _edge(smooth)
    x, y = _xy(im)
    rng = np.random.default_rng(seed)
    phase = (.85*x/max(1, im.width) - .62*y/max(1, im.height) +
             .49*swath + .052*np.sin(y/max(1,im.height)*11) + rng.uniform(0, 1))*2*np.pi
    iridescence = np.stack([np.cos(phase), np.cos(phase+2.13), np.cos(phase+4.31)], axis=-1)
    diffuse = .26+.67*swath**.74
    pearl = (np.array([253,235,224])*.68 + np.asarray(paper)*.32)
    glaze = pearl*diffuse[...,None]+(24 + 17*swath)[...,None]*iridescence
    luster = 24*np.exp(-((swath-.72)/.12)**2) + np.clip((-dx-dy)*330, -32, 48)
    rgb = _rgb(im)*.24+glaze*.76+luster[...,None]
    return _output(rgb, image.size)


def _tremor(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1280)
    w, h = im.size
    rgb = _rgb(_colorize(im,paper,ink,.24))
    x, y = _xy(im)
    rng = np.random.default_rng(seed)
    knots = max(4, round(h/max(10,s*4)))
    slip = np.interp(np.arange(h),np.linspace(0,max(1,h-1),knots),rng.normal(0,1,knots))
    yshift = np.sin(y/max(1,h)*43+slip[:,None]*.55) * (.75+s*.58)
    wobble = slip[:,None]*max(1,w*.010) + yshift
    chroma = np.sin(y/max(1,h)*24)*(.65+s*.46)
    channels = []
    for ch, offset in enumerate((-1, 0, 1)):
        sy,sx = _indices(x+wobble+chroma*offset,y,im.size)
        channels.append(rgb[sy,sx,ch])
    out = np.stack(channels,axis=-1)
    scan = .90+.10*np.cos(y*np.pi)
    return _output(out*scan[...,None], image.size)


def _codeveil(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1250)
    w, h = im.size
    rng = np.random.default_rng(seed)
    tile = max(6, round(s*1.4+3))
    cols, rows = max(1, round(w/tile)), max(1, round(h/(tile*1.46)))
    tone = _gray(im.resize((cols,rows),Image.Resampling.BOX))
    atlas = _glyph_atlas()
    code = rng.integers(2,len(atlas),size=(rows,cols))
    mask = np.zeros((rows,cols),dtype=np.float32)
    # Short trails of characters drift within independent columns.
    for col in range(cols):
        for _ in range(max(1,rows//15)):
            tip=int(rng.integers(0,rows))
            count=int(rng.integers(2, max(3, rows//3+2)))
            offset=np.arange(count)
            rr=(tip-offset)%rows
            mask[rr,col]=np.maximum(mask[rr,col],1-offset/count)
    mask *= .38+.62*(1-tone)
    glyphs = atlas[code]*(mask[...,None,None])
    glyph_img = Image.fromarray(glyphs.transpose(0,2,1,3).reshape(rows*8,cols*6).astype(np.uint8))
    glyph_img = glyph_img.resize(im.size,Image.Resampling.NEAREST)
    rgb = _rgb(_colorize(im,paper,ink,.50))
    base = rgb*.57+np.asarray(ink)*.12
    for _ in range(max(1, rows//5)):
        yy=int(rng.integers(h))
        bh=int(rng.integers(1,max(2, tile//2+1)))
        shift=int(rng.choice((-1,1))*max(1, round(tile*rng.uniform(.5,3))))
        base[yy:yy+bh]=np.roll(base[yy:yy+bh],shift,axis=1)
    lit=tuple((np.asarray(paper)*.66+np.asarray(accent)*.34).astype(int))
    result=Image.composite(Image.new("RGB",im.size,lit),_output(base,im.size),glyph_img)
    return result.resize(image.size, Image.Resampling.LANCZOS)


def _opaline(image, paper, ink, accent, scale, seed):
    im, s = _work(image, scale, 1300)
    w,h=im.size
    xs=np.arange(w,dtype=np.float32)
    tone=_gray(im.filter(ImageFilter.GaussianBlur(max(1,s*.70))))
    step=max(3,round(s*1.45))
    amplitude=max(2.0,min(w,h)*.105)
    canvas=Image.new("RGB",im.size,ink)
    draw=ImageDraw.Draw(canvas)
    weight=max(1,round(min(w,h)/850))
    # Back-to-front ridges mask the hidden contours immediately behind them.
    for level in range(0,h+round(amplitude)+step,step):
        sy=min(h-1,level)
        relief=(1-tone[sy])**1.55
        yy=level-amplitude*relief
        coords=np.column_stack((xs,yy)).ravel().tolist()
        coords=[(coords[k],coords[k+1]) for k in range(0,len(coords),2)]
        draw.polygon([*coords,(w-1,h+1),(0,h+1)],fill=ink)
        f=min(1.0,level/max(1,h))
        hue=np.asarray(paper)*(.88-.42*f)+np.asarray(accent)*(.12+.42*f)
        if len(coords)>1:
            draw.line(coords,fill=tuple(hue.astype(int)),width=weight)
        else:
            draw.point(coords[0],fill=tuple(hue.astype(int)))
    return canvas.resize(image.size,Image.Resampling.LANCZOS)


def _disintegrate(image, paper, ink, accent, scale, seed):
    im,s=_work(image,scale,1100)
    w,h=im.size
    plate=_colorize(im,paper,ink,.20)
    rgb=_rgb(plate)
    rng=np.random.default_rng(seed)
    paper_arr=np.asarray(paper)
    # Locally sample the border to obtain a dissolve field that belongs to the photo.
    backdrop=np.median(np.vstack((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1])),axis=0)*.80+paper_arr*.20
    tile=max(2,round(s*1.05))
    cols,rows=max(1,round(w/tile)),max(1,round(h/tile))
    ly,lx=np.mgrid[:rows,:cols]
    gx=(lx+.5)/cols
    gy=(ly+.5)/rows
    front=.48+.22*(1-gy)+.065*np.sin(gy*9)
    amount=np.clip((gx-front)/.30,0,1)
    lost=rng.random(amount.shape)<amount**1.4
    mask=Image.fromarray((lost*255).astype(np.uint8)).resize(im.size,Image.Resampling.NEAREST)
    field=Image.new("RGB",im.size,tuple(backdrop.astype(int)))
    stage=Image.composite(field,plate,mask)
    draw=ImageDraw.Draw(stage)
    candidates=np.column_stack(np.where(lost & (rng.random(lost.shape)<.78)))
    rng.shuffle(candidates)
    for j,i in candidates:
        strength=amount[j,i]
        px=int(min(w-1,round((i+.5)*w/cols)))
        py=int(min(h-1,round((j+.5)*h/rows)))
        col=rgb[py,px]
        # Concentrate fragments where the source differs from its background.
        contrast=np.linalg.norm(col-backdrop)
        if contrast<24 and rng.random()<.8:
            continue
        dist=rng.uniform(.01,.28)*strength*w
        x=px+dist
        y=py-dist*.27+rng.normal(0,strength*h*.055)
        r=max(.40,tile*rng.uniform(.14,.77)*(1-.40*strength))
        draw.polygon(((x-r,y),(x+r*.58,y-r*.72),(x+r,y+r*.54),(x-r*.20,y+r*.75)),
                     fill=tuple(col.astype(int)))
    return stage.resize(image.size,Image.Resampling.LANCZOS)


def _dome_tiles(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale,1150)
    w,h=im.size
    rgb=_rgb(_colorize(im,paper,ink,.24))
    x,y=_xy(im)
    period=max(12,s*5.6)
    cols=max(1,round(w/period))
    rows=max(1,round(h/period))
    dx,dy=w/cols,h/rows
    u=((x+.5)/dx)%1-.5
    v=((y+.5)/dy)%1-.5
    r=np.hypot(u,v)*2
    interior=_mask(r-.92,max(.035,2/min(dx,dy)))
    lens=np.sqrt(np.maximum(0,1-np.minimum(1,r/.92)**2))
    sx=x-u*dx*lens*.61
    sy=y-v*dy*lens*.61
    refraction=_smooth_rgb(rgb,sx,sy)
    glint=np.exp(-((u+.21)**2/.007+(v+.22)**2/.003))
    rim=np.exp(-((r-.86)/.055)**2)
    surface=refraction*(.82+.21*lens-.17*(u+v))[...,None]
    surface+=glint[...,None]*72+rim[...,None]*22
    view=rgb*.36+np.asarray(ink)*.36
    out=surface*interior[...,None]+view*(1-interior[...,None])
    return _output(out,image.size)


STYLES = {
    "magpie": ("喜鹊特征追踪", _magpie),
    "afterglow": ("熔光余晖", _afterglow),
    "slipstream": ("放射光迹", _slipstream),
    "nacre": ("珍珠母光泽", _nacre),
    "tremor": ("模拟信号震颤", _tremor),
    "codeveil": ("字符故障帘", _codeveil),
    "opaline": ("叠线山脊", _opaline),
    "disintegrate": ("散落粒子", _disintegrate),
    "dome-tiles": ("穹顶透镜阵列", _dome_tiles),
}
