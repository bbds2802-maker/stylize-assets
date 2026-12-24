"""Static signal and video-art treatments. Data-mosh uses displaced image blocks."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from warps import (_bilinear, _geometry, _out_tile, _reflect, _rows, _source,
                   _state, _tile_hash)


def pixel_sort(image, paper, ink, accent, scale, seed):
    # Sort vertical runs inside a brightness window; retain the excluded tones
    # to anchor outlines. RGBA pixels travel with their color.
    mode = "RGBA" if image.mode == "RGBA" else "RGB"
    data = np.asarray(image.convert(mode))
    luma = np.asarray(image.convert("L"))
    w,h = image.size
    sample = luma[::max(1,h//150), ::max(1,w//150)]
    lo, hi = np.percentile(sample, [8, 85])
    dst = data.copy()
    for x in range(w):
        values = luma[:,x]
        jitter = 4*np.sin(x/max(1,w*.033))
        mask = (values>=lo+jitter) & (values<=hi+jitter)
        if mode == "RGBA":
            mask &= data[:,x,3] > 8
        edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
        for y0,y1 in edges.reshape(-1,2):
            if y1-y0 < max(2,scale//3):
                continue
            order = np.argsort(values[y0:y1],kind="stable")
            if (x//max(1,round(w*.12)) + (seed % 3)) % 3:
                order = order[::-1]
            dst[y0:y1,x] = data[y0:y1,x][order]
    return Image.fromarray(dst)


def _jpeg(im, quality):
    with BytesIO() as buf:
        im.save(buf, "JPEG", quality=quality, subsampling=2, optimize=False)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")


def jpeg_corrupt(image, paper, ink, accent, scale, seed):
    # Work exclusively with freshly encoded JPEGs. Exaggerate DCT blocks with
    # staggered, low-quality recompressions and offsets between chroma planes.
    w,h=image.size
    k=max(1,round(min(w,h)/360 + scale/5))
    dims=(max(1,(w+k-1)//k),max(1,(h+k-1)//k))
    reduced=image.convert("RGB").resize(dims,Image.Resampling.BOX)
    for quality in (13,7,5):
        reduced=_jpeg(reduced,quality)
    luma,cb,cr=reduced.convert("YCbCr").split()
    shift=max(1,min(3,dims[0]//50))
    # Expand the chroma edge before shifting to avoid black fill at the border.
    def shifted(plane, offset):
        array=np.asarray(plane)
        return Image.fromarray(array[:,np.clip(np.arange(plane.width)-offset,0,plane.width-1)])
    out=Image.merge("YCbCr",(luma,shifted(cb,shift),shifted(cr,-shift))).convert("RGB")
    out=out.resize((w,h),Image.Resampling.NEAREST)
    if image.mode=="RGBA":
        out.putalpha(image.getchannel("A"))
    return out


def _channels(image, scale, seed, effect):
    w,h=image.size
    source=_source(image)
    alpha=image.mode=="RGBA"
    mode="RGBA" if alpha else "RGB"
    out=Image.new(mode,image.size)
    x=np.arange(w,dtype=np.float32)[None,:]
    s=_state(image,scale,seed)
    span=max(1.0,s.d*(.012 + .00032*scale))
    for top,bottom in _rows(w,h):
        y=np.arange(top,bottom,dtype=np.float32)[:,None]
        if effect=="rgb":
            idx=np.floor(y/max(2,s.d*.024))
            offset=_tile_hash(idx,np.asarray(0),s.phase[0])-.5
            burst=(np.abs(offset)>.23) * offset*span*7.5
            trunk=(np.abs(offset)>.29) * span*np.sign(offset)*1.2
            positions=((x+trunk+burst,y),(x+trunk,y),(x+trunk-burst*.60,y))
        elif effect=="shift":
            positions=((x+span*1.18,y-span*.18),(x,y),(x-span,y+span*.37))
        else:
            dx=(x-s.cx)/max(1,w*.5)
            dy=(y-s.cy)/max(1,h*.5)
            factor=np.clip(dx*dx+dy*dy,0,1.5)**1.25*span*1.9
            positions=((x+dx*factor,y+dy*factor),(x,y),(x-dx*factor,y-dy*factor))
        colors=[]
        alphas=[]
        for i,(sx,sy) in enumerate(positions):
            vals=_bilinear(source,sx,sy)
            colors.append(vals[...,i])
            if alpha:
                alphas.append(vals[...,3])
        if alpha:
            colors.append(np.maximum.reduce(alphas))
        rgb=np.stack(colors,axis=2)
        if effect=="rgb":
            attenuation=(.89+.11*np.cos(y*np.pi/max(1,s.d//550)))
            rgb[...,:3]*=attenuation[...,None]
        out.paste(_out_tile(rgb,mode),(0,top))
    return out


def rgb_glitch(image,paper,ink,accent,scale,seed):
    return _channels(image,scale,seed,"rgb")


def chromatic_shift(image,paper,ink,accent,scale,seed):
    return _channels(image,scale,seed,"shift")


def lens_fringing(image,paper,ink,accent,scale,seed):
    return _channels(image,scale,seed,"lens")


def _components(binary):
    # The mask is a thumbnail (at most 120 pixels to a side), so a plain flood
    # fill works without a connected-component dependency.
    h,w=binary.shape
    seen=np.zeros_like(binary,dtype=bool)
    found=[]
    for y,x in zip(*np.nonzero(binary)):
        if seen[y,x]:
            continue
        queue=[(x,y)]
        seen[y,x]=True
        left=right=x
        top=bottom=y
        count=0
        while queue:
            cx,cy=queue.pop()
            count+=1
            left,right=min(left,cx),max(right,cx)
            top,bottom=min(top,cy),max(bottom,cy)
            for nx,ny in ((cx-1,cy),(cx+1,cy),(cx,cy-1),(cx,cy+1)):
                if 0<=nx<w and 0<=ny<h and binary[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True
                    queue.append((nx,ny))
        if count>max(2,h*w*.001):
            found.append((count,left,top,right,bottom))
    return sorted(found,reverse=True)


def blob_tracker(image,paper,ink,accent,scale,seed):
    w,h=image.size
    small=ImageOps.contain(image.convert("L"), (min(120,w),min(120,h)),Image.Resampling.BILINEAR)
    blurred=np.asarray(small.filter(ImageFilter.GaussianBlur(1)))
    threshold=np.percentile(blurred,26)
    mask=blurred<=threshold
    if image.mode=="RGBA":
        mask &= np.asarray(image.getchannel("A").resize(small.size))>40
    boxes=_components(mask)
    rgb=Image.blend(ImageOps.colorize(image.convert("L"),tuple(ink),tuple(paper)),image.convert("RGB"),.40)
    pen=ImageDraw.Draw(rgb)
    sw,sh=small.size
    px=max(1,round(min(w,h)/530))
    corner=tuple(np.clip(np.array(accent)*.72+np.array(paper)*.28,0,255).astype(int))
    # A small cross marks each region's center, still readable on fine subjects.
    for i,(_,left,top,right,bottom) in enumerate(boxes[:min(12,4+int(scale)//4)]):
        x0,y0=int(left*w/sw),int(top*h/sh)
        x1,y1=min(w-1,int((right+1)*w/sw)),min(h-1,int((bottom+1)*h/sh))
        if x1<x0 or y1<y0:
            continue
        pen.rectangle((x0,y0,x1,y1),outline=tuple(accent),width=px)
        cx,cy=(x0+x1)//2,(y0+y1)//2
        arm=3*px
        pen.line((cx-arm,cy,cx+arm,cy),fill=corner,width=px)
        pen.line((cx,cy-arm,cx,cy+arm),fill=corner,width=px)
        if w>=120 and h>=80:
            text=f"{i+1:02d}"
            try:
                font=ImageFont.load_default(size=max(10,round(min(w,h)/56)))
            except TypeError:  # Pillow versions with a fixed-size bitmap font.
                font=ImageFont.load_default()
            box=pen.textbbox((x0+px,y0+px),text,font=font)
            pen.rectangle((x0,y0,box[2]+px,box[3]+px),fill=tuple(accent))
            pen.text((x0+px,y0+px),text,fill=tuple(ink),font=font)
    if image.mode=="RGBA":
        rgb.putalpha(image.getchannel("A"))
    return rgb


@_geometry
def data_mosh(x,y,s):
    # Macroblock motion compensation on one static frame. Adjacent blocks
    # share bands of displacement with localized coarse source prediction.
    cell=max(2,round(s.d*.037+s.scale*.4))
    col,row=np.floor(x/cell),np.floor(y/cell)
    group=np.floor(col/4)
    v=_tile_hash(group,row,s.phase[0])
    active=v>.43
    off=np.floor((v-.6)*13)*cell
    lag=np.floor((_tile_hash(col,row,s.phase[1])-.5)*3)*cell
    pred=np.where(v>.74,np.floor(x/max(2,cell*.30))*max(2,cell*.30),x)
    return np.where(active,pred-off,x),np.where(v>.64,y-lag,y)


@_geometry
def pixel_stretch(x,y,s):
    # Tear open a vertical seam: anywhere inside the slit samples its very
    # thin left source edge, yielding a long horizontal comb of source colors.
    seam=s.w*(.42+.07*np.sin(y/s.d*6+s.phase[0]))
    width=s.w*(.15+.08*(1+np.sin(y/s.d*5+s.phase[1])))
    u=np.clip((x-seam)/np.maximum(1,width),0,1)
    shift=width*u*.985
    return x-shift,y


@_geometry
def pixel_drift(x,y,s):
    height=max(1,round(s.d*.006))
    row=np.floor(y/height)
    rnd=_tile_hash(row,np.asarray(0),s.phase[0])
    force=np.sin(y/s.d*9+s.phase[1])*(.2+.8*rnd)**1.8
    modulation=.35+.65*(.5+.5*np.sin(x/s.d*5+y/s.d*2))
    return x+s.w*.15*force*modulation,y


def echo(image,paper,ink,accent,scale,seed):
    # Three displaced, recolored time slices keep readable edges across trails.
    s=_state(image,scale,seed)
    src=_source(image)
    mode="RGBA" if image.mode=="RGBA" else "RGB"
    out=Image.new(mode,image.size)
    x=np.arange(s.w,dtype=np.float32)[None,:]
    pitch=max(1,s.d*.040*s.strength)
    for top,bottom in _rows(s.w,s.h):
        y=np.arange(top,bottom,dtype=np.float32)[:,None]
        base=src[top:bottom].astype(np.float32)
        for i,tint in ((3,accent),(2,paper),(1,accent)):
            trail=_bilinear(src,x-i*pitch,y+i*pitch*.22)
            mono=(trail[...,0]*.30+trail[...,1]*.59+trail[...,2]*.11)
            tone=mono[...,None]
            trgb=trail[...,:3]*.50+tone*(np.array(tint,dtype=np.float32)/255)*.50
            # Darken and screen each echo in alternating exposure.
            if i%2:
                base[...,:3]=np.minimum(base[...,:3],base[...,:3]*.58+trgb*.42)
            else:
                base[...,:3]=np.maximum(base[...,:3],base[...,:3]*.63+trgb*.37)
            if mode=="RGBA":
                base[...,3]=np.maximum(base[...,3],trail[...,3]*.45)
        out.paste(_out_tile(base,mode),(0,top))
    return out


@_geometry
def slit_scan(x,y,s):
    # Sample a succession of narrow vertical apertures as the subject moves
    # horizontally and vertically over time.
    pitch=max(1,round(s.d*.003+s.scale*.3))
    t=np.floor(x/pitch)*pitch/max(1,s.w)
    lag=s.h*(.19*np.sin(t*np.pi*2.1+s.phase[1])+.055*np.cos(t*np.pi*4.7))
    return x+s.w*.047*np.cos(t*np.pi*3+s.phase[2]),y+lag


@_geometry
def shatter(x,y,s):
    # A Voronoi mosaic of independently displaced/rotated polygonal shards.
    pitch=max(4,s.d*.15+s.scale)
    col,row=np.floor(x/pitch),np.floor(y/pitch)
    dist=np.full(np.broadcast_shapes(x.shape,y.shape),np.inf,dtype=np.float32)
    second=dist.copy()
    best_x,best_y,best_k=dist.copy(),dist.copy(),dist.copy()
    for j in (-1,0,1):
        for i in (-1,0,1):
            c,r=col+i,row+j
            # Clamp local jitter away from edges to keep nine neighbors sufficient.
            cx=(c+.21+.58*_tile_hash(c,r,s.phase[0]))*pitch
            cy=(r+.21+.58*_tile_hash(c,r,s.phase[1]))*pitch
            d=(x-cx)**2+(y-cy)**2
            better=d<dist
            second=np.where(better,dist,np.minimum(second,d))
            dist=np.minimum(dist,d)
            best_x=np.where(better,cx,best_x)
            best_y=np.where(better,cy,best_y)
            best_k=np.where(better,_tile_hash(c,r,s.phase[2]),best_k)
    angle=(best_k-.5)*.38
    dx,dy=x-best_x,y-best_y
    sx=best_x+dx*np.cos(angle)-dy*np.sin(angle)+pitch*(best_k-.5)*.51
    sy=best_y+dx*np.sin(angle)+dy*np.cos(angle)-pitch*(best_k-.5)*.67
    gap=(np.sqrt(second)-np.sqrt(dist))/max(1,pitch*.018)
    return sx,sy,-.38*np.exp(-gap*.8)+(best_k-.5)*.09


@_geometry
def smear(x,y,s):
    # Taper a diagonal drag stroke across the image, preserving the ends and
    # stretching color along the direction of the painted streak.
    center=s.h*(.57-.34*x/max(1,s.w))+.014*s.h*np.sin(x/s.d*17)
    width=np.maximum(2,s.h*(.14+.02*np.cos(x/s.d*6)))
    t=(y-center)/width
    envelope=np.exp(-t*t*2.0)
    bristles=.80+.20*np.sin(y*1.73+s.phase[0])
    pull=s.w*.26*envelope*bristles*s.strength
    return x-pull,y+pull*.055


STYLES = {
    "pixel-sort": ("像素排序",pixel_sort),
    "jpeg-corrupt": ("JPEG 压缩失真",jpeg_corrupt),
    "rgb-glitch": ("RGB 信号故障",rgb_glitch),
    "chromatic-shift": ("色版位移",chromatic_shift),
    "blob-tracker": ("区域追踪标记",blob_tracker),
    "data-mosh": ("视频块间错位",data_mosh),
    "pixel-stretch": ("像素拉伸",pixel_stretch),
    "pixel-drift": ("像素漂移",pixel_drift),
    "echo": ("多重残像",echo),
    "slit-scan": ("狭缝扫描",slit_scan),
    "lens-fringing": ("镜头边缘色散",lens_fringing),
    "shatter": ("碎片错位",shatter),
    "smear": ("拖抹",smear),
}
