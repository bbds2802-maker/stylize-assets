"""Static optical reliefs and perspective constructions for palette-based images."""
from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from pixels import _chips, _work, _output, _mix, _mask


def _base(image, paper, ink):
    return Image.blend(image, ImageOps.colorize(image.convert("L"), ink, paper), .32)


def _voxel(image,paper,ink,accent,scale,seed):
    im,s = _work(image,scale,1400)
    w,h=im.size
    step=max(6,s*2.6,max(im.size)/140)
    cols,rows=max(1,ceil(w/step)),max(1,ceil(h/(step*.65)))
    color,lum=_chips(im,(cols,rows),paper,ink,accent,.66)
    plate=Image.new("RGB",(w,h),paper)
    draw=ImageDraw.Draw(plate)
    dx,dy=w/cols,h/rows
    for j in range(-1,rows+2):
        for i in range(-1,cols+1):
            qj,qi=np.clip(j,0,rows-1),np.clip(i,0,cols-1)
            c=color[qj,qi]
            x=(i+.5+.5*(j%2))*dx
            y=(j+.5)*dy
            radius=dx*.57
            depth=dy*(.42+.85*(1-lum[qj,qi]))
            rise=dy*.54
            y-=depth*.58
            a,b,c1,d=(x,y-rise),(x+radius,y),(x,y+rise),(x-radius,y)
            draw.polygon((d,c1,(x,y+rise+depth),(x-radius,y+depth)),fill=tuple((c*.68).astype(int)))
            draw.polygon((c1,b,(x+radius,y+depth),(x,y+rise+depth)),fill=tuple((c*.85).astype(int)))
            draw.polygon((a,b,c1,d),fill=tuple(np.clip(c*1.06+4,0,255).astype(int)))
    return plate.resize(image.size,Image.Resampling.LANCZOS)


def _voxel_relief(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale,1380)
    w,h=im.size
    step=max(4,s*2.15)
    cols,rows=max(1,round(w/step)),max(1,round(h/step))
    chip,luma=_chips(im,(cols,rows),paper,ink,accent,.50)
    light=np.asarray(Image.fromarray((luma*255).astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST),dtype=float)/255
    flat=np.asarray(_output(chip,(cols,rows)).resize((w,h),Image.Resampling.NEAREST),dtype=float)
    # Discrete terraces cast short shadows toward the lower right and a bright top-left rim.
    level=np.floor(light*7)/7
    shadow=np.zeros_like(level)
    pad=max(1,round(step*.82))
    high=np.pad(level, ((pad,1),(pad,1)), mode="edge")
    for offset in range(1,pad+1):
        upstream=high[pad-offset:pad-offset+h,pad-offset:pad-offset+w]
        shadow=np.maximum(shadow,upstream-level-offset/(pad+1)*.30)
    neighbor=high[pad+1:pad+1+h,pad+1:pad+1+w]
    light_edge=np.clip(level-neighbor,0,1)
    tint=flat*(1-np.minimum(.53,shadow)*.87)[...,None]+light_edge[...,None]*65
    return _output(tint,image.size)


def _blinds(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    w,h=im.size
    period=max(6,round(s*4))
    y=np.arange(h)
    phase=(y%period+.5)/period
    # Slats rotate along the horizontal axis, compressing the photograph vertically.
    sy=np.clip((y//period)*period+period*(.13+.73*phase**.78),0,h-1).astype(int)
    color=np.asarray(_base(im,paper,ink),dtype=np.float32)[sy]
    light=np.clip(.56+.75*phase-.40*phase**5,.35,1.15)
    light+=.20*np.exp(-((phase-.14)/.09)**2)
    light-=.32*np.exp(-((phase-.98)/.065)**2)
    return _output(color*light[:,None,None],image.size)


def _flip(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale,1300)
    w,h=im.size
    period=max(8,s*3.8)
    cols,rows=max(1,round(w/period)),max(1,round(h/(period*1.18)))
    chip,tone=_chips(im,(cols,rows),paper,ink,accent,.65)
    rng=np.random.default_rng(seed)
    tilt=np.clip(.12+.66*(1-tone)+rng.uniform(-.06,.06,tone.shape),.08,.85)
    canvas=Image.new("RGB",(w,h),tuple((np.asarray(ink)*.64).astype(int)))
    draw=ImageDraw.Draw(canvas)
    cw,ch=w/cols,h/rows
    for j in range(rows):
        for i in range(cols):
            x,y=(i+.5)*cw,(j+.50)*ch
            wd=cw*.47
            c=chip[j,i]
            t=tilt[j,i]
            top=ch*.47*(1-.72*t)
            bottom=ch*.46
            shift=cw*.13*t
            draw.polygon(((x-wd,y-1),(x+wd,y-1),(x+wd-shift,y-top),(x-wd+shift,y-top)),fill=tuple(np.clip(c*(1.12+.13*t)+4,0,255).astype(int)))
            draw.polygon(((x-wd,y+1),(x+wd,y+1),(x+wd,y+bottom),(x-wd,y+bottom)),fill=tuple((c*(.76+.14*t)).astype(int)))
    return canvas.resize(image.size,Image.Resampling.LANCZOS)


def _cloud(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale,1140)
    w,h=im.size
    step=max(3,s*.98)
    cols,rows=max(1,round(w/step)),max(1,round(h/step))
    color,lum=_chips(im,(cols,rows),paper,ink,accent,.52)
    rng=np.random.default_rng(seed)
    gy,gx=np.mgrid[:rows,:cols]
    elevation=(1-lum)**1.45
    x=(gx+.5+rng.uniform(-.32,.32,gx.shape))*w/cols
    y=(gy+.5+rng.uniform(-.32,.32,gy.shape))*h/rows
    x+=elevation*min(w,h)*.045
    y-=elevation*min(w,h)*.058
    canvas=Image.new("RGB",(w,h),tuple((np.asarray(ink)*.40).astype(int)))
    draw=ImageDraw.Draw(canvas)
    light=.25+.75*lum
    palette=np.clip(color*.67+np.asarray(paper)*.33,0,255)
    radius=np.maximum(.50,step*(.14+.28*elevation))
    # Distant particles draw first, foreground silhouettes occlude points beneath.
    for n in np.argsort(elevation.ravel()):
        j,i=divmod(int(n),cols)
        px,py=x[j,i],y[j,i]
        r=radius[j,i]
        c=palette[j,i]*(.52+.48*light[j,i])
        draw.ellipse((px-r,py-r,px+r,py+r),fill=tuple(c.astype(int)))
    return canvas.resize(image.size,Image.Resampling.LANCZOS)


def _pins(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale,1240)
    w,h=im.size
    step=max(5,s*2)
    cols,rows=max(1,round(w/step)),max(1,round(h/step))
    _,lum=_chips(im,(cols,rows),paper,ink,accent,0)
    canvas=Image.new("RGB",(w,h),tuple((np.asarray(ink)*.62).astype(int)))
    draw=ImageDraw.Draw(canvas)
    paper,ink,accent=np.asarray(paper),np.asarray(ink),np.asarray(accent)
    for j in range(rows):
        for i in range(cols):
            v=lum[j,i]
            x,y=(i+.5)*w/cols,(j+.5)*h/rows
            height=v**1.15*step*1.6
            cx,cy=x-height*.34,y-height
            r=max(.6,step*.23)
            silver=(paper*.72+accent*.13+ink*.15)*(.35+.65*v)
            draw.line((x,y,cx,cy),fill=tuple((silver*.60).astype(int)),width=max(1,round(r*1.15)))
            draw.ellipse((cx-r,cy-r,cx+r,cy+r),fill=tuple(silver.astype(int)))
            if r>1.3:
                draw.point((cx-r*.35,cy-r*.55),fill=tuple(np.clip(silver+35,0,255).astype(int)))
    return canvas.resize(image.size,Image.Resampling.LANCZOS)


def _droste(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    w,h=im.size
    if min(w,h)<5:
        return _base(image.convert("RGB"),paper,ink)
    # Repeat the complete scene as a receding stack with a shared vanishing point.
    master=_base(im,paper,ink).convert("RGBA")
    plate=master.copy()
    factor=np.clip(.66-s*.0035,.44,.64)
    sizes=[]
    width,height=w,h
    while min(width,height)>8 and len(sizes)<12:
        width,height=max(1,round(width*factor)),max(1,round(height*factor))
        sizes.append((width,height))
    rng=np.random.default_rng(seed)
    angle=rng.choice([-1,1])*(4+min(6,s*.25))
    for depth,(width,height) in enumerate(sizes,1):
        frame=max(1,round(min(width,height)*.017))
        inset=ImageOps.expand(master.resize((width,height),Image.Resampling.LANCZOS),frame,fill=paper)
        inset=inset.rotate(depth*angle,Image.Resampling.BICUBIC,expand=True)
        fx,fy=w*.53,h*.51
        plate.alpha_composite(inset,(round(fx-inset.width/2), round(fy-inset.height/2)))
    return plate.convert("RGB").resize(image.size,Image.Resampling.LANCZOS)


def _hypnotic(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    w,h=im.size
    rgb=np.asarray(_base(im,paper,ink),dtype=np.float32)
    gray=np.asarray(im.convert("L"),dtype=np.float32)/255
    x=(np.arange(w,dtype=np.float32)[None,:]+.5)-w*.5
    period=max(8,s*3.9)
    out=np.empty((h,w,3),dtype=np.uint8)
    for top in range(0,h,96):
        y=np.arange(top,min(top+96,h),dtype=np.float32)[:,None]+.5-h*.5
        ystop=top+len(y)
        tone=gray[top:ystop]
        angle=np.arctan2(y,x)
        phase=np.hypot(x,y)/period+angle/(2*np.pi)*2+tone*.88
        wave=np.sin(phase*2*np.pi)
        gate=np.clip((wave+.68-tone*1.25)*4+.5,0,1)
        strong=_mix(np.asarray(ink),rgb[top:ystop],.46)
        weak=_mix(np.asarray(paper),rgb[top:ystop],.28)
        ribbons=_mix(weak,strong,gate)
        out[top:ystop]=np.clip(ribbons,0,255).astype(np.uint8)
    return _output(out,image.size)


STYLES={
    "voxel":("立体像素块",_voxel), "voxel-relief":("像素阶梯浮雕",_voxel_relief),
    "blinds":("百叶折面",_blinds), "flip-panels":("翻片阵列",_flip),
    "point-cloud":("透视点云",_cloud), "pin-art":("金属针雕",_pins),
    "droste":("递归画框",_droste), "hypnotic":("螺旋波纹",_hypnotic),
}
