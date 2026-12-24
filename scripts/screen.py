"""Character-display variants, restricted palettes and ink screens."""
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from digital import _glyph_atlas
from pixels import _chips, _work, _output, _mix, _mask


def _character_grid(image,s):
    w,h=image.size
    aw=max(6,s*1.7+3)
    return max(1,round(w/aw)),max(1,round(h/(aw*8/6)))


def _glyph_plane(indices, atlas=None):
    if atlas is None:
        atlas=_glyph_atlas()
    h,w=indices.shape
    masks=atlas[indices].transpose(0,2,1,3)
    return Image.fromarray(masks.reshape(h*atlas.shape[1],w*atlas.shape[2]))


def _ascii_blur(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    shape=_character_grid(im,s)
    g=im.convert("L").filter(ImageFilter.GaussianBlur(max(.7,s*.75))).resize(shape,Image.Resampling.BOX)
    tone=np.asarray(g,dtype=np.float32)/255
    atlas=_glyph_atlas()
    mask=_glyph_plane(np.rint((1-tone)*(len(atlas)-1)).astype(int)).resize(im.size,Image.Resampling.BILINEAR)
    # Selective defocus preserves the highlights and softens denser shadow glyphs.
    depth=ImageOps.invert(g).resize(im.size,Image.Resampling.BICUBIC)
    blurred=mask.filter(ImageFilter.GaussianBlur(max(.7,s*.30)))
    mask=Image.composite(blurred,mask,depth)
    under=ImageOps.colorize(im.convert("L").filter(ImageFilter.GaussianBlur(max(1,s))),ink,paper)
    letters=Image.new("RGB",im.size,tuple((np.asarray(ink)*.78+np.asarray(accent)*.22).astype(int)))
    result=Image.composite(letters,Image.blend(under,Image.new("RGB",im.size,paper),.55),mask)
    return result.resize(image.size,Image.Resampling.LANCZOS)


def _ascii_glow(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    shape=_character_grid(im,s)
    tone=np.asarray(im.convert("L").resize(shape,Image.Resampling.BOX),dtype=np.float32)/255
    atlas=_glyph_atlas()
    mask=_glyph_plane(np.rint(tone*(len(atlas)-1)).astype(int)).resize(im.size,Image.Resampling.BILINEAR)
    halo=mask.filter(ImageFilter.GaussianBlur(max(1.6,s*.83)))
    halo=halo.point(lambda n: min(255,n*2.4))
    dark=tuple((np.asarray(ink)*.31).astype(int))
    result=Image.composite(Image.new("RGB",im.size,accent),Image.new("RGB",im.size,dark),halo)
    beam=tuple((np.asarray(paper)*.65+np.asarray(accent)*.35).astype(int))
    result=Image.composite(Image.new("RGB",im.size,beam),result,mask)
    return result.resize(image.size,Image.Resampling.LANCZOS)


def _ascii_tiles(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    step=max(9,s*2.65)
    shape=max(1,round(im.width/step)),max(1,round(im.height/(step*1.18)))
    rgb,tone=_chips(im,shape,paper,ink,accent,.49)
    atlas=_glyph_atlas()
    glyph=_glyph_plane(np.rint((.24+.76*(1-tone))*(len(atlas)-1)).astype(int))
    # Inset each character on its own keycap, with an embossed rim and valley.
    tile=12
    cols,rows=shape
    ink_arr=np.asarray(ink,dtype=np.float32)
    paper_arr=np.asarray(paper,dtype=np.float32)
    yy,xx=np.mgrid[:tile,:tile]
    border=np.maximum(abs(xx-5.5),abs(yy-5.5))
    face=rgb[:,:,None,None,:]*(.80+.20*(yy/11))[None,None,:,:,None]
    at_top=(border==4.5)&((xx==1)|(yy==1))
    face[:,:,at_top,:]=rgb[:,:,None,:]*.76+paper_arr*.24
    face[:,:,border>4.5,:]=ink_arr*.68
    base=face.transpose(0,2,1,3,4).reshape(rows*tile,cols*tile,3)
    # Pad glyphs within each tile before compositing.
    glyph=glyph.resize((cols*6,rows*8),Image.Resampling.NEAREST)
    gm=np.asarray(glyph).reshape(rows,8,cols,6).transpose(0,2,1,3)
    padded=np.pad(gm,((0,0),(0,0),(2,2),(3,3))).transpose(0,2,1,3).reshape(rows*tile,cols*tile)
    inverse=(tone<.55)[...,None]
    text=np.where(inverse,paper_arr,ink_arr)
    text=Image.fromarray(text.astype(np.uint8)).resize((cols*tile,rows*tile),Image.Resampling.NEAREST)
    plate=Image.composite(text,Image.fromarray(base.clip(0,255).astype(np.uint8)),Image.fromarray(padded))
    return plate.resize(image.size,Image.Resampling.LANCZOS)


# Hand-authored eight-pixel silhouettes: gull, fish, rabbit, beetle, and cat.
_ANIMALS = np.array([
    [0,0,0,0b10000001,0b01111110,0b00011000,0,0],
    [0,0b00100000,0b01111001,0b11111111,0b01111001,0b00100000,0,0],
    [0b01100100,0b01101100,0b01111000,0b01111100,0b01111110,0b11111110,0b11111100,0b01000100],
    [0b01000010,0b00111100,0b01111110,0b10111101,0b01111110,0b10111101,0b00111100,0b01000010],
    [0b11000011,0b11100111,0b11111111,0b10111101,0b11111111,0b11111111,0b01111110,0b00111100],
],dtype=np.uint8)
_ANIMALS = (((_ANIMALS[:,:,None] >> np.arange(7,-1,-1)) & 1)*255).astype(np.uint8)


def _menagerie(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    step=max(10,s*2.45)
    shape=max(1,round(im.width/step)),max(1,round(im.height/step))
    chip,tone=_chips(im,shape,paper,ink,accent,.55)
    rng=np.random.default_rng(seed)
    atlas=np.pad(_ANIMALS,((0,0),(1,1),(1,1)))
    # Interleave flipped specimens without changing their perceived density.
    atlas=np.concatenate((atlas,np.flip(atlas,axis=2)))
    indices=np.minimum(4,((1-tone)*5).astype(int))+rng.integers(0,2,tone.shape)*5
    mask=_glyph_plane(indices,atlas)
    bg=_output(chip*.28+np.asarray(paper)*.72,shape).resize(mask.size,Image.Resampling.NEAREST)
    fg=_output(chip*.45+np.asarray(ink)*.55,shape).resize(mask.size,Image.Resampling.NEAREST)
    return Image.composite(fg,bg,mask).resize(image.size,Image.Resampling.NEAREST)


def _palette_dither(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    step=max(1,round(s/3))
    size=max(1,im.width//step),max(1,im.height//step)
    small=im.resize(size,Image.Resampling.BOX)
    tones=np.array([ink,accent,paper],dtype=np.float32)
    # Six palette colors spanning deep neutral, chromatic mids, and paper tints.
    palette=np.array([tones[0],tones[0]*.65+tones[1]*.35,tones[1],tones[1]*.50+tones[2]*.50,
                      tones[0]*.50+tones[2]*.50,tones[2]],dtype=np.uint8)
    swatch=Image.new("P",(1,1))
    # Pad with paper rather than black so quantization only uses recipe colors.
    swatch.putpalette(np.vstack((palette,np.tile(palette[-1],(250,1)))).tobytes())
    stippled=small.quantize(palette=swatch,dither=Image.Dither.FLOYDSTEINBERG)
    return stippled.convert("RGB").resize(image.size,Image.Resampling.NEAREST)


def _fault(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    w,h=im.size
    pix=np.asarray(Image.blend(im,ImageOps.colorize(im.convert("L"),ink,paper),.35)).copy()
    rng=np.random.default_rng(seed)
    for _ in range(max(2,round(h/(10+6*s)))):
        ht=max(1,round(rng.uniform(1,s*3+2)))
        wd=max(1,min(w,round(w*rng.uniform(.10,.74))))
        y=int(rng.integers(0,h))
        x=int(rng.integers(0,w-wd+1))
        rows=pix[y:y+ht]
        dx=max(1,round(rng.uniform(.6,3.7)*s))*rng.choice((-1,1))
        src=(np.arange(x,x+wd)-dx)%w
        block=rows[:,src].copy()
        channel=int(rng.integers(3))
        block[:,:,channel]=rows[:,(src-dx)%w,channel]
        if rng.random()<.33:
            block=((block.astype(np.uint16)//24)*24).astype(np.uint8)
        rows[:,x:x+wd]=block
    return _output(pix,image.size)


def _comic(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    smooth=im.filter(ImageFilter.MedianFilter(3)) if min(im.size)>=3 else im
    flat=ImageOps.posterize(smooth,3)
    rgb=np.asarray(flat,dtype=np.float32)
    tone=np.asarray(smooth.convert("L"),dtype=np.float32)/255
    size=max(4,s*1.65)
    w,h=im.size
    x=np.arange(w,dtype=np.float32)[None,:]
    dx=np.zeros_like(tone)
    dy=np.zeros_like(tone)
    dx[:,1:]=np.abs(np.diff(tone,axis=1))
    dy[1:,:]=np.abs(np.diff(tone,axis=0))
    outline=np.clip((dx+dy-.050)*8,0,1)
    base=rgb*.67+np.asarray(paper)*.33
    for top in range(0,h,96):
        y=np.arange(top,min(h,top+96),dtype=np.float32)[:,None]
        stop=top+len(y)
        u=((.87*x+.50*y)/size)%1-.5
        v=((-0.5*x+.87*y)/size)%1-.5
        dots=_mask(np.hypot(u,v)-(.40*(1-tone[top:stop])**.75),1/size)
        dot_ink=_mix(np.asarray(ink),np.asarray(accent),.36)
        base[top:stop]=_mix(_mix(base[top:stop],dot_ink,.86*dots),np.asarray(ink),outline[top:stop])
    return _output(base,image.size)


def _hive(image,paper,ink,accent,scale,seed):
    im,s=_work(image,scale)
    tone=np.asarray(im.convert("L"),dtype=np.float32)/255
    w,h=im.size
    step=max(5,s*2.3)
    x=(np.arange(w,dtype=np.float32)[None,:]+.5)/step
    out=np.empty((h,w,3),dtype=np.uint8)
    for top in range(0,h,96):
        y=(np.arange(top,min(h,top+96),dtype=np.float32)[:,None]+.5)/step
        best=np.full((len(y),w),np.inf,dtype=np.float32)
        for neighbor in (-1,0,1):
            j=np.floor(y/.866)+neighbor
            cx=np.rint(x-(j%2)*.5)+(j%2)*.5
            dx=np.abs(x-cx)
            dy=np.abs(y-j*.866)
            # True hex norm; staggered rows pack without gaps.
            best=np.minimum(best,np.maximum(dx, .50*dx+.866*dy))
        stop=top+len(y)
        t=tone[top:stop]
        radius=.05+.42*(1-t)**.68
        band=_mask(best-radius,1/step)
        small=_mask(best-radius*.54,1/step)
        rgb=_mix(_mix(np.asarray(paper),np.asarray(accent),band),np.asarray(ink),small*(1-t))
        out[top:stop]=np.clip(rgb,0,255).astype(np.uint8)
    return _output(out,image.size)


STYLES={
    "ascii-blur":("柔焦字符",_ascii_blur),"ascii-glow":("辉光字符",_ascii_glow),
    "ascii-tiles":("字符键帽",_ascii_tiles),"pixel-menagerie":("像素动物拼画",_menagerie),
    "palette-dither":("限色扩散抖色",_palette_dither),"block-fault":("色块故障",_fault),
    "comic-halftone":("漫画印刷网点",_comic),"hive-screen":("蜂巢网屏",_hive),
}
