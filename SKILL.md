---
name: stylize-assets
description: 把已有照片、产品图、插画或 Logo 做成风格化静态 PNG、成套主图与特写、图案和配色背景。按编号或效果名调用，可叠加并复用配方。适合浏览 FluxPic、Ditther 或 Tooooools 风格，比较同图多种处理方向，或生成可搜索的本地样张库。
---

# 静态素材风格化

先查看指定的图片，判断主体、构图、品牌色、透明区域和交付尺寸。使用用户提供或指明的素材。未指定素材且上下文有多张候选时，请用户指定。所有脚本都在本地运行，输出到新目录。

## 选择效果

- 给出编号、中文名或英文名时先按原意选择。用 `python -B scripts/render.py --list` 查编号、分组、中文名和英文标识。编号固定，例如 007 是长虹玻璃，021 是工程蓝图，100 是珍珠母光泽。可用同一编号处理新素材。
- 要挑风格时执行 `--gallery`。按用户请求选择站点、分组或一组效果；未指定数量且要看全套时使用 `--gallery all`。交付目录中的 `index.html`，支持离线搜索、与原图对照、复制带色值的指令。预览采用缩略图，网点、颗粒和字符应同时看成品原尺寸。
- 要制作一张图时执行 `--mode single`。要一套图时执行 `--mode series`，得到完整主图、1.8 倍特写和配套渐变。用 `--focus X Y` 指定特写中心，取值为从左、从上算起的相对位置 0 至 1。主图等比放入画布。特写默认沿用同款效果，旧版印刷配方延续原先的半调或双色特写。
- 单独制作底图或平铺纹样使用 `--mode single`。生成背景会取原图的颜色，部分效果还取明暗分布。图形的形状由算法生成。纹样 `pattern` 直接使用原图轮廓，适合透明 Logo，输入普通照片时生成带边框的图块。需要平铺时检查 2×2 的拼合。
- 用户要求成批统一风格，先渲染第一张并检查，再用它的 `recipe.json` 逐张出图。保留单独的输出目录。图与图之间可按主体位置调整焦点，品牌色用明确色值。未给颜色时，程序从首图可见像素取色。摄影、几何等效果仍会保留原图色彩。

## 脚本入口

以技能目录为基准解析脚本路径，输入和输出用绝对路径。使用有 Pillow 和 NumPy 的 Python 3.9+ 环境。Codex 桌面可检查 `~/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3`。需要配置时，可在独立虚拟环境执行 `python -m pip install "Pillow>=9.1" "numpy>=1.20"`。

```sh
python -B scripts/render.py --list
python -B scripts/render.py /path/photo.png --gallery fluxpic --out /path/looks
python -B scripts/render.py /path/photo.png --gallery 021 045 052 098 100 --out /path/compare
python -B scripts/render.py /path/photo.png --style 100 --mode single --out /path/pearl
python -B scripts/render.py /path/photo.png --mode series --style reeded-glass --layers film vignette --strength 0.75 --focus 0.62 0.35 --size 1200 1500 --out /path/set-01
python -B scripts/render.py /path/next.png --recipe /path/set-01/recipe.json --focus 0.4 0.6 --out /path/set-02
python -B scripts/render.py /path/logo.png --mode single --style pattern --size 800 800 --paper '#FCF1E6' --ink '#1C2340' --accent '#D15274' --out /path/tile
```

## 参数与成品

- 站点选集接受 `fluxpic`、`ditther`、`tooooools`。也可用 `--gallery 光效 材质` 组合中文分组。单次图库展示独立效果，带叠加或混合强度的配方直接渲染为 PNG。
- `--layers` 的效果按书写顺序叠加。空的 `--layers` 清空旧配方的叠加。主体效果建议 1 种，辅以 1 至 2 层质感。`--strength 0..1` 将最终效果与原图混合，1 为完整效果。独立背景只作首层，使用全强度。无缝纹样单独导出，后续加效果可能改变拼接边缘。
- `--scale 1..64` 影响网点、笔触、棱镜宽度等纹理尺度。部分效果采用固定调色。`--seed` 控制随机细节。输入接受 Pillow 支持的单帧位图。默认保留比例，最长边不超过 1800 像素，纹样默认 1024 方形。显式尺寸单边上限 4096 像素。部分复杂效果会以较低内部分辨率运算，再按目标尺寸导出。
- `--transparent` 让主图和特写保留透明区域。变形与故障组的几何采样会同步移动透明轮廓，其他大部分效果保留输入遮罩；生成背景和纹样使用不透明底。涉及真实产品外观或文字时检查形变与可读性。
- 查看实际 PNG 后交付图片和配方。可复用旧版配方，色值、尺寸、效果顺序、强度和随机种子在新配方内保存。

样式方向参考 [FluxPic](https://shaders.fluxpic.com/dithering)、[Paper Shaders](https://shaders.paper.design/)、[Ditther](https://app.ditther.com/)、[Tooooools](https://www.tooooools.app/)、[Patterninja](https://patterninja.com/) 和 [FOFR 的海报实验](https://fofr.ai/posters-and-album-art-in-python)。本地版本采用独立算法，动态外观以静帧呈现。站点分类用于查找相近效果。
