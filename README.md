# Stylize Assets · 静态素材风格库

把一张照片、产品图或插画做成一组风格一致的静态素材。可以先挑效果，再叠加质感、设定配色，把结果保存为可复用的 JSON 配方。

**[浏览 195 种效果](https://bbds2802-maker.github.io/stylize-assets/)**　·　**[对比 12 组人像配方](https://bbds2802-maker.github.io/stylize-assets/portraits/)**　·　**[下载 Skill 安装包](https://bbds2802-maker.github.io/stylize-assets/stylize-assets.zip)**

![同一张人像在珠光、特征追踪、暖调颗粒、长虹玻璃、拖影、木刻、抖色和熔光下的效果](docs/comparison.jpg)

## 怎么挑风格

在线风格库使用专为公开演示生成的 AI 虚构人物样图，所有变体均由本项目的脚本渲染。按编号、中文名称或英文标识搜索，点开卡片就能对照原图并复制指令。人像配方页可以拖动分界线、下载原尺寸 PNG 和配方。用自己的素材出图时，脚本在本地运行，无需上传到预览网站。

| 想要的效果 | 组合顺序 | 配方 |
| --- | --- | --- |
| 浅色珠光主图、特写和配套背景 | 月光蓝调 → 珍珠母光泽 → 对比曲线 | [01 月光珠母](docs/portraits/recipes/01-pearl.json) |
| 带细线框的科技概念图 | 特征追踪 → 月光蓝调 | [02 冰蓝追踪](docs/portraits/recipes/02-tracking.json) |
| 抽象黑白预告海报 | 黑白电影 → 长虹玻璃 | [04 黑白长虹玻璃](docs/portraits/recipes/04-glass.json) |
| 三色颗粒印刷 | 限色扩散抖色 | [07 玫红抖色](docs/portraits/recipes/07-dither.json) |

人像配方的两位序号和风格库的三位效果编号是两套编号。追踪框和热感颜色仅作视觉装饰。

## 在 Codex 里使用

下载上方安装包，解压后把 `stylize-assets` 文件夹放进 `~/.codex/skills/`。确保 `SKILL.md` 直接位于该文件夹内，在新会话中附上图片试试下面的指令。

> 用 $stylize-assets 给这张照片试 007 长虹玻璃、010 木刻、100 珍珠母光泽和 118 限色扩散抖色，做一份可以对照原图的预览。
>
> 用 $stylize-assets 依次叠加 066、100 和 188，强度 56%，以眼睛和颧骨为特写中心，输出主图、特写、渐变底图和 JSON 配方。

## 直接运行

需要 Python 3.9 或更新版本、Pillow 和 NumPy。在仓库根目录或解压后的技能目录运行以下命令。将 `photo.png` 换成自己的图片路径，输出目录应为空或尚未创建。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B scripts/render.py --list
python -B scripts/render.py photo.png --gallery 007 010 100 118 --out output/compare
python -B scripts/render.py photo.png --style 066 --layers 100 188 --strength 0.56 --mode series --focus 0.58 0.39 --out output/pearl
python -B scripts/render.py next.png --recipe output/pearl/recipe.json --out output/next
```

打开 `output/compare/index.html` 查看离线对照。使用 `--gallery all` 可生成全部 195 种效果的样张。完整仓库还包含可直接传给 `--recipe` 的 [12 个示例](docs/portraits/recipes)。这些示例采用 1536 × 1024 画布，换图时可用 `--size 宽 高` 调整尺寸，用 `--focus X Y` 调整特写中心，两个坐标都在 0 到 1 之间。

更多选项、适用范围和灵感来源见 [SKILL.md](SKILL.md)。在线预览由 GitHub Pages 发布，站点文件在 [docs](docs)。
