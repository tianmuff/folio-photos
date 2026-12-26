# 浮光 FOLIO · 我们之间（情侣纪念版）

一本零依赖、可直接打开的编辑风情侣纪念相册。十五帧关于「我们」的原创画面、三段心动时光（初见 / 同行 / 日常），也支持把你们的合照放进相册。

> 本分支 `couple` 是基于 `main`（《山海之间》通用旅行版）的主题微调版：保留原有设计语言、配色与交互，仅改写品牌文案、三段章节与 15 帧影像的手记。

## 快速开始

无需安装任何依赖，任选一种方式打开：

```powershell
# 方式一：Python 静态服务器（推荐，体验最完整）
python -m http.server 8080
# 然后访问 http://localhost:8080/

# 方式二：直接双击 index.html
# 也可以直接以 file:// 方式运行
```

## 功能亮点

- **杂志级封面**：超大衬线/意式斜体标题、错位拍立得拼贴、旋转印章、悬停视差与入场编排
- **影集画廊**：Masonry 瀑布流 / 胶片墙双视图、分类筛选（初见 / 同行 / 日常 / 我们的胶卷）、只看心动
- **全屏放映厅**：← → 切换、触屏滑动、点击 1.85× 放大并可拖拽平移、信息抽屉（地点 / 时间 / 拍摄参数 / 画面手记）、原图下载
- **沉浸自动放映**：Ken Burns 微动效、分段进度条、暂停 / 继续、空闲自动隐藏界面，支持从任意章节直接开始放映
- **放入你们的照片**：拖拽或选择图片 → 缩略图预览 → 前端压缩（最长边 1800px）→ IndexedDB 本地持久化，刷新后依然存在，可随时移出
- **氛围细节**：自定义跟随光标、Web Audio 合成的潮汐环境声、胶片颗粒叠层、滚动进度条与视差、完整响应式与 `prefers-reduced-motion` 适配
- **键盘快捷键**（放映厅内）：`←` `→` 切换 · `空格` 自动放映 · `F` 收藏 · `I` 信息 · `Esc` 关闭

## 目录结构

```
index.html            页面结构与文案骨架
css/style.css         设计系统、布局、动效与响应式样式
js/data.js            15 帧影像与 3 段章节的数据（标题、地点、手记、参数）
js/app.js             画廊布局、Lightbox、自动放映、上传与本地存储等交互逻辑
assets/images/        15 张原创影像（WebP，共约 1.9 MB）
tools/                影像创作脚本（NumPy + Pillow 程序化绘制）
  ├─ artlib.py        绘画引擎：噪声、大气透视、倒影、极光、胶片调色
  └─ generate_art.py  15 个场景的绘制代码
```

## 替换成你自己的照片

1. 页面底部「把「我们」，放进相册」区域可直接拖拽/选择照片（只保存在当前浏览器，不上传服务器）；
2. 若想替换默认预置影像：将新图片放入 `assets/images/`，并在 `js/data.js` 中修改对应的 `src`、`title`、`en`、`chapter`、`location`、`date`、`ratio` 等字段即可。

## 重新生成或调整原创影像

影像全部由 `tools/generate_art.py` 本地绘制，无需联网或外部图库：

```powershell
pip install numpy pillow
python tools/generate_art.py                  # 重绘全部 15 张
python tools/generate_art.py hero-main glow-1 # 只重绘指定场景
```

可绘制场景名：`hero-main` `hero-wide` `coast-1`…`coast-4` `wild-1`…`wild-4` `glow-1`…`glow-4` `still-life`。
