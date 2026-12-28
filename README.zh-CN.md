<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a> | <a href="README.ja.md">日本語</a> | <b>简体中文</b>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg" />
    <img src="./assets/logo.svg" alt="Rust Motion" width="560" />
  </picture>
</p>

<p align="center">
  <b>用代码编写视频,无需浏览器即可渲染。<br />
  一个用 Rust 编写、结果确定的视频与图形引擎,为人和编程智能体而设计。</b>
</p>

<p align="center">
  <a href="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml"><img src="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="#许可证"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-4ec9b0?style=flat-square" alt="License" /></a>
  <a href="docs/specifications/stability.md"><img src="https://img.shields.io/badge/API-SemVer%202.x-22c55e?style=flat-square" alt="SemVer 2.x" /></a>
</p>

<p align="center">
  <img src="./assets/showcase.gif" alt="Rust Motion 演示:徽标和标题以弹簧动画出现,代码卡片绘制 spring(frame, fps) 曲线,方块跟随该值移动,下方时间轴播放头同步前进" width="720" />
  <br />
  <sub>单个 Rhai 脚本 <a href="./examples/showcase.rhai"><code>examples/showcase.rhai</code></a>,1080p60 ·
  <a href="./assets/showcase.mp4">MP4</a> · <a href="./scripts/make-showcase.sh">生成方式</a></sub>
</p>

<p align="center">
  <a href="#安装">安装</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#面向智能体">智能体</a> ·
  <a href="#gpu-渲染">GPU</a> ·
  <a href="#3d-预览">3D (预览)</a> ·
  <a href="#状态">状态</a> ·
  <a href="#文档">文档</a>
</p>

---

## 这是什么

Rust Motion 把"帧号的函数"变成视频。每一帧都是带类型的场景图,以原生方式光栅化,再由内置编码器编码:不需要 Chromium、Node.js,也不需要任何外部媒体程序。

- **结果确定。** CPU 光栅化器是参考实现。无论按顺序、倒序还是随机顺序渲染,相同的帧索引都得到相同的像素。
- **运行轻快。** 一个原生进程并行光栅化各帧,另有可选的 [GPU 后端](#gpu-渲染)和硬件编码器。
- **一个引擎,多种前端。** Rhai 脚本、Rust、Python、WebAssembly 和 JSON 项目都生成同一种场景图。
- **对智能体友好。** 机器可读的输出、稳定的退出码、通过 MCP 实时编辑,以及教编程智能体使用本工具的技能。
- **功能齐备。** 弹簧与缓动、转场、形状与 SVG 路径、文本排版、字幕、音频混合、图表、噪声与色彩工具。

---

## 安装

> **最新发布版本是 1.3.0,本页描述的是将作为 2.0.0 发布的 `main`。** 要使用下面的全部功能,请从源码构建:`cargo install --locked --git https://github.com/rust-motion/rust-motion rust-motion-cli`

```bash
# 预编译二进制 (安装到 ~/.local/bin;可用 RUST_MOTION_INSTALL_DIR 修改)
curl -fsSL https://raw.githubusercontent.com/rust-motion/rust-motion/main/scripts/install.sh | bash

# crates.io
cargo install --locked rust-motion-cli

# Homebrew (macOS、Linux x86-64)
brew install rust-motion/tap/rust-motion

# Python 3.10-3.13
pip install rust-motion
```

运行 `rust-motion doctor` 可检查包括 GPU 在内的运行环境。作为 Rust 库使用时,依赖所需的工作区 crate 即可,例如 `rust-motion-composition` 和 `rust-motion-rasterizer`。

---

## 快速开始

渲染内置注册表中的合成,不需要其他文件:

```bash
rust-motion render --composition HelloWorld --output video.mp4
rust-motion list-compositions
```

或者下载 Rhai 示例及其 JSON props 并渲染:

```bash
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello.rhai
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello-props.json
rust-motion render \
  --script hello.rhai \
  --props hello-props.json \
  --output hello.mp4 \
  --width 1280 --height 720 --fps 30 --duration 90
```

完整步骤见 [Quickstart](docs/user-guide/quickstart.md) 和 [Hello World 教程](docs/user-guide/hello-world.md),全部参数见 [CLI 参考](docs/user-guide/cli.md)。

---

## 编写视频

脚本是一个接收帧并返回场景的函数。下面是 `examples/hello.rhai`:

```rhai
fn render(ctx, props) {
    let output = scene();
    let width = ctx.width.to_float();
    let height = ctx.height.to_float();

    output.rect(0.0, 0.0, width, height, props.background);

    let content = scene();
    let x = interpolate(
        ctx.frame.to_float(),
        0.0,
        (ctx.duration - 1).to_float(),
        -120.0,
        width * 0.12
    );
    content.circle(width * 0.5, height * 0.5, 96.0, props.accent);
    content.text_bold(x, height * 0.48, props.title, 56.0, "#ffffff");
    content.text(x, height * 0.58, props.subtitle, 24.0, "#9ee7ff");

    output.group(content, 0.0, 0.0, 1.0, ctx.progress * 4.0, 1.0);
    output
}
```

| 前端 | 适用场景 | 指南 |
|---|---|---|
| Rhai | 无需编译、运行在沙箱中的模板 | [脚本参考](docs/user-guide/rhai.md) |
| Rust | 类型安全的合成、时序编排、Flexbox 与 Grid 布局 | [Hello World](docs/user-guide/hello-world.md) |
| Python | 在 Python 程序和笔记本中渲染 | [Python 指南](docs/user-guide/python.md) |
| JSON 项目 | 可由工具编辑的轨道与片段时间轴 | [项目格式](docs/specifications/project-format.md) |
| WebAssembly | 浏览器内的播放器和拖动预览 | [`rust-motion-wasm`](crates/wasm/README.md) |

```python
import rust_motion

rust_motion.render_script("hello.rhai", "output.mp4",
                          props={"title": "Hello", "subtitle": "From Python",
                                 "background": "#0f172a", "accent": "#6c63ff55"},
                          width=1920, height=1080, fps=30.0, duration=90)
```

输出支持带 AAC 音频的 H.264 MP4、动画 GIF、无损 RMLC,以及 PNG、JPEG、WebP 静帧;输入支持 H.264 和 HEVC 的 MP4 文件。确切限制见[编解码器与容器支持](docs/user-guide/media-support.md)。

---

## 面向智能体

```bash
rust-motion skill install                 # (预览) 教编程智能体掌握工作流程
rust-motion validate --script video.rhai  # 在渲染前发现错误
rust-motion --json doctor                 # 输出机器可读结果
```

- **通过 MCP 实时编辑 (预览)。** `rust-motion mcp --project video.rust_motion.json` 让智能体编辑项目,你在浏览器中观看,也可以同时自己编辑。在 Claude Code 中:`claude mcp add rust-motion -- rust-motion mcp --project /absolute/path/video.rust_motion.json --open`。参见 [MCP 指南](docs/user-guide/cli.md#313-mcp)。
- **Studio (预览)。** `rust-motion studio --project video.rust_motion.json` 在没有智能体时通过 HTTP 和 WebSocket 提供同一个编辑器。
- **行为可预期。** [稳定的退出码](docs/user-guide/cli.md#1-exit-code-contract)、带警告信息的 JSON 结果,以及限制脚本可读文件的沙箱 (`--sandbox-root`)。

---

## GPU 渲染

`wgpu` 后端**已可用于生产环境**。它运行在 Metal、Vulkan 和 Direct3D 12 上,默认编译进 CLI,并受 2.x 稳定性策略保障。

```bash
rust-motion render --composition HelloWorld --backend gpu -o video.mp4   # 或 auto
```

| `--backend` | 行为 |
|---|---|
| `native` (默认) | CPU 参考渲染器 |
| `auto` | 硬件适配器可用时使用 GPU,否则使用 CPU,并说明原因 |
| `gpu` | 使用 GPU;没有适配器时直接失败,不会悄悄换用其他渲染器 |

使用前需要了解:

- GPU 输出在 [conformance 容差](docs/architecture/backends.md)内与 CPU 参考一致,但并非逐字节相同。
- GPU 路径未实现的内容由 CPU 绘制并计入结果;使用 `--strict-gpu` 时视为错误。
- 已在 Apple Silicon 和 NVIDIA 硬件上验证。AMD 和 Intel GPU 尚未验证。
- GPU 并非总是更快。在 Apple M4 Pro 上对 1080p 到 8K 的测量中,矢量、特效、噪声和 3D 场景的每秒帧数是 CPU 的 1.2 到 4.3 倍,而只有文本或只有图像的场景是 CPU 更快(仅测渲染,不含编码:[测量结果](docs/performance/benchmarks.md#hardware-measurement-apple-m4-pro-2026-12-28))。

`shader()` 节点运行你编写的 WGSL,这只有 GPU 能做到:

<p align="center">
  <img src="./assets/luna-moth-collage.jpg" alt="翅膀带眼状斑纹的月神蛾停在石拱门上方,位于扇形天空与花丛之间的拼贴画" width="360" />
  <br />
  <sub><a href="examples/luna-moth-collage.rhai"><code>examples/luna-moth-collage.rhai</code></a>:一个带 WGSL 着色器的脚本,不使用图片文件</sub>
</p>

---

## 3D (预览)

3D 目前是**预览**功能:已包含在 CLI 中并有文档,但命令、文档格式和 API 可能在任何次要版本中变化。

| ![成排的光亮充气爱心](assets/3d-art/hearts.jpg) | ![卷纸形成的螺旋与缎带](assets/3d-art/quill.jpg) | ![顶着樱桃的彩虹色果冻圆顶](assets/3d-art/jelly.jpg) |
|---|---|---|
| ![漂浮的透明玻璃造型](assets/3d-art/glass.jpg) | ![一簇光亮的玩具花朵与积木](assets/3d-art/flower-cluster.jpg) | ![拿着棒棒糖的小玩具生物](assets/3d-art/toy-creature.jpg) |

这些画面中的一切都由代码生成:没有使用模型、纹理、图片或字体文件。

场景文档描述画面里有什么、各部分之间是什么关系(“杯子放在桌子上”);位置和相机由引擎计算。文档的 `version` 决定使用哪个渲染器:

| | Version 1:场景文档 | Version 2:路径追踪文档 |
|---|---|---|
| 渲染器 | 快速的 CPU 光栅化器 | CPU 路径追踪器(参考实现)、GPU 与 MetalRT 后端 |
| 输出 | PNG | PNG、帧序列、MP4 |
| 实时预览 | `rust-motion studio --project scene.json` | |
| 指南 | [场景文档](docs/user-guide/scene3d-documents.md) | [路径追踪渲染](docs/user-guide/scene3d-render.md) |

```bash
# 在本仓库的检出目录中
rust-motion scene3d render examples/scene3d/cup-table-lamp.json -o cup.png
rust-motion scene3d render examples/3d/hearts.json --tier preview -o hearts.png
rust-motion scene3d render --preset jelly --tier final -o jelly.png
rust-motion scene3d inspect examples/3d/hearts.json   # 以数值给出曝光、构图和对焦
```

在合成中,`Scene3D` 视口可在 2D 画面内绘制 3D 几何体(基本图元、挤出的 SVG 路径,以及包括从 glTF 解码得到的网格)。它属于稳定的场景类型,CPU 和 GPU 后端都能绘制:参见 [3D 场景渲染](docs/user-guide/scene3d-rendering.md)。

---

## 状态

Rust Motion 遵循 [SemVer 2.x](docs/specifications/stability.md)。

| 级别 | 涵盖内容 |
|---|---|
| **生产(稳定)** | `Scene` 类型、`SceneEmitter` 与时间容器、项目格式、渲染器 API、`render`、`render-project`、`validate`、`validate-project`、`inspect`、`doctor`、`probe`、`serve`、`list-compositions` 命令、CPU 渲染器、`wgpu` GPU 后端、Python 绑定 |
| **预览** | 3D:`rust-motion scene3d`、两种场景文档格式、路径追踪器;使用 `rust-motion studio` 和 `rust-motion mcp` 的实时编辑;`rust-motion font` 和 `rust-motion skill` |
| **实验性** | 浏览器 worker 后端、Remotion 桥接与 `migrate`、`webcodecs-drift`、原生 `metal` 后端、VEX 矢量 IR、`rust-motion-mcp` 服务器的编辑工具 |

---

## 工作原理

```text
 Rust · Rhai · Python · WebAssembly · JSON project
                       │  evaluate frame N
                       ▼
          Deterministic scene graph (Scene IR)
              ┌────────┴────────┐
              ▼                 ▼
      CPU rasterizer       GPU rasterizer
      tiny-skia + Rayon    wgpu
      (reference)          (production)
              └────────┬────────┘
                       ▼  ordered frames
   Built-in H.264 + MP4 · GIF · RMLC · PNG / JPEG / WebP
```

### Rust Motion 与 Remotion

Rust Motion 不是 Remotion 的即插即用替代品。两者做出了不同的取舍:

| | Remotion | Rust Motion |
|---|---|---|
| 渲染 | 无头 Chromium 捕获 React DOM | 场景图以原生方式光栅化 |
| 能绘制的内容 | 浏览器能绘制的一切 | 场景图支持的内容 |
| 编写方式 | TSX | Rhai、Rust、Python、WebAssembly、JSON |
| 运行时 | Node.js 与 Chromium | 单个原生二进制 |
| 生态 | 庞大 | 年轻且较小 |

如果需要任意网页内容或 React 生态,请选择 Remotion。现有 Remotion 项目可以通过可选的[兼容桥](docs/user-guide/remotion-compat.md)运行(`rust-motion remotion render src/index.ts --composition HelloWorld`),它使用官方 Remotion 渲染器,需要 Node.js 和 Chromium,并受 Remotion 许可证约束。

---

## 工作区

| 包 | 用途 |
|---|---|
| [`rust-motion-cli`](crates/cli) | `rust-motion` 二进制与 Rhai 运行时 |
| [`rust-motion-composition`](crates/composition) | `SceneEmitter`、时序编排、时间事件、布局 |
| [`rust-motion-rasterizer`](crates/rasterizer) | Scene IR、CPU 与 GPU 光栅化器、滤镜、文本 |
| [`rust-motion-raytrace`](crates/raytrace) | 路径追踪器与 version 2 3D 文档(预览) |
| [`rust-motion-renderer`](crates/renderer) | 帧流水线与编码 |
| [`rust-motion-animation`](crates/animation) | 插值、弹簧、缓动、颜色过渡 |
| [`rust-motion-typeface`](crates/typeface) | 不依赖字体文件、由代码绘制的字体 |
| [`rust-motion-python`](crates/python) / [`wasm`](crates/wasm) | Python 与 WebAssembly 前端 |

[其他 crate](crates) 负责编解码器、媒体、字幕、图表、形状和色彩科学。每个 crate 都有微基准测试;性能结论须遵守[这些规则](docs/performance/benchmarks.md)。

## 开发

```bash
cargo xtask ci   # 按 CI 的方式运行格式化、lint、测试、依赖检查和基准冒烟测试
```

参见 [CONTRIBUTING.md](CONTRIBUTING.md) 和 [AGENTS.md](AGENTS.md)。

## 文档

- [文档索引](docs/README.md)
- [CLI 与智能体参考](docs/user-guide/cli.md)、[AI-first 渲染](docs/specifications/ai-first-rendering.md)
- [后端](docs/architecture/backends.md)、[混合渲染](docs/architecture/hybrid-rendering.md)、[安全](docs/architecture/security.md)
- [API 稳定性](docs/specifications/stability.md)、[从 Remotion 迁移](docs/user-guide/migration-1.0.md)、[兼容性矩阵](docs/specifications/compatibility-matrix.md)
- [更新日志](CHANGELOG.md)

## 许可证

可任选以下之一:

- Apache License, Version 2.0 ([LICENSE](LICENSE) 或 http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) 或 http://opensource.org/licenses/MIT)
