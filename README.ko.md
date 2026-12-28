<p align="center">
  <a href="README.md">English</a> | <b>한국어</b> | <a href="README.ja.md">日本語</a> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg" />
    <img src="./assets/logo.svg" alt="Rust Motion" width="560" />
  </picture>
</p>

<p align="center">
  <b>영상을 코드로 작성하고 브라우저 없이 렌더링합니다.<br />
  사람과 코딩 에이전트를 위해 만든, Rust 기반의 결정적 영상·그래픽 엔진입니다.</b>
</p>

<p align="center">
  <a href="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml"><img src="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="#라이선스"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-4ec9b0?style=flat-square" alt="License" /></a>
  <a href="docs/specifications/stability.md"><img src="https://img.shields.io/badge/API-SemVer%202.x-22c55e?style=flat-square" alt="SemVer 2.x" /></a>
</p>

<p align="center">
  <img src="./assets/showcase.gif" alt="Rust Motion 쇼케이스: 로고와 제목이 스프링 효과로 등장하고, 코드 카드가 spring(frame, fps)을 그래프로 그리는 동안 사각형이 그 값을 따라가며, 아래에서는 타임라인 재생 헤드가 움직입니다" width="720" />
  <br />
  <sub>Rhai 스크립트 하나, <a href="./examples/showcase.rhai"><code>examples/showcase.rhai</code></a>, 1080p60 ·
  <a href="./assets/showcase.mp4">MP4</a> · <a href="./scripts/make-showcase.sh">생성 방법</a></sub>
</p>

<p align="center">
  <a href="#설치">설치</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#에이전트를-위한-기능">에이전트</a> ·
  <a href="#gpu-렌더링">GPU</a> ·
  <a href="#3d-프리뷰">3D (프리뷰)</a> ·
  <a href="#상태">상태</a> ·
  <a href="#문서">문서</a>
</p>

---

## 무엇인가

Rust Motion은 프레임 번호의 함수를 영상으로 바꿉니다. 각 프레임은 타입이 있는 씬 그래프이며, 네이티브로 래스터화한 뒤 내장 인코더로 인코딩합니다. Chromium, Node.js, 외부 미디어 프로그램이 필요 없습니다.

- **결정적입니다.** CPU 래스터라이저가 기준입니다. 프레임을 순서대로, 역순으로, 임의 순서로 렌더링해도 같은 프레임 인덱스는 같은 픽셀을 만듭니다.
- **가볍게 실행됩니다.** 네이티브 프로세스 하나에서 프레임을 병렬로 래스터화하며, 선택적으로 [GPU 백엔드](#gpu-렌더링)와 하드웨어 인코더를 씁니다.
- **엔진 하나, 여러 프런트엔드.** Rhai 스크립트, Rust, Python, WebAssembly, JSON 프로젝트가 모두 같은 씬 그래프를 만듭니다.
- **에이전트 친화적입니다.** 기계가 읽는 출력, 안정적인 종료 코드, MCP를 통한 실시간 편집, 코딩 에이전트에게 사용법을 가르치는 스킬을 제공합니다.
- **기능이 갖춰져 있습니다.** 스프링과 이징, 전환 효과, 도형과 SVG 경로, 텍스트 레이아웃, 자막, 오디오 믹싱, 차트, 노이즈, 색상 도구.

---

## 설치

> **최신 릴리스는 1.3.0이고, 이 문서는 2.0.0으로 릴리스될 `main`을 설명합니다.** 아래 내용을 모두 쓰려면 소스에서 빌드하세요: `cargo install --locked --git https://github.com/rust-motion/rust-motion rust-motion-cli`

```bash
# 사전 빌드 바이너리 (~/.local/bin에 설치. RUST_MOTION_INSTALL_DIR로 변경)
curl -fsSL https://raw.githubusercontent.com/rust-motion/rust-motion/main/scripts/install.sh | bash

# crates.io
cargo install --locked rust-motion-cli

# Homebrew (macOS, Linux x86-64)
brew install rust-motion/tap/rust-motion

# Python 3.10-3.13
pip install rust-motion
```

`rust-motion doctor`로 GPU를 포함한 실행 환경을 확인할 수 있습니다. Rust 라이브러리로 쓸 때는 필요한 워크스페이스 crate(예: `rust-motion-composition`, `rust-motion-rasterizer`)에 의존하면 됩니다.

---

## 빠른 시작

내장 레지스트리의 컴포지션을 렌더링합니다. 다른 파일이 필요 없습니다.

```bash
rust-motion render --composition HelloWorld --output video.mp4
rust-motion list-compositions
```

또는 Rhai 예제와 JSON props를 내려받아 렌더링합니다.

```bash
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello.rhai
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello-props.json
rust-motion render \
  --script hello.rhai \
  --props hello-props.json \
  --output hello.mp4 \
  --width 1280 --height 720 --fps 30 --duration 90
```

자세한 안내는 [Quickstart](docs/user-guide/quickstart.md)와 [Hello World 튜토리얼](docs/user-guide/hello-world.md), 모든 옵션은 [CLI 레퍼런스](docs/user-guide/cli.md)를 보세요.

---

## 영상 작성하기

스크립트는 프레임을 받아 씬을 돌려주는 함수입니다. 다음은 `examples/hello.rhai`입니다.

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

| 프런트엔드 | 용도 | 안내서 |
|---|---|---|
| Rhai | 컴파일 없이 쓰는 샌드박스 템플릿 | [스크립트 레퍼런스](docs/user-guide/rhai.md) |
| Rust | 타입이 안전한 컴포지션, 시퀀싱, Flexbox·Grid 레이아웃 | [Hello World](docs/user-guide/hello-world.md) |
| Python | Python 프로그램과 노트북에서 렌더링 | [Python 안내서](docs/user-guide/python.md) |
| JSON 프로젝트 | 도구가 편집할 수 있는 트랙·클립 타임라인 | [프로젝트 형식](docs/specifications/project-format.md) |
| WebAssembly | 브라우저 안의 플레이어와 스크러버 | [`rust-motion-wasm`](crates/wasm/README.md) |

```python
import rust_motion

rust_motion.render_script("hello.rhai", "output.mp4",
                          props={"title": "Hello", "subtitle": "From Python",
                                 "background": "#0f172a", "accent": "#6c63ff55"},
                          width=1920, height=1080, fps=30.0, duration=90)
```

출력은 H.264 MP4(AAC 오디오), 애니메이션 GIF, 무손실 RMLC, PNG·JPEG·WebP 스틸이며, H.264와 HEVC MP4 파일을 입력으로 쓸 수 있습니다. 정확한 한계는 [코덱·컨테이너 지원](docs/user-guide/media-support.md)을 보세요.

---

## 에이전트를 위한 기능

```bash
rust-motion skill install                 # (프리뷰) 코딩 에이전트에게 작업 흐름을 가르칩니다
rust-motion validate --script video.rhai  # 렌더링 전에 오류를 찾습니다
rust-motion --json doctor                 # 기계가 읽는 출력
```

- **MCP 실시간 편집(프리뷰).** `rust-motion mcp --project video.rust_motion.json`을 쓰면 에이전트가 프로젝트를 편집하는 모습을 브라우저에서 지켜보면서, 동시에 직접 편집할 수도 있습니다. Claude Code에서는 `claude mcp add rust-motion -- rust-motion mcp --project /absolute/path/video.rust_motion.json --open`. [MCP 안내](docs/user-guide/cli.md#313-mcp)를 보세요.
- **스튜디오(프리뷰).** `rust-motion studio --project video.rust_motion.json`은 에이전트 없이 같은 편집기를 HTTP와 WebSocket으로 제공합니다.
- **예측 가능합니다.** [안정적인 종료 코드](docs/user-guide/cli.md#1-exit-code-contract), 경고를 담은 JSON 결과, 스크립트가 읽을 수 있는 파일을 제한하는 샌드박스(`--sandbox-root`).

---

## GPU 렌더링

`wgpu` 백엔드는 **프로덕션 수준**입니다. Metal, Vulkan, Direct3D 12에서 동작하고, CLI에 기본으로 포함되며, 2.x 안정성 정책의 보장을 받습니다.

```bash
rust-motion render --composition HelloWorld --backend gpu -o video.mp4   # 또는 auto
```

| `--backend` | 동작 |
|---|---|
| `native` (기본값) | CPU 기준 렌더러 |
| `auto` | 하드웨어 어댑터가 동작하면 GPU, 아니면 CPU를 쓰고 이유를 알려 줍니다 |
| `gpu` | GPU를 씁니다. 어댑터가 없으면 다른 렌더러로 조용히 넘어가지 않고 실패합니다 |

사용하기 전에 알아 둘 점:

- GPU 출력은 [conformance 허용 오차](docs/architecture/backends.md) 안에서 CPU 기준과 일치하며, 바이트 단위로 같지는 않습니다.
- GPU 경로가 구현하지 않은 내용은 CPU로 그리고 결과에 그 수를 기록합니다. `--strict-gpu`를 주면 오류가 됩니다.
- Apple Silicon과 NVIDIA 하드웨어에서 검증했습니다. AMD와 Intel GPU는 검증하지 않았습니다.
- GPU가 항상 더 빠른 것은 아닙니다. Apple M4 Pro에서 1080p~8K를 측정했을 때 벡터·효과·노이즈·3D 장면은 CPU보다 초당 1.2~4.3배 많은 프레임을 렌더링했고, 텍스트만 있거나 이미지만 있는 장면은 CPU가 더 빨랐습니다(인코딩을 뺀 렌더링만 측정: [측정 결과](docs/performance/benchmarks.md#hardware-measurement-apple-m4-pro-2026-12-28)).

`shader()` 노드는 작성한 WGSL을 실행하며, 이는 GPU에서만 가능합니다.

<p align="center">
  <img src="./assets/luna-moth-collage.jpg" alt="눈 무늬 날개를 가진 루나 나방이 돌 아치 위에 있고, 물결 모양 하늘과 꽃밭 사이에 놓인 콜라주" width="360" />
  <br />
  <sub><a href="examples/luna-moth-collage.rhai"><code>examples/luna-moth-collage.rhai</code></a>: WGSL 셰이더를 담은 스크립트 하나, 이미지 파일 없음</sub>
</p>

---

## 3D (프리뷰)

3D는 **프리뷰**입니다. CLI에 포함되어 있고 문서도 있지만, 명령·문서 형식·API는 어느 마이너 릴리스에서든 바뀔 수 있습니다.

| ![광택 있는 부푼 하트가 줄지어 있는 모습](assets/3d-art/hearts.jpg) | ![말린 종이의 코일과 리본](assets/3d-art/quill.jpg) | ![체리를 올린 무지갯빛 젤리 돔](assets/3d-art/jelly.jpg) |
|---|---|---|
| ![떠 있는 투명한 유리 도형](assets/3d-art/glass.jpg) | ![광택 있는 장난감 꽃과 블록 무리](assets/3d-art/flower-cluster.jpg) | ![막대사탕을 든 작은 장난감 생물](assets/3d-art/toy-creature.jpg) |

이 그림의 모든 것은 코드에서 생성했습니다. 모델, 텍스처, 이미지, 글꼴 파일을 쓰지 않습니다.

장면 문서는 그림에 무엇이 있고 각 부분이 어떤 관계인지("컵이 탁자 위에 놓여 있다") 적습니다. 위치와 카메라는 엔진이 계산합니다. 문서의 `version`이 렌더러를 고릅니다.

| | Version 1: 장면 문서 | Version 2: 패스 트레이싱 문서 |
|---|---|---|
| 렌더러 | 빠른 CPU 래스터라이저 | CPU 패스 트레이서(기준), GPU와 MetalRT 백엔드 |
| 출력 | PNG | PNG, 프레임 시퀀스, MP4 |
| 실시간 미리보기 | `rust-motion studio --project scene.json` | |
| 안내서 | [장면 문서](docs/user-guide/scene3d-documents.md) | [패스 트레이싱 렌더링](docs/user-guide/scene3d-render.md) |

```bash
# 이 저장소를 체크아웃한 곳에서
rust-motion scene3d render examples/scene3d/cup-table-lamp.json -o cup.png
rust-motion scene3d render examples/3d/hearts.json --tier preview -o hearts.png
rust-motion scene3d render --preset jelly --tier final -o jelly.png
rust-motion scene3d inspect examples/3d/hearts.json   # 노출, 구도, 초점을 수치로
```

컴포지션 안에서는 `Scene3D` 뷰포트가 3D 지오메트리(기본 도형, 돌출한 SVG 경로, glTF에서 디코드한 것을 포함한 메시)를 2D 프레임 안에 그립니다. 안정(stable) 씬 타입의 일부이며 CPU와 GPU 백엔드가 모두 그립니다. [3D 씬 렌더링](docs/user-guide/scene3d-rendering.md)을 보세요.

---

## 상태

Rust Motion은 [SemVer 2.x](docs/specifications/stability.md)를 따릅니다.

| 단계 | 대상 |
|---|---|
| **프로덕션** | `Scene` 타입, `SceneEmitter`와 시간 컨테이너, 프로젝트 형식, 렌더러 API, `render`·`render-project`·`validate`·`validate-project`·`inspect`·`doctor`·`probe`·`serve`·`list-compositions` 명령, CPU 렌더러, `wgpu` GPU 백엔드, Python 바인딩 |
| **프리뷰** | 3D: `rust-motion scene3d`, 두 장면 문서 형식, 패스 트레이서. `rust-motion studio`와 `rust-motion mcp`를 이용한 실시간 편집, `rust-motion font`와 `rust-motion skill` |
| **실험적** | 브라우저 워커 백엔드, Remotion 브리지와 `migrate`, `webcodecs-drift`, 네이티브 `metal` 백엔드, VEX 벡터 IR, `rust-motion-mcp` 서버의 편집 도구 |

---

## 동작 방식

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

### Rust Motion과 Remotion

Rust Motion은 Remotion을 그대로 대체하는 제품이 아닙니다. 두 도구는 서로 다른 선택을 했습니다.

| | Remotion | Rust Motion |
|---|---|---|
| 렌더링 | 헤드리스 Chromium이 React DOM을 캡처 | 씬 그래프를 네이티브로 래스터화 |
| 그릴 수 있는 것 | 브라우저가 그릴 수 있는 모든 것 | 씬 그래프가 지원하는 것 |
| 작성 방식 | TSX | Rhai, Rust, Python, WebAssembly, JSON |
| 런타임 | Node.js와 Chromium | 네이티브 바이너리 하나 |
| 생태계 | 큼 | 아직 젊고 작음 |

임의의 웹 콘텐츠나 React 생태계가 필요하면 Remotion을 선택하세요. 기존 Remotion 프로젝트는 선택적 [호환 브리지](docs/user-guide/remotion-compat.md)(`rust-motion remotion render src/index.ts --composition HelloWorld`)로 실행할 수 있습니다. 이 방식은 공식 Remotion 렌더러를 사용하며 Node.js와 Chromium이 필요하고, Remotion의 라이선스가 적용됩니다.

---

## 워크스페이스

| 패키지 | 용도 |
|---|---|
| [`rust-motion-cli`](crates/cli) | `rust-motion` 바이너리와 Rhai 런타임 |
| [`rust-motion-composition`](crates/composition) | `SceneEmitter`, 시퀀싱, 시간 이벤트, 레이아웃 |
| [`rust-motion-rasterizer`](crates/rasterizer) | Scene IR, CPU·GPU 래스터라이저, 필터, 텍스트 |
| [`rust-motion-raytrace`](crates/raytrace) | 패스 트레이서와 version 2 3D 문서(프리뷰) |
| [`rust-motion-renderer`](crates/renderer) | 프레임 파이프라인과 인코딩 |
| [`rust-motion-animation`](crates/animation) | 보간, 스프링, 이징, 색상 전환 |
| [`rust-motion-typeface`](crates/typeface) | 글꼴 파일 없이 코드로 그린 서체 |
| [`rust-motion-python`](crates/python) / [`wasm`](crates/wasm) | Python과 WebAssembly 프런트엔드 |

[그 밖의 crate](crates)는 코덱, 미디어, 자막, 차트, 도형, 색 과학을 담당합니다. 모든 crate에 마이크로 벤치마크가 있으며, 성능 주장은 [이 규칙](docs/performance/benchmarks.md)을 따릅니다.

## 개발

```bash
cargo xtask ci   # 포맷, 린트, 테스트, 의존성 검사, 벤치마크 스모크를 CI와 같이 실행
```

[CONTRIBUTING.md](CONTRIBUTING.md)와 [AGENTS.md](AGENTS.md)를 보세요.

## 문서

- [문서 색인](docs/README.md)
- [CLI와 에이전트 레퍼런스](docs/user-guide/cli.md), [AI-first 렌더링](docs/specifications/ai-first-rendering.md)
- [백엔드](docs/architecture/backends.md), [하이브리드 렌더링](docs/architecture/hybrid-rendering.md), [보안](docs/architecture/security.md)
- [API 안정성](docs/specifications/stability.md), [Remotion 마이그레이션](docs/user-guide/migration-1.0.md), [호환성 표](docs/specifications/compatibility-matrix.md)
- [변경 내역](CHANGELOG.md)

## 라이선스

다음 중 하나를 선택해 사용할 수 있습니다.

- Apache License, Version 2.0 ([LICENSE](LICENSE) 또는 http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) 또는 http://opensource.org/licenses/MIT)
