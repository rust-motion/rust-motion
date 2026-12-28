<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a> | <b>日本語</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg" />
    <img src="./assets/logo.svg" alt="Rust Motion" width="560" />
  </picture>
</p>

<p align="center">
  <b>動画をコードで書き、ブラウザなしでレンダリングします。<br />
  人とコーディングエージェントのための、Rust 製の決定論的な動画・グラフィックスエンジンです。</b>
</p>

<p align="center">
  <a href="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml"><img src="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="#ライセンス"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-4ec9b0?style=flat-square" alt="License" /></a>
  <a href="docs/specifications/stability.md"><img src="https://img.shields.io/badge/API-SemVer%202.x-22c55e?style=flat-square" alt="SemVer 2.x" /></a>
</p>

<p align="center">
  <img src="./assets/showcase.gif" alt="Rust Motion ショーケース: ロゴとタイトルがスプリングで現れ、コードカードが spring(frame, fps) をグラフに描くあいだ四角形がその値を追い、下ではタイムラインの再生ヘッドが動きます" width="720" />
  <br />
  <sub>1 つの Rhai スクリプト <a href="./examples/showcase.rhai"><code>examples/showcase.rhai</code></a>、1080p60 ·
  <a href="./assets/showcase.mp4">MP4</a> · <a href="./scripts/make-showcase.sh">生成方法</a></sub>
</p>

<p align="center">
  <a href="#インストール">インストール</a> ·
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#エージェント向けの機能">エージェント</a> ·
  <a href="#gpu-レンダリング">GPU</a> ·
  <a href="#3d-プレビュー">3D (プレビュー)</a> ·
  <a href="#ステータス">ステータス</a> ·
  <a href="#ドキュメント">ドキュメント</a>
</p>

---

## 概要

Rust Motion は、フレーム番号の関数を動画に変換します。各フレームは型付きのシーングラフで、ネイティブにラスタライズし、組み込みエンコーダでエンコードします。Chromium、Node.js、外部のメディアプログラムは不要です。

- **決定論的。** CPU ラスタライザがリファレンスです。順方向、逆順、ランダムな順序のいずれでレンダリングしても、同じフレームインデックスは同じピクセルになります。
- **軽快に動作。** 1 つのネイティブプロセスでフレームを並列にラスタライズし、任意で [GPU バックエンド](#gpu-レンダリング)とハードウェアエンコーダを使います。
- **1 つのエンジン、複数のフロントエンド。** Rhai スクリプト、Rust、Python、WebAssembly、JSON プロジェクトはすべて同じシーングラフを生成します。
- **エージェントに優しい。** 機械可読な出力、安定した終了コード、MCP によるライブ編集、コーディングエージェントに使い方を教えるスキルを備えます。
- **機能が揃っています。** スプリングとイージング、トランジション、図形と SVG パス、テキストレイアウト、字幕、音声ミキシング、チャート、ノイズ、色のツール。

---

## インストール

> **最新リリースは 1.3.0 で、このページは 2.0.0 としてリリースされる `main` を説明しています。** 以下の機能をすべて使うには、ソースからビルドしてください: `cargo install --locked --git https://github.com/rust-motion/rust-motion rust-motion-cli`

```bash
# ビルド済みバイナリ (~/.local/bin にインストール。RUST_MOTION_INSTALL_DIR で変更)
curl -fsSL https://raw.githubusercontent.com/rust-motion/rust-motion/main/scripts/install.sh | bash

# crates.io
cargo install --locked rust-motion-cli

# Homebrew (macOS, Linux x86-64)
brew install rust-motion/tap/rust-motion

# Python 3.10-3.13
pip install rust-motion
```

`rust-motion doctor` で GPU を含む環境を確認できます。Rust ライブラリとして使う場合は、必要なワークスペースの crate (例: `rust-motion-composition`、`rust-motion-rasterizer`) に依存してください。

---

## クイックスタート

組み込みレジストリのコンポジションをレンダリングします。他のファイルは不要です。

```bash
rust-motion render --composition HelloWorld --output video.mp4
rust-motion list-compositions
```

または Rhai のサンプルと JSON の props をダウンロードしてレンダリングします。

```bash
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello.rhai
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello-props.json
rust-motion render \
  --script hello.rhai \
  --props hello-props.json \
  --output hello.mp4 \
  --width 1280 --height 720 --fps 30 --duration 90
```

詳しい手順は [Quickstart](docs/user-guide/quickstart.md) と [Hello World チュートリアル](docs/user-guide/hello-world.md)、全オプションは [CLI リファレンス](docs/user-guide/cli.md)を参照してください。

---

## 動画を書く

スクリプトは、フレームを受け取ってシーンを返す関数です。次は `examples/hello.rhai` です。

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

| フロントエンド | 用途 | ガイド |
|---|---|---|
| Rhai | コンパイル不要のサンドボックス化されたテンプレート | [スクリプトリファレンス](docs/user-guide/rhai.md) |
| Rust | 型安全なコンポジション、シーケンス、Flexbox・Grid レイアウト | [Hello World](docs/user-guide/hello-world.md) |
| Python | Python プログラムやノートブックからのレンダリング | [Python ガイド](docs/user-guide/python.md) |
| JSON プロジェクト | ツールが編集できるトラックとクリップのタイムライン | [プロジェクト形式](docs/specifications/project-format.md) |
| WebAssembly | ブラウザ内のプレーヤーとスクラバー | [`rust-motion-wasm`](crates/wasm/README.md) |

```python
import rust_motion

rust_motion.render_script("hello.rhai", "output.mp4",
                          props={"title": "Hello", "subtitle": "From Python",
                                 "background": "#0f172a", "accent": "#6c63ff55"},
                          width=1920, height=1080, fps=30.0, duration=90)
```

出力は H.264 MP4 (AAC 音声)、アニメーション GIF、可逆の RMLC、PNG・JPEG・WebP の静止画です。入力には H.264 と HEVC の MP4 を使えます。正確な制限は[コーデックとコンテナの対応](docs/user-guide/media-support.md)を参照してください。

---

## エージェント向けの機能

```bash
rust-motion skill install                 # (プレビュー) コーディングエージェントに作業手順を教えます
rust-motion validate --script video.rhai  # レンダリング前にエラーを見つけます
rust-motion --json doctor                 # 機械可読な出力
```

- **MCP によるライブ編集 (プレビュー)。** `rust-motion mcp --project video.rust_motion.json` を使うと、エージェントがプロジェクトを編集する様子をブラウザで見ながら、同時に自分でも編集できます。Claude Code では `claude mcp add rust-motion -- rust-motion mcp --project /absolute/path/video.rust_motion.json --open`。[MCP ガイド](docs/user-guide/cli.md#313-mcp)を参照してください。
- **スタジオ (プレビュー)。** `rust-motion studio --project video.rust_motion.json` は、エージェントなしで同じエディタを HTTP と WebSocket で提供します。
- **予測しやすい。** [安定した終了コード](docs/user-guide/cli.md#1-exit-code-contract)、警告を含む JSON の結果、スクリプトが読めるファイルを制限するサンドボックス (`--sandbox-root`)。

---

## GPU レンダリング

`wgpu` バックエンドは**本番利用可能**です。Metal、Vulkan、Direct3D 12 で動作し、CLI に標準で組み込まれ、2.x の安定性ポリシーの対象です。

```bash
rust-motion render --composition HelloWorld --backend gpu -o video.mp4   # または auto
```

| `--backend` | 動作 |
|---|---|
| `native` (既定) | CPU のリファレンスレンダラー |
| `auto` | ハードウェアアダプタが動けば GPU、そうでなければ CPU を使い、理由を示します |
| `gpu` | GPU を使います。アダプタがない場合は別のレンダラーに黙って切り替えず、失敗します |

使う前に知っておくこと:

- GPU の出力は [conformance の許容誤差](docs/architecture/backends.md)内で CPU リファレンスと一致しますが、バイト単位で同一ではありません。
- GPU 経路が実装していない内容は CPU で描画し、結果にその数を記録します。`--strict-gpu` を指定するとエラーになります。
- Apple Silicon と NVIDIA のハードウェアで検証済みです。AMD と Intel の GPU は未検証です。
- GPU が常に速いわけではありません。Apple M4 Pro で 1080p から 8K まで測定したところ、ベクター・エフェクト・ノイズ・3D のシーンでは CPU の 1.2〜4.3 倍のフレーム/秒でレンダリングし、テキストだけ、画像だけのシーンでは CPU のほうが速い結果でした (エンコードを除くレンダリングのみ: [測定結果](docs/performance/benchmarks.md#hardware-measurement-apple-m4-pro-2026-12-28))。

`shader()` ノードは自分で書いた WGSL を実行します。これは GPU でのみ可能です。

<p align="center">
  <img src="./assets/luna-moth-collage.jpg" alt="目玉模様の翅を持つオオミズアオが石のアーチの上にいる、波形の空と花畑のあいだのコラージュ" width="360" />
  <br />
  <sub><a href="examples/luna-moth-collage.rhai"><code>examples/luna-moth-collage.rhai</code></a>: WGSL シェーダーを含むスクリプト 1 つ、画像ファイルなし</sub>
</p>

---

## 3D (プレビュー)

3D は**プレビュー**です。CLI に含まれ文書もありますが、コマンド、ドキュメント形式、API はどのマイナーリリースでも変わる可能性があります。

| ![光沢のある膨らんだハートの列](assets/3d-art/hearts.jpg) | ![丸めた紙のコイルとリボン](assets/3d-art/quill.jpg) | ![さくらんぼを載せた虹色のゼリードーム](assets/3d-art/jelly.jpg) |
|---|---|---|
| ![浮かぶ透明なガラスの形](assets/3d-art/glass.jpg) | ![光沢のあるおもちゃの花とブロックの束](assets/3d-art/flower-cluster.jpg) | ![棒付きキャンディを持つ小さなおもちゃの生き物](assets/3d-art/toy-creature.jpg) |

これらの絵の中身はすべてコードから生成しています。モデル、テクスチャ、画像、フォントのファイルは使っていません。

シーンドキュメントには、何が写るかと部品どうしの関係 (「カップはテーブルの上にある」) を書きます。位置とカメラはエンジンが決めます。ドキュメントの `version` がレンダラーを選びます。

| | Version 1: シーンドキュメント | Version 2: パストレース用ドキュメント |
|---|---|---|
| レンダラー | 高速な CPU ラスタライザ | CPU パストレーサー (リファレンス)、GPU と MetalRT のバックエンド |
| 出力 | PNG | PNG、フレームシーケンス、MP4 |
| ライブプレビュー | `rust-motion studio --project scene.json` | |
| ガイド | [シーンドキュメント](docs/user-guide/scene3d-documents.md) | [パストレースレンダリング](docs/user-guide/scene3d-render.md) |

```bash
# このリポジトリをチェックアウトした場所で
rust-motion scene3d render examples/scene3d/cup-table-lamp.json -o cup.png
rust-motion scene3d render examples/3d/hearts.json --tier preview -o hearts.png
rust-motion scene3d render --preset jelly --tier final -o jelly.png
rust-motion scene3d inspect examples/3d/hearts.json   # 露出、構図、ピントを数値で
```

コンポジションでは、`Scene3D` ビューポートが 3D ジオメトリ (基本図形、押し出した SVG パス、glTF からデコードしたものを含むメッシュ) を 2D フレームの中に描きます。安定版のシーン型の一部で、CPU と GPU の両方のバックエンドが描画します。[3D シーンレンダリング](docs/user-guide/scene3d-rendering.md)を参照してください。

---

## ステータス

Rust Motion は [SemVer 2.x](docs/specifications/stability.md) に従います。

| 段階 | 対象 |
|---|---|
| **本番 (安定)** | `Scene` の型、`SceneEmitter` と時間コンテナ、プロジェクト形式、レンダラー API、`render`・`render-project`・`validate`・`validate-project`・`inspect`・`doctor`・`probe`・`serve`・`list-compositions` コマンド、CPU レンダラー、`wgpu` GPU バックエンド、Python バインディング |
| **プレビュー** | 3D: `rust-motion scene3d`、2 つのシーンドキュメント形式、パストレーサー。`rust-motion studio` と `rust-motion mcp` によるライブ編集、`rust-motion font` と `rust-motion skill` |
| **実験的** | ブラウザワーカーのバックエンド、Remotion ブリッジと `migrate`、`webcodecs-drift`、ネイティブ `metal` バックエンド、VEX ベクター IR、`rust-motion-mcp` サーバーの編集ツール |

---

## 仕組み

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

### Rust Motion と Remotion

Rust Motion は Remotion の完全な代替ではありません。両者は異なる選択をしています。

| | Remotion | Rust Motion |
|---|---|---|
| レンダリング | ヘッドレス Chromium が React DOM をキャプチャ | シーングラフをネイティブにラスタライズ |
| 描けるもの | ブラウザが描けるものすべて | シーングラフが対応するもの |
| 記述方法 | TSX | Rhai、Rust、Python、WebAssembly、JSON |
| ランタイム | Node.js と Chromium | ネイティブバイナリ 1 つ |
| エコシステム | 大きい | 若く小さい |

任意の Web コンテンツや React のエコシステムが必要なら Remotion を選んでください。既存の Remotion プロジェクトは任意の[互換ブリッジ](docs/user-guide/remotion-compat.md) (`rust-motion remotion render src/index.ts --composition HelloWorld`) で実行できます。これは公式の Remotion レンダラーを使うため、Node.js と Chromium が必要で、Remotion のライセンスが適用されます。

---

## ワークスペース

| パッケージ | 役割 |
|---|---|
| [`rust-motion-cli`](crates/cli) | `rust-motion` バイナリと Rhai ランタイム |
| [`rust-motion-composition`](crates/composition) | `SceneEmitter`、シーケンス、時間イベント、レイアウト |
| [`rust-motion-rasterizer`](crates/rasterizer) | Scene IR、CPU・GPU ラスタライザ、フィルター、テキスト |
| [`rust-motion-raytrace`](crates/raytrace) | パストレーサーと version 2 の 3D ドキュメント (プレビュー) |
| [`rust-motion-renderer`](crates/renderer) | フレームパイプラインとエンコード |
| [`rust-motion-animation`](crates/animation) | 補間、スプリング、イージング、色の遷移 |
| [`rust-motion-typeface`](crates/typeface) | フォントファイルを使わず、コードで描く書体 |
| [`rust-motion-python`](crates/python) / [`wasm`](crates/wasm) | Python と WebAssembly のフロントエンド |

[その他の crate](crates) はコーデック、メディア、字幕、チャート、図形、色彩科学を担当します。すべての crate にマイクロベンチマークがあり、性能に関する主張は[このルール](docs/performance/benchmarks.md)に従います。

## 開発

```bash
cargo xtask ci   # フォーマット、lint、テスト、依存関係の検査、ベンチマークのスモーク実行を CI と同じ内容で
```

[CONTRIBUTING.md](CONTRIBUTING.md) と [AGENTS.md](AGENTS.md) を参照してください。

## ドキュメント

- [ドキュメント索引](docs/README.md)
- [CLI・エージェントリファレンス](docs/user-guide/cli.md)、[AI-first レンダリング](docs/specifications/ai-first-rendering.md)
- [バックエンド](docs/architecture/backends.md)、[ハイブリッドレンダリング](docs/architecture/hybrid-rendering.md)、[セキュリティ](docs/architecture/security.md)
- [API の安定性](docs/specifications/stability.md)、[Remotion からの移行](docs/user-guide/migration-1.0.md)、[互換性マトリクス](docs/specifications/compatibility-matrix.md)
- [変更履歴](CHANGELOG.md)

## ライセンス

次のいずれかを選んで利用できます。

- Apache License, Version 2.0 ([LICENSE](LICENSE) または http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) または http://opensource.org/licenses/MIT)
