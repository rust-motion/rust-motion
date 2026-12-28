# Benchmarks

Performance claims need a reproducible measurement: name the benchmark, its inputs, the machine,
the numbers before and after the change and their spread. Compare a change with the previous
commit or with the CPU reference renderer on the same machine, never with another machine.

## Micro-benchmarks

Every crate except `rust-motion-python` has a criterion suite in `benches/micro.rs`. Each suite
has one group, named after the crate, that times that crate's hot paths on fixed, seeded,
in-memory inputs. The python crate is a `cdylib` only, so a benchmark has nothing to link
against; the crates it wraps cover it. The rasterizer also keeps `render_bench` for whole frames.

```bash
cargo bench -p rust-motion-color --bench micro                  # one crate
cargo bench -p rust-motion-psd --bench micro -- rle_decode      # filter by name
cargo bench -p rust-motion-affinity --features synth --bench micro
```

Criterion stores results in `target/criterion` and compares each run with the previous one on
the same machine. To compare two commits, run the suite at the base commit with
`-- --save-baseline base`, then at the change with `-- --baseline base`.

CI only checks that the suites still build and run: the `Micro-benchmark smoke` step of
`Test (ubuntu-latest)` runs every benchmark once in a debug build, without timing. Hosted runners
are too noisy for timing.

## GPU benchmark

The `gpu_profile` example of `rust-motion-rasterizer` writes a JSON benchmark artifact:

```sh
cargo run --release -p rust-motion-rasterizer --features gpu --example gpu_profile -- \
    --resolutions 720p,1080p,4k --frames 30 --runs 3 --out gpu-bench.json
```

- **Scenes**: vector shapes, text, images, a GPU blur layer, a GPU color effect, GPU fractal noise, a native `Scene3D` viewport and an unsharp-mask layer. `--scenes` picks a subset.
- **Runs**: each scene and resolution gets a cold run on fresh backends (GPU device creation is reported apart as `init_ms`), then `--runs` warm runs paired with the same inputs. Pairs alternate which backend goes first. The GPU side goes through `render_stream`, like `--backend gpu`. The CPU side renders frames in parallel on every core, like `--backend native`.
- **Per run**: wall-clock FPS, frame-time p50/p95, upload and readback bytes, GPU frame coverage, fallback categories, CPU island area, GPU execution time from timestamp queries when the adapter has them, and the full stage profile.
- **Stages**: `stages_p50_ms` gives the per-frame p50 of each host-side stage. `scene_compile` is turning the scene into draw lists or a pass plan, `encode_submit` is recording and submitting GPU commands, `cpu_render` is CPU fallback and island rendering, and `submission_wait` is waiting for the GPU. Stages of frames in flight overlap, so they need not add up to the frame interval.
- `--resolutions 8k` adds 7680×4320. It is not in the default set because the CPU reference is slow at that size.
- **Metadata**: commit, build profile, features, OS, architecture and adapter. Video encoding and hardware utilization are not measured, and the artifact says so.
- **Summary**: a case is called `gpu_faster` or `cpu_faster` only with at least three warm pairs whose FPS ranges are more than 5% apart. Otherwise it is `inconclusive`.

CI runs a short 720p pass on lavapipe and WARP and uploads it with the conformance artifacts. Those numbers check that the benchmark works; they say nothing about speed.

## GPU A/B

`benchmark.yml` builds the `gpu_profile` example at the branch and at a base commit (default
`origin/main`), runs both on one runner in alternating rounds, and writes a table of warm FPS for
the CPU reference and the GPU path with the change and round-to-round spread
(`scripts/ci/bench_compare.py`). The raw artifacts are uploaded.

Hosted runners have no GPU: the GPU column runs on lavapipe and measures CPU time. For GPU
claims, run `gpu_profile` on a hardware adapter and compare the two commits the same way:

```bash
python3 scripts/ci/bench_compare.py --base base-*.json --head head-*.json
```

Quote a speedup only with the artifacts that back it, and against the CPU reference or the
previous commit, not against another machine.

## Hardware measurement (Apple M4 Pro, 2026-12-28)

`gpu_profile` on an Apple M4 Pro (14 CPU threads, integrated GPU, Metal), release build, 120 frames
per run, 5 paired warm runs, at the rasterizer code of [#348](https://github.com/rust-motion/rust-motion/pull/348):

```sh
cargo run --release -p rust-motion-rasterizer --features gpu --example gpu_profile -- \
    --resolutions 1080p,4k,8k --frames 120 --runs 5 --out gpu-bench.json
```

Each cell is the median FPS with the slowest and fastest run. Frames are rendered and read back;
**encoding is not measured**. The machine was shared with other work (1-minute load average 7.5 when
the run started), so treat differences below about 10% as noise. Every GPU case drew all of its
frames on the GPU.

**1080p**

| Scene | CPU fps | GPU fps | Speedup | Verdict |
|---|---:|---:|---:|---|
| `vector_grid` | 747 (733–786) | 985 (885–1051) | 1.32× | `gpu_faster` |
| `overdraw_stress` | 151 (142–155) | 251 (244–255) | 1.67× | `gpu_faster` |
| `text_80` | 1548 (1459–1596) | 943 (916–1049) | 0.61× | `cpu_faster` |
| `media_images` | 5108 (5012–5263) | 826 (813–870) | 0.16× | `cpu_faster` |
| `vfx_blur_layer` | 354 (319–372) | 949 (877–958) | 2.68× | `gpu_faster` |
| `vfx_hue_rotate` | 520 (479–566) | 1127 (1033–1146) | 2.17× | `gpu_faster` |
| `mixed_fractal_noise` | 438 (404–444) | 904 (863–955) | 2.06× | `gpu_faster` |
| `mixed_3d` | 590 (588–659) | 894 (841–908) | 1.52× | `gpu_faster` |
| `mixed_unsharp` | 423 (412–433) | 780 (721–790) | 1.85× | `gpu_faster` |

**4K**

| Scene | CPU fps | GPU fps | Speedup | Verdict |
|---|---:|---:|---:|---|
| `vector_grid` | 206 (203–209) | 386 (379–391) | 1.88× | `gpu_faster` |
| `overdraw_stress` | 43.2 (43.0–43.3) | 66.6 (66.0–66.7) | 1.54× | `gpu_faster` |
| `text_80` | 699 (686–735) | 465 (457–505) | 0.66× | `cpu_faster` |
| `media_images` | 1354 (1336–1360) | 498 (489–500) | 0.37× | `cpu_faster` |
| `vfx_blur_layer` | 85.7 (84.5–88.2) | 262 (254–263) | 3.06× | `gpu_faster` |
| `vfx_hue_rotate` | 135 (134–136) | 575 (528–586) | 4.25× | `gpu_faster` |
| `mixed_fractal_noise` | 119 (115–120) | 381 (365–386) | 3.19× | `gpu_faster` |
| `mixed_3d` | 178 (177–182) | 377 (366–387) | 2.12× | `gpu_faster` |
| `mixed_unsharp` | 90.4 (87.9–91.2) | 159 (155–160) | 1.76× | `gpu_faster` |

**8K**

| Scene | CPU fps | GPU fps | Speedup | Verdict |
|---|---:|---:|---:|---|
| `vector_grid` | 77.7 (71.0–79.0) | 108 (106–109) | 1.40× | `gpu_faster` |
| `overdraw_stress` | 13.8 (13.4–14.2) | 17.1 (17.1–17.2) | 1.24× | `gpu_faster` |
| `text_80` | 378 (373–386) | 168 (162–171) | 0.44× | `cpu_faster` |
| `media_images` | 393 (387–396) | 130 (127–130) | 0.33× | `cpu_faster` |
| `vfx_blur_layer` | 22.2 (21.0–23.6) | 58.0 (50.8–60.3) | 2.61× | `gpu_faster` |
| `vfx_hue_rotate` | 37.4 (36.1–38.8) | 156 (125–158) | 4.16× | `gpu_faster` |
| `mixed_fractal_noise` | 42.1 (40.3–42.9) | 95.6 (91.9–95.9) | 2.27× | `gpu_faster` |
| `mixed_3d` | 69.9 (68.4–70.7) | 99.0 (96.1–100.0) | 1.42× | `gpu_faster` |
| `mixed_unsharp` | 15.9 (15.6–16.9) | 27.3 (25.8–27.5) | 1.72× | `gpu_faster` |

The GPU was faster for vector shapes, layer effects, fractal noise and 3D, by 1.2 to 4.3 times.
The CPU was faster for frames that are only text or only images, whose cost on the GPU path is the
upload and readback. No AMD or Intel GPU was measured.

## Hardware validation (Google Colab NVIDIA Tesla T4)

Because GitHub-hosted CI runners have no hardware GPU, NVIDIA/Vulkan validation and disk
`PipelineCache` (`RMPC`) measurements were run on a Google Colab **Tesla T4** runtime
(Ubuntu 24.04.5, 2 vCPU, 12 GiB RAM, driver `580.82.07`, Vulkan `1.4.312`, commit `7dccc2c`).
L4 allocation timed out waiting on `/tun/m/assign` (>3 min), so these measurements are from T4.

### Vulkan ICD setup on Colab Ubuntu 24.04

The Colab container mounts `/usr/lib64-nvidia/libGLX_nvidia.so.0` without exporting a usable
`vkCreateInstance` entry point, while `/usr/lib64-nvidia/libEGL_nvidia.so.0` exposes Vulkan 1.4.
Point the loader at `libEGL_nvidia.so.0`:

```bash
apt-get install -y vulkan-tools libvulkan1 libvulkan-dev pkg-config build-essential
mkdir -p /etc/vulkan/icd.d
cat > /etc/vulkan/icd.d/nvidia_icd.json <<'ICD'
{
    "file_format_version" : "1.0.1",
    "ICD": {
        "library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0",
        "api_version" : "1.4.312"
    }
}
ICD
export LD_LIBRARY_PATH=/usr/lib64-nvidia
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
vulkaninfo --summary
```

### Correctness checks (`RUST_MOTION_REQUIRE_GPU=1`)

- `cargo test --locked -p rust-motion-rasterizer --features gpu --test conformance`: **3 passed, 0 failed** (`12.91s`)
- `cargo test --locked -p rust-motion-rasterizer --features gpu --test gpu_cpu_parity`: **4 passed, 0 failed** (`5.30s`)
- Key WGPU unit tests (`pipeline_cache_envelope_round_trips_and_rejects_corruption`,
  `device_lost_marks_backend_and_returns_error`, `dag_texture_pool_enforces_byte_budget`,
  `gpu_separable_blend_modes_match_cpu`, `plan_cache_handles_sequential_reverse_and_random_access`):
  **5 passed, 0 failed** (`1.56s`)

### Vulkan `PipelineCache` (`RMPC`) cold-start measurements

Measured with release `gpu_profile --resolutions 1080p --frames 5 --runs 1`,
`__GL_SHADER_DISK_CACHE=0`, and 5 fresh processes per mode (cache cleared before each cold run,
reusing `wgpu_pipeline_cache_vulkan_4318_7864.wgpu-cache` = `233,255 bytes` for warm-cache runs):

| Scene (`cold_wall_ms`) | No disk cache (median, range) | Reused `RMPC` cache (median, range) | Speedup |
|---|---:|---:|---:|
| `media_images` | `202.61 ms` (`199.78–312.60`) | `28.93 ms` (`28.30–30.39`) | `7.00×` |
| `text_80` | `250.52 ms` (`241.22–384.25`) | `98.22 ms` (`96.95–145.55`) | `2.55×` |
| `vfx_blur_layer` | `102.25 ms` (`100.36–130.95`) | `40.00 ms` (`39.19–55.05`) | `2.56×` |
| `vector_grid` | `25.11 ms` (`21.97–25.77`) | `25.21 ms` (`24.34–30.45`) | `1.00×` (eager analytic PSO only) |

Device creation (`init_ms`) remained `181–193 ms` in both modes (`VkDevice` fixed overhead); the
speedup comes from skipping lazy PSO driver compilation on the first frame.

### Paired throughput on Tesla T4 vs 2 vCPU (`1080p`, 20 frames × 3 runs, 100.0% GPU coverage)

| Scene | CPU (2 vCPU) | Tesla T4 (Vulkan) | Speedup | Verdict |
|---|---:|---:|---:|---|
| `media_images` | `5.7 fps` (`4.5–7.1`) | `182.9 fps` (`182.3–868.4`) | `31.86×` | `gpu_faster` |
| `vector_grid` | `35.7 fps` (`35.2–36.7`) | `823.4 fps` (`806.6–825.0`) | `23.09×` | `gpu_faster` |
| `text_80` | `54.3 fps` (`53.7–56.6`) | `773.4 fps` (`738.7–828.1`) | `14.23×` | `gpu_faster` |
| `vfx_blur_layer` | `14.7 fps` (`8.1–14.8`) | `167.7 fps` (`51.5–456.4`) | `11.42×` | `gpu_faster` |
