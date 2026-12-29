//! Khronos-spec glTF 2.0 conformance tests and CPU vs GPU BVH vs MetalRT differential checks:
//! - Interleaved `byteStride` accessors (`BoxInterleaved` pattern)
//! - Sparse accessors (base+override and sparse-only, `SimpleSparseAccessor` pattern)
//! - `metallicRoughnessTexture` (packed G=roughness, B=metallic), `occlusionTexture`, `AlphaMode::Mask`, `TEXCOORD_1`
//! - Multi-bone weighted raw `(M⁻¹)ᵀ` skinning normal blend
//! - Differential rendering parity across CPU oracle, `gpu-bvh` (WGSL) and `metal-rt` (MSL)
//!   for textured, normal-mapped, metallic-roughness, emissive PBR assets
//! - Explicit rejection of non-lowerable custom DAG topologies (`MixColor`/`Fresnel`) on GPU

use base64::Engine as _;
use image::ImageEncoder as _;
use rust_motion_raytrace::{apply_skinning, load_gltf_json, v3, AlphaMode, SkinVertex};
#[cfg(feature = "gpu")]
use rust_motion_raytrace::{
    develop, render, MaterialGraph, MaterialNode, MeshData, SceneBuilder, Settings, Softbox,
    ToneMap,
};

fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut out);
    enc.write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .expect("encode png");
    out
}

fn approx(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[cfg(feature = "gpu")]
fn mae_and_psnr(a: &[u8], b: &[u8]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut abs_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (f64::from(x) - f64::from(y)) / 255.0;
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    let n = a.len().max(1) as f64;
    let mae = abs_sum / n;
    let mse = (sq_sum / n).max(1e-12);
    (mae, 10.0 * (1.0 / mse).log10())
}

#[test]
fn box_interleaved_stride_accessor_loads_accurately() {
    // Interleaved layout: stride = 20 bytes (vec3 pos @ +0, vec2 uv @ +12).
    let mut bin = Vec::new();
    let verts = [
        (-1.0_f32, 0.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 1.0, 0.0),
        (0.0, 1.5, 0.0, 0.5, 1.0),
    ];
    for (x, y, z, u, v) in verts {
        for f in [x, y, z, u, v] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    for i in [0_u16, 1, 2] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          "meshes": [{{
            "primitives": [{{
              "attributes": {{"POSITION": 0, "TEXCOORD_0": 1}},
              "indices": 2
            }}]
          }}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 60, "byteStride": 20}},
            {{"buffer": 0, "byteOffset": 60, "byteLength": 6}}
          ],
          "accessors": [
            {{"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC2"}},
            {{"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    );
    let asset = load_gltf_json(&json).expect("interleaved glTF loads");
    let prim = &asset.meshes[0].primitives[0];
    assert!(approx(prim.mesh.pos[2].y, 1.5, 1e-5));
    assert!(approx(prim.mesh.uv[1][0], 1.0, 1e-5));
    assert!(approx(prim.mesh.uv[2][1], 1.0, 1e-5));
}

#[test]
fn simple_sparse_accessor_overrides_base_and_supports_sparse_only() {
    // Base buffer: 3 vec3 positions (36 bytes)
    // Sparse indices: [2] as u16 (2 bytes, padded to 4)
    // Sparse values: (0.0, 5.0, 0.0) (12 bytes)
    let mut bin = Vec::new();
    for f in [-1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    bin.extend_from_slice(&2_u16.to_le_bytes());
    bin.extend_from_slice(&[0u8; 2]);
    for f in [0.0_f32, 5.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0, 1]}}],
          "nodes": [{{"mesh": 0}}, {{"mesh": 1}}],
          "meshes": [
            {{"primitives": [{{"attributes": {{"POSITION": 0}}}}]}},
            {{"primitives": [{{"attributes": {{"POSITION": 1}}}}]}}
          ],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 2}},
            {{"buffer": 0, "byteOffset": 40, "byteLength": 12}}
          ],
          "accessors": [
            {{
              "bufferView": 0,
              "componentType": 5126,
              "count": 3,
              "type": "VEC3",
              "sparse": {{
                "count": 1,
                "indices": {{"bufferView": 1, "componentType": 5123}},
                "values": {{"bufferView": 2}}
              }}
            }},
            {{
              "componentType": 5126,
              "count": 3,
              "type": "VEC3",
              "sparse": {{
                "count": 1,
                "indices": {{"bufferView": 1, "componentType": 5123}},
                "values": {{"bufferView": 2}}
              }}
            }}
          ]
        }}"#,
        bin.len()
    );
    let asset = load_gltf_json(&json).expect("sparse glTF loads");
    let p_base = &asset.meshes[0].primitives[0].mesh.pos;
    assert!(approx(p_base[0].x, -1.0, 1e-5));
    assert!(approx(p_base[2].y, 5.0, 1e-5));

    let p_only = &asset.meshes[1].primitives[0].mesh.pos;
    assert!(approx(p_only[0].x, 0.0, 1e-5));
    assert!(approx(p_only[2].y, 5.0, 1e-5));
}

#[test]
fn gltf_metallic_roughness_occlusion_alpha_mask_and_uv1_evaluate() {
    // 1x1 MR texture: R=0, G=51 (~0.2 roughness), B=204 (~0.8 metallic), A=255.
    let mr_png = encode_png_rgba8(1, 1, &[0, 51, 204, 255]);
    let mr_b64 = base64::engine::general_purpose::STANDARD.encode(&mr_png);
    let mut bin = Vec::new();
    for f in [-1.0_f32, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for f in [0.0_f32, 0.0, 1.0, 0.0, 1.0, 1.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          "images": [{{"uri": "data:image/png;base64,{mr_b64}"}}],
          "textures": [{{"source": 0}}],
          "materials": [{{
            "name": "mr_mat",
            "alphaMode": "MASK",
            "alphaCutoff": 0.42,
            "doubleSided": true,
            "occlusionTexture": {{"index": 0, "strength": 0.7}},
            "pbrMetallicRoughness": {{
              "baseColorFactor": [0.9, 0.8, 0.7, 1.0],
              "metallicRoughnessTexture": {{"index": 0}}
            }}
          }}],
          "meshes": [{{
            "primitives": [{{
              "attributes": {{"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 1}},
              "material": 0
            }}]
          }}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 24}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}}
          ]
        }}"#,
        bin.len()
    );
    let asset = load_gltf_json(&json).expect("MR glTF loads");
    let mat = &asset.materials[0];
    assert_eq!(mat.metallic_roughness_texture, Some(0));
    assert_eq!(mat.occlusion_texture, Some(0));
    assert!(approx(mat.occlusion_strength, 0.7, 1e-4));
    assert!(mat.double_sided);
    assert!(matches!(mat.alpha_mode, AlphaMode::Mask { cutoff } if approx(cutoff, 0.42, 1e-4)));
    assert_eq!(asset.meshes[0].primitives[0].mesh.uv1.len(), 3);

    // Lowered GPU descriptor preserves metallicRoughnessTexture slot cleanly.
    let lowered = mat.graph.lower_principled().expect("lowers for GPU");
    assert_eq!(lowered.metallic_roughness_tex, Some(0));

    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    assert!(!scene.has_unsupported_gpu_materials());
    let hit = scene
        .intersect(v3(0.2, -5.0, -0.5), v3(0.0, 1.0, 0.0))
        .expect("hit MR triangle");
    assert!(
        approx(hit.material.roughness, 0.2, 0.03),
        "expected roughness ~0.2 from G channel, got {}",
        hit.material.roughness
    );
    assert!(
        approx(hit.material.metallic, 0.8, 0.03),
        "expected metallic ~0.8 from B channel, got {}",
        hit.material.metallic
    );
}

#[test]
fn multi_bone_non_uniform_skinning_normal_preserves_inverse_transpose_weighting() {
    // Bone 0 scales Y by 4x (inverse-transpose shrinks Y by 1/4).
    // Bone 1 is identity.
    // With equal weights (0.5, 0.5) on normal (0, 1, 1)/sqrt(2):
    // Raw blend = 0.5*(0, 1/4, 1) + 0.5*(0, 1, 1) = (0, 0.625, 1.0) / sqrt(2)
    // Exact ratio z / y = 1.0 / 0.625 = 1.6 (distinct from early-normalized average ~1.43).
    let bone0 = [
        1.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let bone1 = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let (_, sn) = apply_skinning(
        &[v3(0.0, 0.0, 0.0)],
        &[v3(0.0, inv_s2, inv_s2)],
        &[SkinVertex {
            joints: [0, 1, 0, 0],
            weights: [0.5, 0.5, 0.0, 0.0],
        }],
        &[bone0, bone1],
    );
    let ratio = sn[0].z / sn[0].y;
    assert!(
        approx(ratio, 1.6, 1e-3),
        "expected raw weighted (M^-1)^T ratio 1.6, got {ratio:.4} ({:?})",
        sn[0]
    );
}

#[cfg(feature = "gpu")]
fn build_textured_pbr_gltf_json() -> String {
    let base_png = encode_png_rgba8(2, 1, &[255, 40, 40, 255, 40, 90, 255, 255]);
    let mr_png = encode_png_rgba8(2, 1, &[0, 64, 220, 255, 0, 200, 20, 255]);
    let nrm_png = encode_png_rgba8(1, 1, &[180, 128, 240, 255]);
    let b64_base = base64::engine::general_purpose::STANDARD.encode(&base_png);
    let b64_mr = base64::engine::general_purpose::STANDARD.encode(&mr_png);
    let b64_nrm = base64::engine::general_purpose::STANDARD.encode(&nrm_png);

    let mut bin = Vec::new();
    for f in [
        -1.0_f32, -1.0, 0.0, //
        1.0, -1.0, 0.0, //
        1.0, 1.0, 0.0, //
        -1.0, 1.0, 0.0,
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for f in [0.0_f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u32, 1, 2, 0, 2, 3] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let b64_bin = base64::engine::general_purpose::STANDARD.encode(&bin);

    format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"name": "pbr_quad", "mesh": 0}}],
          "images": [
            {{"uri": "data:image/png;base64,{b64_base}"}},
            {{"uri": "data:image/png;base64,{b64_mr}"}},
            {{"uri": "data:image/png;base64,{b64_nrm}"}}
          ],
          "samplers": [{{"wrapS": 33071, "wrapT": 33071}}],
          "textures": [
            {{"source": 0, "sampler": 0}},
            {{"source": 1, "sampler": 0}},
            {{"source": 2, "sampler": 0}}
          ],
          "materials": [{{
            "name": "pbr_full",
            "pbrMetallicRoughness": {{
              "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
              "baseColorTexture": {{"index": 0}},
              "metallicFactor": 0.4,
              "roughnessFactor": 0.5,
              "metallicRoughnessTexture": {{"index": 1}}
            }},
            "normalTexture": {{"index": 2, "scale": 0.6}},
            "emissiveFactor": [0.05, 0.02, 0.0]
          }}],
          "meshes": [{{
            "primitives": [{{
              "attributes": {{"POSITION": 0, "TEXCOORD_0": 1}},
              "indices": 2,
              "material": 0
            }}]
          }}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64_bin}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": 48, "byteLength": 32}},
            {{"buffer": 0, "byteOffset": 80, "byteLength": 24}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}},
            {{"bufferView": 2, "componentType": 5125, "count": 6, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    )
}

#[cfg(feature = "gpu")]
#[test]
fn cpu_gpu_bvh_and_metal_rt_match_on_textured_pbr_gltf() {
    use rust_motion_raytrace::gpu::{AccelBackend, GpuBvhSession};

    let json = build_textured_pbr_gltf_json();
    let asset = load_gltf_json(&json).expect("textured PBR glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    assert!(scene.has_material_graphs());
    assert!(!scene.has_unsupported_gpu_materials());

    let cam = asset.default_camera();
    let set = Settings {
        width: 64,
        height: 64,
        spp: 64,
        noise: 0.0,
        depth: 4,
        seed: 42,
        multi_ggx: false,
        shadow_terminator: 0.0,
    };
    let grade = rust_motion_raytrace::Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let (cpu_lin, _) = render(&scene, &cam, &set);
    let cpu_rgb = develop(&cpu_lin, set.width, set.height, &grade);

    match GpuBvhSession::new(AccelBackend::GpuBvh) {
        Ok(bvh) => {
            let gpu_out = bvh
                .try_render_scene(&scene, &cam, &set, &grade, false)
                .expect("gpu-bvh renders lowered PBR MaterialGraph");
            let (mae, psnr) = mae_and_psnr(&cpu_rgb, &gpu_out.rgb);
            eprintln!("textured PBR glTF gpu-bvh vs CPU: MAE={mae:.4}, PSNR={psnr:.2} dB");
            assert!(
                mae < 0.045,
                "gpu-bvh diverged: MAE={mae:.4}, PSNR={psnr:.2}"
            );
            assert!(psnr > 24.0, "gpu-bvh PSNR too low: {psnr:.2}");
        }
        Err(rust_motion_raytrace::gpu::GpuError::NoAdapter) => {}
        Err(e) => panic!("failed to init GpuBvhSession: {e}"),
    }

    #[cfg(all(target_os = "macos", feature = "metal-rt"))]
    match rust_motion_raytrace::gpu::MetalRtSession::new() {
        Ok(rt) => {
            let rt_out = rt
                .try_render_scene(&scene, &cam, &set, &grade, false)
                .expect("metal-rt renders lowered PBR MaterialGraph");
            let (mae, psnr) = mae_and_psnr(&cpu_rgb, &rt_out.rgb);
            eprintln!("textured PBR glTF metal-rt vs CPU: MAE={mae:.4}, PSNR={psnr:.2} dB");
            assert!(
                mae < 0.045,
                "metal-rt diverged: MAE={mae:.4}, PSNR={psnr:.2}"
            );
            assert!(psnr > 24.0, "metal-rt PSNR too low: {psnr:.2}");
        }
        Err(
            rust_motion_raytrace::gpu::GpuError::NoAdapter
            | rust_motion_raytrace::gpu::GpuError::Unsupported(_),
        ) => {}
        Err(e) => panic!("failed to init MetalRtSession: {e}"),
    }
}

#[cfg(feature = "gpu")]
#[test]
fn custom_non_lowerable_material_graph_is_rejected_on_gpu() {
    use rust_motion_raytrace::gpu::{AccelBackend, GpuBvhSession};

    let mut builder = SceneBuilder::new();
    let mut mesh = MeshData::default();
    let a = mesh.push(v3(-1.0, 0.0, 0.0), v3(0.0, -1.0, 0.0));
    let b = mesh.push(v3(1.0, 0.0, 0.0), v3(0.0, -1.0, 0.0));
    let c = mesh.push(v3(0.0, 0.0, 1.0), v3(0.0, -1.0, 0.0));
    mesh.tri(a, b, c, 0);
    let mid = builder.mesh(mesh);

    let mut g = MaterialGraph::new("custom_fresnel");
    let c0 = g.push(MaterialNode::ConstantColor(v3(1.0, 0.0, 0.0)));
    let c1 = g.push(MaterialNode::ConstantColor(v3(0.0, 0.0, 1.0)));
    let f = g.push(MaterialNode::Fresnel { ior: 1.5 });
    let mix = g.push(MaterialNode::MixColor {
        a: c0,
        b: c1,
        factor: f,
    });
    let r = g.push(MaterialNode::ConstantFloat(0.4));
    let out = g.push(MaterialNode::PrincipledBsdf {
        base_color: mix,
        roughness: r,
        metallic: None,
        emission: None,
        normal: None,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: 0.0,
        ior: 1.5,
    });
    g.set_output(out);
    let gid = builder.add_material_graph(g);
    let flat = rust_motion_raytrace::Material {
        base: v3(0.5, 0.5, 0.5),
        roughness: 0.4,
        f0: 0.04,
        glow: 0.0,
        grain: 0.0,
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        ..rust_motion_raytrace::Material::default()
    };
    builder.instance_with_graphs(
        "tri",
        mid,
        rust_motion_raytrace::Affine::srt(1.0, 0.0, 0.0, 0.0, v3(0.0, 0.0, 0.0)),
        vec![flat],
        vec![Some(gid)],
    );
    let scene = builder.finish(
        rust_motion_raytrace::Ground {
            z: -1.0,
            material: flat,
            other: flat.base,
            gradient: v3(0.0, 0.0, 0.0),
        },
        rust_motion_raytrace::Environment::new(
            v3(0.2, 0.2, 0.2),
            v3(0.3, 0.3, 0.3),
            vec![Softbox::new(
                v3(0.0, -1.0, 1.0),
                0.5,
                0.5,
                0.0,
                v3(3.0, 3.0, 3.0),
            )],
        ),
    );
    assert!(scene.has_unsupported_gpu_materials());

    let Ok(session) = GpuBvhSession::new(AccelBackend::GpuBvh) else {
        return;
    };
    let cam = rust_motion_raytrace::Camera {
        eye: v3(0.0, -4.0, 0.5),
        target: v3(0.0, 0.0, 0.3),
        up: v3(0.0, 0.0, 1.0),
        fov: 40.0,
        aperture: 0.0,
        focus: 4.0,
    };
    let set = Settings {
        width: 8,
        height: 8,
        spp: 1,
        noise: 0.0,
        depth: 1,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
    };
    let grade = rust_motion_raytrace::Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    assert!(session
        .try_render_scene(&scene, &cam, &set, &grade, false)
        .is_err());
}

/// A square in the XY plane of glTF space (facing +Z there, toward the camera side in scene
/// space), with texture coordinates, using one material.
fn textured_square(materials: &str, extra: &str) -> String {
    let mut bin = Vec::new();
    for f in [
        -1.0_f32, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for f in [0.0_f32, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u16, 1, 2, 0, 2, 3] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          {extra}
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          {materials},
          "meshes": [{{"primitives": [{{
            "attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0
          }}]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": 48, "byteLength": 32}},
            {{"buffer": 0, "byteOffset": 80, "byteLength": 12}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}},
            {{"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    )
}

#[test]
fn transmission_ior_and_volume_extensions_make_glass() {
    let json = textured_square(
        r#""materials": [{
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.1},
            "extensions": {
              "KHR_materials_transmission": {"transmissionFactor": 0.9},
              "KHR_materials_ior": {"ior": 1.33},
              "KHR_materials_volume": {
                "thicknessFactor": 0.2,
                "attenuationDistance": 0.5,
                "attenuationColor": [1.0, 0.5, 0.25]
              }
            }
          }]"#,
        r#""extensionsRequired": ["KHR_materials_transmission", "KHR_materials_ior",
                                 "KHR_materials_volume"],"#,
    );
    let asset = load_gltf_json(&json).expect("glass glTF loads");
    let flat = asset.materials[0].flat;
    assert!(approx(flat.transmission, 0.9, 1e-6));
    assert!(approx(flat.ior, 1.33, 1e-6));
    assert!(!flat.thin_walled);
    // exp(-sigma * distance) gives back the attenuation colour.
    assert!(approx((-flat.absorption.y * 0.5).exp(), 0.5, 1e-5));
    assert!(approx((-flat.absorption.z * 0.5).exp(), 0.25, 1e-5));
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    assert!(scene.has_transmission());
    let lowered = asset.materials[0]
        .graph
        .lower_principled()
        .expect("glass lowers for GPU");
    assert!(approx(lowered.transmission, 0.9, 1e-6));
}

#[test]
fn a_transmission_texture_is_refused_when_required_and_left_opaque_when_not() {
    let materials = r#""materials": [{
        "extensions": {
          "KHR_materials_transmission": {
            "transmissionFactor": 1.0,
            "transmissionTexture": {"index": 0}
          }
        }
      }]"#;
    let required = textured_square(
        materials,
        r#""extensionsRequired": ["KHR_materials_transmission"],"#,
    );
    let error = load_gltf_json(&required).expect_err("the texture cannot be honoured");
    assert!(error.to_string().contains("transmissionTexture"), "{error}");

    let optional = textured_square(materials, "");
    let asset = load_gltf_json(&optional).expect("an optional extension may be skipped");
    assert_eq!(asset.materials[0].flat.transmission, 0.0);
}

#[test]
fn an_unknown_required_extension_is_still_rejected() {
    let json = textured_square(
        r#""materials": [{}]"#,
        r#""extensionsRequired": ["KHR_materials_clearcoat"],"#,
    );
    let error = load_gltf_json(&json).expect_err("unsupported");
    assert!(
        error.to_string().contains("KHR_materials_clearcoat"),
        "{error}"
    );
}

#[test]
fn alpha_mask_cuts_the_surface_out_by_its_texture() {
    // Opaque on the left, transparent on the right.
    let png = encode_png_rgba8(2, 1, &[255, 255, 255, 255, 255, 255, 255, 0]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let json = textured_square(
        &format!(
            r#""images": [{{"uri": "data:image/png;base64,{b64}"}}],
               "textures": [{{"source": 0}}],
               "materials": [{{
                 "alphaMode": "MASK",
                 "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}
               }}]"#
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("masked glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    assert!(scene.has_cutouts());
    let toward = v3(0.0, 1.0, 0.0);
    let left = scene
        .intersect(v3(-0.5, -3.0, 0.0), toward)
        .expect("opaque half");
    assert!(approx(left.t, 3.0, 1e-4), "{}", left.t);
    assert!(
        scene.intersect(v3(0.5, -3.0, 0.0), toward).is_none(),
        "the transparent half is not there"
    );
}

/// The hit in the middle of [`textured_square`], seen from the front.
fn hit_square(json: &str) -> rust_motion_raytrace::scene::Hit {
    let asset = load_gltf_json(json).expect("glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    scene
        .intersect(v3(0.1, -3.0, 0.1), v3(0.0, 1.0, 0.0))
        .expect("hit the square")
}

/// One 1x1 image as texture 0.
fn one_texel(rgba: [u8; 4]) -> String {
    let png = encode_png_rgba8(1, 1, &rgba);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    format!(
        r#""images": [{{"uri": "data:image/png;base64,{b64}"}}], "textures": [{{"source": 0}}]"#
    )
}

#[test]
fn the_default_base_colour_factor_is_white() {
    let json = textured_square(r#""materials": [{}]"#, "");
    let base = hit_square(&json).material.base;
    assert!(approx(base.x, 1.0, 1e-6), "{base:?}");
    assert!(approx(base.y, 1.0, 1e-6), "{base:?}");
    assert!(approx(base.z, 1.0, 1e-6), "{base:?}");
}

#[test]
fn metallic_and_roughness_factors_scale_their_texture() {
    // Roughness 0.8 in green, metallic 1.0 in blue.
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{"pbrMetallicRoughness": {{
                 "metallicFactor": 0.25,
                 "roughnessFactor": 0.5,
                 "metallicRoughnessTexture": {{"index": 0}}
               }}}}]"#,
            one_texel([0, 204, 255, 255])
        ),
        "",
    );
    let material = hit_square(&json).material;
    assert!(approx(material.roughness, 0.4, 1e-3), "{material:?}");
    assert!(approx(material.metallic, 0.25, 1e-3), "{material:?}");
    let lowered = load_gltf_json(&json).expect("loads").materials[0]
        .graph
        .lower_principled()
        .expect("lowers for GPU");
    assert!(approx(lowered.roughness, 0.5, 1e-6));
    assert!(approx(lowered.metallic, 0.25, 1e-6));
    assert_eq!(lowered.metallic_roughness_tex, Some(0));
}

/// The factors must reach the shaders: a texture that says "rough metal" under factors that say
/// "smooth dielectric" renders nothing like the texture alone.
#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_apply_metallic_roughness_factors() {
    use rust_motion_raytrace::{TraceBackend, Tracer};

    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{"pbrMetallicRoughness": {{
                 "baseColorFactor": [0.8, 0.1, 0.1, 1.0],
                 "metallicFactor": 0.0,
                 "roughnessFactor": 0.1,
                 "metallicRoughnessTexture": {{"index": 0}}
               }}}}]"#,
            one_texel([0, 255, 255, 255])
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let cam = asset.default_camera();
    let settings = Settings {
        width: 48,
        height: 48,
        spp: 128,
        noise: 0.0,
        depth: 4,
        seed: 7,
        multi_ggx: false,
        shadow_terminator: 0.0,
    };
    let art = rust_motion_raytrace::Artwork {
        scene,
        camera: cam,
        grade: rust_motion_raytrace::Grade {
            exposure: 1.0,
            bloom: 0.0,
            vignette: 0.0,
            saturation: 1.0,
            tonemap: ToneMap::Standard,
        },
        width: 48,
        height: 48,
        seed: 7,
    };
    let cpu = Tracer::new(TraceBackend::Cpu)
        .expect("cpu")
        .render(&art, &settings, false)
        .expect("renders");
    for backend in [TraceBackend::GpuBvh, TraceBackend::MetalRt] {
        let Ok(mut tracer) = Tracer::new(backend) else {
            continue;
        };
        let gpu = tracer.render(&art, &settings, false).expect("renders");
        let (mae, _) = mae_and_psnr(&cpu, &gpu);
        eprintln!("factor scene {backend:?} vs CPU: MAE={mae:.4}");
        assert!(mae < 0.012, "{backend:?} diverged: MAE={mae:.4}");
    }
}
