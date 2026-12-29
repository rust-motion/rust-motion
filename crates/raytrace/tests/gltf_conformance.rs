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
use rust_motion_raytrace::{
    apply_skinning, load_gltf_json, render, v3, AlphaMode, Camera, Environment, Falloff, Ground,
    Light, Settings, SkinVertex, V3,
};
#[cfg(feature = "gpu")]
use rust_motion_raytrace::{
    develop, MaterialGraph, MaterialNode, MeshData, SceneBuilder, Softbox, ToneMap,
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
        caustics: false,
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
        caustics: false,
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
    textured_square_with_nodes(materials, extra, r#"[{"mesh": 0}]"#)
}

/// [`textured_square`] with its own nodes, of which node 0 is in the scene.
fn textured_square_with_nodes(materials: &str, extra: &str, nodes: &str) -> String {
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
          "nodes": {nodes},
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

/// Renders the asset's default view on the CPU and on every GPU backend that starts, and
/// compares the pictures, which it returns.
#[cfg(feature = "gpu")]
fn assert_gpu_matches_cpu(json: &str, max_mae: f64) -> Vec<Vec<u8>> {
    use rust_motion_raytrace::{TraceBackend, Tracer};

    let asset = load_gltf_json(json).expect("loads");
    let art = rust_motion_raytrace::Artwork {
        scene: asset.build_scene(None, 0.0).expect("scene builds"),
        camera: asset.default_camera(),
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
    let settings = Settings {
        width: 48,
        height: 48,
        spp: 128,
        noise: 0.0,
        depth: 4,
        seed: 7,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let cpu = Tracer::new(TraceBackend::Cpu)
        .expect("cpu")
        .render(&art, &settings, false)
        .expect("renders");
    let mut pictures = vec![cpu];
    for backend in [TraceBackend::GpuBvh, TraceBackend::MetalRt] {
        let Ok(mut tracer) = Tracer::new(backend) else {
            continue;
        };
        let gpu = match tracer.render(&art, &settings, false) {
            Ok(picture) => picture,
            // The Windows software adapter refuses glass, environment maps and cutouts.
            Err(error) if error.contains("(WARP)") => {
                println!("SKIPPED {backend:?}: {error}");
                continue;
            }
            Err(error) => panic!("{backend:?}: {error}"),
        };
        let (mae, _) = mae_and_psnr(&pictures[0], &gpu);
        eprintln!("{backend:?} vs CPU: MAE={mae:.4}");
        assert!(mae < max_mae, "{backend:?} diverged: MAE={mae:.4}");
        pictures.push(gpu);
    }
    pictures
}

/// The factors must reach the shaders: a texture that says "rough metal" under factors that say
/// "smooth dielectric" renders nothing like the texture alone.
#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_apply_metallic_roughness_factors() {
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
    assert_gpu_matches_cpu(&json, 0.012);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_draw_unlit_and_strongly_emissive_materials() {
    let unlit = textured_square(
        &format!(
            r#"{}, "materials": [{{
                 "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}},
                 "extensions": {{"KHR_materials_unlit": {{}}}}
               }}]"#,
            one_texel([255, 188, 0, 255])
        ),
        "",
    );
    // The colour of an unlit surface does not depend on light or chance, so every backend
    // develops exactly it.
    for picture in assert_gpu_matches_cpu(&unlit, 0.012) {
        let centre = &picture[(24 * 48 + 24) * 3..][..3];
        for (got, want) in centre.iter().zip([255_u8, 188, 0]) {
            assert!(got.abs_diff(want) <= 1, "{centre:?}");
        }
    }
    let emissive = textured_square(
        r#""materials": [{
            "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0]},
            "emissiveFactor": [1.0, 0.5, 0.25],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 0.75}}
          }]"#,
        "",
    );
    assert_gpu_matches_cpu(&emissive, 0.012);
}

#[test]
fn emissive_strength_multiplies_the_emission_and_may_exceed_one() {
    let json = textured_square(
        r#""materials": [{
            "emissiveFactor": [1.0, 0.5, 0.25],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}}
          }]"#,
        r#""extensionsRequired": ["KHR_materials_emissive_strength"],"#,
    );
    let emission = hit_square(&json).emission;
    assert!(approx(emission.x, 6.0, 1e-5), "{emission:?}");
    assert!(approx(emission.y, 3.0, 1e-5), "{emission:?}");
    assert!(approx(emission.z, 1.5, 1e-5), "{emission:?}");
}

#[test]
fn an_unlit_material_shows_its_base_colour_and_nothing_else() {
    // Unlit shows base colour times texture, whatever the PBR fields and the lights say.
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{
                 "emissiveFactor": [1.0, 1.0, 1.0],
                 "pbrMetallicRoughness": {{
                   "baseColorFactor": [0.5, 1.0, 1.0, 1.0],
                   "baseColorTexture": {{"index": 0}},
                   "metallicFactor": 1.0
                 }},
                 "extensions": {{
                   "KHR_materials_unlit": {{}},
                   "KHR_materials_emissive_strength": {{"emissiveStrength": 9.0}}
                 }}
               }}]"#,
            one_texel([255, 188, 0, 255])
        ),
        r#""extensionsRequired": ["KHR_materials_unlit"],"#,
    );
    let hit = hit_square(&json);
    assert!(hit.material.unlit);
    assert!(approx(hit.material.base.x, 0.5, 1e-5), "{:?}", hit.material);
    assert!(
        approx(hit.material.base.y, 0.5029, 2e-3),
        "{:?}",
        hit.material
    );
    assert!(approx(hit.material.base.z, 0.0, 1e-5), "{:?}", hit.material);
    assert_eq!(hit.emission, V3::ZERO);

    // Rendered, the picture is the colour itself: not the lit, rough metal it would be.
    let asset = load_gltf_json(&json).expect("loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let settings = Settings {
        width: 1,
        height: 1,
        spp: 16,
        noise: 0.0,
        depth: 3,
        seed: 3,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let camera = rust_motion_raytrace::Camera {
        eye: v3(0.0, -3.0, 0.0),
        target: V3::ZERO,
        up: v3(0.0, 0.0, 1.0),
        fov: 10.0,
        aperture: 0.0,
        focus: 3.0,
    };
    let (linear, _) = render(&scene, &camera, &settings);
    assert!(approx(linear[0].x, 0.5, 1e-3), "{:?}", linear[0]);
    assert!(approx(linear[0].y, 0.5029, 3e-3), "{:?}", linear[0]);
}

/// glTF normal maps are +Y up: green above the middle tilts the normal toward the top of the
/// image (v = 0), with the tangents of the file or with computed ones.
#[test]
fn a_computed_tangent_frame_keeps_the_green_channel_up() {
    // A normal tilted 45 degrees toward the top of the image.
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{"normalTexture": {{"index": 0}}}}]"#,
            one_texel([128, 218, 218, 255])
        ),
        "",
    );
    let hit = hit_square(&json);
    // The top of the square is +z in scene space.
    assert!(approx(hit.ns.z, 0.707, 0.02), "{:?}", hit.ns);
}

/// An image of four solid quarters as texture 0: red and green on top, blue and white below.
fn four_colours() -> String {
    let texels: Vec<u8> = (0..64)
        .flat_map(|i| match (i % 8 >= 4, i / 8 >= 4) {
            (false, false) => [255, 0, 0, 255],
            (true, false) => [0, 255, 0, 255],
            (false, true) => [0, 0, 255, 255],
            (true, true) => [255, 255, 255, 255],
        })
        .collect();
    let png = encode_png_rgba8(8, 8, &texels);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    format!(
        r#""images": [{{"uri": "data:image/png;base64,{b64}"}}], "textures": [{{"source": 0}}]"#
    )
}

/// The base colour at the middle of the top left quarter of the square, where the texture
/// coordinates are (0.25, 0.25), with `transform` on the base colour texture.
fn colour_at_top_left(transform: &str) -> [f32; 3] {
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{
                 "index": 0, "extensions": {{"KHR_texture_transform": {transform}}}
               }}}}}}]"#,
            four_colours()
        ),
        r#""extensionsRequired": ["KHR_texture_transform"],"#,
    );
    let asset = load_gltf_json(&json).expect("glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let base = scene
        .intersect(v3(-0.5, -3.0, 0.5), v3(0.0, 1.0, 0.0))
        .expect("hit the square")
        .material
        .base;
    [base.x, base.y, base.z]
}

fn assert_colour(got: [f32; 3], want: [f32; 3]) {
    for (g, w) in got.iter().zip(want) {
        assert!(approx(*g, w, 1e-3), "got {got:?}, want {want:?}");
    }
}

#[test]
fn texture_transform_scales_turns_and_then_moves_the_coordinates() {
    assert_colour(colour_at_top_left("{}"), [1.0, 0.0, 0.0]);
    assert_colour(
        colour_at_top_left(r#"{"offset": [0.5, 0.0]}"#),
        [0.0, 1.0, 0.0],
    );
    // A quarter turn counter-clockwise on the image takes (u, v) to (v, -u).
    assert_colour(
        colour_at_top_left(r#"{"rotation": 1.5707963}"#),
        [0.0, 0.0, 1.0],
    );
    assert_colour(
        colour_at_top_left(r#"{"scale": [3.0, 1.0], "rotation": 1.5707963, "offset": [0.5, 0.0]}"#),
        [0.0, 1.0, 0.0],
    );
}

#[test]
fn every_texture_slot_and_the_cutout_keep_their_own_transform() {
    let slot = |offset: f32| {
        format!(
            r#"{{"index": 0, "extensions": {{"KHR_texture_transform": {{"offset": [{offset}, 0.0]}}}}}}"#
        )
    };
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{
                 "alphaMode": "MASK",
                 "pbrMetallicRoughness": {{
                   "baseColorTexture": {}, "metallicRoughnessTexture": {}
                 }},
                 "normalTexture": {}, "emissiveTexture": {}, "emissiveFactor": [1.0, 1.0, 1.0]
               }}]"#,
            four_colours(),
            slot(0.1),
            slot(0.2),
            slot(0.3),
            slot(0.4)
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("glTF loads");
    let graph = &asset.materials[0].graph;
    let lowered = graph.lower_principled().expect("lowers for GPU");
    let offsets = lowered.uv_transforms.map(|t| t.offset[0]);
    assert_eq!(offsets, [0.1, 0.2, 0.3, 0.4]);
    assert_eq!(graph.cutout.expect("mask").transform.offset, [0.1, 0.0]);
}

#[test]
fn a_cutout_follows_the_texture_transform() {
    // Opaque on the left, transparent on the right.
    let png = encode_png_rgba8(2, 1, &[255, 255, 255, 255, 255, 255, 255, 0]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let json = textured_square(
        &format!(
            r#""images": [{{"uri": "data:image/png;base64,{b64}"}}],
               "textures": [{{"source": 0}}],
               "materials": [{{
                 "alphaMode": "MASK",
                 "pbrMetallicRoughness": {{"baseColorTexture": {{
                   "index": 0,
                   "extensions": {{"KHR_texture_transform": {{"offset": [0.5, 0.0]}}}}
                 }}}}
               }}]"#
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let toward = v3(0.0, 1.0, 0.0);
    assert!(scene.intersect(v3(-0.5, -3.0, 0.0), toward).is_none());
    assert!(scene.intersect(v3(0.5, -3.0, 0.0), toward).is_some());
}

/// Turning a normal map turns the directions it stores with it.
#[test]
fn a_turned_normal_map_turns_its_normals() {
    // A normal tilted toward the top of the image, turned a quarter.
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{"normalTexture": {{
                 "index": 0,
                 "extensions": {{"KHR_texture_transform": {{"rotation": 1.5707963}}}}
               }}}}]"#,
            one_texel([128, 218, 218, 255])
        ),
        "",
    );
    let hit = hit_square(&json);
    // The image turned counter-clockwise in texture coordinates, so its top now points along
    // +u, which is +x here.
    assert!(approx(hit.ns.x, 0.707, 0.02), "{:?}", hit.ns);
    assert!(approx(hit.ns.z, 0.0, 0.02), "{:?}", hit.ns);
}

#[test]
fn a_texture_transform_can_move_a_texture_to_the_second_coordinate_set() {
    let materials = format!(
        r#"{}, "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{
             "index": 0, "extensions": {{"KHR_texture_transform": {{"texCoord": 1}}}}
           }}}}}}]"#,
        red_and_blue()
    );
    let json = attributed_square(
        &materials,
        r#""extensionsRequired": ["KHR_texture_transform"],"#,
        Some(AT_THE_SECOND_TEXEL),
        None,
    );
    let base = hit_square(&json).material.base;
    assert_colour([base.x, base.y, base.z], [0.0, 0.0, 1.0]);
}

#[test]
fn a_texture_transform_on_a_third_coordinate_set_is_refused_when_required_and_skipped_when_not() {
    let materials = format!(
        r#"{}, "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{
             "index": 0,
             "extensions": {{"KHR_texture_transform": {{"offset": [0.5, 0.0], "texCoord": 2}}}}
           }}}}}}]"#,
        four_colours()
    );
    let required = textured_square(
        &materials,
        r#""extensionsRequired": ["KHR_texture_transform"],"#,
    );
    let error = load_gltf_json(&required).expect_err("TEXCOORD_2 is not read");
    assert!(error.to_string().contains("texCoord"), "{error}");

    let asset = load_gltf_json(&textured_square(&materials, "")).expect("skipped");
    let lowered = asset.materials[0].graph.lower_principled().expect("lowers");
    assert_eq!(lowered.uv_transforms[0].offset, [0.0, 0.0]);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_apply_texture_transforms() {
    let slot = |transform: &str| {
        format!(r#"{{"index": 0, "extensions": {{"KHR_texture_transform": {transform}}}}}"#)
    };
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{
                 "pbrMetallicRoughness": {{
                   "baseColorTexture": {}, "metallicFactor": 0.0
                 }},
                 "normalTexture": {}
               }}]"#,
            four_colours(),
            slot(r#"{"offset": [0.25, 0.5], "rotation": 0.6, "scale": [1.5, -0.75]}"#),
            slot(r#"{"rotation": 1.1, "scale": [2.0, -2.0]}"#)
        ),
        "",
    );
    assert_gpu_matches_cpu(&json, 0.012);
}

/// A file with only nodes, carrying the lights of `KHR_lights_punctual`.
fn lit_nodes(lights: &str, nodes: &str) -> String {
    format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "extensionsUsed": ["KHR_lights_punctual"],
          "extensionsRequired": ["KHR_lights_punctual"],
          "extensions": {{"KHR_lights_punctual": {{"lights": {lights}}}}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": {nodes}
        }}"#
    )
}

fn lights_of(json: &str) -> Vec<Light> {
    load_gltf_json(json)
        .expect("glTF loads")
        .build_scene(None, 0.0)
        .expect("scene builds")
        .lights
}

fn close(a: V3, b: [f32; 3]) -> bool {
    approx(a.x, b[0], 1e-5) && approx(a.y, b[1], 1e-5) && approx(a.z, b[2], 1e-5)
}

/// Units: candela and lux divided by 683, the photometric constant that Blender's exporter and
/// importer use.
#[test]
fn punctual_lights_take_their_place_from_their_node() {
    // The root is turned -90 degrees about x, so local -z points down (glTF -y).
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let json = lit_nodes(
        r#"[
          {"type": "directional", "intensity": 683.0, "color": [1.0, 0.5, 0.25]},
          {"type": "point", "intensity": 1366.0, "range": 7.0},
          {"type": "spot", "intensity": 683.0,
           "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.5}},
          {"type": "spot", "intensity": 683.0, "spot": {}}
        ]"#,
        &format!(
            r#"[
              {{"children": [1, 2, 3, 4]}},
              {{"rotation": [-{s}, 0.0, 0.0, {s}], "extensions": {{"KHR_lights_punctual": {{"light": 0}}}}}},
              {{"translation": [1.0, 2.0, 3.0], "extensions": {{"KHR_lights_punctual": {{"light": 1}}}}}},
              {{"translation": [0.0, 4.0, 0.0], "rotation": [-{s}, 0.0, 0.0, {s}],
                "scale": [2.0, 2.0, 2.0], "extensions": {{"KHR_lights_punctual": {{"light": 2}}}}}},
              {{"extensions": {{"KHR_lights_punctual": {{"light": 3}}}}}}
            ]"#
        ),
    );
    let lights = lights_of(&json);
    assert_eq!(lights.len(), 4);
    let mut checked = 0;
    for light in lights {
        match light {
            Light::Directional {
                toward,
                irradiance,
                angle,
            } => {
                // Light travels down (-z in scene space), so it is toward +z.
                assert!(close(toward, [0.0, 0.0, 1.0]), "{toward:?}");
                assert!(close(irradiance, [1.0, 0.5, 0.25]), "{irradiance:?}");
                assert_eq!(angle, 0.0);
                checked += 1;
            }
            Light::Point {
                position,
                intensity,
                radius,
                falloff,
            } => {
                // glTF (1, 2, 3) is (1, -3, 2) in the scene.
                assert!(close(position, [1.0, -3.0, 2.0]), "{position:?}");
                assert!(close(intensity, [2.0; 3]), "{intensity:?}");
                assert_eq!(radius, 0.0);
                assert_eq!(falloff, Falloff::InverseSquare { range: Some(7.0) });
                checked += 1;
            }
            Light::Spot {
                position,
                direction,
                cos_inner,
                cos_outer,
                falloff,
                ..
            } => {
                assert_eq!(falloff, Falloff::InverseSquare { range: None });
                if approx(cos_outer, 0.5_f32.cos(), 1e-5) {
                    assert!(approx(cos_inner, 0.2_f32.cos(), 1e-5));
                    // Neither the scale nor the parent turns the cone anywhere else.
                    assert!(close(position, [0.0, 0.0, 4.0]), "{position:?}");
                    assert!(close(direction, [0.0, 0.0, -1.0]), "{direction:?}");
                } else {
                    // The defaults: a hard inner angle of 0 and 45 degrees outside.
                    assert!(approx(cos_inner, 1.0, 1e-6));
                    assert!(approx(cos_outer, std::f32::consts::FRAC_PI_4.cos(), 1e-5));
                    // Unturned, -z in glTF is +y in the scene.
                    assert!(close(direction, [0.0, 1.0, 0.0]), "{direction:?}");
                }
                checked += 1;
            }
            Light::Area { .. } => panic!("glTF has no area lights"),
        }
    }
    assert_eq!(checked, 4);
}

#[test]
fn only_lights_of_reachable_nodes_are_lit() {
    let json = lit_nodes(
        r#"[{"type": "point"}]"#,
        r#"[{}, {"extensions": {"KHR_lights_punctual": {"light": 0}}}]"#,
    );
    assert!(lights_of(&json).is_empty());
}

#[test]
fn malformed_punctual_lights_are_refused() {
    let node = r#"[{"extensions": {"KHR_lights_punctual": {"light": 0}}}]"#;
    for (lights, message) in [
        (r#"[]"#, "missing light"),
        (r#"[{"type": "laser"}]"#, "type"),
        (r#"[{"type": "spot"}]"#, "spot"),
        (
            r#"[{"type": "spot", "spot": {"innerConeAngle": 0.6, "outerConeAngle": 0.5}}]"#,
            "cone",
        ),
        (r#"[{"type": "point", "range": 0.0}]"#, "range"),
        (r#"[{"type": "point", "intensity": -1.0}]"#, "intensity"),
    ] {
        let error = load_gltf_json(&lit_nodes(lights, node)).expect_err(lights);
        assert!(error.to_string().contains(message), "{lights}: {error}");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_light_the_scene_with_punctual_lights() {
    // A spot above the square's face, pointing at it, and a warm point light beside it.
    let json = textured_square_with_nodes(
        r#""materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0}}]"#,
        r#""extensions": {"KHR_lights_punctual": {"lights": [
             {"type": "spot", "intensity": 2000.0,
              "spot": {"innerConeAngle": 0.3, "outerConeAngle": 0.6}},
             {"type": "point", "intensity": 700.0, "color": [1.0, 0.4, 0.1], "range": 4.0}
           ]}},"#,
        r#"[{"mesh": 0, "children": [1, 2]},
            {"translation": [0.3, 0.2, 1.5], "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"translation": [-1.2, 0.0, 0.5], "extensions": {"KHR_lights_punctual": {"light": 1}}}]"#,
    );
    let pictures = assert_gpu_matches_cpu(&json, 0.012);
    // The lights are there: without them the picture is darker.
    let dark = textured_square(
        r#""materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0}}]"#,
        "",
    );
    let unlit_mean = |rgb: &[u8]| rgb.iter().map(|&v| f64::from(v)).sum::<f64>() / rgb.len() as f64;
    let without = assert_gpu_matches_cpu(&dark, 0.012);
    assert!(unlit_mean(&pictures[0]) > unlit_mean(&without[0]) + 3.0);
}

/// Models ship 4K textures: DamagedHelmet alone has five 2048x2048 images.
#[test]
fn a_4096_square_texture_loads() {
    let png = encode_png_rgba8(4096, 4096, &vec![128; 4096 * 4096 * 4]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let json = textured_square(
        &format!(
            r#""images": [{{"uri": "data:image/png;base64,{b64}"}}],
               "textures": [{{"source": 0}}],
               "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}}]"#
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("a 4K texture fits");
    assert_eq!(asset.textures[0].width, 4096);
}

/// Textures past wgpu's default storage binding (128 MiB) still render, or are refused by name
/// on an adapter that cannot bind them.
#[cfg(feature = "gpu")]
#[test]
fn gpu_bvh_binds_textures_larger_than_the_default_limit() {
    use rust_motion_raytrace::{TraceBackend, Tracer};

    let png = encode_png_rgba8(3000, 3000, &vec![200; 3000 * 3000 * 4]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let json = textured_square(
        &format!(
            r#""images": [{{"uri": "data:image/png;base64,{b64}"}}],
               "textures": [{{"source": 0}}],
               "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}}]"#
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("loads");
    let art = rust_motion_raytrace::Artwork {
        scene: asset.build_scene(None, 0.0).expect("scene builds"),
        camera: asset.default_camera(),
        grade: rust_motion_raytrace::Grade {
            exposure: 1.0,
            bloom: 0.0,
            vignette: 0.0,
            saturation: 1.0,
            tonemap: ToneMap::Standard,
        },
        width: 16,
        height: 16,
        seed: 1,
    };
    let settings = Settings {
        width: 16,
        height: 16,
        spp: 4,
        noise: 0.0,
        depth: 2,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let Ok(mut tracer) = Tracer::new(TraceBackend::GpuBvh) else {
        return;
    };
    match tracer.render(&art, &settings, false) {
        Ok(picture) => assert_eq!(picture.len(), 16 * 16 * 3),
        Err(error) => assert!(error.contains("binding"), "{error}"),
    }
}

/// The ground colour at `(x, y)` times `scale`, under the square scaled by `scale`.
fn ground_base(scale: f32, x: f32, y: f32) -> V3 {
    let nodes = format!(r#"[{{"mesh": 0, "scale": [{scale}, {scale}, {scale}]}}]"#);
    let json = textured_square_with_nodes(r#""materials": [{}]"#, "", &nodes);
    load_gltf_json(&json)
        .expect("loads")
        .build_scene(None, 0.0)
        .expect("scene builds")
        .intersect(v3(x, y, 10.0) * scale, v3(0.0, 0.0, -1.0))
        .expect("hit the ground")
        .material
        .base
}

#[test]
fn the_ground_looks_the_same_under_a_model_of_any_size() {
    for (x, y) in [(-2.0, -1.0), (0.5, -1.5), (2.0, 2.0)] {
        let one = ground_base(1.0, x, y);
        for scale in [0.01, 100.0] {
            let other = ground_base(scale, x, y);
            assert!(
                (one - other).len() < 1e-4,
                "at ({x}, {y}), scale {scale}: {one:?} against {other:?}"
            );
        }
    }
}

#[test]
fn the_default_view_is_as_close_to_a_small_model_as_to_a_large_one() {
    // A square 2 cm across.
    let camera = |scale: f32| {
        let nodes = format!(r#"[{{"mesh": 0, "scale": [{scale}, {scale}, {scale}]}}]"#);
        let json = textured_square_with_nodes(r#""materials": [{}]"#, "", &nodes);
        load_gltf_json(&json).expect("loads").default_camera()
    };
    let (one, small) = (camera(1.0), camera(0.01));
    let (from_one, from_small) = (one.eye - one.target, small.eye - small.target);
    assert!(
        (from_one * 0.01 - from_small).len() < 1e-5,
        "{from_small:?} against {from_one:?}"
    );
}

#[test]
fn a_spot_light_may_have_a_hard_edge() {
    let json = lit_nodes(
        r#"[{"type": "spot", "spot": {"innerConeAngle": 0.5, "outerConeAngle": 0.5}}]"#,
        r#"[{"extensions": {"KHR_lights_punctual": {"light": 0}}}]"#,
    );
    assert_eq!(lights_of(&json).len(), 1);
}

#[test]
fn a_skin_cannot_list_more_joints_than_there_can_be_nodes() {
    let joints = vec!["0"; 16_385].join(",");
    let json = format!(
        r#"{{"asset": {{"version": "2.0"}}, "nodes": [{{}}], "skins": [{{"joints": [{joints}]}}]}}"#
    );
    let error = load_gltf_json(&json).expect_err("too many joints");
    assert!(error.to_string().contains("joint"), "{error}");
}

/// A 2x2 square, standing up, that rises 3 units in one second.
fn rising_square() -> String {
    let mut bin = Vec::new();
    for f in [
        -1.0_f32, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u16, 1, 2, 0, 2, 3] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    for f in [0.0_f32, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}],
          "animations": [{{
            "channels": [{{"sampler": 0, "target": {{"node": 0, "path": "translation"}}}}],
            "samplers": [{{"input": 2, "output": 3}}]
          }}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": 48, "byteLength": 12}},
            {{"buffer": 0, "byteOffset": 60, "byteLength": 8}},
            {{"buffer": 0, "byteOffset": 68, "byteLength": 24}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}},
            {{"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR"}},
            {{"bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC3"}}
          ]
        }}"#,
        bin.len()
    )
}

#[test]
fn the_ground_stays_put_while_a_model_animates() {
    let asset = load_gltf_json(&rising_square()).expect("loads");
    for time in [0.0, 0.5] {
        let scene = asset.build_scene(Some(0), time).expect("scene builds");
        assert!(
            approx(scene.ground.z, -1.0, 1e-6),
            "at {time} s: {}",
            scene.ground.z
        );
    }
}

/// The bytes of a `COLOR_0` accessor, one element per corner of the square.
struct Colours {
    bytes: Vec<u8>,
    component: u32,
    kind: &'static str,
}

impl Colours {
    fn floats(corners: [[f32; 3]; 4]) -> Self {
        Self {
            bytes: corners
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            component: 5126,
            kind: "VEC3",
        }
    }

    fn bytes(corners: [[u8; 4]; 4]) -> Self {
        Self {
            bytes: corners.concat(),
            component: 5121,
            kind: "VEC4",
        }
    }

    fn shorts(corners: [[u16; 4]; 4]) -> Self {
        Self {
            bytes: corners
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            component: 5123,
            kind: "VEC4",
        }
    }
}

/// [`textured_square`] with a second set of texture coordinates, vertex colours, or both. The
/// corners are bottom left, bottom right, top right, top left.
fn attributed_square(
    materials: &str,
    extra: &str,
    uv1: Option<[[f32; 2]; 4]>,
    colours: Option<Colours>,
) -> String {
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut add = |data: &[u8], component: u32, count: u32, kind: &str, normalized: bool| {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        views.push(format!(
            r#"{{"buffer": 0, "byteOffset": {}, "byteLength": {}}}"#,
            bin.len(),
            data.len()
        ));
        accessors.push(format!(
            r#"{{"bufferView": {}, "componentType": {component}, "count": {count},
                 "type": "{kind}", "normalized": {normalized}}}"#,
            views.len() - 1
        ));
        bin.extend_from_slice(data);
        accessors.len() - 1
    };
    let floats =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let positions = [
        -1.0_f32, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
    ];
    add(&floats(&positions), 5126, 4, "VEC3", false);
    let uv0 = [0.0_f32, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    add(&floats(&uv0), 5126, 4, "VEC2", false);
    let indices: Vec<u8> = [0_u16, 1, 2, 0, 2, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    add(&indices, 5123, 6, "SCALAR", false);
    let mut attributes = r#""POSITION": 0, "TEXCOORD_0": 1"#.to_owned();
    if let Some(uv1) = uv1 {
        let at = add(&floats(uv1.as_flattened()), 5126, 4, "VEC2", false);
        attributes += &format!(r#", "TEXCOORD_1": {at}"#);
    }
    if let Some(colours) = colours {
        let normalized = colours.component != 5126;
        let at = add(
            &colours.bytes,
            colours.component,
            4,
            colours.kind,
            normalized,
        );
        attributes += &format!(r#", "COLOR_0": {at}"#);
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
            "attributes": {{{attributes}}}, "indices": 2, "material": 0
          }}]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [{}],
          "accessors": [{}]
        }}"#,
        bin.len(),
        views.join(","),
        accessors.join(",")
    )
}

/// A 2x1 image as texture 0: red, then blue.
fn red_and_blue() -> String {
    let png = encode_png_rgba8(2, 1, &[255, 0, 0, 255, 0, 0, 255, 255]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    format!(
        r#""images": [{{"uri": "data:image/png;base64,{b64}"}}], "textures": [{{"source": 0}}]"#
    )
}

/// Coordinates that read the second texel of a 2x1 image everywhere. One would wrap to the
/// first.
const AT_THE_SECOND_TEXEL: [[f32; 2]; 4] = [[0.9999, 0.0]; 4];

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_apply_vertex_colours_and_the_second_coordinate_set() {
    let materials = format!(
        r#"{}, "materials": [{{
             "pbrMetallicRoughness": {{
               "baseColorTexture": {{"index": 0, "texCoord": 1}}, "metallicFactor": 0.0
             }},
             "normalTexture": {{"index": 0, "texCoord": 1}}
           }}]"#,
        four_colours()
    );
    let turned = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    let colours = Colours::floats([
        [1.0, 0.3, 0.3],
        [0.3, 1.0, 0.3],
        [0.3, 0.3, 1.0],
        [1.0, 1.0, 1.0],
    ]);
    let json = attributed_square(&materials, "", Some(turned), Some(colours));
    assert_gpu_matches_cpu(&json, 0.012);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_cut_and_blend_by_the_vertex_alpha() {
    let (on, off) = ([255, 200, 100, 255], [100, 200, 255, 0]);
    for mode in ["MASK", "BLEND"] {
        let materials = format!(r#""materials": [{{"alphaMode": "{mode}"}}]"#);
        let colours = Colours::bytes([on, off, off, on]);
        let json = attributed_square(&materials, "", None, Some(colours));
        assert_gpu_matches_cpu(&json, 0.015);
    }
}

#[test]
fn a_texture_reads_the_coordinate_set_it_names() {
    let materials = format!(
        r#"{}, "materials": [{{"pbrMetallicRoughness":
             {{"baseColorTexture": {{"index": 0, "texCoord": 1}}}}}}]"#,
        red_and_blue()
    );
    let json = attributed_square(&materials, "", Some(AT_THE_SECOND_TEXEL), None);
    let base = hit_square(&json).material.base;
    assert_colour([base.x, base.y, base.z], [0.0, 0.0, 1.0]);
}

#[test]
fn each_texture_slot_reads_its_own_coordinate_set() {
    // The second texel: roughness 64/255 in green, fully metal in blue.
    let png = encode_png_rgba8(2, 1, &[0, 255, 0, 255, 0, 64, 255, 255]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    // Two textures over one image: one is read as linear values, one as sRGB colour.
    let materials = format!(
        r#""images": [{{"uri": "data:image/png;base64,{b64}"}}],
           "textures": [{{"source": 0}}, {{"source": 0}}],
           "materials": [{{
             "pbrMetallicRoughness": {{"metallicRoughnessTexture": {{"index": 0, "texCoord": 1}}}},
             "emissiveFactor": [1.0, 1.0, 1.0],
             "emissiveTexture": {{"index": 1, "texCoord": 1}}
           }}]"#
    );
    let json = attributed_square(&materials, "", Some(AT_THE_SECOND_TEXEL), None);
    let hit = hit_square(&json);
    assert!(
        approx(hit.material.roughness, 64.0 / 255.0, 1e-3),
        "{}",
        hit.material.roughness
    );
    assert!(approx(hit.material.metallic, 1.0, 1e-3));
    assert!(approx(hit.emission.z, 1.0, 1e-3), "{:?}", hit.emission);
    assert!(approx(hit.emission.y, 0.0513, 1e-3), "{:?}", hit.emission);
}

#[test]
fn a_normal_map_on_the_second_set_takes_its_tangents_from_it() {
    // A normal tilted toward +u.
    let materials = |set: u32| {
        format!(
            r#"{}, "materials": [{{"normalTexture": {{"index": 0, "texCoord": {set}}}}}]"#,
            one_texel([218, 128, 218, 255])
        )
    };
    // u runs right in the first set and up in the second.
    let up = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    let first = hit_square(&attributed_square(&materials(0), "", Some(up), None));
    assert!(
        first.ns.x > 0.5 && first.ns.z.abs() < 0.05,
        "{:?}",
        first.ns
    );
    let second = hit_square(&attributed_square(&materials(1), "", Some(up), None));
    assert!(
        second.ns.z > 0.5 && second.ns.x.abs() < 0.05,
        "{:?}",
        second.ns
    );
}

#[test]
fn a_missing_second_coordinate_set_reads_the_first() {
    let json = textured_square(
        &format!(
            r#"{}, "materials": [{{"pbrMetallicRoughness":
                 {{"baseColorTexture": {{"index": 0, "texCoord": 1}}}}}}]"#,
            four_colours()
        ),
        "",
    );
    let asset = load_gltf_json(&json).expect("glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let hit = scene
        .intersect(v3(-0.5, -3.0, 0.5), v3(0.0, 1.0, 0.0))
        .expect("hit the square");
    let base = hit.material.base;
    assert_colour([base.x, base.y, base.z], [1.0, 0.0, 0.0]);
}

#[test]
fn vertex_colours_multiply_the_base_colour() {
    let materials = r#""materials": [{"pbrMetallicRoughness":
        {"baseColorFactor": [0.8, 0.8, 0.8, 1.0]}}]"#;
    // Red at the left corners, blue at the right ones.
    let floats = Colours::floats([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ]);
    let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
    let bytes = Colours::bytes([red, blue, blue, red]);
    let (red, blue) = ([65535, 0, 0, 65535], [0, 0, 65535, 65535]);
    let shorts = Colours::shorts([red, blue, blue, red]);
    for colours in [floats, bytes, shorts] {
        let json = attributed_square(materials, "", None, Some(colours));
        // The hit is at x = 0.1, a little more than halfway to the blue side.
        let base = hit_square(&json).material.base;
        assert_colour([base.x, base.y, base.z], [0.36, 0.0, 0.44]);
    }
}

#[test]
fn vertex_alpha_joins_the_alpha_test() {
    let materials = r#""materials": [{"alphaMode": "MASK"}]"#;
    // Alpha one at the left corners and zero at the right ones.
    let (on, off) = ([255, 255, 255, 255], [255, 255, 255, 0]);
    let colours = Colours::bytes([on, off, off, on]);
    let asset =
        load_gltf_json(&attributed_square(materials, "", None, Some(colours))).expect("glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let toward = v3(0.0, 1.0, 0.0);
    assert!(scene.intersect(v3(-0.5, -3.0, 0.0), toward).is_some());
    assert!(scene.intersect(v3(0.5, -3.0, 0.0), toward).is_none());
}

#[test]
fn an_opaque_material_ignores_vertex_alpha() {
    let colours = Colours::bytes([[255, 255, 255, 0]; 4]);
    let json = attributed_square(r#""materials": [{}]"#, "", None, Some(colours));
    assert!(approx(hit_square(&json).material.base.x, 1.0, 1e-6));
}

#[test]
fn a_blended_material_covers_by_its_alpha() {
    let json = textured_square(
        r#""materials": [{"alphaMode": "BLEND",
             "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 0.25]}}]"#,
        "",
    );
    let asset = load_gltf_json(&json).expect("glTF loads");
    let lowered = asset.materials[0].graph.lower_principled().expect("lowers");
    assert_eq!(lowered.alpha_mode, AlphaMode::Blend);
    let scene = asset.build_scene(None, 0.0).expect("scene builds");
    let toward = v3(0.0, 1.0, 0.0);
    // Three quarters of the light gets past, exactly.
    let through = scene.transmittance(v3(0.1, -3.0, 0.2), toward, 10.0);
    assert!(approx(through.x, 0.75, 1e-5), "{through:?}");
    // And a quarter of the rays meet the surface.
    let rays = 4000;
    let met = (0..rays)
        .filter(|i| {
            let x = -0.9 + 1.8 * (i % 80) as f32 / 80.0;
            let z = -0.9 + 1.8 * (i / 80) as f32 / 50.0;
            scene.intersect(v3(x, -3.0, z), toward).is_some()
        })
        .count();
    let share = met as f32 / rays as f32;
    assert!((share - 0.25).abs() < 0.025, "{share}");
}

#[test]
fn the_dispersion_extension_reaches_solid_glass() {
    let glass = |volume: &str| {
        let materials = format!(
            r#""materials": [{{
                 "extensions": {{
                   "KHR_materials_transmission": {{"transmissionFactor": 1.0}},
                   "KHR_materials_dispersion": {{"dispersion": 0.4}}{volume}
                 }}
               }}]"#
        );
        let json = textured_square(
            &materials,
            r#""extensionsRequired": ["KHR_materials_dispersion"],"#,
        );
        load_gltf_json(&json).expect("glTF loads").materials[0].flat
    };
    let solid = glass(r#", "KHR_materials_volume": {"thicknessFactor": 0.2}"#);
    assert_eq!(solid.dispersion, 0.4);
    // A pane has no inside to disperse in.
    assert_eq!(glass("").dispersion, 0.0);
}

/// A closed cube of glass written as two primitives of three faces each, as a split mesh or one
/// with two materials is.
fn split_glass_cube() -> String {
    type Axis = [f32; 3];
    let (x, y, z) = ([0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]);
    let neg = |a: Axis| a.map(|v| -v);
    let faces: [(Axis, Axis, Axis); 6] = [
        (x, y, z),
        (neg(x), z, y),
        (y, z, x),
        (neg(y), x, z),
        (z, x, y),
        (neg(z), y, x),
    ];
    let mut bin = Vec::new();
    for (c, u, v) in faces {
        for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            for k in 0..3 {
                bin.extend_from_slice(&(c[k] + su * u[k] + sv * v[k]).to_le_bytes());
            }
        }
    }
    // Two index lists: the first three faces, then the other three.
    for half in [0u16, 3] {
        for face in half..half + 3 {
            for i in [0u16, 1, 2, 0, 2, 3] {
                bin.extend_from_slice(&(face * 4 + i).to_le_bytes());
            }
        }
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          "materials": [{{
            "pbrMetallicRoughness": {{"metallicFactor": 0.0, "roughnessFactor": 0.0}},
            "extensions": {{
              "KHR_materials_transmission": {{"transmissionFactor": 1.0}},
              "KHR_materials_volume": {{"thicknessFactor": 1.0}}
            }}
          }}],
          "meshes": [{{"primitives": [
            {{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}},
            {{"attributes": {{"POSITION": 0}}, "indices": 2, "material": 0}}
          ]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 288}},
            {{"buffer": 0, "byteOffset": 288, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 324, "byteLength": 36}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5123, "count": 18, "type": "SCALAR"}},
            {{"bufferView": 2, "componentType": 5123, "count": 18, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    )
}

#[test]
fn a_closed_solid_split_between_primitives_is_one_solid() {
    let asset = load_gltf_json(&split_glass_cube()).expect("loads");
    let mut scene = asset.build_scene(None, 0.0).expect("scene builds");
    scene.env = Environment::new(V3::splat(1.0), V3::splat(1.0), Vec::new());
    scene.ground = Ground::none();
    let settings = Settings {
        width: 4,
        height: 4,
        spp: 1024,
        noise: 0.0,
        depth: 6,
        seed: 1,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    };
    // From above, so that the ray enters through one primitive and leaves through the other.
    let camera = Camera {
        eye: v3(0.1, 0.05, 4.0),
        target: v3(0.1, 0.05, 0.0),
        up: v3(0.0, 1.0, 0.0),
        fov: 2.0,
        aperture: 0.0,
        focus: 4.0,
    };
    let (pixels, _) = render(&scene, &camera, &settings);
    let count = pixels.len() as f32;
    let got = pixels.into_iter().fold(V3::ZERO, |a, b| a + b) * (1.0 / count);
    // Clear glass under an even sky cannot be told from the sky.
    for channel in [got.x, got.y, got.z] {
        assert!(approx(channel, 1.0, 0.02), "got {got:?}");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_backends_match_the_cpu_on_a_split_glass_solid() {
    assert_gpu_matches_cpu(&split_glass_cube(), 0.02);
}
