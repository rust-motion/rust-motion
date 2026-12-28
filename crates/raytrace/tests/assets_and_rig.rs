//! Integration tests for 3D-05..3D-10:
//! - UV/Tangent generation on `MeshData`
//! - `TextureImage` wrap modes, bilinear filtering, sRGB conversion and normal mapping
//! - Typed `MaterialGraph` evaluation, compilation and error handling
//! - `AnimationClip` interpolation (`Step`, `Linear`, `CubicSpline`, morph weights) and `AnimationMixer`
//! - `Skeleton` FK, linear-blend skinning, morph targets, FABRIK IK and motion retargeting
//! - Pure-Rust glTF 2.0 JSON (embedded base64) and binary GLB import + ray-traced rendering

use base64::Engine as _;
use rust_motion_raytrace::{
    apply_morph_targets, apply_skinning, develop, load_glb, load_gltf_json, mat4_identity,
    mat4_transform_point, render, retarget_pose, solve_fabrik_ik, v3, AnimationClip,
    AnimationLayer, AnimationMixer, BlendMode, BoneMap, GltfError, Grade, Interpolation, Joint,
    KeyframeCurve, MaterialError, MaterialGraph, MaterialNode, MeshData, MorphTarget,
    MorphWeightCurve, Quat, Settings, Skeleton, SkinVertex, TextureImage, ToneMap, TransformTrack,
    TrsPose, WrapMode,
};
use std::collections::BTreeSet;

fn approx(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn mesh_compute_tangents_produces_orthonormal_basis() {
    let mut mesh = MeshData::default();
    let i0 = mesh.push_uv(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), [0.0, 0.0]);
    let i1 = mesh.push_uv(v3(2.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), [1.0, 0.0]);
    let i2 = mesh.push_uv(v3(0.0, 2.0, 0.0), v3(0.0, 0.0, 1.0), [0.0, 1.0]);
    mesh.tri(i0, i1, i2, 0);
    mesh.compute_tangents();

    assert_eq!(mesh.tangent.len(), 3);
    for t in &mesh.tangent {
        let tv = v3(t[0], t[1], t[2]);
        assert!(approx(tv.len(), 1.0, 1e-4), "tangent not unit: {t:?}");
        assert!(
            approx(tv.dot(v3(0.0, 0.0, 1.0)), 0.0, 1e-4),
            "tangent not orthogonal to normal: {t:?}"
        );
        assert!(approx(tv.x, 1.0, 1e-4), "expected +X tangent, got {t:?}");
        assert!(approx(t[3], 1.0, 1e-4), "expected +1 handedness, got {t:?}");
    }
}

#[test]
fn texture_wrap_modes_bilinear_and_normal_map() {
    let bytes = [
        255, 0, 0, 255, // (0, 0) red
        0, 255, 0, 255, // (1, 0) green
        0, 0, 255, 255, // (0, 1) blue
        255, 255, 255, 255, // (1, 1) white
    ];
    let mut tex = TextureImage::from_srgb_rgba8(2, 2, &bytes).expect("2x2 texture");

    // Bilinear center averages all 4 linear texels.
    let mid = tex.sample(0.5, 0.5);
    assert!(approx(mid[0], 0.5, 1e-3));
    assert!(approx(mid[1], 0.5, 1e-3));
    assert!(approx(mid[2], 0.5, 1e-3));
    assert!(approx(mid[3], 1.0, 1e-3));

    // Clamp vs Repeat vs MirroredRepeat.
    tex.wrap_u = WrapMode::ClampToEdge;
    tex.wrap_v = WrapMode::ClampToEdge;
    assert!(tex.sample(1.5, 0.0)[1] > 0.99);

    tex.wrap_u = WrapMode::Repeat;
    assert!(tex.sample(1.0, 0.0)[0] > 0.99);

    tex.wrap_u = WrapMode::MirroredRepeat;
    assert!(tex.sample(1.0, 0.0)[1] > 0.99);

    // Normal map pointing toward +X in tangent space (1, 0.5, 0.5 -> x=1, y=0, z=0).
    let nmap = TextureImage::from_linear_rgba8(1, 1, &[255, 128, 220, 255]).expect("1x1 nmap");
    let perturbed = nmap.sample_normal(0.5, 0.5, 1.0, v3(0.0, 0.0, 1.0), [1.0, 0.0, 0.0, 1.0]);
    assert!(perturbed.x > 0.5, "expected +X tilt, got {perturbed:?}");
    assert!(approx(perturbed.len(), 1.0, 1e-4));
}

#[test]
fn material_graph_evaluates_compiles_and_validates_errors() {
    let albedo = TextureImage::from_linear_rgba8(1, 1, &[255, 128, 64, 255]).expect("tex");
    let nmap = TextureImage::from_linear_rgba8(1, 1, &[255, 128, 220, 255]).expect("nmap");

    let mut g = MaterialGraph::new("coated_metal");
    let uv = g.push(MaterialNode::TexCoord);
    let tex_c = g.push(MaterialNode::ImageTexture {
        texture: 0,
        uv: Some(uv),
    });
    let tint = g.push(MaterialNode::ConstantColor(v3(0.5, 1.0, 1.0)));
    let mult = g.push(MaterialNode::MultiplyColor { a: tex_c, b: tint });
    let fres = g.push(MaterialNode::Fresnel { ior: 1.5 });
    let white = g.push(MaterialNode::ConstantColor(v3(1.0, 1.0, 1.0)));
    let mixed = g.push(MaterialNode::MixColor {
        a: mult,
        b: white,
        factor: fres,
    });
    let rough = g.push(MaterialNode::ConstantFloat(0.25));
    let metal = g.push(MaterialNode::ConstantFloat(0.6));
    let nrm = g.push(MaterialNode::NormalMap {
        texture: 1,
        strength: 0.8,
        uv: Some(uv),
    });
    let bsdf = g.push(MaterialNode::PrincipledBsdf {
        base_color: mixed,
        roughness: rough,
        metallic: Some(metal),
        emission: None,
        normal: Some(nrm),
        sheen: 0.2,
        sss: 0.1,
        sss_radius: 0.05,
        transmission: 0.0,
        ior: 1.5,
    });
    g.set_output(bsdf);

    let sample = g
        .evaluate_surface(
            [0.5, 0.5],
            v3(0.0, 0.0, 1.0),
            [1.0, 0.0, 0.0, 1.0],
            0.2,
            &[albedo.clone(), nmap.clone()],
        )
        .expect("valid graph");
    assert!(sample.normal.x > 0.3);
    assert!(approx(sample.roughness, 0.25, 1e-4));
    assert!(approx(sample.metallic, 0.6, 1e-4));
    assert!(sample.base_color.x > 0.5);

    let flat = g.compile_to_material(&[albedo, nmap]).expect("compile");
    assert!(approx(flat.roughness, 0.25, 1e-4));
    assert!(approx(flat.sheen, 0.2, 1e-4));

    // Missing output.
    let empty = MaterialGraph::new("empty");
    assert_eq!(empty.validate(0), Err(MaterialError::MissingOutput));

    // Missing texture.
    assert_eq!(g.validate(1), Err(MaterialError::MissingTexture(1)));

    // Cycle detection.
    let mut cyclic = MaterialGraph::new("cycle");
    let a = cyclic.push(MaterialNode::MultiplyColor {
        a: rust_motion_raytrace::NodeRef(0),
        b: rust_motion_raytrace::NodeRef(0),
    });
    cyclic.set_output(a);
    assert!(matches!(
        cyclic.validate(0),
        Err(MaterialError::CycleDetected(0))
    ));

    // Type mismatch on output node.
    let mut bad_out = MaterialGraph::new("bad_out");
    let f = bad_out.push(MaterialNode::ConstantFloat(0.5));
    bad_out.set_output(f);
    assert!(matches!(
        bad_out.evaluate_surface(
            [0.0, 0.0],
            v3(0.0, 0.0, 1.0),
            [1.0, 0.0, 0.0, 1.0],
            1.0,
            &[]
        ),
        Err(MaterialError::TypeMismatch { .. })
    ));
}

#[test]
fn animation_clip_interpolation_and_mixer_blending() {
    let base_clip = AnimationClip {
        name: "walk".to_string(),
        duration: 2.0,
        tracks: vec![
            TransformTrack {
                target: "hips".to_string(),
                translation: Some(KeyframeCurve {
                    times: vec![0.0, 2.0],
                    values: vec![v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 4.0)],
                    interpolation: Interpolation::Linear,
                }),
                rotation: None,
                scale: None,
                weights: Some(MorphWeightCurve {
                    times: vec![0.0, 2.0],
                    target_count: 2,
                    values: vec![0.0, 1.0, 1.0, 0.0],
                    interpolation: Interpolation::Linear,
                }),
            },
            TransformTrack {
                target: "arm".to_string(),
                translation: Some(KeyframeCurve {
                    times: vec![0.0, 2.0],
                    values: vec![v3(0.0, 0.0, 0.0), v3(2.0, 0.0, 0.0)],
                    interpolation: Interpolation::Step,
                }),
                rotation: None,
                scale: None,
                weights: None,
            },
        ],
    };

    let mid = base_clip.sample_at(1.0, false);
    assert!(approx(mid.poses["hips"].translation.z, 2.0, 1e-4));
    assert!(approx(mid.poses["arm"].translation.x, 0.0, 1e-4)); // STEP holds first key
    assert!(approx(mid.morph_weights["hips"][0], 0.5, 1e-4));
    assert!(approx(mid.morph_weights["hips"][1], 0.5, 1e-4));

    // CubicSpline curve preserves endpoints and tangent slope.
    let spline = KeyframeCurve {
        times: vec![0.0, 1.0],
        values: vec![
            v3(0.0, 0.0, 0.0),
            v3(0.0, 0.0, 0.0),
            v3(0.0, 3.0, 0.0), // key 0: p0=(0,0,0), m0=(0,3,0)
            v3(0.0, 3.0, 0.0),
            v3(0.0, 1.0, 0.0),
            v3(0.0, 0.0, 0.0), // key 1: m1=(0,3,0), p1=(0,1,0)
        ],
        interpolation: Interpolation::CubicSpline,
    };
    let s0 = spline.sample(0.0).unwrap();
    let s_half = spline.sample(0.5).unwrap();
    let s1 = spline.sample(1.0).unwrap();
    assert!(approx(s0.y, 0.0, 1e-4));
    assert!(approx(s1.y, 1.0, 1e-4));
    assert!(approx(s_half.y, 0.5, 1e-4));

    // Additive upper-body mask layer affects only `arm`, not `hips`.
    let wave = AnimationClip {
        name: "wave".to_string(),
        duration: 1.0,
        tracks: vec![
            TransformTrack {
                target: "hips".to_string(),
                translation: Some(KeyframeCurve {
                    times: vec![0.0],
                    values: vec![v3(10.0, 0.0, 0.0)],
                    interpolation: Interpolation::Linear,
                }),
                ..Default::default()
            },
            TransformTrack {
                target: "arm".to_string(),
                translation: Some(KeyframeCurve {
                    times: vec![0.0],
                    values: vec![v3(0.0, 1.0, 0.0)],
                    interpolation: Interpolation::Linear,
                }),
                ..Default::default()
            },
        ],
    };
    let mut arm_mask = BTreeSet::new();
    arm_mask.insert("arm".to_string());
    let mixer = AnimationMixer {
        layers: vec![
            AnimationLayer {
                clip: base_clip,
                weight: 1.0,
                blend_mode: BlendMode::Override,
                speed: 1.0,
                phase_offset: 0.0,
                looping: true,
                node_mask: None,
            },
            AnimationLayer {
                clip: wave,
                weight: 0.5,
                blend_mode: BlendMode::Additive,
                speed: 1.0,
                phase_offset: 0.0,
                looping: true,
                node_mask: Some(arm_mask),
            },
        ],
    };
    let blended = mixer.evaluate(1.0);
    assert!(approx(blended.poses["hips"].translation.x, 0.0, 1e-4));
    assert!(approx(blended.poses["hips"].translation.z, 2.0, 1e-4));
    assert!(approx(blended.poses["arm"].translation.y, 0.5, 1e-4));
}

#[test]
fn skeleton_skinning_morph_fabrik_ik_and_retargeting() {
    let skel = Skeleton {
        joints: vec![
            Joint {
                name: "root".to_string(),
                parent: None,
                local_rest: TrsPose::IDENTITY,
                inverse_bind: mat4_identity(),
            },
            Joint {
                name: "child".to_string(),
                parent: Some(0),
                local_rest: TrsPose {
                    translation: v3(0.0, 1.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: v3(1.0, 1.0, 1.0),
                },
                inverse_bind: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
                ],
            },
        ],
    };
    let posed = vec![
        TrsPose {
            translation: v3(0.0, 0.0, 0.0),
            rotation: Quat::from_axis_angle(v3(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2),
            scale: v3(1.0, 1.0, 1.0),
        },
        skel.joints[1].local_rest,
    ];
    let globals = skel.evaluate_fk(&posed);
    let child_world = mat4_transform_point(&globals[1], v3(0.0, 0.0, 0.0));
    assert!(approx(child_world.x, -1.0, 1e-4));
    assert!(approx(child_world.y, 0.0, 1e-4));

    let skin_mats = skel.skinning_matrices(&posed);
    let (sp, sn) = apply_skinning(
        &[v3(0.0, 1.0, 0.0)],
        &[v3(1.0, 0.0, 0.0)],
        &[SkinVertex {
            joints: [1, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }],
        &skin_mats,
    );
    assert!(approx(sp[0].x, -1.0, 1e-4));
    assert!(approx(sn[0].y, 1.0, 1e-4));

    // Morph targets blend deltas before skinning.
    let (mp, _) = apply_morph_targets(
        &[v3(0.0, 0.0, 0.0)],
        &[v3(0.0, 1.0, 0.0)],
        &[MorphTarget {
            name: "tall".to_string(),
            pos_deltas: vec![v3(0.0, 2.0, 0.0)],
            nrm_deltas: vec![],
        }],
        &[0.5],
    );
    assert!(approx(mp[0].y, 1.0, 1e-4));

    // FABRIK IK reaches reachable target and preserves segment lengths.
    let chain = [v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(2.0, 0.0, 0.0)];
    let target = v3(1.0, 1.0, 0.0);
    let sol = solve_fabrik_ik(&chain, target, 1e-3, 32);
    assert!(sol.error <= 1e-2, "IK error too high: {}", sol.error);
    assert!(approx((sol.positions[0] - chain[0]).len(), 0.0, 1e-4));
    assert!(approx(
        (sol.positions[1] - sol.positions[0]).len(),
        1.0,
        1e-4
    ));
    assert!(approx(
        (sol.positions[2] - sol.positions[1]).len(),
        1.0,
        1e-4
    ));

    // Unreachable target stretches straight toward target while preserving total length.
    let far = solve_fabrik_ik(&chain, v3(10.0, 0.0, 0.0), 1e-3, 32);
    assert!(approx(far.positions[2].x, 2.0, 1e-4));
    assert!(approx(far.error, 8.0, 1e-4));

    // Retargeting transfers rotation delta onto differently named/scaled target skeleton.
    let target_skel = Skeleton {
        joints: vec![
            Joint {
                name: "pelvis".to_string(),
                parent: None,
                local_rest: TrsPose::IDENTITY,
                inverse_bind: mat4_identity(),
            },
            Joint {
                name: "spine".to_string(),
                parent: Some(0),
                local_rest: TrsPose {
                    translation: v3(0.0, 2.5, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: v3(1.0, 1.0, 1.0),
                },
                inverse_bind: mat4_identity(),
            },
        ],
    };
    let mut bmap = BoneMap::default();
    bmap.insert("root", "pelvis");
    let retargeted = retarget_pose(&skel, &posed, &target_skel, &bmap);
    assert!(approx(retargeted[0].rotation.z, posed[0].rotation.z, 1e-4));
    assert!(approx(retargeted[1].translation.y, 2.5, 1e-4)); // target length preserved
}

fn build_sample_glb_and_json() -> (Vec<u8>, String) {
    // Pack buffers sequentially (4-byte aligned):
    // 0..36:    3x vec3 POSITION (triangle in +Y up space)
    // 36..60:   3x vec2 TEXCOORD_0
    // 60..72:   3x u32 indices
    // 72..108:  3x vec3 morph target POSITION deltas
    // 108..120: 3x u8x4 JOINTS_0 (12 bytes)
    // 120..168: 3x vec4 WEIGHTS_0 (48 bytes)
    // 168..232: 1x mat4 inverseBindMatrix (64 bytes)
    // 232..240: 2x f32 anim times [0.0, 1.0] (8 bytes)
    // 240..264: 2x vec3 anim translation [(0,0,0), (0,0.5,0)] (24 bytes)
    // 264..272: 2x f32 morph weights [0.0, 1.0] (8 bytes)
    let mut bin = Vec::new();
    let push_f32s = |buf: &mut Vec<u8>, vals: &[f32]| {
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_u32s = |buf: &mut Vec<u8>, vals: &[u32]| {
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };

    push_f32s(&mut bin, &[-0.6, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 1.2, 0.0]);
    push_f32s(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.5, 1.0]);
    push_u32s(&mut bin, &[0, 1, 2]);
    push_f32s(&mut bin, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0]);
    bin.extend_from_slice(&[0u8; 12]); // JOINTS_0: all joint 0
    push_f32s(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, 0.0,
        ],
    );
    push_f32s(&mut bin, &mat4_identity());
    push_f32s(&mut bin, &[0.0, 1.0]);
    push_f32s(&mut bin, &[0.0, 0.0, 0.0, 0.0, 0.5, 0.0]);
    push_f32s(&mut bin, &[0.0, 1.0]);
    assert_eq!(bin.len(), 272);

    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let make_json = |uri: Option<&str>| {
        let uri_field = match uri {
            Some(u) => format!(r#", "uri": "{u}""#),
            None => String::new(),
        };
        format!(
            r#"{{
              "asset": {{ "version": "2.0" }},
              "scene": 0,
              "scenes": [{{ "nodes": [0, 1] }}],
              "nodes": [
                {{ "name": "root_bone" }},
                {{ "name": "hero", "mesh": 0, "skin": 0 }}
              ],
              "materials": [{{
                "name": "coral",
                "pbrMetallicRoughness": {{
                  "baseColorFactor": [0.9, 0.3, 0.25, 1.0],
                  "metallicFactor": 0.1,
                  "roughnessFactor": 0.35
                }}
              }}],
              "meshes": [{{
                "name": "fin",
                "weights": [0.0],
                "primitives": [{{
                  "attributes": {{
                    "POSITION": 0,
                    "TEXCOORD_0": 1,
                    "JOINTS_0": 4,
                    "WEIGHTS_0": 5
                  }},
                  "indices": 2,
                  "material": 0,
                  "targets": [{{ "POSITION": 3 }}]
                }}]
              }}],
              "skins": [{{ "joints": [0], "inverseBindMatrices": 6 }}],
              "animations": [{{
                "name": "rise",
                "samplers": [
                  {{ "input": 7, "output": 8, "interpolation": "LINEAR" }},
                  {{ "input": 7, "output": 9, "interpolation": "LINEAR" }}
                ],
                "channels": [
                  {{ "sampler": 0, "target": {{ "node": 0, "path": "translation" }} }},
                  {{ "sampler": 1, "target": {{ "node": 1, "path": "weights" }} }}
                ]
              }}],
              "buffers": [{{ "byteLength": 272{uri_field} }}],
              "bufferViews": [
                {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                {{ "buffer": 0, "byteOffset": 36, "byteLength": 24 }},
                {{ "buffer": 0, "byteOffset": 60, "byteLength": 12 }},
                {{ "buffer": 0, "byteOffset": 72, "byteLength": 36 }},
                {{ "buffer": 0, "byteOffset": 108, "byteLength": 12 }},
                {{ "buffer": 0, "byteOffset": 120, "byteLength": 48 }},
                {{ "buffer": 0, "byteOffset": 168, "byteLength": 64 }},
                {{ "buffer": 0, "byteOffset": 232, "byteLength": 8 }},
                {{ "buffer": 0, "byteOffset": 240, "byteLength": 24 }},
                {{ "buffer": 0, "byteOffset": 264, "byteLength": 8 }}
              ],
              "accessors": [
                {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" }},
                {{ "bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR" }},
                {{ "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC4" }},
                {{ "bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC4" }},
                {{ "bufferView": 6, "componentType": 5126, "count": 1, "type": "MAT4" }},
                {{ "bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR" }},
                {{ "bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC3" }},
                {{ "bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR" }}
              ]
            }}"#
        )
    };

    let data_uri = format!("data:application/octet-stream;base64,{b64}");
    let embedded_json = make_json(Some(&data_uri));
    let glb_json = make_json(None);
    let mut json_bytes = glb_json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // magic "glTF"
    glb.extend_from_slice(&2_u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    (glb, embedded_json)
}

#[test]
fn gltf_json_and_glb_load_animate_and_render_deterministically() {
    let (glb, json) = build_sample_glb_and_json();
    let from_json = load_gltf_json(&json).expect("embedded glTF JSON loads");
    let from_glb = load_glb(&glb).expect("binary GLB loads");

    for asset in [&from_json, &from_glb] {
        assert_eq!(asset.meshes.len(), 1);
        assert_eq!(asset.materials.len(), 1);
        assert_eq!(asset.skins.len(), 1);
        assert_eq!(asset.animations.len(), 1);
        let prim = &asset.meshes[0].primitives[0];
        assert_eq!(prim.mesh.uv.len(), 3);
        assert_eq!(prim.mesh.tangent.len(), 3);
        assert_eq!(prim.skin_vertices.len(), 3);
        assert_eq!(prim.morph_targets.len(), 1);
        assert!(asset.materials[0].graph.validate(0).is_ok());
    }

    let scene_t0 = from_glb.build_scene(Some(0), 0.0).expect("scene t0");
    let scene_t1 = from_glb.build_scene(Some(0), 0.9).expect("scene t1");
    let cam = from_glb.default_camera();
    let settings = Settings {
        width: 32,
        height: 32,
        spp: 2,
        noise: 0.0,
        depth: 2,
        seed: 7,
        multi_ggx: true,
        shadow_terminator: 0.1,
    };
    let (img0_a, _) = render(&scene_t0, &cam, &settings);
    let (img0_b, _) = render(&scene_t0, &cam, &settings);
    let (img1, _) = render(&scene_t1, &cam, &settings);
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let rgb0_a = develop(&img0_a, 32, 32, &grade);
    let rgb0_b = develop(&img0_b, 32, 32, &grade);
    let rgb1 = develop(&img1, 32, 32, &grade);

    assert_eq!(rgb0_a, rgb0_b, "GLB render must be deterministic");
    assert_ne!(
        rgb0_a, rgb1,
        "morph + skeletal animation must change rendered pixels"
    );
    assert!(rgb0_a.iter().any(|&c| c > 10), "render must not be black");
}

#[test]
fn gltf_rejects_malformed_inputs_without_panicking() {
    assert!(matches!(
        load_glb(&[0, 1, 2]),
        Err(GltfError::InvalidGlbHeader(_))
    ));
    let mut bad_magic = vec![0u8; 20];
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        load_glb(&bad_magic),
        Err(GltfError::InvalidGlbHeader(_))
    ));
    let mut bad_ver = vec![0u8; 20];
    bad_ver[0..4].copy_from_slice(&0x4654_6C67_u32.to_le_bytes());
    bad_ver[4..8].copy_from_slice(&1_u32.to_le_bytes());
    bad_ver[8..12].copy_from_slice(&20_u32.to_le_bytes());
    assert!(matches!(
        load_glb(&bad_ver),
        Err(GltfError::UnsupportedGlbVersion(1))
    ));
    let ext_uri = r#"{"buffers":[{"byteLength":4,"uri":"secret.bin"}]}"#;
    assert!(matches!(
        load_gltf_json(ext_uri),
        Err(GltfError::UnsupportedUri { .. })
    ));
}
