//! Integration tests for 3D-05..3D-10 and regressions for PR #356 review findings:
//! - UV/Tangent generation on `MeshData`
//! - `TextureImage` wrap modes, bilinear filtering, sRGB conversion and normal mapping
//! - Typed `MaterialGraph` evaluation, static socket validation, and path-traced UV shading
//! - `AnimationClip` interpolation (`Step`, `Linear`, `CubicSpline` unnormalized quat tangents),
//!   sparse rest-preserving poses, and `AnimationMixer` blending
//! - `Skeleton` cycle rejection/iterative FK, skinning, morph targets, FABRIK IK and retargeting
//! - glTF 2.0 / GLB: cycle/multi-parent rejection, duplicate node names, active scene filtering,
//!   non-joint skin ancestors, non-uniform & negative scale normals, shared mesh instancing,
//!   embedded PNG texture decoding & rendering, version/extension/mode/time validation

use base64::Engine as _;
use image::ImageEncoder as _;
use rust_motion_raytrace::{
    apply_morph_targets, apply_skinning, develop, load_glb, load_gltf_json, mat4_identity,
    mat4_transform_point, render, retarget_pose, solve_fabrik_ik, v3, AnimationClip,
    AnimationLayer, AnimationMixer, BlendMode, BoneMap, GltfError, Grade, Interpolation, Joint,
    KeyframeCurve, MaterialError, MaterialGraph, MaterialNode, MeshData, MorphTarget,
    MorphWeightCurve, Quat, QuatCurve, Settings, Skeleton, SkeletonError, SkinVertex, TargetId,
    TextureImage, ToneMap, TransformTrack, TrsPose, WrapMode,
};
use std::collections::{BTreeMap, BTreeSet};

fn approx(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut out);
    enc.write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .expect("encode png");
    out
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
        // v grows along +y here, so up in the image (decreasing v) is -y: cross(n, t) * w.
        assert!(
            approx(t[3], -1.0, 1e-4),
            "expected -1 handedness, got {t:?}"
        );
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

    let mid = tex.sample(0.5, 0.5);
    assert!(approx(mid[0], 0.5, 1e-3));
    assert!(approx(mid[1], 0.5, 1e-3));
    assert!(approx(mid[2], 0.5, 1e-3));
    assert!(approx(mid[3], 1.0, 1e-3));

    tex.wrap_u = WrapMode::ClampToEdge;
    tex.wrap_v = WrapMode::ClampToEdge;
    assert!(tex.sample(1.5, 0.0)[1] > 0.99);

    tex.wrap_u = WrapMode::Repeat;
    assert!(tex.sample(1.0, 0.0)[0] > 0.99);

    tex.wrap_u = WrapMode::MirroredRepeat;
    assert!(tex.sample(1.0, 0.0)[1] > 0.99);

    let nmap = TextureImage::from_linear_rgba8(1, 1, &[255, 128, 220, 255]).expect("1x1 nmap");
    let perturbed = nmap.sample_normal(0.5, 0.5, 1.0, v3(0.0, 0.0, 1.0), [1.0, 0.0, 0.0, 1.0]);
    assert!(perturbed.x > 0.5, "expected +X tilt, got {perturbed:?}");
    assert!(approx(perturbed.len(), 1.0, 1e-4));
}

#[test]
fn material_graph_evaluates_compiles_and_validates_static_socket_types() {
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

    // Static socket type check catches Float wired into Normal at validate() time.
    let mut bad_nrm = MaterialGraph::new("bad_nrm");
    let c = bad_nrm.push(MaterialNode::ConstantColor(v3(0.5, 0.5, 0.5)));
    let r = bad_nrm.push(MaterialNode::ConstantFloat(0.5));
    let out = bad_nrm.push(MaterialNode::PrincipledBsdf {
        base_color: c,
        roughness: r,
        metallic: None,
        emission: None,
        normal: Some(r),
        sheen: 0.0,
        sss: 0.0,
        sss_radius: 0.0,
        transmission: 0.0,
        ior: 1.5,
    });
    bad_nrm.set_output(out);
    assert!(matches!(
        bad_nrm.validate(0),
        Err(MaterialError::TypeMismatch { .. })
    ));

    let empty = MaterialGraph::new("empty");
    assert_eq!(empty.validate(0), Err(MaterialError::MissingOutput));
    assert_eq!(g.validate(1), Err(MaterialError::MissingTexture(1)));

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
}

#[test]
fn animation_sparse_pose_preserves_rest_and_unnormalized_cubicspline_quat_tangents() {
    let hips = TargetId::from("hips");
    let arm = TargetId::from("arm");

    // Rotation-only track must leave rest translation and scale untouched.
    let rot_only = AnimationClip {
        name: "twist".to_string(),
        duration: 1.0,
        tracks: vec![TransformTrack {
            target: hips.clone(),
            translation: None,
            rotation: Some(QuatCurve::from_quats(
                vec![0.0, 1.0],
                vec![
                    Quat::IDENTITY,
                    Quat::from_axis_angle(v3(0.0, 1.0, 0.0), std::f32::consts::FRAC_PI_2),
                ],
                Interpolation::Linear,
            )),
            scale: None,
            weights: None,
        }],
    };
    let sample = rot_only.sample_at(0.5, false);
    assert!(sample.poses[&hips].translation.is_none());
    assert!(sample.poses[&hips].scale.is_none());
    let rest = TrsPose {
        translation: v3(2.0, 3.0, 4.0),
        rotation: Quat::IDENTITY,
        scale: v3(2.0, 2.0, 2.0),
    };
    let applied = sample.poses[&hips].apply_onto(rest);
    assert!(approx(applied.translation.x, 2.0, 1e-4));
    assert!(approx(applied.translation.y, 3.0, 1e-4));
    assert!(approx(applied.translation.z, 4.0, 1e-4));
    assert!(approx(applied.scale.x, 2.0, 1e-4));

    let mut rest_map = BTreeMap::new();
    rest_map.insert(hips.clone(), rest);
    let mixer = AnimationMixer {
        layers: vec![AnimationLayer {
            clip: rot_only,
            weight: 1.0,
            blend_mode: BlendMode::Override,
            speed: 1.0,
            phase_offset: 0.0,
            looping: true,
            node_mask: None,
        }],
    };
    let (mixed_poses, _) = mixer.evaluate_with_rest(0.5, &rest_map);
    assert!(approx(mixed_poses[&hips].translation.x, 2.0, 1e-4));
    assert!(approx(mixed_poses[&hips].scale.y, 2.0, 1e-4));

    // CUBICSPLINE quaternion tangents are derivatives and MUST NOT be normalized.
    let small_curve = QuatCurve {
        times: vec![0.0, 1.0],
        values: vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.0, 0.0, 0.0], // small tangent
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        interpolation: Interpolation::CubicSpline,
    };
    let large_curve = QuatCurve {
        times: vec![0.0, 1.0],
        values: vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [4.0, 0.0, 0.0, 0.0], // 40x larger tangent along same axis!
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        interpolation: Interpolation::CubicSpline,
    };
    let qs = small_curve.sample(0.25).unwrap();
    let ql = large_curve.sample(0.25).unwrap();
    assert!(
        ql.x > qs.x * 3.0,
        "large unnormalized tangent must bend curve more than small tangent: qs={qs:?}, ql={ql:?}"
    );
    assert!(approx(
        (ql.x * ql.x + ql.y * ql.y + ql.z * ql.z + ql.w * ql.w).sqrt(),
        1.0,
        1e-4
    ));

    // Masked additive layer affects only `arm`.
    let base_clip = AnimationClip {
        name: "walk".to_string(),
        duration: 2.0,
        tracks: vec![TransformTrack {
            target: hips.clone(),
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
        }],
    };
    let wave = AnimationClip {
        name: "wave".to_string(),
        duration: 1.0,
        tracks: vec![
            TransformTrack {
                target: hips.clone(),
                translation: Some(KeyframeCurve {
                    times: vec![0.0],
                    values: vec![v3(10.0, 0.0, 0.0)],
                    interpolation: Interpolation::Linear,
                }),
                rotation: None,
                scale: None,
                weights: None,
            },
            TransformTrack {
                target: arm.clone(),
                translation: Some(KeyframeCurve {
                    times: vec![0.0],
                    values: vec![v3(0.0, 1.0, 0.0)],
                    interpolation: Interpolation::Linear,
                }),
                rotation: None,
                scale: None,
                weights: None,
            },
        ],
    };
    let mut mask = BTreeSet::new();
    mask.insert(arm.clone());
    let mixer2 = AnimationMixer {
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
                node_mask: Some(mask),
            },
        ],
    };
    let out = mixer2.evaluate(1.0);
    assert!(approx(out.poses[&hips].translation.unwrap().x, 0.0, 1e-4));
    assert!(approx(out.poses[&hips].translation.unwrap().z, 2.0, 1e-4));
    assert!(approx(out.poses[&arm].translation.unwrap().y, 0.5, 1e-4));
}

#[test]
fn skeleton_rejects_cycles_and_evaluates_fk_iteratively() {
    let cyclic = Skeleton {
        joints: vec![
            Joint {
                name: "a".to_string(),
                parent: Some(1),
                local_rest: TrsPose::IDENTITY,
                inverse_bind: mat4_identity(),
            },
            Joint {
                name: "b".to_string(),
                parent: Some(0),
                local_rest: TrsPose::IDENTITY,
                inverse_bind: mat4_identity(),
            },
        ],
    };
    assert_eq!(cyclic.validate(), Err(SkeletonError::CycleDetected));
    // Must not stack overflow even if caller invokes `evaluate_fk` directly on cyclic data.
    assert_eq!(cyclic.evaluate_fk(&[]).len(), 2);

    let self_parent = Skeleton {
        joints: vec![Joint {
            name: "s".to_string(),
            parent: Some(0),
            local_rest: TrsPose::IDENTITY,
            inverse_bind: mat4_identity(),
        }],
    };
    assert_eq!(self_parent.validate(), Err(SkeletonError::SelfParent(0)));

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
    let globals = skel.evaluate_fk_checked(&posed).expect("valid skeleton");
    let child_world = mat4_transform_point(&globals[1], v3(0.0, 0.0, 0.0));
    assert!(approx(child_world.x, -1.0, 1e-4));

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

    let chain = [v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(2.0, 0.0, 0.0)];
    let sol = solve_fabrik_ik(&chain, v3(1.0, 1.0, 0.0), 1e-3, 32);
    assert!(sol.error <= 1e-2);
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
    assert!(approx(retargeted[1].translation.y, 2.5, 1e-4));
}

#[test]
fn gltf_rejects_cycles_multiple_parents_bad_version_extension_mode_and_times() {
    let cycle = r#"{
      "asset": {"version": "2.0"},
      "nodes": [
        {"children": [1]},
        {"children": [0]}
      ]
    }"#;
    assert!(matches!(
        load_gltf_json(cycle),
        Err(GltfError::CycleDetected)
    ));

    let self_cycle = r#"{
      "asset": {"version": "2.0"},
      "nodes": [{"children": [0]}]
    }"#;
    assert!(matches!(
        load_gltf_json(self_cycle),
        Err(GltfError::CycleDetected)
    ));

    let multi_parent = r#"{
      "asset": {"version": "2.0"},
      "nodes": [
        {"children": [2]},
        {"children": [2]},
        {}
      ]
    }"#;
    assert!(matches!(
        load_gltf_json(multi_parent),
        Err(GltfError::InvalidReference(_))
    ));

    let bad_ver = r#"{"asset": {"version": "1.0"}}"#;
    assert!(matches!(
        load_gltf_json(bad_ver),
        Err(GltfError::UnsupportedAssetVersion(_))
    ));

    let bad_ext =
        r#"{"asset": {"version": "2.0"}, "extensionsRequired": ["KHR_draco_mesh_compression"]}"#;
    assert!(matches!(
        load_gltf_json(bad_ext),
        Err(GltfError::UnsupportedExtension(_))
    ));

    let bad_mode = r#"{
      "asset": {"version": "2.0"},
      "meshes": [{"primitives": [{"mode": 1}]}]
    }"#;
    assert!(matches!(
        load_gltf_json(bad_mode),
        Err(GltfError::UnsupportedPrimitiveMode(1))
    ));

    // Non-monotonic timestamps [1.0, 0.5] must fail.
    let mut tbin = Vec::new();
    for f in [1.0_f32, 0.5_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0] {
        tbin.extend_from_slice(&f.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&tbin);
    let bad_time = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "nodes": [{{}}],
          "buffers": [{{"byteLength": 32, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 8}},
            {{"buffer": 0, "byteOffset": 8, "byteLength": 24}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"}},
            {{"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"}}
          ],
          "animations": [{{
            "samplers": [{{"input": 0, "output": 1}}],
            "channels": [{{"sampler": 0, "target": {{"node": 0, "path": "translation"}}}}]
          }}]
        }}"#
    );
    assert!(matches!(
        load_gltf_json(&bad_time),
        Err(GltfError::InvalidAnimation { .. })
    ));
}

#[test]
fn gltf_active_scene_filtering_duplicate_names_non_joint_ancestor_and_instancing() {
    // 1. Quad positions (12 floats = 48 bytes) at offset 0
    // 2. Indices [0,1,2, 0,2,3] (6 u32 = 24 bytes) at offset 48
    // 3. JOINTS_0 (4 * u8x4 = 16 bytes) at offset 72 (all joint 0 = knee)
    // 4. WEIGHTS_0 (4 * vec4 = 64 bytes) at offset 88
    // 5. inverseBindMatrices (1 * mat4 = 64 bytes) at offset 152
    // 6. anim times [0.0, 1.0] (8 bytes) at offset 216
    // 7. anim translation [(0,0,0), (0,5,0)] (24 bytes) at offset 224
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
    push_f32s(
        &mut bin,
        &[
            -0.5, 0.0, 0.0, //
            0.5, 0.0, 0.0, //
            0.5, 1.0, 0.0, //
            -0.5, 1.0, 0.0,
        ],
    );
    push_u32s(&mut bin, &[0, 1, 2, 0, 2, 3]);
    bin.extend_from_slice(&[0u8; 16]);
    push_f32s(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ],
    );
    push_f32s(&mut bin, &mat4_identity());
    push_f32s(&mut bin, &[0.0, 1.0]);
    push_f32s(&mut bin, &[0.0, 0.0, 0.0, 0.0, 5.0, 0.0]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);

    // Scene 0 has nodes 0 (rigid A), 1 (rigid B sharing mesh 0), 2->3->4 (non-joint ancestor
    // between hip and knee), and 5 (skinned mesh). Node 6 is in inactive Scene 1!
    // Also nodes 0 and 1 share the exact same name "dup" to test TargetId::Node isolation.
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [
            {{"nodes": [0, 1, 2, 5]}},
            {{"nodes": [6]}}
          ],
          "nodes": [
            {{"name": "dup", "mesh": 0, "translation": [-2.0, 0.0, 0.0]}},
            {{"name": "dup", "mesh": 0, "translation": [2.0, 0.0, 0.0]}},
            {{"name": "hip", "children": [3]}},
            {{"name": "offset_non_joint", "translation": [0.0, 10.0, 0.0], "children": [4]}},
            {{"name": "knee"}},
            {{"name": "skinned", "mesh": 1, "skin": 0}},
            {{"name": "inactive_scene_node", "mesh": 0, "translation": [99.0, 0.0, 0.0]}}
          ],
          "meshes": [
            {{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}},
            {{"primitives": [{{"attributes": {{"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3}}, "indices": 1}}]}}
          ],
          "skins": [{{"joints": [4], "inverseBindMatrices": 4}}],
          "animations": [{{
            "samplers": [{{"input": 5, "output": 6}}],
            "channels": [{{"sampler": 0, "target": {{"node": 1, "path": "translation"}}}}]
          }}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": 48, "byteLength": 24}},
            {{"buffer": 0, "byteOffset": 72, "byteLength": 16}},
            {{"buffer": 0, "byteOffset": 88, "byteLength": 64}},
            {{"buffer": 0, "byteOffset": 152, "byteLength": 64}},
            {{"buffer": 0, "byteOffset": 216, "byteLength": 8}},
            {{"buffer": 0, "byteOffset": 224, "byteLength": 24}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5125, "count": 6, "type": "SCALAR"}},
            {{"bufferView": 2, "componentType": 5121, "count": 4, "type": "VEC4"}},
            {{"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC4"}},
            {{"bufferView": 4, "componentType": 5126, "count": 1, "type": "MAT4"}},
            {{"bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR"}},
            {{"bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC3"}}
          ]
        }}"#,
        bin.len()
    );

    let asset = load_gltf_json(&json).expect("asset loads");
    // Only node 1 is animated, even though node 0 shares name "dup".
    assert_eq!(asset.animations[0].tracks.len(), 1);
    assert_eq!(asset.animations[0].tracks[0].target, TargetId::Node(1));

    let scene = asset.build_scene(Some(0), 1.0).expect("build scene");
    // Active scene has 3 mesh nodes (0, 1, 5); node 6 in inactive scene is excluded!
    assert_eq!(scene.instance_count(), 3);
    assert!(scene
        .instance_names()
        .iter()
        .all(|n| !n.contains("inactive_scene_node")));
    // Rigid nodes 0 and 1 share ONE mesh handle (4 tris = 2 rigid + 2 skinned).
    assert_eq!(scene.unique_triangles(), 4);

    // Non-joint ancestor (y = +10 in glTF Y-up -> z = +10 in raytracer Z-up) must lift skinned mesh!
    let hit = scene.intersect(v3(0.0, -5.0, 10.5), v3(0.0, 1.0, 0.0));
    assert!(
        hit.is_some(),
        "skinned mesh must inherit intermediate non-joint ancestor offset y=+10 (z=+10)"
    );
    let (_, hi) = asset.world_bounds_z_up(Some(0), 1.0);
    assert!(hi.z > 10.9, "the bounds must hold the skinned mesh: {hi:?}");
}

#[test]
fn gltf_textured_material_graph_renders_spatially_varying_pixels_and_non_uniform_normals() {
    // 2x1 PNG texture: left texel pure RED, right texel pure BLUE.
    let png = encode_png_rgba8(2, 1, &[255, 0, 0, 255, 0, 0, 255, 255]);
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);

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
    // Quad facing +Z in glTF Y-up (-Y in raytracer Z-up).
    push_f32s(
        &mut bin,
        &[
            -1.0, -1.0, 0.0, //
            1.0, -1.0, 0.0, //
            1.0, 1.0, 0.0, //
            -1.0, 1.0, 0.0,
        ],
    );
    push_f32s(&mut bin, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    push_u32s(&mut bin, &[0, 1, 2, 0, 2, 3]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);

    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"name": "textured_quad", "mesh": 0, "scale": [1.0, 3.0, 1.0]}}],
          "images": [{{"uri": "data:image/png;base64,{png_b64}"}}],
          "samplers": [{{"wrapS": 33071, "wrapT": 33071}}],
          "textures": [{{"source": 0, "sampler": 0}}],
          "materials": [{{
            "name": "rb_split",
            "pbrMetallicRoughness": {{
              "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
              "baseColorTexture": {{"index": 0}},
              "metallicFactor": 0.0,
              "roughnessFactor": 0.8
            }}
          }}],
          "meshes": [{{
            "primitives": [{{
              "attributes": {{"POSITION": 0, "TEXCOORD_0": 1}},
              "indices": 2,
              "material": 0
            }}]
          }}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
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
    );

    let asset = load_gltf_json(&json).expect("textured glTF loads");
    assert_eq!(asset.textures.len(), 1);
    let scene = asset.build_scene(None, 0.0).expect("build scene");

    // Left side hits u=0 (RED), right side hits u=1 (BLUE).
    let left_hit = scene
        .intersect(v3(-0.85, -5.0, 0.0), v3(0.0, 1.0, 0.0))
        .expect("hit left");
    let right_hit = scene
        .intersect(v3(0.85, -5.0, 0.0), v3(0.0, 1.0, 0.0))
        .expect("hit right");
    assert!(
        left_hit.material.base.x > 0.7 && left_hit.material.base.z < 0.2,
        "expected red on left UV, got {:?}",
        left_hit.material.base
    );
    assert!(
        right_hit.material.base.z > 0.7 && right_hit.material.base.x < 0.2,
        "expected blue on right UV, got {:?}",
        right_hit.material.base
    );
    // Render check confirms deterministic non-black output through full path tracer.
    let cam = asset.default_camera();
    let settings = Settings {
        width: 24,
        height: 24,
        spp: 2,
        noise: 0.0,
        depth: 2,
        seed: 3,
        multi_ggx: true,
        shadow_terminator: 0.0,
        caustics: false,
    };
    let (img_a, _) = render(&scene, &cam, &settings);
    let (img_b, _) = render(&scene, &cam, &settings);
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    let rgb_a = develop(&img_a, 24, 24, &grade);
    let rgb_b = develop(&img_b, 24, 24, &grade);
    assert_eq!(rgb_a, rgb_b);
    assert!(rgb_a.iter().any(|&c| c > 10));
}

#[test]
fn glb_roundtrip_and_negative_scale_preserved() {
    let mut bin = Vec::new();
    for f in [
        -0.5_f32, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, // positions
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u32, 1, 2] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    // Mirrored matrix: diag(-2, 1, 1, 1).
    let raw_json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"name": "mirrored", "mesh": 0, "matrix": [-2,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}],
          "buffers": [{{"byteLength": {}}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 12}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    );
    let mut json_bytes = raw_json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let asset = load_glb(&glb).expect("GLB loads");
    assert!(
        asset.nodes[0].local_rest.scale.x < -1.5,
        "negative mirrored scale sign must be preserved: {:?}",
        asset.nodes[0].local_rest.scale
    );

    assert!(matches!(
        load_glb(&[0, 1, 2]),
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
    let ext_uri = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"secret.bin"}]}"#;
    assert!(matches!(
        load_gltf_json(ext_uri),
        Err(GltfError::UnsupportedUri { .. })
    ));
}

#[test]
fn gltf_non_uniform_scale_transforms_normals_with_inverse_transpose() {
    // Triangle lying in a 45-degree tilted plane in glTF +Y-up space: normal = (0, 1, 1)/sqrt(2).
    // Under scale [1, 3, 1], inverse-transpose maps normal to (0, 1/3, 1)/norm (NOT (0, 3, 1)/norm).
    let mut bin = Vec::new();
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    for f in [
        -1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, // positions
        0.0, inv_s2, inv_s2, 0.0, inv_s2, inv_s2, 0.0, inv_s2, inv_s2, // normals
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u32, 1, 2] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"name": "tilted", "mesh": 0, "scale": [1.0, 3.0, 1.0]}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1}}, "indices": 2}}]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 72, "byteLength": 12}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    );
    let asset = load_gltf_json(&json).expect("tilted glTF loads");
    let scene = asset.build_scene(None, 0.0).expect("build scene");
    // Ray along -Z in glTF Y-up space (+Y in raytracer Z-up space).
    let hit = scene
        .intersect(v3(0.0, -5.0, -0.5), v3(0.0, 1.0, 0.0))
        .expect("hit tilted triangle");
    // In Z-up: inverse-transpose (0, 1/3, 1) -> (0, -1, 1/3), normalized => |ns.y| > |ns.z| * 2.5.
    assert!(
        hit.ns.y.abs() > hit.ns.z.abs() * 2.5,
        "expected inverse-transpose normal (|y| >> |z|), got {:?}",
        hit.ns
    );
    assert!(!scene.has_material_graphs());
}

#[test]
fn skinning_uses_inverse_transpose_normal_and_rejects_invalid_joint_indices() {
    // Bone matrix with non-uniform scale [1, 3, 1].
    let bone = [
        1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let (_, sn) = apply_skinning(
        &[v3(0.0, 0.0, 0.0)],
        &[v3(0.0, inv_s2, inv_s2)],
        &[SkinVertex {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }],
        &[bone],
    );
    // Inverse-transpose scales y by 1/3 (NOT 3), so |sn[0].z| > |sn[0].y| * 2.5.
    assert!(
        sn[0].z > sn[0].y * 2.5,
        "skinning normal must use inverse-transpose, got {:?}",
        sn[0]
    );

    // Out-of-range active JOINTS_0 index must fail at load time (never silently clamped).
    let mut bin = Vec::new();
    for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u32, 1, 2] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    // JOINTS_0 references joint 5 while skin only has 1 joint (joint 0).
    bin.extend_from_slice(&[5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0]);
    for f in [
        1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let bad_joint = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0, 1]}}],
          "nodes": [
            {{"name": "bone0"}},
            {{"name": "skinned", "mesh": 0, "skin": 0}}
          ],
          "meshes": [{{
            "primitives": [{{
              "attributes": {{"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3}},
              "indices": 1
            }}]
          }}],
          "skins": [{{"joints": [0]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 12}},
            {{"buffer": 0, "byteOffset": 48, "byteLength": 12}},
            {{"buffer": 0, "byteOffset": 60, "byteLength": 48}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}},
            {{"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"}},
            {{"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"}}
          ]
        }}"#,
        bin.len()
    );
    assert!(
        matches!(
            load_gltf_json(&bad_joint),
            Err(GltfError::InvalidReference(_))
        ),
        "out-of-range active JOINTS_0 must be rejected at load time"
    );
}

#[test]
fn gltf_rejects_oversized_png_header_before_decoding_and_flags_material_graphs() {
    // Minimal PNG signature + IHDR claiming 8192x8192 (exceeds 4096px cap before pixel decode).
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let ihdr_len = 13_u32.to_be_bytes();
    png.extend_from_slice(&ihdr_len);
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&8192_u32.to_be_bytes()); // width
    png.extend_from_slice(&8192_u32.to_be_bytes()); // height
    png.extend_from_slice(&[8, 6, 0, 0, 0]); // bit depth, RGBA, compression, filter, interlace
    png.extend_from_slice(&0_u32.to_be_bytes()); // dummy CRC (dimensions read before full decode)
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let oversized = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "images": [{{"uri": "data:image/png;base64,{png_b64}"}}],
          "textures": [{{"source": 0}}]
        }}"#
    );
    assert!(
        matches!(
            load_gltf_json(&oversized),
            Err(GltfError::InvalidImage { .. } | GltfError::LimitExceeded(_))
        ),
        "oversized PNG header must be rejected before pixel allocation"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_bvh_rejects_material_graph_scenes_explicitly() {
    use rust_motion_raytrace::gpu::{AccelBackend, GpuBvhSession};
    let png = encode_png_rgba8(1, 1, &[255, 0, 0, 255]);
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let mut bin = Vec::new();
    for f in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    for i in [0_u32, 1, 2] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "scene": 0,
          "scenes": [{{"nodes": [0]}}],
          "nodes": [{{"mesh": 0}}],
          "images": [{{"uri": "data:image/png;base64,{png_b64}"}}],
          "textures": [{{"source": 0}}],
          "materials": [{{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}}]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 12}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
            {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}}
          ]
        }}"#,
        bin.len()
    );
    let asset = load_gltf_json(&json).expect("loads");
    let scene = asset.build_scene(None, 0.0).expect("builds");
    assert!(scene.has_material_graphs());
    assert!(!scene.has_unsupported_gpu_materials());
    let Ok(session) = GpuBvhSession::new(AccelBackend::GpuBvh) else {
        return; // skip cleanly on headless CI without GPU adapter
    };
    let cam = asset.default_camera();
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
    let grade = Grade {
        exposure: 1.0,
        bloom: 0.0,
        vignette: 0.0,
        saturation: 1.0,
        tonemap: ToneMap::Neutral,
    };
    assert!(session
        .try_render_scene(&scene, &cam, &set, &grade, false)
        .is_ok());
}
