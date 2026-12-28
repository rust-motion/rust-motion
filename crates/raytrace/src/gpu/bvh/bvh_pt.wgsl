// Unified GPU TLAS+BLAS SAH-BVH path tracer (WGSL compute on wgpu 22).
//
// Matches the CPU reference path tracer (`crates/raytrace/src/render.rs`) directly:
//  - Same flattened binned-SAH TLAS and BLAS trees (`nodes` buffer: TLAS at 0..tlas_len, BLAS after)
//  - Same Möller-Trumbore ray-triangle intersection + instance transform + smooth normals
//  - Same ground plane with gradient blend + paper grain value noise
//  - Same GGX VNDF (`visible_normal`) + Lambert + Charlie sheen + rim glow
//  - Same softbox NEE + Veach power-heuristic MIS + reflection-only highlight cards
//  - Same thin-lens camera + tent pixel filter + progressive batch accumulation
//  - Auxiliary bounce-0 guiding passes (albedo, normal, depth, luma_sq) for `denoise.rs`

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318531;

struct BvhNode {
    bmin_start: vec4<f32>, // bmin.xyz, bitcast<f32>(start)
    bmax_count: vec4<f32>, // bmax.xyz, bitcast<f32>(count)
}

struct Tri {
    v0_mat: vec4<f32>, // v0.xyz, f32(mat_slot)
    e1_pad: vec4<f32>, // e1.xyz, 0
    e2_pad: vec4<f32>, // e2.xyz, 0
    n0_pad: vec4<f32>, // n0.xyz, 0
    n1_pad: vec4<f32>, // n1.xyz, 0
    n2_pad: vec4<f32>, // n2.xyz, 0
    uv0_uv1: vec4<f32>,
    uv2_pad: vec4<f32>, // uv2.xy, has_uv, has_tan
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
}

struct Instance {
    // Inverse transform (world -> object), stored as columns matching `Affine`.
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    t: vec4<f32>,
    // node_offset, tri_offset, mat_offset, 0
    offsets: vec4<u32>,
}

struct Material {
    base_rough: vec4<f32>,     // base.rgb, roughness
    props: vec4<f32>,          // f0, glow, grain, sheen
    emission_metal: vec4<f32>, // emission.rgb, metallic
    tex_ids: vec4<i32>,        // base_color, metallic_roughness, normal, emissive
    tex_params: vec4<f32>,     // normal_scale, 0, 0, 0
}

struct Softbox {
    dir_hu: vec4<f32>,    // dir.xyz, hu
    u_hv: vec4<f32>,      // u.xyz, hv
    v_weight: vec4<f32>,  // v.xyz, weight
    rad_flags: vec4<f32>, // radiance.rgb, reflect_only (0/1)
}

struct Params {
    size: vec4<u32>,         // width, height, first_sample, sample_count
    cfg: vec4<u32>,          // depth, seed, box_count, has_instances
    flags: vec4<f32>,        // multi_ggx, shadow_terminator, ground_z, 0
    cam_eye: vec4<f32>,      // eye.xyz, tan_half_fov
    cam_fwd: vec4<f32>,      // fwd.xyz, aperture
    cam_right: vec4<f32>,    // right.xyz, focus
    cam_up: vec4<f32>,       // up.xyz, aspect
    sky_zenith: vec4<f32>,   // zenith.rgb, 0
    sky_horizon: vec4<f32>,  // horizon.rgb, 0
    ground_other: vec4<f32>, // other.rgb, 0
    ground_grad: vec4<f32>,  // grad.xyz, 0
    ground_base: vec4<f32>,  // base.rgb, roughness
    ground_props: vec4<f32>, // f0, glow, grain, sheen
    boxes: array<Softbox, 16>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> instances: array<Instance>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> guide_a: array<vec4<f32>>; // albedo.rgb, depth
@group(0) @binding(7) var<storage, read_write> guide_n: array<vec4<f32>>; // normal.rgb, luma_sq
@group(0) @binding(8) var<storage, read> tex_data: array<vec4<f32>>; // [descriptors..., texels...]

fn wrap_coord(t: f32, mode: u32) -> f32 {
    if (mode == 1u) {
        return clamp(t, 0.0, 1.0);
    }
    if (mode == 2u) {
        let p = t - 2.0 * floor(t * 0.5);
        return select(p, 2.0 - p, p > 1.0);
    }
    return t - floor(t);
}

fn sample_tex(tex_id: i32, uv: vec2<f32>) -> vec4<f32> {
    let raw_desc = tex_data[u32(tex_id)];
    let off = bitcast<u32>(raw_desc.x);
    let w = max(bitcast<u32>(raw_desc.y), 1u);
    let h = max(bitcast<u32>(raw_desc.z), 1u);
    let wrap_bits = bitcast<u32>(raw_desc.w);
    let wu = wrap_coord(uv.x, wrap_bits & 0xFFu);
    let wv = wrap_coord(uv.y, (wrap_bits >> 8u) & 0xFFu);
    let fx = wu * f32(w - 1u);
    let fy = wv * f32(h - 1u);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let p00 = tex_data[off + y0 * w + x0];
    let p10 = tex_data[off + y0 * w + x1];
    let p01 = tex_data[off + y1 * w + x0];
    let p11 = tex_data[off + y1 * w + x1];
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

fn inst_world_tan(inst: Instance, v: vec3<f32>) -> vec3<f32> {
    // Inverse of `to_object` linear columns gives `to_world` vector transform.
    let r0 = cross(inst.c1.xyz, inst.c2.xyz);
    let r1 = cross(inst.c2.xyz, inst.c0.xyz);
    let r2 = cross(inst.c0.xyz, inst.c1.xyz);
    let det = dot(inst.c0.xyz, r0);
    if (abs(det) < 1.0e-12) {
        return safe_norm(v);
    }
    let inv = 1.0 / det;
    let c0 = vec3<f32>(r0.x, r1.x, r2.x) * inv;
    let c1 = vec3<f32>(r0.y, r1.y, r2.y) * inv;
    let c2 = vec3<f32>(r0.z, r1.z, r2.z) * inv;
    return safe_norm(c0 * v.x + c1 * v.y + c2 * v.z);
}

var<private> rng_state: u32;

fn pcg_hash(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand() -> f32 {
    rng_state = pcg_hash(rng_state);
    return f32(rng_state >> 8u) * (1.0 / 16777216.0);
}

fn hash2(a: u32, b: u32) -> u32 {
    var x = a ^ (b * 0x9e3779b9u);
    x ^= x >> 16u;
    x = x * 0x7feb352du;
    x ^= x >> 15u;
    x = x * 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn noise3(pos: vec3<f32>) -> f32 {
    let fp = floor(pos);
    let tp = pos - fp;
    let fx = i32(clamp(fp.x, -1.0e8, 1.0e8));
    let fy = i32(clamp(fp.y, -1.0e8, 1.0e8));
    let fz = i32(clamp(fp.z, -1.0e8, 1.0e8));
    let bx = bitcast<u32>(fx);
    let by = bitcast<u32>(fy);
    let bz = bitcast<u32>(fz);

    let c000 = f32(hash2(bx, hash2(by, bz)) >> 8u) * (1.0 / 16777216.0);
    let c100 = f32(hash2(bx + 1u, hash2(by, bz)) >> 8u) * (1.0 / 16777216.0);
    let c010 = f32(hash2(bx, hash2(by + 1u, bz)) >> 8u) * (1.0 / 16777216.0);
    let c110 = f32(hash2(bx + 1u, hash2(by + 1u, bz)) >> 8u) * (1.0 / 16777216.0);
    let c001 = f32(hash2(bx, hash2(by, bz + 1u)) >> 8u) * (1.0 / 16777216.0);
    let c101 = f32(hash2(bx + 1u, hash2(by, bz + 1u)) >> 8u) * (1.0 / 16777216.0);
    let c011 = f32(hash2(bx, hash2(by + 1u, bz + 1u)) >> 8u) * (1.0 / 16777216.0);
    let c111 = f32(hash2(bx + 1u, hash2(by + 1u, bz + 1u)) >> 8u) * (1.0 / 16777216.0);

    let x00 = mix(c000, c100, tp.x);
    let x10 = mix(c010, c110, tp.x);
    let x01 = mix(c001, c101, tp.x);
    let x11 = mix(c011, c111, tp.x);
    return mix(mix(x00, x10, tp.y), mix(x01, x11, tp.y), tp.z);
}

fn safe_norm(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v / l, l > 0.0);
}

fn basis_t(n: vec3<f32>) -> vec3<f32> {
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.5);
    return safe_norm(helper - n * dot(n, helper));
}

fn inst_vec(inst: Instance, v: vec3<f32>) -> vec3<f32> {
    return inst.c0.xyz * v.x + inst.c1.xyz * v.y + inst.c2.xyz * v.z;
}

fn inst_point(inst: Instance, q: vec3<f32>) -> vec3<f32> {
    return inst_vec(inst, q) + inst.t.xyz;
}

fn inst_transpose_vec(inst: Instance, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(inst.c0.xyz, v), dot(inst.c1.xyz, v), dot(inst.c2.xyz, v));
}

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    return 1.0 / select(d, vec3<f32>(1.0e-18), abs(d) < vec3<f32>(1.0e-18));
}

fn slab_hit(bmin: vec3<f32>, bmax: vec3<f32>, ro: vec3<f32>, inv_d: vec3<f32>, t_max: f32) -> f32 {
    let a = (bmin - ro) * inv_d;
    let c = (bmax - ro) * inv_d;
    let lo = min(a, c);
    let hi = max(a, c);
    let t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
    let t1 = min(min(hi.x, hi.y), min(hi.z, t_max)) * 1.0000004;
    return select(1.0e30, t0, t0 <= t1);
}

struct Hit {
    t: f32,
    p: vec3<f32>,
    ng: vec3<f32>,
    ns: vec3<f32>,
    base: vec3<f32>,
    emission: vec3<f32>,
    roughness: f32,
    f0: f32,
    glow: f32,
    grain: f32,
    sheen: f32,
    hit: bool,
}

struct BlasResult {
    hit: bool,
    t: f32,
    tri_idx: u32,
    u: f32,
    v: f32,
}

fn intersect_blas(
    node_offset: u32,
    tri_offset: u32,
    lo: vec3<f32>,
    ld: vec3<f32>,
    t_limit: f32,
    any_hit: bool,
) -> BlasResult {
    var res = BlasResult(false, t_limit, 0u, 0.0, 0.0);
    let inv_d = safe_inv(ld);
    let root = nodes[node_offset];
    if (slab_hit(root.bmin_start.xyz, root.bmax_count.xyz, lo, inv_d, res.t) >= 1.0e29) {
        return res;
    }

    var stack_n: array<u32, 32>;
    var stack_t: array<f32, 32>;
    var sp = 0;
    var node_idx = node_offset;

    loop {
        let n = nodes[node_idx];
        let start = bitcast<u32>(n.bmin_start.w);
        let count = bitcast<u32>(n.bmax_count.w);
        if (count > 0u) {
            for (var i = 0u; i < count; i++) {
                let ti = tri_offset + start + i;
                let tri = tris[ti];
                let e1 = tri.e1_pad.xyz;
                let e2 = tri.e2_pad.xyz;
                let pvec = cross(ld, e2);
                let det = dot(e1, pvec);
                if (abs(det) <= 1.0e-18) { continue; }
                let inv_det = 1.0 / det;
                let svec = lo - tri.v0_mat.xyz;
                let u = dot(svec, pvec) * inv_det;
                if (u < -1.0e-6 || u > 1.000001) { continue; }
                let qvec = cross(svec, e1);
                let v = dot(ld, qvec) * inv_det;
                if (v < -1.0e-6 || u + v > 1.000001) { continue; }
                let t = dot(e2, qvec) * inv_det;
                if (t > 0.0 && t < res.t) {
                    res = BlasResult(true, t, ti, u, v);
                    if (any_hit) {
                        return res;
                    }
                }
            }
        } else {
            let l_idx = node_offset + start;
            let r_idx = l_idx + 1u;
            let nl = nodes[l_idx];
            let nr = nodes[r_idx];
            let tl = slab_hit(nl.bmin_start.xyz, nl.bmax_count.xyz, lo, inv_d, res.t);
            let tr = slab_hit(nr.bmin_start.xyz, nr.bmax_count.xyz, lo, inv_d, res.t);
            let near_i = select(r_idx, l_idx, tl <= tr);
            let far_i = select(l_idx, r_idx, tl <= tr);
            let t_near = min(tl, tr);
            let t_far = max(tl, tr);
            if (t_near < 1.0e29) {
                if (t_far < 1.0e29 && sp < 32) {
                    stack_n[sp] = far_i;
                    stack_t[sp] = t_far;
                    sp += 1;
                }
                node_idx = near_i;
                continue;
            }
        }
        var found = false;
        while (sp > 0) {
            sp -= 1;
            if (stack_t[sp] <= res.t) {
                node_idx = stack_n[sp];
                found = true;
                break;
            }
        }
        if (!found) {
            break;
        }
    }
    return res;
}

fn apply_grain(base: vec3<f32>, grain: f32, pos: vec3<f32>) -> vec3<f32> {
    if (grain <= 0.0) {
        return base;
    }
    let n = noise3(pos * 95.0) * 0.6 + noise3(pos * 260.0) * 0.4;
    return base * (1.0 + grain * (n - 0.5));
}

fn intersect_scene(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    var best_t = 1.0e30;
    if (rd.z < 0.0 && ro.z > p.flags.z) {
        best_t = (p.flags.z - ro.z) / rd.z;
    }
    var best_inst = 0u;
    var best_tri = 0u;
    var best_u = 0.0;
    var best_v = 0.0;
    var got_mesh = false;

    if (p.cfg.w > 0u) {
        let inv_d = safe_inv(rd);
        let root = nodes[0u];
        if (slab_hit(root.bmin_start.xyz, root.bmax_count.xyz, ro, inv_d, best_t) < 1.0e29) {
            var stack_n: array<u32, 32>;
            var stack_t: array<f32, 32>;
            var sp = 0;
            var node_idx = 0u;
            loop {
                let n = nodes[node_idx];
                let start = bitcast<u32>(n.bmin_start.w);
                let count = bitcast<u32>(n.bmax_count.w);
                if (count > 0u) {
                    for (var i = 0u; i < count; i++) {
                        let inst_idx = start + i;
                        let inst = instances[inst_idx];
                        let lo = inst_point(inst, ro);
                        let ld = inst_vec(inst, rd);
                        let br = intersect_blas(inst.offsets.x, inst.offsets.y, lo, ld, best_t, false);
                        if (br.hit) {
                            best_t = br.t;
                            best_inst = inst_idx;
                            best_tri = br.tri_idx;
                            best_u = br.u;
                            best_v = br.v;
                            got_mesh = true;
                        }
                    }
                } else {
                    let l_idx = start;
                    let r_idx = start + 1u;
                    let nl = nodes[l_idx];
                    let nr = nodes[r_idx];
                    let tl = slab_hit(nl.bmin_start.xyz, nl.bmax_count.xyz, ro, inv_d, best_t);
                    let tr = slab_hit(nr.bmin_start.xyz, nr.bmax_count.xyz, ro, inv_d, best_t);
                    let near_i = select(r_idx, l_idx, tl <= tr);
                    let far_i = select(l_idx, r_idx, tl <= tr);
                    let t_near = min(tl, tr);
                    let t_far = max(tl, tr);
                    if (t_near < 1.0e29) {
                        if (t_far < 1.0e29 && sp < 32) {
                            stack_n[sp] = far_i;
                            stack_t[sp] = t_far;
                            sp += 1;
                        }
                        node_idx = near_i;
                        continue;
                    }
                }
                var found = false;
                while (sp > 0) {
                    sp -= 1;
                    if (stack_t[sp] <= best_t) {
                        node_idx = stack_n[sp];
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    break;
                }
            }
        }
    }

    if (got_mesh) {
        let inst = instances[best_inst];
        let tri = tris[best_tri];
        let hp = ro + rd * best_t;
        let w0 = 1.0 - best_u - best_v;
        let local_n = tri.n0_pad.xyz * w0 + tri.n1_pad.xyz * best_u + tri.n2_pad.xyz * best_v;
        var ng = safe_norm(inst_transpose_vec(inst, cross(tri.e1_pad.xyz, tri.e2_pad.xyz)));
        var ns = safe_norm(inst_transpose_vec(inst, local_n));
        if (dot(ng, rd) > 0.0) { ng = -ng; }
        if (dot(ns, ng) < 0.0) { ns = -ns; }
        let mat_idx = inst.offsets.z + u32(tri.v0_mat.w + 0.5);
        let m = materials[mat_idx];
        var base = apply_grain(m.base_rough.xyz, m.props.z, hp);
        var rough = m.base_rough.w;
        var metal = m.emission_metal.w;
        var emission = m.emission_metal.xyz;
        var f0 = m.props.x;
        let uv = tri.uv0_uv1.xy * w0 + tri.uv0_uv1.zw * best_u + tri.uv2_pad.xy * best_v;
        if (m.tex_ids.x >= 0) {
            base = base * sample_tex(m.tex_ids.x, uv).xyz;
        }
        if (m.tex_ids.y >= 0) {
            let mr = sample_tex(m.tex_ids.y, uv);
            rough = clamp(mr.y, 0.02, 1.0);
            metal = clamp(mr.z, 0.0, 1.0);
            let lum = 0.2126 * base.x + 0.7152 * base.y + 0.0722 * base.z;
            f0 = 0.04 * (1.0 - metal) + clamp(lum, 0.04, 1.0) * metal;
        }
        if (m.tex_ids.w >= 0) {
            emission = emission * sample_tex(m.tex_ids.w, uv).xyz;
        }
        if (m.tex_ids.z >= 0) {
            let lt = tri.t0.xyz * w0 + tri.t1.xyz * best_u + tri.t2.xyz * best_v;
            let tw = inst_world_tan(inst, lt);
            let det = dot(inst.c0.xyz, cross(inst.c1.xyz, inst.c2.xyz));
            let sign_w = select(tri.t0.w, -tri.t0.w, det < 0.0);
            let t_ortho = safe_norm(tw - ns * dot(ns, tw));
            let b_vec = cross(ns, t_ortho) * sign_w;
            let nm = sample_tex(m.tex_ids.z, uv).xyz;
            let strength = m.tex_params.x;
            let ts = vec3<f32>((nm.x * 2.0 - 1.0) * strength, (nm.y * 2.0 - 1.0) * strength, max(nm.z * 2.0 - 1.0, 0.05));
            var pert = safe_norm(t_ortho * ts.x + b_vec * ts.y + ns * ts.z);
            if (dot(pert, ng) < 0.0) { pert = -pert; }
            ns = pert;
        }
        return Hit(best_t, hp, ng, ns, base, emission, rough, f0, m.props.y, m.props.z, m.props.w, true);
    }

    if (best_t < 1.0e29) {
        let hp = ro + rd * best_t;
        let k = clamp(dot(hp, p.ground_grad.xyz) + 0.5, 0.0, 1.0);
        let ks = k * k * (3.0 - 2.0 * k);
        let base = apply_grain(mix(p.ground_base.xyz, p.ground_other.xyz, ks), p.ground_props.z, hp);
        let n = vec3<f32>(0.0, 0.0, 1.0);
        return Hit(best_t, hp, n, n, base, vec3<f32>(0.0), p.ground_base.w, p.ground_props.x, p.ground_props.y, p.ground_props.z, p.ground_props.w, true);
    }

    return Hit(best_t, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.5, 0.04, 0.0, 0.0, 0.0, false);
}

fn occluded_scene(ro: vec3<f32>, rd: vec3<f32>) -> bool {
    if (rd.z < 0.0 && ro.z > p.flags.z) {
        return true;
    }
    if (p.cfg.w == 0u) {
        return false;
    }
    let inv_d = safe_inv(rd);
    let root = nodes[0u];
    if (slab_hit(root.bmin_start.xyz, root.bmax_count.xyz, ro, inv_d, 1.0e30) >= 1.0e29) {
        return false;
    }
    var stack_n: array<u32, 32>;
    var sp = 0;
    var node_idx = 0u;
    loop {
        let n = nodes[node_idx];
        let start = bitcast<u32>(n.bmin_start.w);
        let count = bitcast<u32>(n.bmax_count.w);
        if (count > 0u) {
            for (var i = 0u; i < count; i++) {
                let inst = instances[start + i];
                let lo = inst_point(inst, ro);
                let ld = inst_vec(inst, rd);
                if (intersect_blas(inst.offsets.x, inst.offsets.y, lo, ld, 1.0e30, true).hit) {
                    return true;
                }
            }
        } else {
            let l_idx = start;
            let r_idx = start + 1u;
            let tl = slab_hit(nodes[l_idx].bmin_start.xyz, nodes[l_idx].bmax_count.xyz, ro, inv_d, 1.0e30);
            let tr = slab_hit(nodes[r_idx].bmin_start.xyz, nodes[r_idx].bmax_count.xyz, ro, inv_d, 1.0e30);
            if (tl < 1.0e29) {
                if (tr < 1.0e29 && sp < 32) {
                    stack_n[sp] = r_idx;
                    sp += 1;
                }
                node_idx = l_idx;
                continue;
            }
            if (tr < 1.0e29) {
                node_idx = r_idx;
                continue;
            }
        }
        if (sp == 0) {
            break;
        }
        sp -= 1;
        node_idx = stack_n[sp];
    }
    return false;
}

fn box_radiance_at(b: Softbox, w: vec3<f32>) -> vec3<f32> {
    let c = dot(w, b.dir_hu.xyz);
    if (c <= 0.0) { return vec3<f32>(0.0); }
    let a = dot(w, b.u_hv.xyz) / (c * b.dir_hu.w);
    let bb = dot(w, b.v_weight.xyz) / (c * b.u_hv.w);
    if (abs(a) >= 1.0 || abs(bb) >= 1.0) { return vec3<f32>(0.0); }
    let a2 = a * a;
    let b2 = bb * bb;
    let t = clamp((1.0 - a2 * a2 - b2 * b2) * 1.8, 0.0, 1.0);
    return b.rad_flags.xyz * (t * t * (3.0 - 2.0 * t));
}

fn box_pdf_at(b: Softbox, w: vec3<f32>) -> f32 {
    let c = dot(w, b.dir_hu.xyz);
    if (c <= 0.0) { return 0.0; }
    let a = dot(w, b.u_hv.xyz) / (c * b.dir_hu.w);
    let bb = dot(w, b.v_weight.xyz) / (c * b.u_hv.w);
    if (abs(a) >= 1.0 || abs(bb) >= 1.0) { return 0.0; }
    return 1.0 / (4.0 * b.dir_hu.w * b.u_hv.w * c * c * c);
}

struct EnvSample {
    lit: vec3<f32>,
    card: vec3<f32>,
}

fn env_box_radiance(w: vec3<f32>) -> EnvSample {
    var lit = vec3<f32>(0.0);
    var card = vec3<f32>(0.0);
    let n = min(p.cfg.z, 16u);
    for (var i = 0u; i < n; i++) {
        let b = p.boxes[i];
        let r = box_radiance_at(b, w);
        if (b.rad_flags.w > 0.5) {
            card += r;
        } else {
            lit += r;
        }
    }
    return EnvSample(lit, card);
}

fn env_pdf(w: vec3<f32>) -> f32 {
    var sum = 0.0;
    let n = min(p.cfg.z, 16u);
    for (var i = 0u; i < n; i++) {
        let b = p.boxes[i];
        sum += b.v_weight.w * box_pdf_at(b, w);
    }
    return sum;
}

fn env_sample(pick: f32, u: f32, v: f32) -> vec3<f32> {
    let n = min(p.cfg.z, 16u);
    if (n == 0u) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    var acc = 0.0;
    var chosen = p.boxes[n - 1u];
    for (var i = 0u; i < n; i++) {
        let b = p.boxes[i];
        acc += b.v_weight.w;
        if (pick < acc) {
            chosen = b;
            break;
        }
    }
    return safe_norm(
        chosen.dir_hu.xyz
            + chosen.u_hv.xyz * ((u * 2.0 - 1.0) * chosen.dir_hu.w)
            + chosen.v_weight.xyz * ((v * 2.0 - 1.0) * chosen.u_hv.w),
    );
}

fn sky_radiance(w: vec3<f32>) -> vec3<f32> {
    return mix(p.sky_horizon.xyz, p.sky_zenith.xyz, clamp(w.z, 0.0, 1.0));
}

fn fresnel_s(f0: f32, c: f32) -> f32 {
    let m = clamp(1.0 - c, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * m2 * m2 * m;
}

fn d_ggx(nh: f32, a2: f32) -> f32 {
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn g1(nx: f32, a2: f32) -> f32 {
    return 2.0 * nx / (nx + sqrt(a2 + (1.0 - a2) * nx * nx));
}

fn visible_normal(v: vec3<f32>, a: f32, u1: f32, u2: f32) -> vec3<f32> {
    let s = safe_norm(vec3<f32>(a * v.x, a * v.y, v.z));
    let z = 1.0 - u1 * (1.0 + s.z);
    let r = sqrt(max((1.0 - z) * (1.0 + z), 0.0));
    let phi = TAU * u2;
    let h = s + vec3<f32>(r * cos(phi), r * sin(phi), z);
    return safe_norm(vec3<f32>(a * h.x, a * h.y, max(h.z, 1.0e-6)));
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    return (a * a) / max(a * a + b * b, 1.0e-18);
}

fn clamp_lum(c: vec3<f32>, mx: f32) -> vec3<f32> {
    let l = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    return select(c, c * (mx / l), l > mx);
}

struct BsdfEval {
    diff: vec3<f32>,
    spec: vec3<f32>,
    pdf: f32,
}

fn eval_bsdf(hit: Hit, spec_p: f32, v: vec3<f32>, l: vec3<f32>) -> BsdfEval {
    if (l.z <= 0.0 || v.z <= 0.0) {
        return BsdfEval(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    }
    let a = max(hit.roughness * hit.roughness, 0.002);
    let a2 = a * a;
    let h = safe_norm(v + l);
    let d = d_ggx(h.z, a2);
    let f = fresnel_s(hit.f0, max(dot(v, h), 0.0));
    let gv = g1(v.z, a2);
    let gl = g1(l.z, a2);
    var spec_s = d * f * gv * gl / (4.0 * v.z);
    if (p.flags.x > 0.5) {
        // Lightweight analytic multi-GGX boost approximating the CPU directional albedo table.
        let rough_loss = a * (0.42 - 0.18 * v.z);
        spec_s *= 1.0 + hit.f0 * max(rough_loss, 0.0);
    }
    let keep = (1.0 - fresnel_s(hit.f0, v.z)) * (1.0 - fresnel_s(hit.f0, l.z));
    var diff = hit.base * (keep * l.z / PI);
    if (hit.sheen > 0.0) {
        let alpha_s = clamp(a, 0.08, 1.0);
        let inv_a = 1.0 / alpha_s;
        let sin2h = max(1.0 - h.z * h.z, 0.0);
        let ndf_s = (2.0 + inv_a) * pow(sin2h, 0.5 * inv_a) / TAU;
        let vis_s = 1.0 / (4.0 * max(l.z + v.z - l.z * v.z, 0.15));
        let tint = mix(hit.base, vec3<f32>(1.0), 0.72);
        let k_s = 1.0 - clamp(hit.sheen, 0.0, 1.0) * pow(1.0 - v.z, 3.0) * 0.45;
        diff = diff * k_s + tint * (clamp(hit.sheen, 0.0, 1.0) * ndf_s * vis_s * l.z);
    }
    let pdf = spec_p * d * gv / (4.0 * v.z) + (1.0 - spec_p) * l.z / PI;
    return BsdfEval(diff, vec3<f32>(spec_s), pdf);
}

fn sample_dir(roughness: f32, spec_p: f32, v: vec3<f32>, pick: f32, x: f32, y: f32) -> vec3<f32> {
    if (pick < spec_p) {
        let a = max(roughness * roughness, 0.002);
        let h = visible_normal(v, a, x, y);
        return h * (2.0 * dot(v, h)) - v;
    }
    let r = sqrt(x);
    let phi = TAU * y;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - x, 0.0)));
}

struct PathOut {
    rad: vec3<f32>,
    alb: vec3<f32>,
    nrm: vec3<f32>,
    depth: f32,
}

fn trace_path(o_in: vec3<f32>, d_in: vec3<f32>) -> PathOut {
    var o = o_in;
    var d = d_in;
    var out_c = vec3<f32>(0.0);
    var through = vec3<f32>(1.0);
    var glossy = vec3<f32>(1.0);
    var last_pdf = 0.0;
    var g_alb = sky_radiance(d_in);
    var g_nrm = vec3<f32>(0.0);
    var g_depth = 100.0;

    let max_depth = p.cfg.x;
    for (var bounce = 0u; bounce < max_depth; bounce++) {
        let h = intersect_scene(o, d);
        if (!h.hit) {
            var l = sky_radiance(d);
            let env_lc = env_box_radiance(d);
            let lit = env_lc.lit;
            let card = env_lc.card;
            var c = vec3<f32>(0.0);
            if (max(max(lit.x, lit.y), lit.z) > 0.0 || max(max(card.x, card.y), card.z) > 0.0) {
                let w = select(power_heuristic(last_pdf, env_pdf(d)), 1.0, bounce == 0u);
                l += lit * w;
                c += glossy * (card * w);
            }
            c += through * l;
            out_c += select(c, clamp_lum(c, 6.0), bounce > 1u);
            break;
        }
        if (bounce == 0u) {
            g_alb = h.base;
            g_nrm = h.ns;
            g_depth = h.t;
        }
        let n = h.ns;
        let tx = basis_t(n);
        let ty = cross(n, tx);
        let wo = -d;
        var v = vec3<f32>(dot(wo, tx), dot(wo, ty), dot(wo, n));
        if (v.z < 1.0e-4) {
            v.z = 1.0e-4;
            v = safe_norm(v);
        }
        if (max(max(h.emission.x, h.emission.y), h.emission.z) > 0.0) {
            out_c += through * h.emission;
        }
        if (h.glow > 0.0) {
            let rim = 1.0 - v.z;
            out_c += through * h.base * (h.glow * (0.25 + rim * rim));
        }
        let spec_p = clamp(fresnel_s(h.f0, v.z) * 3.0 + 0.12, 0.15, 0.8);
        let start = h.p + h.ng * (1.0e-4 + h.t * 2.0e-6);

        // Next-event estimation on softboxes.
        if (p.cfg.z > 0u) {
            let pick_l = rand();
            let ul = rand();
            let vl = rand();
            let ld = env_sample(pick_l, ul, vl);
            let ll = vec3<f32>(dot(ld, tx), dot(ld, ty), dot(ld, n));
            let ng_dot = dot(ld, h.ng);
            let sterm = p.flags.y;
            var term_w = select(0.0, 1.0, ng_dot > 0.0);
            if (sterm > 0.0) {
                let slope = max(1.0 - clamp(dot(h.ng, h.ns), 0.0, 1.0), 0.0);
                let cut = -sterm * slope * 0.65;
                if (ng_dot <= cut) {
                    term_w = 0.0;
                } else if (ng_dot <= 0.0) {
                    term_w = clamp((ng_dot - cut) / max(-cut, 1.0e-5), 0.0, 1.0);
                } else {
                    term_w = 1.0;
                }
            }
            if (ll.z > 0.0 && term_w > 0.0) {
                var lift = 0.0;
                if (sterm > 0.0 && ng_dot < 0.15) {
                    let slope = max(1.0 - clamp(dot(h.ng, h.ns), 0.0, 1.0), 0.0);
                    lift = sterm * slope * 0.012;
                }
                let ev = eval_bsdf(h, spec_p, v, ll);
                let lp = env_pdf(ld);
                let env_lc = env_box_radiance(ld);
                let val = ((ev.diff + ev.spec) * env_lc.lit + ev.spec * env_lc.card) * term_w;
                if (lp > 0.0 && max(max(val.x, val.y), val.z) > 1.0e-6 && !occluded_scene(start + h.ng * lift, ld)) {
                    let c = through * val * (power_heuristic(lp, ev.pdf) / lp);
                    out_c += select(c, clamp_lum(c, 6.0), bounce > 0u);
                }
            }
        }

        let pick_b = rand();
        let ub = rand();
        let vb = rand();
        let lb = sample_dir(h.roughness, spec_p, v, pick_b, ub, vb);
        let evb = eval_bsdf(h, spec_p, v, lb);
        if (evb.pdf <= 1.0e-8) {
            break;
        }
        glossy = through * (evb.spec / evb.pdf);
        through *= (evb.diff + evb.spec) / evb.pdf;
        d = safe_norm(tx * lb.x + ty * lb.y + n * lb.z);
        if (dot(d, h.ng) <= 0.0) {
            break;
        }
        o = start;
        last_pdf = evb.pdf;
        if (bounce >= 2u) {
            let q = min(max(max(through.x, through.y), through.z), 0.95);
            if (rand() >= q) {
                break;
            }
            through *= 1.0 / q;
            glossy *= 1.0 / q;
        }
    }
    return PathOut(out_c, g_alb, g_nrm, g_depth);
}

fn tent(u: f32) -> f32 {
    return select(1.0 - sqrt(max(2.0 - 2.0 * u, 0.0)), sqrt(max(2.0 * u, 0.0)) - 1.0, u < 0.5);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= p.size.x || py >= p.size.y) { return; }

    let w = f32(p.size.x);
    let h = f32(p.size.y);
    let index = py * p.size.x + px;
    let first_s = p.size.z;
    let count = p.size.w;

    let fwd = p.cam_fwd.xyz;
    let right = p.cam_right.xyz;
    let up = p.cam_up.xyz;
    let half_t = p.cam_eye.w;
    let aspect = p.cam_up.w;
    let aperture = p.cam_fwd.w;
    let focus_dist = p.cam_right.w;

    var sum_rad = vec3<f32>(0.0);
    var sum_alb = vec3<f32>(0.0);
    var sum_nrm = vec3<f32>(0.0);
    var sum_d = 0.0;
    var sum_l2 = 0.0;

    let base_hash = pcg_hash(px + pcg_hash(py + pcg_hash(p.cfg.y)));
    for (var s = 0u; s < count; s++) {
        let n = first_s + s;
        rng_state = pcg_hash(base_hash + pcg_hash(n));
        let jx = rand();
        let jy = rand();
        let sx = (f32(px) + 0.5 + tent(jx) * 0.75) / w * 2.0 - 1.0;
        let sy = 1.0 - (f32(py) + 0.5 + tent(jy) * 0.75) / h * 2.0;
        var ro = p.cam_eye.xyz;
        var rd = safe_norm(fwd + right * (sx * half_t * aspect) + up * (sy * half_t));
        if (aperture > 0.0) {
            let focus_p = ro + rd * (focus_dist / max(dot(rd, fwd), 1.0e-5));
            let lr = sqrt(rand()) * aperture;
            let la = TAU * rand();
            ro += right * (lr * cos(la)) + up * (lr * sin(la));
            rd = safe_norm(focus_p - ro);
        }
        let po = trace_path(ro, rd);
        sum_rad += po.rad;
        sum_alb += po.alb;
        sum_nrm += po.nrm;
        sum_d += po.depth;
        let lum = 0.2126 * po.rad.x + 0.7152 * po.rad.y + 0.0722 * po.rad.z;
        sum_l2 += lum * lum;
    }

    let prev_r = select(vec3<f32>(0.0), accum[index].xyz, first_s > 0u);
    let prev_a = select(vec4<f32>(0.0), guide_a[index], first_s > 0u);
    let prev_n = select(vec4<f32>(0.0), guide_n[index], first_s > 0u);
    accum[index] = vec4<f32>(prev_r + sum_rad, 1.0);
    guide_a[index] = prev_a + vec4<f32>(sum_alb, sum_d);
    guide_n[index] = prev_n + vec4<f32>(sum_nrm, sum_l2);
}
