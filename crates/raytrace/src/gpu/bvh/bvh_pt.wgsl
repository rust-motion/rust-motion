// Unified GPU TLAS+BLAS SAH-BVH path tracer (WGSL compute on wgpu 22).
//
// Matches the CPU reference path tracer (`crates/raytrace/src/render.rs`) directly:
//  - Same flattened binned-SAH TLAS and BLAS trees (`nodes` buffer: TLAS at 0..tlas_len, BLAS after)
//  - Same Möller-Trumbore ray-triangle intersection + instance transform + smooth normals
//  - Same ground plane with gradient blend + paper grain value noise
//  - Same GGX VNDF (`visible_normal`) + Lambert + Charlie sheen + rim glow
//  - Same softbox NEE + Veach power-heuristic MIS + reflection-only highlight cards
//  - Same metals, rough glass, alpha cutouts, local lights and environment map
//    (lights and environment tables follow the texels in `tex_data`)
//  - Same thin-lens camera + tent pixel filter + progressive batch accumulation
//  - Auxiliary bounce-0 guiding passes (albedo, normal, depth, luma_sq) for `denoise.rs`
//
// Blocks between `#if` and `#endif` comments are optional parts: the host compiles only those
// that a scene uses (see `shader.rs`).

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318531;

struct BvhNode {
    bmin_start: vec4<f32>, // bmin.xyz, bitcast<f32>(start)
    bmax_count: vec4<f32>, // bmax.xyz, bitcast<f32>(count)
}

struct Tri {
    v0_mat: vec4<f32>, // v0.xyz, f32(mat_slot)
    e1_pad: vec4<f32>, // e1.xyz, bitcast<f32>(colours and second coordinates in tex_data; 0 none)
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
    // node_offset, tri_offset, mat_offset, the glass solid it is a part of
    offsets: vec4<u32>,
}

struct Material {
    base_rough: vec4<f32>,     // base.rgb, roughness
    props: vec4<f32>,          // f0, glow, grain, sheen
    emission_metal: vec4<f32>, // emission.rgb, metallic
    tex_ids: vec4<i32>,        // base_color, metallic_roughness, normal, emissive
    tex_params: vec4<f32>,     // normal_scale, alpha_factor, bit i = slot i reads set 1, dispersion
    extra: vec4<f32>,          // metallic, transmission, ior, flags (1 thin walled, 2 unlit)
    absorb_cutoff: vec4<f32>,  // absorption.rgb, alpha cutoff (0 = opaque, -1 = blend)
    // Where each texture slot lies (base colour, metallic-roughness, normal, emissive):
    uv_mat: array<vec4<f32>, 4>,  // m00, m01, m10, m11
    uv_off: array<vec4<f32>, 2>,  // the offsets of slots 0 and 1, then 2 and 3
    normal_turn: vec4<f32>,       // m00, m01, m10, m11 applied to a normal map's x and y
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
    scene: vec4<u32>,        // light_offset, light_count, has_transmission, coverage bits
    env_tables: vec4<u32>,   // texel_offset, rows_offset, columns_offset, has_light
    env_size: vec4<u32>,     // width, height, has_map, bounced_rays_find_lights
    env_map: vec4<f32>,      // intensity, rotation, caustics (0/1), 0
    cam_eye: vec4<f32>,      // eye.xyz, tan_half_fov
    cam_fwd: vec4<f32>,      // fwd.xyz, aperture
    cam_right: vec4<f32>,    // right.xyz, focus
    cam_up: vec4<f32>,       // up.xyz, aspect
    sky_zenith: vec4<f32>,   // zenith.rgb, 0
    sky_horizon: vec4<f32>,  // horizon.rgb, 0
    backdrop: vec4<f32>,     // rgb, present (0/1)
    ground_other: vec4<f32>, // other.rgb, 0
    ground_grad: vec4<f32>,  // grad.xyz, 0
    ground_base: vec4<f32>,  // base.rgb, roughness
    ground_props: vec4<f32>, // f0, glow, grain, sheen
    ground_extra: vec4<f32>,         // as `Material.extra`
    ground_absorb_cutoff: vec4<f32>, // as `Material.absorb_cutoff`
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

// The coordinates of a texture slot: its matrix and offset applied to the surface's.
fn place(matrix: vec4<f32>, offset: vec2<f32>, uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(dot(matrix.xy, uv), dot(matrix.zw, uv)) + offset;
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

// Shuffled, Owen-scrambled Sobol sampling, as the CPU reference (`rng.rs`) samples: every call
// takes the next two-dimensional point of the sequence, with keys of its own for this pixel and
// dimension, so that the samples of a pixel cover each decision evenly.
var<private> sampler_index: u32;
var<private> sampler_key: u32;
var<private> sampler_dim: u32;

fn mix_bits(v: u32) -> u32 {
    var x = v ^ (v >> 16u);
    x = x * 0x21f0aaadu;
    x ^= x >> 15u;
    x = x * 0x735a2d97u;
    return x ^ (x >> 15u);
}

fn mix_pair(a: u32, b: u32) -> u32 {
    return mix_bits(a ^ (mix_bits(b) + 0x9e3779b9u));
}

// Owen's nested scramble of a binary fraction, given with its first digit in bit 0. Every step
// only carries upward (adding, multiplying by an odd number, xor with a multiple of an even one),
// so each digit is flipped by the digits before it and no others. Scrambling by such hashes is
// Laine and Karras's idea (2011); the steps here are our own. The even multipliers come from the
// key, without which the first few digits are not flipped evenly over keys.
fn nested_scramble(v: u32, key: u32) -> u32 {
    let a = mix_bits(key);
    let b = mix_bits(a);
    var x = v + key;
    x ^= x * (a << 1u);
    x += b;
    x ^= x * (b << 1u);
    x += a >> 7u;
    x ^= x * ((a >> 13u) << 1u);
    x += b >> 11u;
    x ^= x * ((b >> 9u) << 1u);
    x = x * (b | 1u);
    x ^= x * 0x43e1555au;
    return x;
}

// The generator matrix of Sobol's second dimension is Pascal's triangle modulo 2. This returns
// its point with the first digit in bit 0.
fn sobol_second(index: u32) -> u32 {
    var parity = index;
    parity ^= (parity >> 1u) & 0x55555555u;
    parity ^= (parity >> 2u) & 0x33333333u;
    parity ^= (parity >> 4u) & 0x0f0f0f0fu;
    parity ^= (parity >> 8u) & 0x00ff00ffu;
    parity ^= (parity >> 16u) & 0x0000ffffu;
    return parity;
}

fn start_sample(pixel: u32, index: u32) {
    sampler_index = index;
    sampler_key = mix_pair(p.cfg.y, pixel);
    sampler_dim = 0u;
}

fn rand2() -> vec2<f32> {
    let key = mix_pair(sampler_key, sampler_dim);
    sampler_dim += 1u;
    let index = reverseBits(nested_scramble(reverseBits(sampler_index), mix_pair(key, 0u)));
    // The first dimension of Sobol's sequence is the reversed index.
    let x = reverseBits(nested_scramble(index, mix_pair(key, 1u)));
    let y = reverseBits(nested_scramble(sobol_second(index), mix_pair(key, 2u)));
    return vec2<f32>(f32(x >> 8u), f32(y >> 8u)) * (1.0 / 16777216.0);
}

fn rand() -> f32 {
    return rand2().x;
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
    metallic: f32,
    transmission: f32,
    ior: f32,
    absorption: vec3<f32>,
    thin_walled: bool,
    unlit: bool,
    front_face: bool,
    covered: f32, // how much of the surface is there: the alpha of a blended one
    solid: u32, // the glass solid that was hit, or all ones for the ground
    dispersion: f32,
}

//#if GLASS
// The glass solids that the ray is inside of, in the order it entered them. The one entered last
// is what the ray travels through. Every write to it names its slot with a constant: FXC, the
// compiler of DirectX 12, gives up on the loops around a write to a slot that varies.
struct Media {
    absorption: array<vec4<f32>, 4>,
    ior: array<vec4<f32>, 4>, // of red, green and blue
    solid: array<u32, 4>,
    len: u32,
}

var<private> media: Media;

// The index of refraction of a hit's material for red, green and blue.
fn indices(h: Hit) -> vec3<f32> {
    var spread = 0.0;
    if (!h.thin_walled) { spread = max(h.ior - 1.0, 0.0) * 0.025 * max(h.dispersion, 0.0); }
    return max(vec3<f32>(h.ior - spread, h.ior, h.ior + spread), vec3<f32>(1.0));
}

fn media_ior() -> vec3<f32> {
    if (media.len == 0u) { return vec3<f32>(1.0); }
    return media.ior[media.len - 1u].xyz;
}

fn media_sigma() -> vec3<f32> {
    if (media.len == 0u) { return vec3<f32>(0.0); }
    return media.absorption[media.len - 1u].xyz;
}

// Where `solid` was entered last, or 4.
fn media_find(solid: u32) -> u32 {
    var at = 4u;
    for (var i = 0u; i < 4u; i++) {
        if (i < media.len && media.solid[i] == solid) { at = i; }
    }
    return at;
}

// What absorbs light on the way to a hit. A ray that leaves a solid it never entered, as one
// from a camera inside it does, was in that solid.
fn media_absorption(h: Hit) -> vec3<f32> {
    if (media.len > 0u) { return media_sigma(); }
    if (h.transmission > 0.0 && !h.thin_walled && !h.front_face) { return h.absorption; }
    return vec3<f32>(0.0);
}

// The index on the side of a hit that the ray arrives from over the index on the far side, for
// red, green and blue.
fn media_eta(h: Hit) -> vec3<f32> {
    let own = indices(h);
    if (h.thin_walled || h.front_face) { return media_ior() / own; }
    let at = media_find(h.solid);
    if (at == 4u) { return own / media_ior(); }
    // The far side is what is left once this solid is gone.
    var outside = media_ior();
    if (at == media.len - 1u) {
        outside = vec3<f32>(1.0);
        if (at > 0u) { outside = media.ior[at - 1u].xyz; }
    }
    return media_ior() / outside;
}

// Takes the ray through the interface at a hit.
fn media_cross(h: Hit) {
    if (h.thin_walled) { return; }
    if (!h.front_face) {
        // Close the gap that the solid being left leaves in the list.
        let at = media_find(h.solid);
        if (at == 4u) { return; }
        if (at == 0u) {
            media.absorption[0] = media.absorption[1];
            media.ior[0] = media.ior[1];
            media.solid[0] = media.solid[1];
        }
        if (at <= 1u) {
            media.absorption[1] = media.absorption[2];
            media.ior[1] = media.ior[2];
            media.solid[1] = media.solid[2];
        }
        if (at <= 2u) {
            media.absorption[2] = media.absorption[3];
            media.ior[2] = media.ior[3];
            media.solid[2] = media.solid[3];
        }
        media.len -= 1u;
    } else if (media.len < 4u) {
        let absorption = vec4<f32>(h.absorption, 0.0);
        let ior = vec4<f32>(indices(h), 0.0);
        switch media.len {
            case 0u: {
                media.absorption[0] = absorption;
                media.ior[0] = ior;
                media.solid[0] = h.solid;
            }
            case 1u: {
                media.absorption[1] = absorption;
                media.ior[1] = ior;
                media.solid[1] = h.solid;
            }
            case 2u: {
                media.absorption[2] = absorption;
                media.ior[2] = ior;
                media.solid[2] = h.solid;
            }
            default: {
                media.absorption[3] = absorption;
                media.ior[3] = ior;
                media.solid[3] = h.solid;
            }
        }
        media.len += 1u;
    }
}
//#endif

struct BlasResult {
    hit: bool,
    t: f32,
    tri_idx: u32,
    u: f32,
    v: f32,
}

// The vertex colour and alpha at (u, v): white where the mesh has none.
fn tri_color(tri: Tri, u: f32, v: f32) -> vec4<f32> {
    let at = bitcast<u32>(tri.e1_pad.w);
    if (at == 0u) {
        return vec4<f32>(1.0);
    }
    return tex_data[at] * (1.0 - u - v) + tex_data[at + 1u] * u + tex_data[at + 2u] * v;
}

// The texture coordinates of set 0 or 1 at (u, v), and in z whether the mesh has them. A mesh
// without a second set reads the first.
fn tri_uv(tri: Tri, second: bool, u: f32, v: f32) -> vec3<f32> {
    let w = 1.0 - u - v;
    let at = bitcast<u32>(tri.e1_pad.w);
    if (second && at != 0u) {
        let ab = tex_data[at + 3u];
        let c = tex_data[at + 4u];
        return vec3<f32>(ab.xy * w + ab.zw * u + c.xy * v, c.z);
    }
    return vec3<f32>(tri.uv0_uv1.xy * w + tri.uv0_uv1.zw * u + tri.uv2_pad.xy * v, tri.uv2_pad.z);
}

// How much of the surface is there at (u, v): one or zero for a cutout, and the alpha of a
// blended surface.
fn coverage(mat_offset: u32, tri: Tri, u: f32, v: f32) -> f32 {
//#if CUTOUT
    if (p.scene.w == 0u) {
        return 1.0;
    }
    let m = materials[mat_offset + u32(tri.v0_mat.w + 0.5)];
    let cutoff = m.absorb_cutoff.w;
    if (cutoff == 0.0) {
        return 1.0;
    }
    var alpha = m.tex_params.y * tri_color(tri, u, v).w;
    if (m.tex_ids.x >= 0) {
        let uv = tri_uv(tri, (u32(m.tex_params.z + 0.5) & 1u) != 0u, u, v);
        if (uv.z > 0.5) {
            alpha *= sample_tex(m.tex_ids.x, place(m.uv_mat[0], m.uv_off[0].xy, uv.xy)).w;
        }
    }
    if (cutoff > 0.0) {
        return select(0.0, 1.0, alpha >= cutoff);
    }
    return clamp(alpha, 0.0, 1.0);
//#else
    return 1.0;
//#endif
}

// A uniform number in [0, 1) for one ray meeting one triangle, as `scene.rs` draws it.
fn ray_random(o: vec3<f32>, d: vec3<f32>, instance: u32, tri: u32) -> f32 {
    var h = mix_pair(instance, tri);
    h = mix_pair(h, bitcast<u32>(o.x));
    h = mix_pair(h, bitcast<u32>(o.y));
    h = mix_pair(h, bitcast<u32>(o.z));
    h = mix_pair(h, bitcast<u32>(d.x));
    h = mix_pair(h, bitcast<u32>(d.y));
    h = mix_pair(h, bitcast<u32>(d.z));
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Set while a shadow ray walks: it meets every blended surface and weighs it by its alpha,
// where a path meets a random share of them.
var<private> meet_always: bool;

fn meets(covered: f32, o: vec3<f32>, d: vec3<f32>, instance: u32, tri: u32) -> bool {
    return covered >= 1.0
        || (covered > 0.0 && (meet_always || ray_random(o, d, instance, tri) < covered));
}

fn intersect_blas(
    node_offset: u32,
    tri_offset: u32,
    lo: vec3<f32>,
    ld: vec3<f32>,
    t_limit: f32,
    any_hit: bool,
    mat_offset: u32,
    instance: u32,
) -> BlasResult {
    var res = BlasResult(false, t_limit, 0u, 0.0, 0.0);
    let inv_d = safe_inv(ld);
    let root = nodes[node_offset];
    // An empty tree has a root with neither triangles nor children.
    if (bitcast<u32>(root.bmax_count.w) == 0u && bitcast<u32>(root.bmin_start.w) == 0u) {
        return res;
    }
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
                if (t > 0.0 && t < res.t
                    && meets(coverage(mat_offset, tri, u, v), lo, ld, instance, ti)) {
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
                        let br = intersect_blas(inst.offsets.x, inst.offsets.y, lo, ld, best_t, false, inst.offsets.z, inst_idx);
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
        // A mirrored instance turns its triangles inside out.
        let facing = dot(ng, rd) <= 0.0;
        let mirrored = dot(inst.c0.xyz, cross(inst.c1.xyz, inst.c2.xyz)) < 0.0;
        let front_face = facing != mirrored;
        if (!facing) { ng = -ng; }
        if (dot(ns, ng) < 0.0) { ns = -ns; }
        let mat_idx = inst.offsets.z + u32(tri.v0_mat.w + 0.5);
        let m = materials[mat_idx];
        var base = apply_grain(m.base_rough.xyz, m.props.z, hp) * tri_color(tri, best_u, best_v).xyz;
        var rough = m.base_rough.w;
        var metal = m.emission_metal.w;
        var emission = m.emission_metal.xyz;
        let f0 = m.props.x;
        let first = tri_uv(tri, false, best_u, best_v).xy;
        let second = tri_uv(tri, true, best_u, best_v).xy;
        let sets = u32(m.tex_params.z + 0.5);
        if (m.tex_ids.x >= 0) {
            let uv = select(first, second, (sets & 1u) != 0u);
            base = base * sample_tex(m.tex_ids.x, place(m.uv_mat[0], m.uv_off[0].xy, uv)).xyz;
        }
        if (m.tex_ids.y >= 0) {
            let uv = select(first, second, (sets & 2u) != 0u);
            let mr = sample_tex(m.tex_ids.y, place(m.uv_mat[1], m.uv_off[0].zw, uv));
            rough = clamp(rough * mr.y, 0.02, 1.0);
            metal = clamp(metal * mr.z, 0.0, 1.0);
        }
        if (m.tex_ids.w >= 0) {
            let uv = select(first, second, (sets & 8u) != 0u);
            emission = emission * sample_tex(m.tex_ids.w, place(m.uv_mat[3], m.uv_off[1].zw, uv)).xyz;
        }
        if (m.tex_ids.z >= 0) {
            let lt = tri.t0.xyz * w0 + tri.t1.xyz * best_u + tri.t2.xyz * best_v;
            let tw = inst_world_tan(inst, lt);
            let det = dot(inst.c0.xyz, cross(inst.c1.xyz, inst.c2.xyz));
            let sign_w = select(tri.t0.w, -tri.t0.w, det < 0.0);
            let t_ortho = safe_norm(tw - ns * dot(ns, tw));
            let b_vec = cross(ns, t_ortho) * sign_w;
            let uv = select(first, second, (sets & 4u) != 0u);
            let nm = sample_tex(m.tex_ids.z, place(m.uv_mat[2], m.uv_off[1].xy, uv)).xyz;
            let strength = m.tex_params.x;
            let xy = (nm.xy * 2.0 - 1.0) * strength;
            let ts = vec3<f32>(dot(m.normal_turn.xy, xy), dot(m.normal_turn.zw, xy), max(nm.z * 2.0 - 1.0, 0.05));
            var pert = safe_norm(t_ortho * ts.x + b_vec * ts.y + ns * ts.z);
            if (dot(pert, ng) < 0.0) { pert = -pert; }
            ns = pert;
        }
        let bits = u32(m.extra.w + 0.5);
        return Hit(best_t, hp, ng, ns, base, emission, rough, f0, m.props.y, m.props.z, m.props.w, true,
            metal, m.extra.y * (1.0 - clamp(metal, 0.0, 1.0)), m.extra.z, m.absorb_cutoff.xyz,
            (bits & 1u) != 0u, (bits & 2u) != 0u, front_face,
            coverage(inst.offsets.z, tri, best_u, best_v), inst.offsets.w, m.tex_params.w);
    }

    if (best_t < 1.0e29) {
        let hp = ro + rd * best_t;
        let k = clamp(dot(hp, p.ground_grad.xyz) + 0.5, 0.0, 1.0);
        let ks = k * k * (3.0 - 2.0 * k);
        let base = apply_grain(mix(p.ground_base.xyz, p.ground_other.xyz, ks), p.ground_props.z, hp);
        let n = vec3<f32>(0.0, 0.0, 1.0);
        let bits = u32(p.ground_extra.w + 0.5);
        return Hit(best_t, hp, n, n, base, vec3<f32>(0.0), p.ground_base.w, p.ground_props.x, p.ground_props.y, p.ground_props.z, p.ground_props.w, true,
            p.ground_extra.x, p.ground_extra.y * (1.0 - clamp(p.ground_extra.x, 0.0, 1.0)), p.ground_extra.z, p.ground_absorb_cutoff.xyz,
            (bits & 1u) != 0u, (bits & 2u) != 0u, rd.z <= 0.0, 1.0, 0xffffffffu, 0.0);
    }

    return Hit(best_t, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.5, 0.04, 0.0, 0.0, 0.0, false,
        0.0, 0.0, 1.5, vec3<f32>(0.0), false, false, true, 1.0, 0xffffffffu, 0.0);
}

fn occluded_scene(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> bool {
    if (rd.z < 0.0 && ro.z > p.flags.z && (p.flags.z - ro.z) / rd.z < max_t) {
        return true;
    }
    if (p.cfg.w == 0u) {
        return false;
    }
    let inv_d = safe_inv(rd);
    let root = nodes[0u];
    if (slab_hit(root.bmin_start.xyz, root.bmax_count.xyz, ro, inv_d, max_t) >= 1.0e29) {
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
                if (intersect_blas(inst.offsets.x, inst.offsets.y, lo, ld, max_t, true, inst.offsets.z, start + i).hit) {
                    return true;
                }
            }
        } else {
            let l_idx = start;
            let r_idx = start + 1u;
            let tl = slab_hit(nodes[l_idx].bmin_start.xyz, nodes[l_idx].bmax_count.xyz, ro, inv_d, max_t);
            let tr = slab_hit(nodes[r_idx].bmin_start.xyz, nodes[r_idx].bmax_count.xyz, ro, inv_d, max_t);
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

// ---- Environment map -------------------------------------------------------------------------

//#if ENVMAP
fn table_at(off: u32, i: u32) -> f32 {
    return tex_data[off + (i >> 2u)][i & 3u];
}

// The interval of a cumulative table containing u, and the position of u inside it.
fn invert_cdf(off: u32, first: u32, intervals: u32, u: f32) -> vec2<f32> {
    var lo = 0u;
    var hi = intervals;
    loop {
        if (hi - lo <= 1u) { break; }
        let mid = (lo + hi) / 2u;
        if (table_at(off, first + mid) <= u) { lo = mid; } else { hi = mid; }
    }
    let a = table_at(off, first + lo);
    let span = table_at(off, first + lo + 1u) - a;
    var inside = 0.5;
    if (span > 0.0) {
        inside = clamp((u - a) / span, 0.0, 0.999999);
    }
    return vec2<f32>(f32(lo), inside);
}

fn env_texel(x: i32, y: i32) -> vec3<f32> {
    let w = i32(p.env_size.x);
    let h = i32(p.env_size.y);
    let xi = ((x % w) + w) % w;
    let yi = clamp(y, 0, h - 1);
    return tex_data[p.env_tables.x + u32(yi * w + xi)].xyz;
}

fn env_coords(d: vec3<f32>) -> vec2<f32> {
    // Straight up or down has no heading, and atan2(0, 0) is not a number under fast math.
    var heading = 0.0;
    if (d.x != 0.0 || d.y != 0.0) {
        heading = atan2(d.x, d.y);
    }
    let around = heading + p.env_map.y;
    let u = 0.5 + around / TAU;
    let v = acos(clamp(d.z, -1.0, 1.0)) / PI;
    return vec2<f32>(u - floor(u), clamp(v, 0.0, 1.0));
}

fn env_map_radiance(d: vec3<f32>) -> vec3<f32> {
    let uv = env_coords(d);
    let x = uv.x * f32(p.env_size.x) - 0.5;
    let y = uv.y * f32(p.env_size.y) - 0.5;
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let tx = x - floor(x);
    let ty = y - floor(y);
    let top = mix(env_texel(x0, y0), env_texel(x0 + 1, y0), tx);
    let bottom = mix(env_texel(x0, y0 + 1), env_texel(x0 + 1, y0 + 1), tx);
    return mix(top, bottom, ty) * p.env_map.x;
}

fn env_density(x: u32, y: u32, v: f32) -> f32 {
    let at = y * (p.env_size.x + 1u) + x;
    let pr = table_at(p.env_tables.y, y + 1u) - table_at(p.env_tables.y, y);
    let pc = table_at(p.env_tables.z, at + 1u) - table_at(p.env_tables.z, at);
    let st = sin(v * PI);
    if (st <= 1.0e-6) {
        return 0.0;
    }
    return pr * pc * f32(p.env_size.x * p.env_size.y) / (2.0 * PI * PI * st);
}

fn env_map_pdf(d: vec3<f32>) -> f32 {
    if (p.env_tables.w == 0u) {
        return 0.0;
    }
    let uv = env_coords(d);
    let x = min(u32(uv.x * f32(p.env_size.x)), p.env_size.x - 1u);
    let y = min(u32(uv.y * f32(p.env_size.y)), p.env_size.y - 1u);
    return env_density(x, y, uv.y);
}

struct DirPdf {
    d: vec3<f32>,
    pdf: f32,
}

fn env_map_sample(u1: f32, u2: f32) -> DirPdf {
    let row = invert_cdf(p.env_tables.y, 0u, p.env_size.y, u1);
    let y = u32(row.x);
    let col = invert_cdf(p.env_tables.z, y * (p.env_size.x + 1u), p.env_size.x, u2);
    let x = u32(col.x);
    let u = (col.x + col.y) / f32(p.env_size.x);
    let v = (row.x + row.y) / f32(p.env_size.y);
    let around = (u - 0.5) * TAU - p.env_map.y;
    let theta = v * PI;
    let st = sin(theta);
    return DirPdf(vec3<f32>(st * sin(around), st * cos(around), cos(theta)), env_density(x, y, v));
}
//#endif

fn sky_radiance(w: vec3<f32>) -> vec3<f32> {
//#if ENVMAP
    if (p.env_size.z != 0u) {
        return env_map_radiance(w);
    }
//#endif
    return mix(p.sky_horizon.xyz, p.sky_zenith.xyz, clamp(w.z, 0.0, 1.0));
}

// ---- Local lights ----------------------------------------------------------------------------
// Each light is four vec4s, laid out by `Light::words`.

//#if LIGHTS
struct LightSample {
    dir: vec3<f32>,
    distance: f32,
    value: vec3<f32>,
    pdf: f32, // 0 for lights that bounced rays cannot find
    ok: bool,
}

fn no_light() -> LightSample {
    return LightSample(vec3<f32>(0.0), 0.0, vec3<f32>(0.0), 0.0, false);
}

fn light_word(i: u32, k: u32) -> vec4<f32> {
    return tex_data[p.scene.x + i * 4u + k];
}

fn falloff_at(model: f32, range: f32, decay: f32, dist: f32) -> f32 {
    if (model < 0.5) {
        var window = 1.0;
        if (range > 0.0) {
            let q = (dist / range) * (dist / range);
            window = clamp(1.0 - q * q, 0.0, 1.0);
        }
        return window / max(dist * dist, 1.0e-6);
    }
    if (range <= 0.0 || dist >= range) {
        return 0.0;
    }
    return pow(1.0 - dist / range, decay);
}

// Whether a ray can run into the light: only the rectangles.
fn light_hittable(i: u32) -> bool {
    return light_word(i, 0u).w > 2.5;
}

fn light_needs_random(i: u32) -> bool {
    let kind = light_word(i, 0u).w;
    return kind > 2.5 || light_word(i, 1u).w > 0.0;
}

fn sample_light(i: u32, pt: vec3<f32>, u1: f32, u2: f32) -> LightSample {
    let a = light_word(i, 0u);
    let b = light_word(i, 1u);
    let c = light_word(i, 2u);
    let d = light_word(i, 3u);
    if (a.w < 0.5) {
        var dir = a.xyz;
        if (b.w > 0.0) {
            let cos_t = 1.0 - u1 * (1.0 - cos(b.w));
            let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
            let phi = TAU * u2;
            let t = basis_t(a.xyz);
            let bt = cross(a.xyz, t);
            dir = t * (sin_t * cos(phi)) + bt * (sin_t * sin(phi)) + a.xyz * cos_t;
        }
        return LightSample(safe_norm(dir), 1.0e30, b.xyz, 0.0, true);
    }
    if (a.w > 2.5) {
        let target_p = a.xyz + c.xyz * (2.0 * u1 - 1.0) + d.xyz * (2.0 * u2 - 1.0);
        let to = target_p - pt;
        let dist = length(to);
        if (dist <= 1.0e-6) { return no_light(); }
        let dir = to / dist;
        let cr = cross(c.xyz, d.xyz);
        let area = 4.0 * length(cr);
        if (area <= 0.0) { return no_light(); }
        let cos_light = -dot(dir, safe_norm(cr));
        if (cos_light <= 1.0e-6) { return no_light(); }
        let pdf = dist * dist / (area * cos_light);
        return LightSample(dir, dist * 0.999, b.xyz / pdf, pdf, true);
    }
    let to_center = a.xyz - pt;
    let center_distance = length(to_center);
    if (center_distance <= 1.0e-6) { return no_light(); }
    var target_p = a.xyz;
    if (b.w > 0.0) {
        let axis = to_center / center_distance;
        let t = basis_t(axis);
        let bt = cross(axis, t);
        let r = b.w * sqrt(u1);
        let phi = TAU * u2;
        target_p = a.xyz + t * (r * cos(phi)) + bt * (r * sin(phi));
    }
    let to = target_p - pt;
    let dist = length(to);
    if (dist <= 1.0e-6) { return no_light(); }
    let dir = to / dist;
    var strength = falloff_at(d.x, d.y, d.z, center_distance);
    if (a.w > 1.5) {
        let cos_angle = -dot(dir, c.xyz);
        if (cos_angle < d.w) { return no_light(); }
        var cone = 1.0;
        if (c.w > d.w) {
            cone = clamp((cos_angle - d.w) / (c.w - d.w), 0.0, 1.0);
        }
        if (d.x < 0.5) { cone *= cone; }
        strength *= cone;
    }
    let value = b.xyz * strength;
    if (max(max(value.x, value.y), value.z) <= 0.0) { return no_light(); }
    return LightSample(dir, dist, value, 0.0, true);
}

struct LightHit {
    radiance: vec3<f32>,
    t: f32,
    pdf: f32,
}

// Where a ray meets the emitting side of an area light; t < 0 when it does not.
fn hit_light(i: u32, o: vec3<f32>, d: vec3<f32>) -> LightHit {
    let none = LightHit(vec3<f32>(0.0), -1.0, 0.0);
    let a = light_word(i, 0u);
    if (a.w < 2.5) { return none; }
    let radiance = light_word(i, 1u).xyz;
    let hu = light_word(i, 2u).xyz;
    let hv = light_word(i, 3u).xyz;
    let cr = cross(hu, hv);
    let area = 4.0 * length(cr);
    if (area <= 0.0) { return none; }
    let n = safe_norm(cr);
    let cos_light = -dot(d, n);
    if (cos_light <= 1.0e-6) { return none; }
    let t = dot(o - a.xyz, n) / cos_light;
    if (t <= 1.0e-4) { return none; }
    let q = o + d * t - a.xyz;
    let denom = dot(cr, cr);
    let qa = dot(cross(q, hv), cr) / denom;
    let qb = dot(cross(hu, q), cr) / denom;
    if (abs(qa) > 1.0 || abs(qb) > 1.0) { return none; }
    return LightHit(radiance, t, t * t / (area * cos_light));
}
//#endif

// ---- Glass -----------------------------------------------------------------------------------

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let c = clamp(cos_i, 0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - c * c);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let ct = sqrt(1.0 - sin2_t);
    let rs = (eta * c - ct) / (eta * c + ct);
    let rp = (c - eta * ct) / (c + eta * ct);
    return 0.5 * (rs * rs + rp * rp);
}

//#if GLASS
// Reflectance of a rough glass interface for red, green and blue, whose indices `eta` gives.
fn glass_fresnel(h: Hit, eta: vec3<f32>, cos_i: f32) -> vec3<f32> {
    var r = vec3<f32>(fresnel_dielectric(cos_i, eta.x), fresnel_dielectric(cos_i, eta.y), fresnel_dielectric(cos_i, eta.z));
    if (h.thin_walled) { r = 2.0 * r / (vec3<f32>(1.0) + r); }
    return r;
}

// Light that a rough glass surface reflects from `l` toward `v`, times the cosine.
fn glass_reflection(h: Hit, eta: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let a = max(h.roughness * h.roughness, 0.002);
    let a2 = a * a;
    let m = safe_norm(v + l);
    let shape = d_ggx(m.z, a2) * g1(v.z, a2) * g1(l.z, a2) / (4.0 * v.z);
    return glass_fresnel(h, eta, dot(v, m)) * shape;
}

struct GlassBounce {
    l: vec3<f32>,
    weight: vec3<f32>,
    reflected: bool,
    ok: bool,
    colour: i32, // the one colour the path follows from here, or -1 for all three
}

// `eta` is the index on the incoming side over the index on the far side, for red, green and
// blue. Reflection keeps every colour. Refraction by a dispersive interface bends each its own
// way, so a white path goes on with one of them, three times as strong.
fn sample_glass(h: Hit, eta: vec3<f32>, v: vec3<f32>, colour: i32) -> GlassBounce {
    let a = max(h.roughness * h.roughness, 0.002);
    let xy = rand2();
    let m = visible_normal(v, a, xy.x, xy.y);
    let dispersive = eta.x != eta.z;
    var at = 1;
    if (colour >= 0) {
        at = colour;
    } else if (dispersive) {
        at = min(i32(rand() * 3.0), 2);
    }
    let reflectance = glass_fresnel(h, eta, dot(v, m));
    // A white path reflects as often as its three colours do on average.
    var chance = reflectance[at];
    if (colour < 0 && dispersive) { chance = (reflectance.x + reflectance.y + reflectance.z) / 3.0; }
    let reflected = rand() < chance;
    var next_colour = colour;
    let mirror = m * (2.0 * dot(v, m)) - v;
    var l = mirror;
    var tint = vec3<f32>(1.0);
    if (reflected) {
        tint = reflectance / chance;
    } else {
        if (h.thin_walled) {
            l = vec3<f32>(mirror.x, mirror.y, -mirror.z);
            tint = h.base;
        } else {
            let c = dot(v, m);
            let ratio = eta[at];
            let sin2_t = ratio * ratio * max(1.0 - c * c, 0.0);
            if (sin2_t >= 1.0) {
                return GlassBounce(vec3<f32>(0.0), vec3<f32>(0.0), false, false, colour);
            }
            l = safe_norm(m * (ratio * c - sqrt(1.0 - sin2_t)) - v * ratio);
            // The colour tints light once, on its way into the solid.
            if (h.front_face) { tint = h.base; }
            tint *= (1.0 - reflectance[at]) / (1.0 - chance);
            if (dispersive && colour < 0) {
                next_colour = at;
                tint *= select(vec3<f32>(0.0), vec3<f32>(3.0), vec3<bool>(at == 0, at == 1, at == 2));
            }
        }
    }
    if (reflected != (l.z > 0.0) || l.z == 0.0) {
        return GlassBounce(vec3<f32>(0.0), vec3<f32>(0.0), false, false, colour);
    }
    return GlassBounce(l, tint * g1(abs(l.z), a * a), reflected, true, next_colour);
}
//#endif

// ---- Shadow rays -----------------------------------------------------------------------------

struct ShadowRay {
    pass_through: vec3<f32>,
    blocked: bool,
    glass: bool,
    solid: bool, // some of that glass is a solid, which would have bent the light
}

// What a shadow ray finds before max_t. A blended surface takes its alpha's share, and glass
// lets light straight through, tinted.
fn shadow(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> ShadowRay {
//#if GLASS
    let outside = media;
    let found = shadow_walk(ro, rd, max_t);
    media = outside;
    return found;
//#else
    return shadow_walk(ro, rd, max_t);
//#endif
}

fn shadow_walk(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> ShadowRay {
//#if WALK
    if (p.scene.z == 0u && (p.scene.w & 2u) == 0u) {
        return ShadowRay(vec3<f32>(1.0), occluded_scene(ro, rd, max_t), false, false);
    }
    var through = vec3<f32>(1.0);
    var glass = false;
    var solid = false;
    var origin = ro;
    var left = max_t;
    for (var i = 0u; i < 16u; i++) {
        meet_always = true;
        let h = intersect_scene(origin, rd);
        meet_always = false;
        if (!h.hit || h.t >= left) {
//#if GLASS
            // A light inside a solid is reached through it.
            if (left < 1.0e29) { through *= exp(-media_sigma() * left); }
//#endif
            return ShadowRay(through, false, glass, solid);
        }
//#if GLASS
        through *= exp(-media_absorption(h) * h.t);
//#endif
        let step = h.ng * (1.0e-4 + h.t * 2.0e-6);
        var covered = h.covered;
//#if GLASS
        // Glass that is partly there is there or not by chance, as it is for a path.
        if (h.transmission > 0.0 && covered < 1.0) {
            if (ray_random(origin, rd, h.solid, 0xffffffffu) >= covered) {
                origin = h.p - step;
                left -= h.t;
                continue;
            }
            covered = 1.0;
        }
//#endif
        // What gets past the part of the surface that is there.
        var past = vec3<f32>(0.0);
        if (h.transmission > 0.0) {
//#if GLASS
            // A straight line takes its angle to be the one on the rarer side.
            let eta = media_eta(h).y;
            var reflectance = fresnel_dielectric(abs(dot(rd, h.ns)), min(eta, 1.0 / eta));
            past = vec3<f32>(min(h.transmission, 1.0));
            if (h.thin_walled) {
                reflectance = 2.0 * reflectance / (1.0 + reflectance);
                past *= h.base;
            } else if (h.front_face) {
                past *= h.base;
            }
            past *= 1.0 - reflectance;
            glass = true;
            if (!h.thin_walled) { solid = true; }
            media_cross(h);
//#endif
        } else if (covered >= 1.0) {
            return ShadowRay(vec3<f32>(0.0), true, false, false);
        }
        through *= vec3<f32>(1.0 - covered) + past * covered;
        if (max(max(through.x, through.y), through.z) <= 1.0e-4) {
            return ShadowRay(vec3<f32>(0.0), true, false, false);
        }
        origin = h.p - step;
        left -= h.t;
    }
    return ShadowRay(vec3<f32>(0.0), true, false, false);
//#else
    return ShadowRay(vec3<f32>(1.0), occluded_scene(ro, rd, max_t), false, false);
//#endif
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

// The shading normal, tilted back toward the surface's own until the mirror direction of the view
// leaves the surface (`reflecting_normal` in render.rs).
fn reflecting_normal(ng: vec3<f32>, ns: vec3<f32>, v: vec3<f32>, roughness: f32) -> vec3<f32> {
    let mirror = ns * (2.0 * dot(v, ns)) - v;
    let lobe = max(roughness * roughness, 0.002);
    let floor_h = max(min(clamp(4.0 * lobe, 0.02, 0.25), 0.9 * dot(ng, v)), 0.0);
    if (dot(mirror, ng) >= floor_h) {
        return ns;
    }
    let along = mirror - ng * dot(mirror, ng);
    let len = length(along);
    if (len <= 1.0e-6) {
        return ng;
    }
    let raised = along * (sqrt(1.0 - floor_h * floor_h) / len) + ng * floor_h;
    return safe_norm(v + raised);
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
    let metal = clamp(hit.metallic, 0.0, 1.0);
    // A metal reflects its own colour.
    let f0 = mix(vec3<f32>(hit.f0), hit.base, metal);
    let fm = clamp(1.0 - max(dot(v, h), 0.0), 0.0, 1.0);
    let fm2 = fm * fm;
    let f = f0 + (vec3<f32>(1.0) - f0) * (fm2 * fm2 * fm);
    let gv = g1(v.z, a2);
    let gl = g1(l.z, a2);
    var spec = f * (d * gv * gl / (4.0 * v.z));
    if (p.flags.x > 0.5) {
        // Lightweight analytic multi-GGX boost approximating the CPU directional albedo table.
        let rough_loss = a * (0.42 - 0.18 * v.z);
        spec *= vec3<f32>(1.0) + f0 * max(rough_loss, 0.0);
    }
    let keep = (1.0 - fresnel_s(hit.f0, v.z)) * (1.0 - fresnel_s(hit.f0, l.z));
    var diff = hit.base * (keep * l.z / PI) * (1.0 - metal);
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
    return BsdfEval(diff, spec, pdf);
}

fn specular_probability(h: Hit, v: vec3<f32>) -> f32 {
    let dielectric = clamp(fresnel_s(h.f0, v.z) * 3.0 + 0.12, 0.15, 0.8);
    return mix(dielectric, 0.95, clamp(h.metallic, 0.0, 1.0));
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

// The surface a light direction is tested against.
struct Facing {
    l: vec3<f32>, // local frame
    term_w: f32,
    origin: vec3<f32>,
    ok: bool,
}

fn facing(h: Hit, tx: vec3<f32>, ty: vec3<f32>, n: vec3<f32>, start: vec3<f32>, ld: vec3<f32>) -> Facing {
    let l = vec3<f32>(dot(ld, tx), dot(ld, ty), dot(ld, n));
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
    var lift = 0.0;
    if (sterm > 0.0 && ng_dot < 0.15) {
        let slope = max(1.0 - clamp(dot(h.ng, h.ns), 0.0, 1.0), 0.0);
        lift = sterm * slope * 0.012;
    }
    return Facing(l, term_w, start + h.ng * lift, l.z > 0.0 && term_w > 0.0);
}

fn max3(v: vec3<f32>) -> f32 {
    return max(max(v.x, v.y), v.z);
}

fn trace_path(o_in: vec3<f32>, d_in: vec3<f32>) -> PathOut {
    var o = o_in;
    var d = d_in;
    var out_c = vec3<f32>(0.0);
    var through = vec3<f32>(1.0);
    // Specular share of the last surface bounce: what reflection-only cards light, and what
    // a sampled light found past glass may still add.
    var glossy = vec3<f32>(1.0);
    var last_pdf = 0.0;
    var g_alb = sky_radiance(d_in);
    if (p.backdrop.w > 0.5) { g_alb = p.backdrop.xyz; }
    var g_nrm = vec3<f32>(0.0);
    var g_depth = 100.0;
    var guided = false;

    let max_depth = p.cfg.x;
    var bounce = 0u;
    var glass_events = 0u;
    var specular = true;
    var lit_vertex = false;
    var behind_glass = false;
    // Whether any of that glass was solid, so that it bent the ray. With caustics on, nothing
    // samples the lights past a solid.
    var behind_solid = false;
    let caustics = p.env_map.z > 0.5;
    // What the indices have scaled the throughput by: radiance over the index squared is what a
    // ray keeps, so the scale is the square of the index that the path started in over the one
    // that it is in now, as `render.rs` works it out.
    var squeeze = 1.0;
    // The index that the camera is in, which a path learns by leaving a solid that it never
    // entered, and whether it has entered one.
    var started_in = 1.0;
    var entered = false;
    // The one colour a dispersed path follows, or -1 for all three.
    var colour = -1;
//#if GLASS
    media.len = 0u;
//#endif
    // Light samples at the last bounce share their weight with a bounced ray, so a path goes
    // one segment further to find what they sampled, and nothing else.
    let segments = max_depth + select(0u, 1u, max_depth > 0u && p.env_size.w != 0u);
    loop {
        if (bounce >= segments || glass_events > 16u) { break; }
        let closing = bounce == max_depth;
        let h = intersect_scene(o, d);
        // Shadow rays took the diffuse share of the sampled lights straight through glass, so
        // past glass only their specular share is left for the bent ray to add.
        let bent = caustics && behind_solid;
        let counted = lit_vertex && behind_glass && !bent;
//#if LIGHTS
        if (p.scene.y > 0u && bounce + glass_events > 0u) {
            var path = through;
            if (counted) { path = glossy; }
            var reach = 1.0e30;
            if (h.hit) { reach = h.t; }
            for (var i = 0u; i < p.scene.y; i++) {
                let lh = hit_light(i, o, d);
                if (lh.t < 0.0 || lh.t >= reach) { continue; }
                var w = 1.0;
                if (!specular) { w = power_heuristic(last_pdf, lh.pdf); }
                var c = path * lh.radiance * w;
//#if GLASS
                c *= exp(-media_sigma() * lh.t);
//#endif
                out_c += select(c, clamp_lum(c, 6.0), bounce > 1u);
            }
        }
//#endif
        if (!h.hit) {
            // The sky is in the air, whatever the ray still counts itself inside of.
            let air = started_in * started_in / squeeze;
            through *= air;
            glossy *= air;
            // A camera ray that hits nothing shows the colour behind the scene.
            if (bounce + glass_events == 0u && p.backdrop.w > 0.5) {
                out_c += p.backdrop.xyz;
                break;
            }
            var l = vec3<f32>(0.0);
//#if ENVMAP
            if (p.env_size.z == 0u) {
                if (!closing) { l = sky_radiance(d); }
            } else {
                var w = 1.0;
                if (!specular && p.env_tables.w != 0u) {
                    w = power_heuristic(last_pdf, env_map_pdf(d));
                }
                l = env_map_radiance(d) * w;
            }
//#else
            if (!closing) { l = sky_radiance(d); }
//#endif
            var lit = vec3<f32>(0.0);
            var card = vec3<f32>(0.0);
            if (!closing || (lit_vertex && bent)) {
                let env_lc = env_box_radiance(d);
                lit = env_lc.lit;
                card = env_lc.card;
            }
            var c = vec3<f32>(0.0);
            if (max3(lit) > 0.0 || max3(card) > 0.0) {
                var w = 1.0;
                if (!specular) { w = power_heuristic(last_pdf, env_pdf(d)); }
                if (counted) {
                    c += glossy * (lit * w);
                } else {
                    l += lit * w;
                }
                c += glossy * (card * w);
            }
            // Nothing samples the gradient sky, so glass does not change what it adds.
            var path = through;
            if (counted && p.env_size.z != 0u) { path = glossy; }
            c += path * l;
            out_c += select(c, clamp_lum(c, 6.0), bounce > 1u);
            break;
        }
//#if GLASS
        {
            let left = exp(-media_absorption(h) * h.t);
            through *= left;
            glossy *= left;
        }
//#endif
        let wo = -d;
        var n = h.ns;
        // A metal has nothing but its reflection, which a bent normal must not lose.
        if (h.metallic > 0.0) {
            n = reflecting_normal(h.ng, h.ns, wo, h.roughness);
        }
        let tx = basis_t(n);
        let ty = cross(n, tx);
        var v = vec3<f32>(dot(wo, tx), dot(wo, ty), dot(wo, n));
        if (v.z < 1.0e-4) {
            v.z = 1.0e-4;
            v = safe_norm(v);
        }
        if (!closing && max3(h.emission) > 0.0) {
            out_c += through * h.emission;
        }
        if (h.unlit) {
            if (!closing) {
                if (!guided) { g_alb = h.base; g_nrm = n; g_depth = h.t; }
                out_c += through * h.base;
            }
            break;
        }
        if (!closing && h.glow > 0.0) {
            let rim = 1.0 - v.z;
            out_c += through * h.base * (h.glow * (0.25 + rim * rim));
        }
//#if GLASS
        let glass_event = h.transmission > 0.0 && (h.transmission >= 1.0 || rand() < h.transmission);
//#else
        let glass_event = false;
//#endif
        var eta = vec3<f32>(1.0);
//#if GLASS
        if (glass_event) { eta = media_eta(h); }
//#endif
        if (closing && !glass_event) { break; }
        let spec_p = specular_probability(h, v);
        let start = h.p + h.ng * (1.0e-4 + h.t * 2.0e-6);

        // Next-event estimation, one light at a time so that the shader holds a single shadow
        // ray: FXC cannot compile a copy of the traversal for every kind of light. Turn 0 is
        // the softboxes, turn 1 the environment map and the rest the local lights. The outside
        // of glass only takes the lights that no reflected ray can hit.
        var turns = 0u;
        if (!closing && (!glass_event || h.thin_walled || h.front_face)) { turns = 2u + p.scene.y; }
        for (var turn = 0u; turn < turns; turn++) {
            var ld = vec3<f32>(0.0);
            var reach = 1.0e30;
            var lit = vec3<f32>(0.0);
            var card = vec3<f32>(0.0);
            var lp = 0.0;    // density of the sample, if a bounced ray can also hit the light
            var share = 1.0; // what is left to divide by
            if (turn == 0u) {
                if (glass_event || p.cfg.z == 0u) { continue; }
                let pick_l = rand();
                let uv_l = rand2();
                ld = env_sample(pick_l, uv_l.x, uv_l.y);
                lp = env_pdf(ld);
                if (lp <= 0.0) { continue; }
                let env_lc = env_box_radiance(ld);
                lit = env_lc.lit;
                card = env_lc.card;
                share = 1.0 / lp;
            } else if (turn == 1u) {
//#if ENVMAP
                if (glass_event || p.env_tables.w == 0u) { continue; }
                let uv_l = rand2();
                let es = env_map_sample(uv_l.x, uv_l.y);
                if (es.pdf <= 0.0) { continue; }
                ld = es.d;
                lp = es.pdf;
                share = 1.0 / lp;
                lit = env_map_radiance(ld);
//#else
                continue;
//#endif
            } else {
//#if LIGHTS
                let i = turn - 2u;
                if (glass_event && light_hittable(i)) { continue; }
                var uv_l = vec2<f32>(0.0);
                if (light_needs_random(i)) {
                    uv_l = rand2();
                }
                let ls = sample_light(i, start, uv_l.x, uv_l.y);
                if (!ls.ok) { continue; }
                ld = ls.dir;
                reach = ls.distance;
                lit = ls.value;
                lp = ls.pdf;
//#else
                continue;
//#endif
            }

            // What the light adds along a clear shadow ray, and along one through glass.
            var clear = vec3<f32>(0.0);
            var behind = vec3<f32>(0.0);
            var origin = start;
//#if GLASS
            if (glass_event) {
                let l = vec3<f32>(dot(ld, tx), dot(ld, ty), dot(ld, n));
                if (l.z <= 0.0 || dot(ld, h.ng) <= 0.0) { continue; }
                clear = lit * glass_reflection(h, eta, v, l);
                if (max3(clear) <= 1.0e-6) { continue; }
                behind = clear;
            } else {
//#else
            {
//#endif
                let f = facing(h, tx, ty, n, start, ld);
                if (!f.ok) { continue; }
                let ev = eval_bsdf(h, spec_p, v, f.l);
                let value = ((ev.diff + ev.spec) * lit + ev.spec * card) * f.term_w;
                if (max3(value) <= 1.0e-6) { continue; }
                origin = f.origin;
                clear = value * share;
                behind = clear;
                if (lp > 0.0) {
                    // A bounced ray can hit this light too: share the work with it, and past
                    // glass take only the diffuse part; the ray, which bends, finds the rest.
                    clear *= power_heuristic(lp, ev.pdf);
                    behind = ev.diff * lit * f.term_w * share;
                }
            }
            let sh = shadow(origin, ld, reach);
            if (sh.blocked || (caustics && sh.solid && lp > 0.0)) { continue; }
            var c = through * clear;
            if (sh.glass) { c = through * behind; }
            c *= sh.pass_through;
            out_c += select(c, clamp_lum(c, 6.0), bounce > 0u);
        }

//#if GLASS
        if (glass_event) {
            let next = sample_glass(h, eta, v, colour);
            if (!next.ok) { break; }
            d = safe_norm(tx * next.l.x + ty * next.l.y + n * next.l.z);
            if (next.reflected != (dot(d, h.ng) > 0.0)) { break; }
            let step = h.ng * (1.0e-4 + h.t * 2.0e-6);
            o = select(h.p - step, h.p + step, next.reflected);
            through *= next.weight;
            glossy *= next.weight;
            if (!next.reflected) {
                behind_glass = true;
                if (!h.thin_walled) { behind_solid = true; }
                if (!h.thin_walled) {
                    // A path that was white is squeezed as much as the colour it goes on with.
                    colour = next.colour;
                    var at = 1;
                    if (colour >= 0) { at = colour; }
                    if (!h.front_face && !entered && media_find(h.solid) == 4u) {
                        let own = indices(h);
                        started_in = own[at];
                    }
                    entered = entered || h.front_face;
                    media_cross(h);
                    let now = media_ior();
                    let ratio = started_in / now[at];
                    let scale = ratio * ratio;
                    through *= scale / squeeze;
                    glossy *= scale / squeeze;
                    squeeze = scale;
                }
            }
            specular = true;
            glass_events += 1u;
            if (glass_events > 4u) {
                let q = min(max3(through) / squeeze, 0.95);
                if (rand() >= q) { break; }
                through *= 1.0 / q;
                glossy *= 1.0 / q;
            }
            continue;
        }
//#endif
        if (!guided) {
            guided = true;
            g_alb = h.base;
            g_nrm = n;
            g_depth = h.t;
        }
        let pick_b = rand();
        let uv_b = rand2();
        let lb = sample_dir(h.roughness, spec_p, v, pick_b, uv_b.x, uv_b.y);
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
            let q = min(max3(through) / squeeze, 0.95);
            if (rand() >= q) {
                break;
            }
            through *= 1.0 / q;
            glossy *= 1.0 / q;
        }
        specular = false;
        lit_vertex = true;
        behind_glass = false;
        behind_solid = false;
        bounce += 1u;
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
//#if ADAPTIVE
    // With a noise threshold, the second half of `accum` holds every pixel's error estimate:
    // the sum and sum of squares of a perceptual brightness, and whether it has converged.
    let noise = p.flags.w;
    let stats_index = p.size.x * p.size.y + index;
    var stats = vec4<f32>(0.0);
    if (p.size.z > 0u) {
        stats = accum[stats_index];
        if (stats.z > 0.5) { return; }
    }
//#endif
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

    for (var s = 0u; s < count; s++) {
        start_sample(index, first_s + s);
        let jitter = rand2();
        let sx = (f32(px) + 0.5 + tent(jitter.x) * 0.75) / w * 2.0 - 1.0;
        let sy = 1.0 - (f32(py) + 0.5 + tent(jitter.y) * 0.75) / h * 2.0;
        var ro = p.cam_eye.xyz;
        var rd = safe_norm(fwd + right * (sx * half_t * aspect) + up * (sy * half_t));
        if (aperture > 0.0) {
            let focus_p = ro + rd * (focus_dist / max(dot(rd, fwd), 1.0e-5));
            let lens = rand2();
            let lr = sqrt(lens.x) * aperture;
            let la = TAU * lens.y;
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
//#if ADAPTIVE
        let capped = min(lum, 4.0);
        let brightness = sqrt(capped / (1.0 + capped));
        stats.x += brightness;
        stats.y += brightness * brightness;
//#endif
    }

    let prev_r = select(vec4<f32>(0.0), accum[index], first_s > 0u);
    let prev_a = select(vec4<f32>(0.0), guide_a[index], first_s > 0u);
    let prev_n = select(vec4<f32>(0.0), guide_n[index], first_s > 0u);
    let used = prev_r.w + f32(count);
    accum[index] = vec4<f32>(prev_r.xyz + sum_rad, used);
    guide_a[index] = prev_a + vec4<f32>(sum_alb, sum_d);
    guide_n[index] = prev_n + vec4<f32>(sum_nrm, sum_l2);
//#if ADAPTIVE
    // As the CPU reference: from 96 samples, every 32.
    if (used >= 96.0 && u32(used) % 32u == 0u) {
        let mean = stats.x / used;
        let variance = max(stats.y / used - mean * mean, 0.0);
        if (sqrt(variance / used) < noise) { stats.z = 1.0; }
    }
    accum[stats_index] = stats;
//#endif
}
