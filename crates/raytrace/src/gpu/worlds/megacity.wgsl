// Progressive path-traced Megacity / Diorama GPU world engine.
// Features:
//  - R4 low-discrepancy progressive accumulation + thin-lens tilt-shift DoF
//  - 2D-DDA articulated architectural kitbashing: recessed curtain walls, 4 corner pilasters,
//    stepped cornice collars, hollow rooftop parapet basins, HVAC chillers, water tanks, antennae,
//    clustered 3D rooftop trees, articulated viaduct skybridges with under-deck trusses & 3D cars
//  - Parallax 3D interior rooms behind every curtain-wall window (ceiling lights, blinds, depth)
//  - Real ray-traced soft sun shadows, hemisphere AO + sky/emissive bounce GI, GGX Fresnel reflections
//  - Crisp 768x192 backlit lightbox signage baked from rust-motion-typeface (zero external assets)
//  - Silky progressive height fog, waterfall streams, mist cloud, searchlight cones, flying traffic

struct Params {
    size: vec4<u32>,    // width, height, first_sample, sample_count
    mode: vec4<u32>,    // style (0=megacity_day, 1=diorama_night), signage_count, seed, frame
    cam: vec4<f32>,     // yaw_rad, pitch_rad, dist, fov_tan
    scene: vec4<f32>,   // density, height_scale, bridge_level, time_s
    fx: vec4<f32>,      // waterfall_amt, mist_amt, greenery_amt, traffic_amt
    col_fog: vec4<f32>, // fog rgb, fog_density
    col_key: vec4<f32>, // key light rgb, key_power
    col_acc: vec4<f32>, // accent neon rgb, exposure
    focus: vec4<f32>,   // focus_dist, aperture_radius, tilt_slope, 0
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var signage_tex: texture_2d<f32>;
@group(0) @binding(2) var signage_samp: sampler;
@group(0) @binding(3) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> guide_a: array<vec4<f32>>; // albedo.rgb, depth
@group(0) @binding(5) var<storage, read_write> guide_n: array<vec4<f32>>; // normal.rgb, luma_sq

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318531;
const PITCH: f32 = 3.2;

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

fn hash21(q: vec2<f32>) -> f32 {
    return fract(sin(dot(q, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn hash22(q: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(hash21(q), hash21(q + vec2<f32>(19.19, 73.47)));
}

fn hash31(q: vec3<f32>) -> f32 {
    return fract(sin(dot(q, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453123);
}

fn vnoise2(x: vec2<f32>) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn vnoise3(x: vec3<f32>) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(hash31(i), hash31(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let b = mix(hash31(i + vec3<f32>(0.0, 1.0, 0.0)), hash31(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let c = mix(hash31(i + vec3<f32>(0.0, 0.0, 1.0)), hash31(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let d = mix(hash31(i + vec3<f32>(0.0, 1.0, 1.0)), hash31(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

fn fbm2(x: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = x;
    for (var i = 0; i < 4; i++) {
        v += a * vnoise2(q);
        q = q * 2.04 + vec2<f32>(1.7, 9.2);
        a *= 0.5;
    }
    return v;
}

fn fbm3(x: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = x;
    for (var i = 0; i < 4; i++) {
        v += a * vnoise3(q);
        q = q * 2.06 + vec3<f32>(3.1, 1.7, 5.2);
        a *= 0.5;
    }
    return v;
}

struct Hit {
    t: f32,
    n: vec3<f32>,
    kind: u32, // 0=miss, 1=curtain_wall, 2=concrete/pilaster/cornice, 3=street, 4=skybridge, 5=hero_monolith, 6=foliage, 7=rooftop_deck, 8=car, 9=hvac_louver, 10=beacon_or_lamp
    cell: vec2<i32>,
    h: f32,
    hw: f32,
}

fn cell_height(cell: vec2<i32>) -> f32 {
    let fc = vec2<f32>(cell);
    let r = hash21(fc + f32(p.mode.z) * 0.13);
    let r2 = hash21(fc * 1.73 + vec2<f32>(11.3, 4.9));
    if (cell.x == 0 && cell.y == 0) {
        return 19.0 * p.scene.y;
    }
    let plaza = smoothstep(0.5, 2.5, abs(fc.x)) * 0.25 + 0.75;
    let ring = smoothstep(14.0, 2.0, length(fc));
    var h = (2.4 + pow(r, 1.50) * 14.5 + ring * 5.2 * r2) * plaza * p.scene.y;
    // Open dramatic street canyons & viewing corridors.
    if ((abs(cell.x) == 1 && cell.y == 2) || (cell.x == 2 && cell.y == 3)) {
        h = 0.0;
    }
    // Keep wide foreground wedge low in diorama_night so nothing blocks the twin waterfall monolith!
    if (p.mode.x == 1u && cell.x >= -3 && cell.x <= 4 && cell.y >= 1 && cell.y <= 7) {
        h = (1.1 + r * 1.9) * p.scene.y;
    }
    if (p.mode.x == 0u && cell.x >= 2 && cell.x <= 6 && cell.y >= 2 && cell.y <= 6) {
        h = (2.0 + r * 3.6) * p.scene.y;
    }
    return h;
}

fn cell_has_tower(cell: vec2<i32>) -> bool {
    if (cell.x == 0 && cell.y == 0) { return true; }
    if ((abs(cell.x) == 1 && cell.y == 2) || (cell.x == 2 && cell.y == 3)) { return false; }
    return hash21(vec2<f32>(cell) + 3.7) < (0.62 + p.scene.x * 0.30);
}

fn intersect_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec3<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    let tnear = max(max(lo.x, lo.y), lo.z);
    let tfar = min(min(hi.x, hi.y), hi.z);
    if (tnear > tfar || tfar < 0.0005) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    var axis = 0.0;
    if (lo.y >= lo.x && lo.y >= lo.z) { axis = 1.0; }
    else if (lo.z >= lo.x) { axis = 2.0; }
    return vec3<f32>(max(tnear, 0.0), tfar, axis);
}

fn intersect_sphere(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, rad: f32) -> f32 {
    let oc = ro - c;
    let b = dot(oc, rd);
    let cc = dot(oc, oc) - rad * rad;
    let disc = b * b - cc;
    if (disc < 0.0) { return -1.0; }
    let t = -b - sqrt(disc);
    return select(-1.0, t, t > 0.001);
}

fn aabb_normal(rd: vec3<f32>, axis: f32) -> vec3<f32> {
    if (axis < 0.5) { return vec3<f32>(-sign(rd.x), 0.0, 0.0); }
    if (axis < 1.5) { return vec3<f32>(0.0, -sign(rd.y), 0.0); }
    return vec3<f32>(0.0, 0.0, -sign(rd.z));
}

fn trace_city_impl(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32, any_hit: bool) -> Hit {
    var best = Hit(max_dist, vec3<f32>(0.0, 1.0, 0.0), 0u, vec2<i32>(0), 0.0, 1.0);
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));

    // Ground street plane (y = 0).
    if (!any_hit && rd.y < -1e-4) {
        let tg = -ro.y / rd.y;
        if (tg > 0.0 && tg < best.t) {
            best = Hit(tg, vec3<f32>(0.0, 1.0, 0.0), 3u, vec2<i32>(0), 0.0, 1.0);
        }
    }

    // Articulated viaduct skybridges: concrete deck, glowing railings, under-deck trusses, 3D cars.
    for (var li = 0; li < 3; li++) {
        let by = (6.0 + f32(li) * 3.5) * p.scene.z;
        if (by <= 1.5) { continue; }
        let bz = (f32(li) - 1.0) * (PITCH * 2.0) + PITCH * 0.5;
        let deck_r = intersect_aabb(ro, inv_rd, vec3<f32>(-24.0, by - 0.16, bz - 0.64), vec3<f32>(24.0, by + 0.16, bz + 0.64));
        if (deck_r.x >= 0.0 && deck_r.x < best.t) {
            if (any_hit) { best.t = deck_r.x; best.kind = 4u; return best; }
            best = Hit(deck_r.x, aabb_normal(rd, deck_r.z), 4u, vec2<i32>(li, 0), by, 0.64);
        }
        // Under-deck girder truss belly
        let truss_r = intersect_aabb(ro, inv_rd, vec3<f32>(-24.0, by - 0.42, bz - 0.44), vec3<f32>(24.0, by - 0.16, bz + 0.44));
        if (truss_r.x >= 0.0 && truss_r.x < best.t) {
            if (any_hit) { best.t = truss_r.x; best.kind = 2u; return best; }
            best = Hit(truss_r.x, aabb_normal(rd, truss_r.z), 2u, vec2<i32>(li, 0), by - 0.16, 0.44);
        }
        // Parapet side rails + rhythmic 3D street lamp posts & glowing heads
        for (var sr = -1; sr <= 1; sr += 2) {
            let rz = bz + f32(sr) * 0.60;
            let rail_r = intersect_aabb(ro, inv_rd, vec3<f32>(-24.0, by + 0.16, rz - 0.045), vec3<f32>(24.0, by + 0.34, rz + 0.045));
            if (rail_r.x >= 0.0 && rail_r.x < best.t) {
                if (any_hit) { best.t = rail_r.x; best.kind = 2u; return best; }
                best = Hit(rail_r.x, aabb_normal(rd, rail_r.z), 2u, vec2<i32>(li, 0), by + 0.34, 0.05);
            }
        }
        if (!any_hit) {
            for (var lp = -4; lp <= 4; lp++) {
                let lx = f32(lp) * 3.8;
                let lz = bz - 0.56;
                let pole = intersect_aabb(ro, inv_rd, vec3<f32>(lx - 0.028, by + 0.16, lz - 0.028), vec3<f32>(lx + 0.028, by + 0.92, lz + 0.028));
                if (pole.x >= 0.0 && pole.x < best.t) {
                    best = Hit(pole.x, aabb_normal(rd, pole.z), 2u, vec2<i32>(li, 0), by + 0.92, 0.03);
                }
                let head = intersect_aabb(ro, inv_rd, vec3<f32>(lx - 0.06, by + 0.88, lz - 0.06), vec3<f32>(lx + 0.06, by + 0.98, lz + 0.18));
                if (head.x >= 0.0 && head.x < best.t) {
                    best = Hit(head.x, aabb_normal(rd, head.z), 10u, vec2<i32>(li, 1), by + 0.98, 0.12);
                }
            }
            // Actual 3D miniature cars cruising along X-spanning viaducts!
            if (p.fx.w > 0.05) {
                let dir_s = select(1.0, -1.0, li % 2 == 0);
                for (var ci = 0; ci < 5; ci++) {
                    let raw_x = (f32(ci) * 6.4 + p.scene.w * 2.2 * dir_s + 16.0) % 32.0 - 16.0;
                    let lane_z = bz + select(-0.24, 0.24, ci % 2 == 0);
                    let body = intersect_aabb(ro, inv_rd, vec3<f32>(raw_x - 0.28, by + 0.16, lane_z - 0.12), vec3<f32>(raw_x + 0.28, by + 0.29, lane_z + 0.12));
                    if (body.x >= 0.0 && body.x < best.t) {
                        best = Hit(body.x, aabb_normal(rd, body.z), 8u, vec2<i32>(ci, li), raw_x, 0.28);
                    }
                    let cab = intersect_aabb(ro, inv_rd, vec3<f32>(raw_x - 0.14, by + 0.29, lane_z - 0.10), vec3<f32>(raw_x + 0.14, by + 0.38, lane_z + 0.10));
                    if (cab.x >= 0.0 && cab.x < best.t) {
                        best = Hit(cab.x, aabb_normal(rd, cab.z), 8u, vec2<i32>(ci, li), raw_x, 0.14);
                    }
                }
            }
        }
        // Crossing Z-span viaduct
        if (li != 1) {
            let bxp = (f32(li) - 1.0) * (PITCH * 2.0) + PITCH * 0.5;
            let byz = by + 0.65;
            let rz_d = intersect_aabb(ro, inv_rd, vec3<f32>(bxp - 0.64, byz - 0.16, -24.0), vec3<f32>(bxp + 0.64, byz + 0.16, 24.0));
            if (rz_d.x >= 0.0 && rz_d.x < best.t) {
                if (any_hit) { best.t = rz_d.x; best.kind = 4u; return best; }
                best = Hit(rz_d.x, aabb_normal(rd, rz_d.z), 4u, vec2<i32>(li, 1), byz, 0.64);
            }
            let rz_t = intersect_aabb(ro, inv_rd, vec3<f32>(bxp - 0.44, byz - 0.42, -24.0), vec3<f32>(bxp + 0.44, byz - 0.16, 24.0));
            if (rz_t.x >= 0.0 && rz_t.x < best.t) {
                if (any_hit) { best.t = rz_t.x; best.kind = 2u; return best; }
                best = Hit(rz_t.x, aabb_normal(rd, rz_t.z), 2u, vec2<i32>(li, 1), byz - 0.16, 0.44);
            }
        }
    }

    // 2D-DDA skyscraper grid with per-cell articulated architectural kitbashing.
    let inv_p = 1.0 / PITCH;
    var cell = vec2<i32>(floor(ro.xz * inv_p));
    let step_x = select(-1, 1, rd.x >= 0.0);
    let step_z = select(-1, 1, rd.z >= 0.0);
    let tdx = abs(PITCH * inv_rd.x);
    let tdz = abs(PITCH * inv_rd.z);
    let next_x = (f32(cell.x) + select(0.0, 1.0, rd.x >= 0.0)) * PITCH;
    let next_z = (f32(cell.y) + select(0.0, 1.0, rd.z >= 0.0)) * PITCH;
    var tmax_x = select(1e9, (next_x - ro.x) * inv_rd.x, abs(rd.x) > 1e-6);
    var tmax_z = select(1e9, (next_z - ro.z) * inv_rd.z, abs(rd.z) > 1e-6);

    for (var i = 0; i < 64; i++) {
        if (abs(cell.x) <= 10 && abs(cell.y) <= 10 && cell_has_tower(cell)) {
            let h = cell_height(cell);
            if (h > 0.25) {
                let fc = vec2<f32>(cell);
                let is_hero = cell.x == 0 && cell.y == 0;
                let pad = select(0.28 + hash21(fc + 7.1) * 0.24, 0.14, is_hero);
                let cx = (fc.x + 0.5) * PITCH;
                let cz = (fc.y + 0.5) * PITCH;
                let hw = PITCH * 0.5 - pad;

                // Fast cell outer bounding check before testing kitbashed sub-parts.
                let cell_b = intersect_aabb(
                    ro, inv_rd,
                    vec3<f32>(cx - hw - 0.14, 0.0, cz - hw - 0.14),
                    vec3<f32>(cx + hw + 0.14, h + 4.4, cz + hw + 0.14),
                );
                if (cell_b.x >= 0.0 && cell_b.x < best.t) {
                    // 1) Distinct architectural archetypes: 0=corporate glass, 1=brutalist finned, 2=terraced eco-tower
                    let arch = select(u32(floor(hash21(fc + 91.3) * 3.0)), 0u, is_hero);
                    let core = intersect_aabb(ro, inv_rd, vec3<f32>(cx - hw, 0.0, cz - hw), vec3<f32>(cx + hw, h, cz + hw));
                    if (core.x >= 0.0 && core.x < best.t) {
                        if (any_hit) { best.t = core.x; best.kind = 1u; return best; }
                        let n = aabb_normal(rd, core.z);
                        let kind = select(select(1u, 5u, is_hero), 7u, n.y > 0.5);
                        best = Hit(core.x, n, kind, cell, h, hw);
                    }

                    if (arch == 1u && h > 5.0) {
                        // Brutalist cantilevered mega-block: protruding horizontal floor fins casting crisp stripe shadows!
                        for (var fi = 1; fi <= 3; fi++) {
                            let fy = h * (f32(fi) * 0.25);
                            let fin = intersect_aabb(
                                ro, inv_rd,
                                vec3<f32>(cx - hw - 0.14, fy - 0.08, cz - hw - 0.14),
                                vec3<f32>(cx + hw + 0.14, fy + 0.08, cz + hw + 0.14),
                            );
                            if (fin.x >= 0.0 && fin.x < best.t) {
                                if (any_hit) { best.t = fin.x; best.kind = 2u; return best; }
                                best = Hit(fin.x, aabb_normal(rd, fin.z), 2u, cell, h, hw);
                            }
                        }
                    } else if (arch == 2u && h > 4.5) {
                        // Terraced eco-residential setback podium with lush mid-height moss deck!
                        let tw = hw * 1.12;
                        let th = h * 0.48;
                        let pod = intersect_aabb(
                            ro, inv_rd,
                            vec3<f32>(cx - tw, 0.0, cz - tw),
                            vec3<f32>(cx + tw, th, cz + tw),
                        );
                        if (pod.x >= 0.0 && pod.x < best.t) {
                            if (any_hit) { best.t = pod.x; best.kind = 1u; return best; }
                            let pn = aabb_normal(rd, pod.z);
                            best = Hit(pod.x, pn, select(1u, 7u, pn.y > 0.5), cell, th, tw);
                        }
                    }

                    // 2) Four protruding structural corner pilasters (breaks up flat cube silhouettes!)
                    let pw = 0.16;
                    let poff = hw - pw * 0.45;
                    for (var sx = -1; sx <= 1; sx += 2) {
                        for (var sz = -1; sz <= 1; sz += 2) {
                            let px = cx + f32(sx) * poff;
                            let pz = cz + f32(sz) * poff;
                            let pr = intersect_aabb(
                                ro, inv_rd,
                                vec3<f32>(px - pw, 0.0, pz - pw),
                                vec3<f32>(px + pw, h + 0.28, pz + pw),
                            );
                            if (pr.x >= 0.0 && pr.x < best.t) {
                                if (any_hit) { best.t = pr.x; best.kind = 2u; return best; }
                                best = Hit(pr.x, aabb_normal(rd, pr.z), 2u, cell, h + 0.28, hw);
                            }
                        }
                    }

                    // 3) Stepped cornice collar & hollow rooftop parapet rim
                    let collar = intersect_aabb(
                        ro, inv_rd,
                        vec3<f32>(cx - hw - 0.08, h - 0.18, cz - hw - 0.08),
                        vec3<f32>(cx + hw + 0.08, h + 0.06, cz + hw + 0.08),
                    );
                    if (collar.x >= 0.0 && collar.x < best.t) {
                        if (any_hit) { best.t = collar.x; best.kind = 2u; return best; }
                        let cn = aabb_normal(rd, collar.z);
                        best = Hit(collar.x, cn, select(2u, 7u, cn.y > 0.5), cell, h, hw);
                    }
                    // Raised parapet rim walls creating realistic shadowed rooftop basin
                    let pt = 0.10;
                    for (var side = 0; side < 4; side++) {
                        var bmin = vec3<f32>(cx - hw, h + 0.06, cz - hw);
                        var bmax = vec3<f32>(cx + hw, h + 0.28, cz + hw);
                        if (side == 0) { bmax.z = cz - hw + pt; }
                        else if (side == 1) { bmin.z = cz + hw - pt; }
                        else if (side == 2) { bmax.x = cx - hw + pt; }
                        else { bmin.x = cx + hw - pt; }
                        let rw = intersect_aabb(ro, inv_rd, bmin, bmax);
                        if (rw.x >= 0.0 && rw.x < best.t) {
                            if (any_hit) { best.t = rw.x; best.kind = 2u; return best; }
                            best = Hit(rw.x, aabb_normal(rd, rw.z), 2u, cell, h, hw);
                        }
                    }

                    // 4) Mechanical penthouse + HVAC chiller boxes + spire antenna
                    if (h > 4.2) {
                        let cw = hw * 0.62;
                        let ch = h + 0.92 + hash21(fc + 21.0) * 1.15;
                        let ph = intersect_aabb(ro, inv_rd, vec3<f32>(cx - cw, h, cz - cw), vec3<f32>(cx + cw, ch, cz + cw));
                        if (ph.x >= 0.0 && ph.x < best.t) {
                            if (any_hit) { best.t = ph.x; best.kind = 2u; return best; }
                            let pn = aabb_normal(rd, ph.z);
                            best = Hit(ph.x, pn, select(2u, 7u, pn.y > 0.5), cell, ch, cw);
                        }
                        // Louvered HVAC chiller unit on penthouse
                        let ac = (hash22(fc + 41.0) - 0.5) * cw * 0.55;
                        let ha = intersect_aabb(
                            ro, inv_rd,
                            vec3<f32>(cx + ac.x - 0.24, ch, cz + ac.y - 0.20),
                            vec3<f32>(cx + ac.x + 0.24, ch + 0.30, cz + ac.y + 0.20),
                        );
                        if (ha.x >= 0.0 && ha.x < best.t) {
                            if (any_hit) { best.t = ha.x; best.kind = 9u; return best; }
                            best = Hit(ha.x, aabb_normal(rd, ha.z), 9u, cell, ch + 0.30, cw);
                        }
                        // Radio spire antenna + blinking red aviation warning beacon on top!
                        if (hash21(fc + 55.0) > 0.42) {
                            let ant_h = ch + 1.95;
                            let ant = intersect_aabb(
                                ro, inv_rd,
                                vec3<f32>(cx - 0.03, ch, cz - 0.03),
                                vec3<f32>(cx + 0.03, ant_h, cz + 0.03),
                            );
                            if (ant.x >= 0.0 && ant.x < best.t) {
                                if (any_hit) { best.t = ant.x; best.kind = 2u; return best; }
                                best = Hit(ant.x, aabb_normal(rd, ant.z), 2u, cell, ant_h, cw);
                            }
                            if (!any_hit) {
                                let bt = intersect_sphere(ro, rd, vec3<f32>(cx, ant_h + 0.06, cz), 0.065);
                                if (bt > 0.0 && bt < best.t) {
                                    best = Hit(bt, normalize(ro + rd * bt - vec3<f32>(cx, ant_h + 0.06, cz)), 10u, cell, ant_h, 0.065);
                                }
                            }
                        }
                    }

                    // 5) Clustered 3D rooftop garden trees (multi-sphere canopies casting real shadows!)
                    if (!any_hit && p.fx.z > 0.15 && hash21(fc + 88.0) > 0.28) {
                        for (var ti = 0; ti < 3; ti++) {
                            let toff = (hash22(fc + vec2<f32>(f32(ti) * 7.3, 19.4)) - 0.5) * hw * 1.15;
                            let tr = 0.16 + hash21(fc + f32(ti) * 3.1) * 0.13;
                            let tc = vec3<f32>(cx + toff.x, h + 0.14 + tr * 0.72, cz + toff.y);
                            let ts = intersect_sphere(ro, rd, tc, tr);
                            if (ts > 0.0 && ts < best.t) {
                                let hp = ro + rd * ts;
                                best = Hit(ts, normalize(hp - tc), 6u, cell, h, hw);
                            }
                        }
                    }
                }
            }
        }
        if (tmax_x < tmax_z) {
            if (tmax_x > best.t) { break; }
            tmax_x += tdx;
            cell.x += step_x;
        } else {
            if (tmax_z > best.t) { break; }
            tmax_z += tdz;
            cell.y += step_z;
        }
    }
    return best;
}

fn trace_city(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    return trace_city_impl(ro, rd, 120.0, false);
}

fn occluded(ro: vec3<f32>, rd: vec3<f32>, dist: f32) -> bool {
    return trace_city_impl(ro, rd, dist, true).kind != 0u;
}

fn sample_billboard(uv: vec2<f32>, slot: f32) -> vec2<f32> {
    let count = max(f32(p.mode.y), 1.0);
    let band = 1.0 / count;
    let sy = (floor(slot % count) + clamp(uv.y, 0.015, 0.985)) * band;
    let sx = clamp(uv.x, 0.015, 0.985);
    return textureSampleLevel(signage_tex, signage_samp, vec2<f32>(sx, sy), 0.0).rg;
}

fn sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let is_night = p.mode.x == 1u;
    let up_t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    if (is_night) {
        let horizon = vec3<f32>(0.08, 0.11, 0.16);
        let zenith = vec3<f32>(0.015, 0.022, 0.042);
        return mix(horizon, zenith, pow(up_t, 0.7));
    }
    let horizon = p.col_fog.rgb * 1.15;
    let zenith = vec3<f32>(0.24, 0.42, 0.52);
    let sun_dir = normalize(vec3<f32>(-0.55, 0.68, 0.48));
    let sun_glow = pow(max(dot(d, sun_dir), 0.0), 48.0) * p.col_key.rgb * 2.5;
    return mix(horizon, zenith, pow(up_t, 0.65)) + sun_glow;
}

fn fresnel_schlick(f0: f32, cos_t: f32) -> f32 {
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * m2 * m2 * m;
}

fn tangent_basis(n: vec3<f32>) -> mat2x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat2x3<f32>(t, b);
}

fn cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(max(u1, 0.0));
    let phi = TAU * u2;
    let tb = tangent_basis(n);
    return normalize(tb[0] * (r * cos(phi)) + tb[1] * (r * sin(phi)) + n * sqrt(max(1.0 - u1, 0.0)));
}

// Parallax 3D room interior behind curtain-wall windows!
fn eval_window_interior(pos: vec3<f32>, n: vec3<f32>, rd: vec3<f32>, cell_f: vec2<f32>, is_night: bool) -> vec4<f32> {
    let horiz = select(pos.x, pos.z, abs(n.x) > 0.5);
    let fx = fract(horiz * 4.8);
    let fy = fract(pos.y * 3.6);
    let wid = vec2<f32>(floor(horiz * 4.8), floor(pos.y * 3.6)) + cell_f * 23.0;
    let r = hash21(wid);
    let floor_r = hash21(vec2<f32>(floor(pos.y * 3.6), cell_f.x * 7.0 + cell_f.y * 13.0));
    let is_pane = smoothstep(0.08, 0.14, fx) * smoothstep(0.92, 0.86, fx)
                * smoothstep(0.14, 0.22, fy) * smoothstep(0.88, 0.80, fy);
    if (is_pane < 0.01) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    // Virtual interior depth along tangent plane.
    let tb = tangent_basis(n);
    let local_d = vec3<f32>(dot(rd, tb[0]), dot(rd, tb[1]), max(-dot(rd, n), 0.12));
    let depth = 0.35 + fract(r * 7.3) * 0.45;
    let back_x = fx + (local_d.x / local_d.z) * depth * 0.35;
    let back_y = fy + (local_d.y / local_d.z) * depth * 0.35;
    let ceil_light = smoothstep(0.68, 0.90, back_y) * smoothstep(0.15, 0.30, back_x) * smoothstep(0.85, 0.70, back_x);
    let blinds = select(1.0, 0.42 + 0.58 * step(0.35, fract(fy * 7.0)), r > 0.72 && fy > 0.55);
    let lit = step(select(0.60, 0.42, is_night), r * 0.70 + floor_r * 0.30);
    let warm = vec3<f32>(1.0, 0.74, 0.38);
    let cool = vec3<f32>(0.40, 0.86, 1.0);
    let pink = vec3<f32>(1.0, 0.32, 0.65);
    var room_c = mix(warm, cool, step(0.48, hash21(wid + 3.9)));
    if (is_night && hash21(wid + 19.1) > 0.88) { room_c = pink; }
    let grad = (0.35 + 0.65 * clamp(back_y, 0.0, 1.0)) * (0.65 + 0.65 * ceil_light);
    let strength = select(0.75, 1.95, is_night) * (0.45 + 0.55 * fract(r * 13.1));
    return vec4<f32>(room_c * grad * blinds * lit * strength, is_pane);
}

struct MatSample {
    albedo: vec3<f32>,
    emit: vec3<f32>,
    rough: f32,
    f0: f32,
}

fn eval_surface(hit: Hit, pos: vec3<f32>, rd: vec3<f32>) -> MatSample {
    let is_night = p.mode.x == 1u;
    let cell_f = vec2<f32>(hit.cell);
    let r_cell = hash21(cell_f + 2.3);
    let r_col = hash21(cell_f + 9.7);
    var mat = MatSample(vec3<f32>(0.16), vec3<f32>(0.0), 0.75, 0.04);

    if (hit.kind == 1u || hit.kind == 5u) {
        let base_wall = select(
            mix(vec3<f32>(0.12, 0.24, 0.24), vec3<f32>(0.24, 0.30, 0.32), r_col),
            mix(vec3<f32>(0.04, 0.048, 0.068), vec3<f32>(0.08, 0.082, 0.105), r_col),
            is_night,
        );
        let win = eval_window_interior(pos, hit.n, rd, cell_f, is_night);
        mat.albedo = mix(base_wall, vec3<f32>(0.05, 0.08, 0.10), win.a * 0.85);
        mat.emit = win.rgb * win.a;
        mat.rough = mix(0.65, 0.09, win.a);
        mat.f0 = mix(0.04, 0.18, win.a);

        // Aspect-matched 4:1 backlit lightbox billboard signage (rust-motion-typeface).
        let horiz = select(pos.x, pos.z, abs(hit.n.x) > 0.5);
        let sign_w = hit.hw * 1.82;
        let sign_h = sign_w * 0.25;
        let sign_y = hit.h - 1.15;
        if (p.mode.y > 0u && hit.h > 4.8 && abs(hit.n.y) < 0.5 && pos.y >= sign_y && pos.y <= sign_y + sign_h) {
            let cx = (cell_f.x + 0.5) * PITCH;
            let cz = (cell_f.y + 0.5) * PITCH;
            let center_h = select(cx, cz, abs(hit.n.x) > 0.5);
            let raw_u = (horiz - center_h) / sign_w + 0.5;
            let flip = (hit.n.x > 0.5) || (hit.n.z < -0.5);
            let local_u = select(raw_u, 1.0 - raw_u, flip);
            let local_v = 1.0 - (pos.y - sign_y) / sign_h;
            if (local_u >= 0.0 && local_u <= 1.0 && r_cell > 0.26) {
                let tex = sample_billboard(vec2<f32>(local_u, local_v), floor(r_cell * 6.0));
                let tint = select(
                    mix(vec3<f32>(0.05, 0.62, 0.72), vec3<f32>(0.92, 0.34, 0.12), step(0.5, r_col)),
                    mix(vec3<f32>(0.05, 0.85, 1.0), vec3<f32>(0.98, 0.22, 0.62), step(0.5, r_col)),
                    is_night,
                );
                let glyph = smoothstep(0.10, 0.55, tex.r);
                let frame = smoothstep(0.15, 0.60, tex.g);
                mat.albedo = tint * 0.15;
                mat.rough = 0.14;
                mat.f0 = 0.08;
                mat.emit = tint * (0.28 + 1.45 * frame) + vec3<f32>(1.15, 1.22, 1.28) * glyph * select(1.6, 2.8, is_night);
            }
        }

        // Diorama hero monolith twin luminous waterfall + glowing crest emblem!
        if (hit.kind == 5u && is_night && hit.n.z > 0.5 && p.fx.x > 0.01) {
            let rel_x = pos.x - 0.5 * PITCH;
            let badge_d = length(vec2<f32>(rel_x, pos.y - 12.6));
            if (badge_d < 0.48) {
                mat.emit += vec3<f32>(2.4, 0.25, 0.16) * smoothstep(0.48, 0.14, badge_d);
            }
            let fall = abs(abs(rel_x) - 0.36);
            if (fall < 0.22 && pos.y < 11.8) {
                let flow = fbm2(vec2<f32>(rel_x * 14.0, pos.y * 1.4 + p.scene.w * 2.8));
                let streak = smoothstep(0.22, 0.02, fall) * (0.45 + 0.85 * flow);
                mat.emit += vec3<f32>(0.72, 0.90, 1.12) * streak * 2.8 * p.fx.x;
            }
        }
    } else if (hit.kind == 2u) {
        // Pilasters, cornices, parapets, trusses.
        let gr = 0.78 + 0.28 * fbm2(pos.xz * 5.0 + pos.y * 3.0);
        mat.albedo = select(vec3<f32>(0.18, 0.24, 0.24), vec3<f32>(0.07, 0.08, 0.10), is_night) * gr;
        mat.rough = 0.52;
        mat.f0 = 0.05;
    } else if (hit.kind == 9u) {
        // Louvered rooftop HVAC chiller with crisp dark horizontal intake slats.
        let slats = select(1.0, 0.35 + 0.65 * step(0.45, fract(pos.y * 18.0)), abs(hit.n.y) < 0.5);
        mat.albedo = select(vec3<f32>(0.22, 0.26, 0.27), vec3<f32>(0.08, 0.09, 0.11), is_night) * slats;
        mat.rough = 0.45;
        mat.f0 = 0.08;
    } else if (hit.kind == 8u) {
        // 3D miniature skybridge vehicle with glossy painted chassis + headlights/taillights!
        let hue = fract(f32(hit.cell.x) * 0.37 + f32(hit.cell.y) * 0.19);
        let paint = mix(vec3<f32>(0.82, 0.22, 0.24), vec3<f32>(0.90, 0.88, 0.82), step(0.4, hue));
        mat.albedo = select(paint, vec3<f32>(0.22, 0.42, 0.78), hue > 0.72);
        mat.rough = 0.16;
        mat.f0 = 0.12;
        if (hit.n.x > 0.5) {
            mat.emit = vec3<f32>(3.2, 2.5, 1.4);
        } else if (hit.n.x < -0.5) {
            mat.emit = vec3<f32>(2.8, 0.24, 0.20);
        }
    } else if (hit.kind == 10u) {
        // Street lamp head (cell.y==1) or blinking red aviation warning beacon on antenna tip.
        let is_lamp = hit.cell.y == 1 && hit.hw > 0.09;
        if (is_lamp) {
            mat.emit = select(vec3<f32>(2.2, 1.8, 1.2), vec3<f32>(1.6, 2.4, 3.0), is_night);
        } else {
            let blink = 0.45 + 0.55 * sin(p.scene.w * 3.8 + hash21(vec2<f32>(hit.cell)) * TAU);
            mat.emit = vec3<f32>(4.2, 0.22, 0.18) * blink;
        }
        mat.albedo = vec3<f32>(0.1);
        mat.rough = 0.2;
    } else if (hit.kind == 7u) {
        // Rooftop deck: textured concrete basin + lush moss gardens.
        let panel = vnoise2(pos.xz * 4.2);
        let concrete = select(vec3<f32>(0.17, 0.21, 0.22), vec3<f32>(0.055, 0.062, 0.078), is_night) * (0.72 + 0.38 * panel);
        let moss = fbm2(pos.xz * 4.4 + cell_f * 2.1);
        let green = mix(vec3<f32>(0.05, 0.19, 0.08), vec3<f32>(0.18, 0.44, 0.17), moss) * select(1.0, 0.45, is_night);
        mat.albedo = mix(concrete, green, smoothstep(0.32, 0.62, moss) * p.fx.z);
        mat.rough = 0.84;
    } else if (hit.kind == 6u) {
        // 3D rooftop garden tree canopy.
        let lf = fbm3(pos * 6.5);
        mat.albedo = mix(vec3<f32>(0.05, 0.18, 0.08), vec3<f32>(0.22, 0.48, 0.16), lf) * select(1.0, 0.45, is_night);
        mat.rough = 0.78;
    } else if (hit.kind == 3u) {
        // Glossy wet asphalt street canyon with crosswalks & crowd specks.
        let st = fract(pos.xz / PITCH);
        let asphalt = select(vec3<f32>(0.14, 0.17, 0.19), vec3<f32>(0.035, 0.04, 0.055), is_night);
        let cross = step(0.15, abs(st.x - 0.5)) * step(0.5, fract(pos.x * 7.0)) * step(abs(st.y - 0.5), 0.11);
        mat.albedo = asphalt + vec3<f32>(0.42, 0.44, 0.46) * cross * select(0.7, 0.35, is_night);
        mat.rough = select(0.32, 0.14, is_night);
        mat.f0 = select(0.05, 0.12, is_night);
        let crowd = hash21(floor(pos.xz * 15.0));
        if (crowd > 0.94) {
            mat.emit = mix(vec3<f32>(1.2, 0.42, 0.22), vec3<f32>(0.48, 0.92, 1.15), hash21(floor(pos.xz * 15.0) + 4.1)) * select(0.9, 1.6, is_night);
        }
    } else if (hit.kind == 4u) {
        // Viaduct skybridge roadway with lane markings, streetlights, cars & pedestrians.
        let along = select(pos.x, pos.z, hit.cell.y == 1);
        let across = select(pos.z, pos.x, hit.cell.y == 1);
        let base_deck = select(vec3<f32>(0.14, 0.21, 0.20), vec3<f32>(0.045, 0.058, 0.072), is_night);
        mat.albedo = base_deck;
        mat.rough = 0.28;
        mat.f0 = 0.06;
        if (hit.n.y > 0.5) {
            let lane = step(abs(sin(across * 10.5)), 0.12) * step(0.45, fract(along * 1.4));
            mat.albedo = mix(mat.albedo, vec3<f32>(0.55, 0.58, 0.52), lane * 0.65);
            let speed = along - p.scene.w * 2.0 * select(1.0, -1.0, hit.cell.x % 2 == 0);
            let car = step(0.93, fract(speed * 0.42 + f32(hit.cell.x) * 0.27)) * p.fx.w;
            if (car > 0.5) {
                mat.emit += mix(vec3<f32>(1.8, 1.15, 0.55), vec3<f32>(1.6, 0.25, 0.22), step(0.5, fract(across * 0.85)));
            }
            let ped = hash21(vec2<f32>(floor(along * 8.0), floor(across * 8.0) + f32(hit.cell.x) * 7.0));
            if (ped > 0.91 && p.fx.w > 0.01) {
                mat.emit += vec3<f32>(0.85, 0.96, 1.1) * 0.7;
            }
        } else {
            let strip = smoothstep(0.06, 0.0, abs(fract(pos.y * 2.0) - 0.5));
            mat.emit += p.col_acc.rgb * strip * select(0.45, 1.1, is_night);
        }
    }
    return mat;
}

// Henyey-Greenstein anisotropic phase function (matches src/volume.rs & Cycles shade_volume.h).
fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * cos_t, 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

// Equiangular importance sampling along [t0, t1] toward a light at position `lpos`.
// Returns vec2(t, pdf).
fn sample_equiangular(ro: vec3<f32>, rd: vec3<f32>, lpos: vec3<f32>, t0: f32, t1: f32, u: f32) -> vec2<f32> {
    let delta = dot(lpos - ro, rd);
    let perp = max(length((lpos - ro) - rd * delta), 0.15);
    let ta = atan((t0 - delta) / perp);
    let tb = atan((t1 - delta) / perp);
    let span = max(tb - ta, 1e-4);
    let t = clamp(delta + perp * tan(ta + u * span), t0, t1);
    let pdf = perp / (span * (perp * perp + (t - delta) * (t - delta)));
    return vec2<f32>(t, max(pdf, 1e-4));
}

// Shadowed volumetric transport:
//  - Equiangular importance sampling + Henyey-Greenstein phase around twin searchlights
//  - Real 2D-DDA building/skybridge occlusion rays inside the searchlight cones (god-ray shafts!)
//  - Billowing waterfall mist cloud & flying hover-traffic streaks
fn sample_volumetrics(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    let is_night = p.mode.x == 1u;
    if (!is_night && p.fx.w <= 0.01) {
        return acc;
    }
    let t_end = min(max_t, 58.0);

    // 1) Equiangular-sampled shadowed searchlight shafts (Cycles shade_volume.h approach).
    if (is_night && t_end > 0.5) {
        let lpos_a = vec3<f32>(-2.4, 15.0, -1.0);
        let ldir_a = normalize(vec3<f32>(0.42, -0.78, 0.46));
        let lpos_b = vec3<f32>(4.8, 16.2, 2.2);
        let ldir_b = normalize(vec3<f32>(-0.34, -0.82, 0.44));
        let samples_v = 4;
        for (var vi = 0; vi < samples_v; vi++) {
            let u = (f32(vi) + rand()) / f32(samples_v);
            // Primary cyan searchlight shaft
            let sa = sample_equiangular(ro, rd, lpos_a, 0.0, t_end, u);
            let qa = ro + rd * sa.x;
            let va = qa - lpos_a;
            let da = length(va);
            let dir_a = va / max(da, 1e-4);
            let cone_a = dot(dir_a, ldir_a);
            if (cone_a > 0.84 && da < 24.0) {
                let spot_a = smoothstep(0.84, 0.96, cone_a) * exp(-da * 0.08);
                let phase_a = hg_phase(dot(rd, -dir_a), 0.58);
                if (!occluded(lpos_a, dir_a, max(da - 0.15, 0.0))) {
                    let wt = (spot_a * phase_a) / (sa.y * f32(samples_v));
                    acc += vec3<f32>(0.42, 0.88, 1.25) * min(wt * 3.8, 1.8);
                }
            }
            // Secondary warm amber accent shaft
            let sb = sample_equiangular(ro, rd, lpos_b, 0.0, t_end, u);
            let qb = ro + rd * sb.x;
            let vb = qb - lpos_b;
            let db = length(vb);
            let dir_b = vb / max(db, 1e-4);
            let cone_b = dot(dir_b, ldir_b);
            if (cone_b > 0.86 && db < 22.0) {
                let spot_b = smoothstep(0.86, 0.97, cone_b) * exp(-db * 0.09);
                let phase_b = hg_phase(dot(rd, -dir_b), 0.55);
                if (!occluded(lpos_b, dir_b, max(db - 0.15, 0.0))) {
                    let wt = (spot_b * phase_b) / (sb.y * f32(samples_v));
                    acc += vec3<f32>(1.05, 0.62, 0.34) * min(wt * 2.2, 1.2);
                }
            }
        }
    }

    // 2) Waterfall mist plume + flying hover-traffic streaks.
    let steps = 12;
    let dt = t_end / f32(steps);
    let j = rand();
    let mist_c = vec3<f32>(0.5 * PITCH, 2.2, 1.2 * PITCH);
    for (var i = 0; i < steps; i++) {
        let t = (f32(i) + j) * dt;
        let q = ro + rd * t;
        if (is_night && p.fx.y > 0.01) {
            let md = length((q - mist_c) * vec3<f32>(0.26, 0.34, 0.26));
            if (md < 1.35) {
                let d = smoothstep(1.35, 0.0, md) * fbm3(q * 0.42 + vec3<f32>(0.0, -p.scene.w * 0.55, 0.0));
                let phase_m = 0.65 + 0.55 * hg_phase(dot(rd, normalize(vec3<f32>(-0.42, 0.62, 0.66))), 0.42);
                acc += vec3<f32>(0.45, 0.62, 0.80) * d * dt * 0.36 * p.fx.y * phase_m;
            }
        }
        if (p.fx.w > 0.01) {
            let ly = floor(q.y * 0.45);
            if (ly >= 2.0 && ly <= 13.0) {
                let fx = fract(q.x * 0.19 + p.scene.w * 0.42 * select(1.0, -1.0, ly % 2.0 == 0.0) + ly * 0.37);
                let fy = abs(fract(q.y * 0.45) - 0.5);
                let fz = abs(fract(q.z * 0.22) - 0.5);
                if (fx > 0.88 && fy < 0.028 && fz < 0.028) {
                    let gc = mix(vec3<f32>(1.5, 0.62, 0.24), vec3<f32>(0.42, 0.94, 1.25), hash21(vec2<f32>(ly, floor(q.z * 0.22))));
                    acc += gc * dt * 0.30 * p.fx.w;
                }
            }
        }
    }
    return acc;
}

struct PathSample {
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    depth: f32,
}

// True 2-bounce path tracer with soft sun shadows, hemisphere GI, GGX Fresnel reflections,
// shadowed volumetric shafts, and bounce-0 guiding passes (albedo, normal, depth).
fn trace_path(cam_o: vec3<f32>, cam_d: vec3<f32>) -> PathSample {
    let is_night = p.mode.x == 1u;
    let sun_dir = normalize(select(vec3<f32>(-0.55, 0.68, 0.48), vec3<f32>(-0.42, 0.62, 0.66), is_night));
    let sun_basis = tangent_basis(sun_dir);
    let sun_radius = select(0.085, 0.14, is_night);

    var ro = cam_o;
    var rd = cam_d;
    var through = vec3<f32>(1.0);
    var out_c = vec3<f32>(0.0);
    var primary_t = 65.0;
    var g_albedo = sky_radiance(cam_d);
    var g_normal = vec3<f32>(0.0);

    for (var bounce = 0; bounce < 2; bounce++) {
        let hit = trace_city(ro, rd);
        if (hit.kind == 0u) {
            out_c += through * sky_radiance(rd);
            break;
        }
        let pos = ro + rd * hit.t;
        let mat = eval_surface(hit, pos, rd);
        if (bounce == 0) {
            primary_t = hit.t;
            // Include emissive signage/window tint in guide albedo so denoising keeps text razor sharp.
            g_albedo = clamp(mat.albedo + mat.emit * 0.45, vec3<f32>(0.0), vec3<f32>(2.5));
            g_normal = hit.n;
        }
        out_c += through * mat.emit;

        // Direct sun illumination with jittered soft shadow ray.
        let s_ang = TAU * rand();
        let s_rad = sqrt(rand()) * sun_radius;
        let s_dir = normalize(sun_dir + (sun_basis[0] * cos(s_ang) + sun_basis[1] * sin(s_ang)) * s_rad);
        let ndl = max(dot(hit.n, s_dir), 0.0);
        let bias = pos + hit.n * 0.025;
        if (ndl > 0.0 && !occluded(bias, s_dir, 40.0)) {
            out_c += through * mat.albedo * p.col_key.rgb * (ndl * p.col_key.w * 1.35);
        }

        // Secondary ray: Fresnel specular reflection (glass/wet streets) OR cosine GI/AO bounce!
        let cos_v = clamp(-dot(rd, hit.n), 0.0, 1.0);
        let fres = fresnel_schlick(mat.f0, cos_v);
        let pick_spec = rand() < clamp(fres * 2.2, 0.04, 0.72);
        let u1 = rand();
        let u2 = rand();
        if (pick_spec) {
            let r_dir = reflect(rd, hit.n);
            let jitter_d = cosine_hemisphere(r_dir, u1, u2);
            rd = normalize(mix(r_dir, jitter_d, mat.rough * mat.rough));
            if (dot(rd, hit.n) <= 0.0) { rd = r_dir; }
            through *= mix(vec3<f32>(1.0), mat.albedo + vec3<f32>(0.2), 0.25) * clamp(fres * 2.4, 0.25, 0.92);
        } else {
            rd = cosine_hemisphere(hit.n, u1, u2);
            through *= mat.albedo * 1.15;
        }
        ro = bias;
    }

    // Smooth height-exponential aerial perspective integrated per sample.
    let h_fog = exp(-max(ro.y, 0.0) * 0.085);
    let d_fog = 1.0 - exp(-primary_t * p.col_fog.w * (0.60 + 0.55 * h_fog));
    out_c = mix(out_c, sky_radiance(cam_d), clamp(d_fog, 0.0, 0.92));
    out_c += sample_volumetrics(cam_o, cam_d, primary_t);
    return PathSample(
        clamp(out_c, vec3<f32>(0.0), vec3<f32>(24.0)),
        g_albedo,
        g_normal,
        primary_t,
    );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= p.size.x || py >= p.size.y) { return; }

    let w = f32(p.size.x);
    let h = f32(p.size.y);
    let aspect = w / h;
    let yaw = p.cam.x;
    let pitch = p.cam.y;
    let dist = p.cam.z;
    let aim = vec3<f32>(0.5 * PITCH, 6.4, 0.5 * PITCH);
    let base_ro = aim + vec3<f32>(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)) * dist;
    let fwd = normalize(aim - base_ro);
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);

    let index = py * p.size.x + px;
    let base = pcg_hash(px + pcg_hash(py + pcg_hash(p.mode.z + p.mode.w * 7919u)));
    let rot = vec4<f32>(
        f32(pcg_hash(base + 1u) >> 8u) * (1.0 / 16777216.0),
        f32(pcg_hash(base + 2u) >> 8u) * (1.0 / 16777216.0),
        f32(pcg_hash(base + 3u) >> 8u) * (1.0 / 16777216.0),
        f32(pcg_hash(base + 4u) >> 8u) * (1.0 / 16777216.0),
    );

    let focus_dist = max(p.focus.x, 4.0);
    let aperture = p.focus.y;
    let first_s = p.size.z;
    let count = p.size.w;

    var sum = vec3<f32>(0.0);
    var sum_alb = vec3<f32>(0.0);
    var sum_nrm = vec3<f32>(0.0);
    var sum_d = 0.0;
    var sum_l2 = 0.0;
    for (var s = 0u; s < count; s++) {
        let n = first_s + s;
        rng_state = pcg_hash(base + pcg_hash(n));
        // Martin Roberts R4 low-discrepancy jitter for smooth AA & bokeh convergence.
        let k = f32(n % 65536u);
        let ld = fract(rot + k * vec4<f32>(0.8566748838, 0.7338918566, 0.6287067210, 0.5385972572));
        let ndc = vec2<f32>(
            ((f32(px) + ld.x) / w * 2.0 - 1.0) * aspect,
            1.0 - (f32(py) + ld.y) / h * 2.0,
        );
        var ray_o = base_ro;
        var ray_d = normalize(fwd + right * (ndc.x * p.cam.w) + up * (ndc.y * p.cam.w));
        if (aperture > 0.0) {
            let focus_p = base_ro + ray_d * focus_dist;
            let lr = sqrt(ld.z) * aperture;
            let la = ld.w * TAU;
            ray_o = base_ro + right * (cos(la) * lr) + up * (sin(la) * lr);
            ray_d = normalize(focus_p - ray_o);
        }
        let ps = trace_path(ray_o, ray_d);
        sum += ps.radiance;
        sum_alb += ps.albedo;
        sum_nrm += ps.normal;
        sum_d += ps.depth;
        let l = 0.2126 * ps.radiance.x + 0.7152 * ps.radiance.y + 0.0722 * ps.radiance.z;
        sum_l2 += l * l;
    }

    let prev = select(vec3<f32>(0.0), accum[index].xyz, first_s > 0u);
    let prev_ga = select(vec4<f32>(0.0), guide_a[index], first_s > 0u);
    let prev_gn = select(vec4<f32>(0.0), guide_n[index], first_s > 0u);
    accum[index] = vec4<f32>(prev + sum, 1.0);
    guide_a[index] = prev_ga + vec4<f32>(sum_alb, sum_d);
    guide_n[index] = prev_gn + vec4<f32>(sum_nrm, sum_l2);
}
