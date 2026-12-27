// Agent-first Retro CRT Command Deck & Cyberspace Tunnel shader.
// Draws a 3D perspective wireframe corridor opening to a starfield, sunlit raymarched volumetric
// cumulus clouds, a 4x2 bank of curved CRT monitors (each showing distinct live procedural
// telemetry/earth/spectrum/rainbow/matrix content with scanlines and phosphor masks), and a
// backlit glowing command console.

struct Params {
    size: vec4<u32>,   // width, height, frame, seed
    mode: vec4<u32>,   // monitor_count, flags, unused, unused
    scene: vec4<f32>,  // time_s, cloud_density, grid_glow, scanlines
    color: vec4<f32>,  // grid rgb, exposure
    accent: vec4<f32>, // console phosphor rgb, unused
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;

const PI: f32 = 3.14159265;

fn hash21(q: vec2<f32>) -> f32 {
    return fract(sin(dot(q, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn hash31(q: vec3<f32>) -> f32 {
    return fract(sin(dot(q, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453123);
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

fn fbm3(x: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = x;
    for (var i = 0; i < 5; i++) {
        v += a * vnoise3(q);
        q = q * 2.04 + vec3<f32>(2.7, 1.3, 4.1);
        a *= 0.5;
    }
    return v;
}

fn vnoise2(x: vec2<f32>) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn rainbow(t: f32) -> vec3<f32> {
    return 0.5 + 0.5 * cos(6.28318 * (t + vec3<f32>(0.0, 0.33, 0.67)));
}

// Volumetric cumulus cloud bank billowing dramatically through the wireframe tunnel.
fn trace_clouds(ro: vec3<f32>, rd: vec3<f32>) -> vec4<f32> {
    let t_s = p.scene.x;
    var trans = 1.0;
    var light = vec3<f32>(0.0);
    let sun = normalize(vec3<f32>(-0.55, 0.72, 0.42));
    for (var i = 0; i < 40; i++) {
        let t = 1.8 + f32(i) * 0.26;
        let q = ro + rd * t;
        if (abs(q.x) > 5.2 || q.y < -1.9 || q.y > 2.0) { continue; }
        let bank_l = length((q - vec3<f32>(-2.45, -0.75, 5.4)) * vec3<f32>(0.34, 0.56, 0.24));
        let bank_r = length((q - vec3<f32>(2.35, -0.55, 6.0)) * vec3<f32>(0.30, 0.46, 0.22));
        let puff_c = length((q - vec3<f32>(0.2, -1.25, 7.6)) * vec3<f32>(0.28, 0.75, 0.25));
        let base = max(1.0 - min(min(bank_l, bank_r), puff_c), 0.0);
        if (base <= 0.02) { continue; }
        let n = fbm3(q * 0.95 + vec3<f32>(t_s * 0.10, 0.0, t_s * 0.16));
        let dens = max(n + base * 0.92 - 0.80, 0.0) * p.scene.y * 2.8;
        if (dens > 0.01) {
            let n_sun = fbm3((q + sun * 0.42) * 0.95 + vec3<f32>(t_s * 0.10, 0.0, t_s * 0.16));
            let occ = clamp(1.0 - max(n_sun - n + 0.08, 0.0) * 3.1, 0.12, 1.0);
            let sun_col = vec3<f32>(1.28, 1.20, 1.06) * occ * 1.55;
            let sky_col = vec3<f32>(0.18, 0.22, 0.34) * (0.4 + 0.6 * clamp(q.y * 0.5 + 0.45, 0.0, 1.0));
            let a = 1.0 - exp(-dens * 0.58);
            light += trans * a * (sun_col + sky_col);
            trans *= (1.0 - a);
            if (trans < 0.02) { break; }
        }
    }
    return vec4<f32>(light, 1.0 - trans);
}

fn grid_line(v: f32, width: f32) -> f32 {
    let f = abs(fract(v) - 0.5);
    return smoothstep(width, width * 0.22, 0.5 - f);
}

fn render_viewport(uv: vec2<f32>) -> vec3<f32> {
    let t = p.scene.x;
    let ndc = uv * 2.0 - 1.0;
    let ro = vec3<f32>(0.0, 0.15, 0.0);
    let rd = normalize(vec3<f32>(ndc.x * 1.42, ndc.y * 0.82, 1.0));

    // Deep space background with subtle stars.
    var col = vec3<f32>(0.01, 0.01, 0.02);
    let star_cell = floor(ndc * 90.0);
    let star_r = hash21(star_cell);
    if (star_r > 0.992) {
        let twinkle = 0.65 + 0.35 * sin(t * 2.5 + star_r * 99.0);
        col += vec3<f32>(0.9, 0.95, 1.0) * twinkle * 1.2;
    }

    // 3D perspective wireframe corridor box (walls, ceiling, floor).
    let hw = 3.2;
    let hh = 1.95;
    let z_far = 11.5;
    var best_t = 1e9;
    var hit_grid = 0.0;
    var is_floor = false;
    var floor_pos = vec3<f32>(0.0);

    // Side walls x = +-hw
    if (abs(rd.x) > 1e-4) {
        let tx = (select(-hw, hw, rd.x > 0.0) - ro.x) / rd.x;
        let q = ro + rd * tx;
        if (tx > 0.0 && q.z < z_far && abs(q.y) < hh) {
            best_t = tx;
            hit_grid = max(grid_line(q.y * 2.2, 0.045), grid_line((q.z + t * 0.4) * 1.4, 0.045));
        }
    }
    // Ceiling y = +hh, Floor y = -hh
    if (abs(rd.y) > 1e-4) {
        let ty = (select(-hh, hh, rd.y > 0.0) - ro.y) / rd.y;
        let q = ro + rd * ty;
        if (ty > 0.0 && q.z < z_far && abs(q.x) < hw && ty < best_t) {
            best_t = ty;
            is_floor = rd.y < 0.0;
            floor_pos = q;
            hit_grid = max(grid_line(q.x * 2.2, 0.045), grid_line((q.z + t * 0.4) * 1.4, 0.045));
        }
    }
    if (best_t < 1e8) {
        let fade = smoothstep(z_far, 2.0, best_t);
        if (is_floor) {
            // Digital topographic floor inside the corridor.
            let elev = vnoise2(floor_pos.xz * 0.75 + vec2<f32>(0.0, t * 0.2));
            let topo = smoothstep(0.4, 0.7, elev);
            col = mix(vec3<f32>(0.08, 0.10, 0.28), vec3<f32>(0.36, 0.46, 0.78), topo) * 0.65 * fade;
        }
        col += p.color.rgb * hit_grid * (0.45 + 0.95 * fade) * p.scene.z;
    }

    // Raymarched sunlit cumulus clouds erupting through the wireframe corridor!
    let clouds = trace_clouds(ro, rd);
    col = mix(col, clouds.rgb, clouds.a);

    // Outer frame border glow.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    col += p.accent.rgb * smoothstep(0.025, 0.0, edge) * 0.55;
    return col;
}

fn crt_content(idx: u32, uv: vec2<f32>) -> vec3<f32> {
    let t = p.scene.x;
    switch idx {
        case 0u: { // scrolling matrix green/amber telemetry
            let g = floor(uv * vec2<f32>(18.0, 14.0));
            let r = hash21(g + vec2<f32>(0.0, floor(t * 6.0)));
            let on = step(0.55, r);
            return mix(vec3<f32>(0.08, 1.0, 0.28), vec3<f32>(1.0, 0.52, 0.10), step(0.84, r)) * on * 1.3;
        }
        case 1u: { // curved planetary horizon + stars
            let d = length(uv - vec2<f32>(0.85, 0.15));
            let rim = smoothstep(0.08, 0.0, abs(d - 0.68));
            let st = step(0.96, hash21(floor(uv * 55.0)));
            return vec3<f32>(0.02, 0.03, 0.06) + vec3<f32>(0.85) * st + rainbow(uv.y * 0.8 + t * 0.05) * rim * 1.6;
        }
        case 2u: { // analog rainbow spectrum wave
            let wave = sin(uv.x * 10.0 + t * 1.5) * 0.06 + uv.y;
            let bar = 0.5 + 0.5 * sin(uv.y * 28.0);
            return rainbow(wave * 1.2 + t * 0.08) * (0.45 + 0.75 * bar) * 1.1;
        }
        case 3u: { // wireframe Earth globe with continents
            let q = (uv - 0.5) * 2.15;
            let r2 = dot(q, q);
            if (r2 > 0.96) { return vec3<f32>(0.02, 0.04, 0.12); }
            let z = sqrt(1.0 - r2);
            let lon = atan2(q.x, z) + t * 0.35;
            let lat = asin(clamp(q.y, -1.0, 1.0));
            let grid = max(grid_line(lon * 2.5, 0.08), grid_line(lat * 3.0, 0.08));
            let land = smoothstep(0.48, 0.56, vnoise2(vec2<f32>(lon * 1.8, lat * 2.2)));
            return mix(vec3<f32>(0.06, 0.25, 0.85), vec3<f32>(0.30, 0.92, 0.42), land) * (0.4 + 0.6 * z) + vec3<f32>(0.5, 0.85, 1.0) * grid * 0.7;
        }
        case 4u: { // sunset rainbow horizon
            let sky = rainbow(uv.y * 0.9 + 0.55);
            let horiz = smoothstep(0.46, 0.35, uv.y);
            let st = step(0.95, hash21(floor(uv * 40.0))) * horiz;
            return mix(sky * 1.2, vec3<f32>(0.05, 0.08, 0.18), horiz) + vec3<f32>(1.0) * st;
        }
        case 5u: { // pixel-grid world map readout
            let cell = floor(uv * vec2<f32>(24.0, 16.0));
            let land = smoothstep(0.46, 0.56, vnoise2(cell * 0.28 + vec2<f32>(t * 0.1, 0.0)));
            let sub = step(0.18, fract(uv.x * 24.0)) * step(0.18, fract(uv.y * 16.0));
            return mix(vec3<f32>(0.06, 0.22, 0.78), vec3<f32>(0.35, 1.0, 0.36), land) * sub * 1.25;
        }
        case 6u: { // red/green LED oscilloscope matrix
            let g = grid_line(uv.x * 8.0, 0.08) + grid_line(uv.y * 6.0, 0.08);
            let led = step(0.65, hash21(floor(uv * vec2<f32>(16.0, 12.0)) + vec2<f32>(0.0, floor(t * 4.0))));
            return vec3<f32>(1.15, 0.16, 0.12) * clamp(g, 0.0, 1.0) * 0.8 + vec3<f32>(0.25, 1.2, 0.45) * led;
        }
        default: { // glowing rainbow calibration bars
            let idx_b = floor(uv.y * 8.0);
            let bars = rainbow(idx_b / 8.0);
            let grid = max(grid_line(uv.x * 10.0, 0.04), grid_line(uv.y * 8.0, 0.04));
            return bars * 1.15 + vec3<f32>(1.0) * grid * 0.35;
        }
    }
}

fn render_crt_bank(uv: vec2<f32>) -> vec3<f32> {
    // 4x2 grid of curved CRT monitors.
    let grid = uv * vec2<f32>(4.0, 2.0);
    let cell = vec2<u32>(clamp(floor(grid), vec2<f32>(0.0), vec2<f32>(3.0, 1.0)));
    let local = fract(grid);
    let d = abs(local - 0.5) * 2.0;
    let frame_mask = smoothstep(0.92, 0.84, max(d.x, d.y));
    var col = vec3<f32>(0.018, 0.014, 0.012);
    // Tiny glowing amber micro-telemetry strip above each CRT.
    if (local.y > 0.91 && local.y < 0.96 && local.x > 0.12 && local.x < 0.88) {
        let tc = vec2<f32>(local.x * 60.0, local.y * 40.0);
        let glyph = step(0.46, hash21(floor(tc) + vec2<f32>(cell))) * step(0.22, fract(tc.x)) * step(0.25, fract(tc.y));
        col += p.accent.rgb * glyph * 0.85;
    }
    if (frame_mask > 0.001) {
        // Subtle CRT barrel curvature.
        var c_uv = local - 0.5;
        c_uv *= 1.0 + 0.14 * dot(c_uv, c_uv);
        c_uv = (c_uv / 0.84) + 0.5;
        if (c_uv.x >= 0.0 && c_uv.x <= 1.0 && c_uv.y >= 0.0 && c_uv.y <= 1.0) {
            let idx = (1u - cell.y) * 4u + cell.x;
            var screen = crt_content(idx, c_uv);
            // Scanlines & RGB aperture mask.
            let scan = 1.0 - p.scene.w * 0.35 * (0.5 + 0.5 * sin(c_uv.y * 160.0));
            let vig = smoothstep(0.75, 0.18, length(c_uv - 0.5));
            screen *= scan * (0.72 + 0.38 * vig);
            col = mix(col, screen, frame_mask);
        }
    }
    return col;
}

fn render_console(uv: vec2<f32>) -> vec3<f32> {
    let t = p.scene.x;
    // Perspective-foreshortened keyboard/telemetry deck at bottom of frame.
    let persp = vec2<f32>((uv.x - 0.5) / max(0.35 + (1.0 - uv.y) * 0.9, 0.1) + 0.5, uv.y);
    let cell = floor(persp * vec2<f32>(46.0, 20.0));
    let sub = fract(persp * vec2<f32>(46.0, 20.0));
    let key = step(0.18, sub.x) * step(sub.x, 0.82) * step(0.24, sub.y) * step(sub.y, 0.78);
    let r = hash21(cell + vec2<f32>(0.0, floor(t * 2.5) * 0.17));
    let base = vec3<f32>(0.02, 0.015, 0.015);
    var glow = vec3<f32>(0.0);
    if (r > 0.72) {
        glow = mix(p.accent.rgb, rainbow(r * 2.7), smoothstep(0.82, 0.98, r)) * (0.65 + 0.95 * fract(r * 13.7));
    }
    let strip = smoothstep(0.06, 0.0, abs(fract(uv.y * 4.5) - 0.5));
    return base + glow * key * 1.4 + p.accent.rgb * strip * 0.32;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= p.size.x || py >= p.size.y) { return; }

    let uv = vec2<f32>(
        (f32(px) + 0.5) / f32(p.size.x),
        1.0 - (f32(py) + 0.5) / f32(p.size.y),
    );
    var col = vec3<f32>(0.012, 0.010, 0.010);

    // Upper region: 3D wireframe cyberspace tunnel + billowing cumulus clouds.
    if (uv.y > 0.44 && uv.y < 0.96 && uv.x > 0.03 && uv.x < 0.97) {
        let v_uv = vec2<f32>((uv.x - 0.03) / 0.94, (uv.y - 0.44) / 0.52);
        col = render_viewport(v_uv);
    } else if (uv.y > 0.19 && uv.y <= 0.42 && uv.x > 0.03 && uv.x < 0.97) {
        // Middle region: 4x2 curved CRT monitor bank.
        let m_uv = vec2<f32>((uv.x - 0.03) / 0.94, (uv.y - 0.19) / 0.23);
        col = render_crt_bank(m_uv);
    } else if (uv.y <= 0.18) {
        // Bottom region: glowing backlit command console.
        let c_uv = vec2<f32>(uv.x, uv.y / 0.18);
        col = render_console(c_uv);
    }

    // Glowing micro-LED phosphor telemetry header strip across the very top.
    if (uv.y >= 0.968 && uv.y <= 0.986) {
        let cell = vec2<f32>(uv.x * 180.0, uv.y * 90.0);
        let tick = step(0.45, hash21(floor(cell))) * step(0.22, fract(cell.x)) * step(0.25, fract(cell.y));
        col += p.accent.rgb * tick * 0.85;
    }

    out_buf[py * p.size.x + px] = vec4<f32>(col * p.color.w, 1.0);
}
