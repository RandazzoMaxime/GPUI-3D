// Prepended to every shader made with `Gpu::shader`. The Rust mirror is `Globals` (gpu.rs).
struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    eye: vec3<f32>,
    time: f32,
    resolution: vec2<f32>,
    near: f32,
    far: f32,
    // One value per slider, in order: param(0), param(1)...
    params: array<vec4<f32>, 2>,
}
@group(0) @binding(0) var<uniform> g: Globals;

fn param(i: u32) -> f32 { return g.params[i / 4u][i % 4u]; }

struct Fullscreen {
    @builtin(position) pos: vec4<f32>,
    // 0..1, row 0 at the top, like a texture.
    @location(0) uv: vec2<f32>,
}

// One triangle that covers the target: draw(0..3).
@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> Fullscreen {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Fullscreen(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

// World position of a pixel, from its uv and depth (0 near, 1 far).
fn world_at(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let p = g.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return p.xyz / p.w;
}

fn ray_dir(uv: vec2<f32>) -> vec3<f32> { return normalize(world_at(uv, 1.0) - g.eye); }

// After Dave Hoskins' "Hash without Sine" (MIT, see NOTICE).
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}
fn hash21(p: vec2<f32>) -> f32 { return hash31(p.xyx); }

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}
fn fbm2(p: vec2<f32>) -> f32 {
    return noise2(p) * 0.5 + noise2(p * 2.03 + 7.1) * 0.25 + noise2(p * 4.01 + 3.7) * 0.125 + noise2(p * 8.05) * 0.0625;
}

// Filmic curve (Narkowicz's ACES fit): scene light in, 0..1 out.
fn tonemap(x: vec3<f32>) -> vec3<f32> {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
