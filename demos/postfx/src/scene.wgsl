// The scene behind the effects: a floor and rows of balls, some of them lamps.
struct Shaded {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) id: u32,
}

struct Outputs {
    // Light, and 1 in alpha where ambient occlusion must not darken it (a lamp).
    @location(0) color: vec4<f32>,
    // View-space normal.
    @location(1) normal: vec4<f32>,
}

const SLICES: u32 = 28u;
const RINGS: u32 = 16u;
const SIDE: u32 = 13u;
const PI: f32 = 3.14159265;

@vertex
fn ball_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Shaded {
    let quad = v / 6u;
    let corner = array(vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
                       vec2<u32>(0u, 1u), vec2<u32>(1u, 0u), vec2<u32>(1u, 1u))[v % 6u];
    let uv = vec2<f32>(vec2<u32>(quad % SLICES, quad / SLICES) + corner) / vec2<f32>(f32(SLICES), f32(RINGS));
    let a = uv.x * 2.0 * PI;
    let b = uv.y * PI;
    let n = vec3<f32>(sin(b) * cos(a), cos(b), sin(b) * sin(a));

    let cell = vec2<f32>(f32(i % SIDE), f32(i / SIDE)) - f32(SIDE - 1u) * 0.5;
    let q = vec3<f32>(cell, 4.0);
    let radius = 0.26 + 0.26 * hash31(q);
    let hop = max(sin(g.time * 1.3 + hash31(q + 2.0) * 6.28), 0.0) * 0.35 * step(0.6, hash31(q + 5.0));
    let jitter = vec2<f32>(hash31(q + 7.0), hash31(q + 9.0)) - 0.5;
    let center = vec3<f32>(cell.x + jitter.x * 0.3, radius + hop, cell.y + jitter.y * 0.3);
    let world = center + n * radius;
    return Shaded(g.view_proj * vec4<f32>(world, 1.0), world, n, i + 1u);
}

@vertex
fn floor_vs(@builtin(vertex_index) v: u32) -> Shaded {
    let p = array(vec2<f32>(-1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0),
                  vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0))[v] * 60.0;
    let world = vec3<f32>(p.x, 0.0, p.y);
    return Shaded(g.view_proj * vec4<f32>(world, 1.0), world, vec3<f32>(0.0, 1.0, 0.0), 0u);
}

@fragment
fn scene_fs(in: Shaded) -> Outputs {
    let n = normalize(in.normal);
    let to_eye = normalize(g.eye - in.world);
    let sun = normalize(vec3<f32>(0.45, 0.75, 0.25));
    let q = vec3<f32>(f32(in.id), 1.0, 6.0);
    var albedo = mix(vec3<f32>(0.86, 0.84, 0.80), vec3<f32>(0.10, 0.24, 0.42), step(0.55, hash31(q)));
    albedo = mix(albedo, vec3<f32>(0.80, 0.20, 0.12), step(0.86, hash31(q + 3.0)));
    if in.id == 0u { albedo = vec3<f32>(0.62, 0.63, 0.66); }
    let half_way = normalize(sun + to_eye);
    let shine = pow(max(dot(n, half_way), 0.0), 90.0) * 1.6 * step(1.0, f32(in.id));
    let sky = mix(vec3<f32>(0.20, 0.19, 0.20), vec3<f32>(0.42, 0.52, 0.68), n.y * 0.5 + 0.5);
    var color = albedo * (sky + vec3<f32>(1.0, 0.9, 0.74) * max(dot(n, sun), 0.0) * 0.75) + shine;
    var lamp = 0.0;
    if in.id != 0u && hash31(q + 8.0) > 0.88 {
        lamp = 1.0;
        color = mix(vec3<f32>(1.0, 0.42, 0.10), vec3<f32>(0.16, 0.60, 1.0), step(0.5, hash31(q + 12.0))) * 7.0;
    }
    let fog = 1.0 - exp(-distance(in.world, g.eye) * 0.02);
    color = mix(color, vec3<f32>(0.50, 0.58, 0.70), fog * (1.0 - lamp));
    return Outputs(vec4<f32>(color, lamp), vec4<f32>((g.view * vec4<f32>(n, 0.0)).xyz, 1.0));
}
