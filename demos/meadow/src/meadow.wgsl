// A windy meadow in flat tones: every surface picks one of a few colours, never a gradient.
const SUN: vec3<f32> = vec3<f32>(0.53, 0.62, 0.58);
const RADIUS: f32 = 22.0;
const PI: f32 = 3.14159265;

fn hill(p: vec2<f32>) -> f32 {
    return (fbm2(p * 0.07 + 3.0) - 0.45) * 4.2 + (noise2(p * 0.31) - 0.5) * 0.35;
}

fn hill_normal(p: vec2<f32>) -> vec3<f32> {
    let e = 0.15;
    return normalize(vec3<f32>(hill(p - vec2<f32>(e, 0.0)) - hill(p + vec2<f32>(e, 0.0)), 2.0 * e,
                               hill(p - vec2<f32>(0.0, e)) - hill(p + vec2<f32>(0.0, e))));
}

// Gusts: wide bands of pressure crossing the field. 0 calm, 1 full gust.
fn gust(p: vec2<f32>) -> f32 {
    let drift = p * 0.16 - vec2<f32>(0.85, 0.5) * g.time * 0.42;
    return smoothstep(0.34, 0.72, noise2(drift + (noise2(p * 0.3) - 0.5) * 0.5)) * param(0u);
}

// Light in `bands` flat steps.
fn toon(light: f32) -> f32 {
    let bands = max(round(param(2u)), 1.0);
    return floor(clamp(light, 0.0, 0.999) * (bands + 1.0)) / bands;
}

fn cloud_shadow(p: vec2<f32>) -> f32 {
    return mix(0.62, 1.0, smoothstep(0.44, 0.47, fbm2(p * 0.055 - vec2<f32>(0.05, 0.03) * g.time + 9.0)));
}

// Distance swallows detail into the colour of the air.
fn air(color: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let d = distance(p, g.eye);
    return mix(color, vec3<f32>(0.62, 0.83, 0.90), smoothstep(12.0, 48.0, d) * 0.75);
}

fn grass_tone(tone: f32, p: vec2<f32>) -> vec3<f32> {
    let field = step(0.52, noise2(p * 0.22 + 20.0));
    let dark = mix(vec3<f32>(0.05, 0.25, 0.12), vec3<f32>(0.08, 0.27, 0.08), field);
    let light = mix(vec3<f32>(0.36, 0.66, 0.16), vec3<f32>(0.58, 0.72, 0.18), field);
    return mix(dark, light, tone);
}

struct Lit {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Meaning set by each vertex shader.
    @location(2) misc: vec4<f32>,
}

// --- Ground: a 96 x 96 grid, finer near the middle -------------------------------------------
const GRID: u32 = 96u;

@vertex
fn ground_vs(@builtin(vertex_index) v: u32) -> Lit {
    let quad = v / 6u;
    let corner = array(vec2<u32>(0u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 0u),
                       vec2<u32>(1u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 1u))[v % 6u];
    let cell = vec2<f32>(vec2<u32>(quad % GRID, quad / GRID) + corner) / f32(GRID) * 2.0 - 1.0;
    let p = cell * (0.35 + 0.65 * abs(cell)) * 70.0;
    let world = vec3<f32>(p.x, hill(p), p.y);
    return Lit(g.view_proj * vec4<f32>(world, 1.0), world, hill_normal(p), vec4<f32>(0.0));
}

@fragment
fn ground_fs(in: Lit) -> @location(0) vec4<f32> {
    let p = in.world.xz;
    let n = hill_normal(p);
    let tone = toon(dot(n, SUN) * 0.42 + gust(p) * 0.25 + (noise2(p * 2.5) - 0.5) * 0.12);
    return vec4<f32>(air(grass_tone(tone, p) * cloud_shadow(p), in.world), 1.0);
}

// --- Grass: one curved blade per instance ----------------------------------------------------
@vertex
fn grass_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Lit {
    let id = vec3<f32>(f32(i % 1024u), f32(i / 1024u), 0.5);
    // Uniform over a disc, denser toward the middle.
    let r = RADIUS * pow(hash31(id), 0.72);
    let a = hash31(id + 7.0) * 2.0 * PI;
    let root = vec2<f32>(cos(a), sin(a)) * r;

    // Three quads of a tapering strip, the last one closed to a point.
    let side = array(0.0, 1.0, 0.0, 0.0, 1.0, 1.0)[v % 6u];
    let row = f32(v / 6u) + array(0.0, 0.0, 1.0, 1.0, 0.0, 1.0)[v % 6u];
    let t = row / 3.0;

    let tuft = noise2(root * 0.9 + 40.0);
    let height = param(1u) * (0.45 + 0.75 * hash31(id + 13.0)) * (0.55 + 0.9 * tuft) * (1.0 - 0.55 * smoothstep(0.8 * RADIUS, RADIUS, r));
    let facing = hash31(id + 29.0) * 2.0 * PI;
    let across = vec2<f32>(cos(facing), sin(facing));

    // Wind bends the blade, more at the tip; each one flutters on its own beat.
    let blow = gust(root);
    let flutter = sin(g.time * (3.0 + 3.0 * hash31(id + 3.0)) + hash31(id + 5.0) * 6.28) * 0.10 * (0.4 + blow);
    let lean = vec2<f32>(0.86, 0.5) * (0.16 * param(0u) + blow * 0.85 + flutter) + vec2<f32>(-across.y, across.x) * 0.28;
    let bend = lean * t * t * height;
    let width = 0.05 * (1.0 + r * 0.05) * (1.0 - t * t);
    let xz = root + bend + across * (side - 0.5) * width;
    let drop = dot(lean, lean) * t * t * 0.32 * height;
    let world = vec3<f32>(xz.x, hill(root) + height * t - drop, xz.y);

    let flower = step(0.985, hash31(id + 61.0)) * step(0.45, noise2(root * 0.35 + 70.0));
    return Lit(g.view_proj * vec4<f32>(world, 1.0), world, hill_normal(root), vec4<f32>(t, blow, hash31(id + 17.0), flower));
}

@fragment
fn grass_fs(in: Lit) -> @location(0) vec4<f32> {
    let t = in.misc.x;
    let p = in.world.xz;
    // Dark at the root, bright at the tip, brighter where a gust turns the blades over.
    let light = 0.10 + t * 0.52 + in.misc.y * t * 0.42 + (in.misc.z - 0.5) * 0.16 + dot(in.normal, SUN) * 0.12;
    var color = grass_tone(toon(light), p);
    if in.misc.w > 0.5 && t > 0.72 {
        color = mix(vec3<f32>(0.98, 0.93, 0.85), vec3<f32>(0.93, 0.32, 0.30), step(0.5, in.misc.z));
    }
    return vec4<f32>(air(color * cloud_shadow(p), in.world), 1.0);
}

// --- Trees: a trunk and a few round puffs of leaves, each puff an instance --------------------
const PUFFS: u32 = 7u;
const RINGS: u32 = 10u;
const SLICES: u32 = 14u;

fn ball(v: u32) -> vec3<f32> {
    let quad = v / 6u;
    let corner = array(vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
                       vec2<u32>(0u, 1u), vec2<u32>(1u, 0u), vec2<u32>(1u, 1u))[v % 6u];
    let uv = vec2<f32>(vec2<u32>(quad % SLICES, quad / SLICES) + corner) / vec2<f32>(f32(SLICES), f32(RINGS));
    let a = uv.x * 2.0 * PI;
    let b = uv.y * PI;
    return vec3<f32>(sin(b) * cos(a), cos(b), sin(b) * sin(a));
}

@vertex
fn tree_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Lit {
    let tree = i / PUFFS;
    let part = i % PUFFS;
    let id = vec3<f32>(f32(tree), 3.0, 8.0);
    let a = (f32(tree) + hash31(id) * 0.7) * 2.399;
    let root = vec2<f32>(cos(a), sin(a)) * (9.0 + 2.3 * f32(tree) + hash31(id + 1.0) * 3.0);
    let size = 0.8 + 0.7 * hash31(id + 2.0);
    let base = vec3<f32>(root.x, hill(root) - 0.1, root.y);
    let n = ball(v);

    var world: vec3<f32>;
    if part == 0u {
        world = base + n * vec3<f32>(0.16, 1.5, 0.16) * size + vec3<f32>(0.0, 1.2 * size, 0.0);
    } else {
        let q = vec3<f32>(f32(i), 5.0, 2.0);
        let around = f32(part) * 2.399;
        let up = f32(part) / f32(PUFFS);
        let sway = vec3<f32>(0.86, 0.0, 0.5) * (gust(root) * 0.22 + sin(g.time * 1.4 + f32(i)) * 0.03);
        let center = vec3<f32>(cos(around) * 0.75 * (1.1 - up), 2.1 + up * 1.35, sin(around) * 0.75 * (1.1 - up)) + sway;
        let lump = 1.0 + (noise2(n.xy * 3.1 + n.zz * 2.3 + f32(i)) - 0.5) * 0.35;
        world = base + (center + n * (0.72 + 0.3 * hash31(q)) * lump) * size;
    }
    return Lit(g.view_proj * vec4<f32>(world, 1.0), world, n, vec4<f32>(f32(part), hash31(id + 4.0), 0.0, 0.0));
}

@fragment
fn tree_fs(in: Lit) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let to_eye = normalize(g.eye - in.world);
    let grain = (noise2(in.world.xy * 5.0 + in.world.zz * 3.0) - 0.5) * 0.28;
    let tone = toon(dot(n, SUN) * 0.5 + 0.42 + grain);
    var color: vec3<f32>;
    if in.misc.x < 0.5 {
        color = mix(vec3<f32>(0.16, 0.09, 0.07), vec3<f32>(0.42, 0.26, 0.16), tone);
    } else {
        let autumn = step(0.72, in.misc.y);
        let dark = mix(vec3<f32>(0.03, 0.17, 0.13), vec3<f32>(0.36, 0.10, 0.06), autumn);
        let light = mix(vec3<f32>(0.24, 0.55, 0.22), vec3<f32>(0.95, 0.55, 0.16), autumn);
        color = mix(dark, light, tone);
    }
    // Ink where the surface turns away.
    color *= mix(0.45, 1.0, smoothstep(0.16, 0.24, dot(n, to_eye)));
    return vec4<f32>(air(color, in.world), 1.0);
}

// --- Sky ---------------------------------------------------------------------------------------
@vertex
fn sky_vs(@builtin(vertex_index) i: u32) -> Fullscreen {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    // Depth 1: behind everything.
    return Fullscreen(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0), uv);
}

@fragment
fn sky_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let dir = ray_dir(in.uv);
    let up = max(dir.y, 0.0);
    // The blue comes in bands too.
    let bands = floor(sqrt(up) * 7.0) / 7.0;
    var color = mix(vec3<f32>(0.66, 0.87, 0.92), vec3<f32>(0.12, 0.42, 0.78), bands);
    let sun = dot(dir, normalize(SUN));
    color = mix(color, vec3<f32>(1.0, 0.95, 0.76), step(0.9965, sun) + 0.25 * step(0.99, sun));
    // Flat clouds with a lit top and a grey belly.
    let p = dir.xz / (up + 0.22) * 1.25 + vec2<f32>(0.02, 0.012) * g.time;
    let puff = fbm2(p) + noise2(p * 5.0) * 0.05;
    let lit = fbm2(p - SUN.xz * 0.10) + noise2(p * 5.0) * 0.05;
    let cloud = step(0.50, puff) * step(0.03, up);
    color = mix(color, mix(vec3<f32>(0.98, 0.99, 1.0), vec3<f32>(0.70, 0.80, 0.90), step(puff - 0.012, lit) * step(0.53, puff)), cloud);
    return vec4<f32>(color, 1.0);
}
