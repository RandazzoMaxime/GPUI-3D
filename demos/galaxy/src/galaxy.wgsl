// Stars moved by a compute shader and drawn straight from the same buffer.
struct Star { pos: vec4<f32>, vel: vec4<f32> }

@group(1) @binding(0) var<storage, read_write> stars: array<Star>;

const CORE: f32 = 0.09;

// Pull of the bulge and of the disc's halo (which keeps far stars as fast as near ones).
fn gravity(p: vec3<f32>) -> vec3<f32> {
    let r2 = dot(p, p) + CORE;
    return -p * (0.55 / (r2 * sqrt(r2)) + 0.5 / r2);
}

@compute @workgroup_size(256)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&stars) { return; }
    let a = vec3<f32>(f32(i % 4096u), f32(i / 4096u), 1.7);
    let r = 0.08 + 1.9 * pow(hash31(a), 0.75);
    // Two arms, wound more the farther out.
    let arm = f32(i % 2u) * 3.14159 + r * 2.4;
    let angle = arm + (hash31(a + 11.0) + hash31(a + 23.0) - 1.0) * 1.3;
    let height = (hash31(a + 37.0) + hash31(a + 41.0) - 1.0) * 0.22 * exp(-r * 1.1);
    let p = vec3<f32>(cos(angle) * r, height, sin(angle) * r);
    let speed = sqrt(length(gravity(p)) * length(p));
    let tangent = vec3<f32>(-sin(angle), 0.0, cos(angle));
    stars[i] = Star(vec4<f32>(p, hash31(a + 53.0)), vec4<f32>(tangent * speed, 0.0));
}

@compute @workgroup_size(256)
fn move_stars(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&stars) { return; }
    let dt = 0.006 * param(0u);
    var star = stars[i];
    // Leapfrog: orbits neither spiral in nor fly away.
    var v = star.vel.xyz + gravity(star.pos.xyz) * dt * 0.5;
    let p = star.pos.xyz + v * dt;
    v += gravity(p) * dt * 0.5;
    stars[i] = Star(vec4<f32>(p, star.pos.w), vec4<f32>(v, 0.0));
}
