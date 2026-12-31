struct Star { pos: vec4<f32>, vel: vec4<f32> }
@group(1) @binding(0) var<storage, read> stars: array<Star>;

struct Glow {
    @builtin(position) pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) color: vec3<f32>,
}

@vertex
fn star_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Glow {
    let star = stars[i];
    let corners = array(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
                        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    let corner = corners[v];
    var clip = g.view_proj * vec4<f32>(star.pos.xyz, 1.0);
    // One star in 200 is a giant.
    let giant = step(0.995, star.pos.w);
    let pixels = param(1u) * (1.0 + giant * 3.0);
    clip += vec4<f32>(corner * pixels / g.resolution * clip.w, 0.0, 0.0);

    let r = length(star.pos.xyz);
    let core = vec3<f32>(1.0, 0.72, 0.42);
    let arms = mix(vec3<f32>(0.36, 0.55, 1.0), vec3<f32>(0.95, 0.36, 0.62), smoothstep(0.55, 0.95, fract(star.pos.w * 7.0)));
    let color = mix(core, arms, smoothstep(0.1, 0.8, r)) * (1.0 - smoothstep(0.9, 2.0, r) * 0.85);
    return Glow(clip, corner, color * (0.5 + giant * 2.5) * param(2u));
}

@fragment
fn star_fs(in: Glow) -> @location(0) vec4<f32> {
    let fall = max(1.0 - dot(in.corner, in.corner), 0.0);
    return vec4<f32>(in.color * fall * fall, 1.0);
}
