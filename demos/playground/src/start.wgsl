// Edit and save: the window follows. Sliders (name, min, max, start) are read at launch.
//@ slider Speed 0 3 0.6
//@ slider Scale 0.5 6 2.2
//@ slider Swirl 0 4 1.8
//@ slider Rings 2 40 16

// In scope: g (camera, time, resolution), param(i), ray_dir, world_at, noise2, fbm2, tonemap.
// See shell/src/prelude.wgsl.

// Ink in water: noise bends the plane, noise again on the bent plane, then contour lines.
// After Inigo Quilez's "Domain warping" and Evan Wallace's anti-aliased lines (see NOTICE).
@fragment
fn main_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let aspect = vec2<f32>(g.resolution.x / g.resolution.y, 1.0);
    let time = g.time * param(0u) * 0.15;
    let p = in.uv * aspect * param(1u);

    let bend = vec2<f32>(fbm2(p + time), fbm2(p + vec2<f32>(5.2, 1.3) - time)) - 0.47;
    let ink = fbm2(p + bend * param(2u) + time * 0.5);
    let deep = fbm2(p * 0.7 - bend * param(2u) * 1.5 + 11.0);

    var color = mix(vec3<f32>(0.02, 0.04, 0.16), vec3<f32>(0.05, 0.42, 0.62), smoothstep(0.25, 0.65, ink));
    color = mix(color, vec3<f32>(0.95, 0.30, 0.28), smoothstep(0.48, 0.72, deep));
    color = mix(color, vec3<f32>(1.0, 0.82, 0.46), smoothstep(0.55, 0.80, ink) * smoothstep(0.4, 0.6, deep));

    // One line per ring, as wide everywhere on screen.
    let height = ink * param(3u);
    let line = abs(fract(height - 0.5) - 0.5) / fwidth(height);
    color += (1.0 - smoothstep(0.0, 1.6, line)) * vec3<f32>(0.55, 0.75, 0.95) * 0.35;
    return vec4<f32>(tonemap(color * 1.25), 1.0);
}
