// Edit and save: the window follows. Sliders (name, min, max, start) are read at launch.
//@ slider Speed 0 3 0.6
//@ slider Folds 1 8 5
//@ slider Glow 0 2 1
//@ slider Zoom 0.4 3 1

// In scope: g (camera, time, resolution), param(i), ray_dir, world_at, noise2, fbm2, tonemap.
// See shell/src/prelude.wgsl.

@fragment
fn main_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let aspect = vec2<f32>(g.resolution.x / g.resolution.y, 1.0);
    var p = (in.uv * 2.0 - 1.0) * aspect / param(3u);
    let time = g.time * param(0u);
    let origin = p;
    var color = vec3<f32>(0.0);
    for (var i = 0; i < i32(param(1u)); i++) {
        p = fract(p * 1.45) - 0.5;
        let k = f32(i) * 0.4 + length(origin) + time * 0.4;
        let tint = 0.5 + 0.5 * cos(6.2831 * (k + vec3<f32>(0.26, 0.41, 0.55)));
        let d = abs(sin(length(p) * exp(-length(origin)) * 8.0 + time) / 8.0);
        color += tint * pow(0.01 / max(d, 0.0005), 1.2) * param(2u);
    }
    return vec4<f32>(tonemap(color), 1.0);
}
