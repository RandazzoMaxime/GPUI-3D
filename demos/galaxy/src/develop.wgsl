// The stars add up in HDR; this brings the sum back to the screen.
@group(1) @binding(0) var light: texture_2d<f32>;
@group(1) @binding(1) var linear: sampler;

@fragment
fn develop_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let color = textureSampleLevel(light, linear, in.uv, 0.0).rgb;
    let night = vec3<f32>(0.004, 0.005, 0.012);
    return vec4<f32>(tonemap(color + night), 1.0);
}
