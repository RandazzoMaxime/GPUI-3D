// A distance function, sphere traced. In scope: see shell/src/prelude.wgsl.

fn shape(at: vec3<f32>) -> f32 {
    let a = g.time * 0.6 * param(1u);
    let p = vec3<f32>(at.x * cos(a) - at.z * sin(a), at.y, at.x * sin(a) + at.z * cos(a));
    let kind = u32(param(0u) + 0.5);
    if kind == 0u { return length(p) - 0.8; }
    if kind == 1u { return length(vec2<f32>(length(p.xy) - 0.7, p.z)) - 0.27; }
    let gyroid = abs(dot(sin(p * 7.0), cos(p.zxy * 7.0))) / 7.0 - 0.03;
    return max(gyroid * 0.7, length(p) - 0.9);
}

@fragment
fn shapes_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let dir = ray_dir(in.uv);
    var t = 0.5;
    for (var i = 0; i < 128; i++) {
        let d = shape(g.eye + dir * t);
        if d < 0.0005 || t > 20.0 { break; }
        t += d;
    }
    let background = mix(vec3<f32>(0.020, 0.022, 0.034), vec3<f32>(0.004, 0.004, 0.008), in.uv.y);
    if t > 20.0 { return vec4<f32>(background, 1.0); }
    let p = g.eye + dir * t;
    let e = vec2<f32>(0.001, 0.0);
    let n = normalize(vec3<f32>(shape(p + e.xyy) - shape(p - e.xyy), shape(p + e.yxy) - shape(p - e.yxy), shape(p + e.yyx) - shape(p - e.yyx)));
    let key = max(dot(n, normalize(vec3<f32>(0.5, 0.8, 0.4))), 0.0);
    let rim = pow(1.0 - max(dot(n, -dir), 0.0), 3.0);
    let color = vec3<f32>(0.10, 0.25, 0.80) * (0.15 + key) + vec3<f32>(0.9, 0.5, 1.0) * rim * 0.7 + pow(key, 40.0) * 0.6;
    return vec4<f32>(tonemap(color), 1.0);
}
