// Emission-absorption raymarching of a 3D density texture in the cube -1..1.
@group(1) @binding(0) var volume: texture_3d<f32>;
@group(1) @binding(1) var linear: sampler;

fn density(p: vec3<f32>) -> f32 {
    return textureSampleLevel(volume, linear, p * 0.5 + 0.5, 0.0).r;
}

fn gradient(p: vec3<f32>) -> vec3<f32> {
    let e = 0.02;
    return vec3<f32>(
        density(p + vec3<f32>(e, 0.0, 0.0)) - density(p - vec3<f32>(e, 0.0, 0.0)),
        density(p + vec3<f32>(0.0, e, 0.0)) - density(p - vec3<f32>(0.0, e, 0.0)),
        density(p + vec3<f32>(0.0, 0.0, e)) - density(p - vec3<f32>(0.0, 0.0, e)),
    );
}

// Transfer function: density to colour. Soft matter is blue and thin, the core warm.
fn transfer(d: f32) -> vec4<f32> {
    let low = param(1u);
    let t = clamp((d - low) / max(1.0 - low, 0.01), 0.0, 1.0);
    let cold = mix(vec3<f32>(0.05, 0.16, 0.42), vec3<f32>(0.15, 0.62, 0.78), smoothstep(0.0, 0.35, t));
    let hot = mix(vec3<f32>(0.98, 0.55, 0.18), vec3<f32>(1.0, 0.93, 0.72), smoothstep(0.55, 0.9, t));
    return vec4<f32>(mix(cold, hot, smoothstep(0.3, 0.6, t)), t * t * param(0u));
}

@fragment
fn volume_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let dir = ray_dir(in.uv);
    let background = mix(vec3<f32>(0.012, 0.016, 0.03), vec3<f32>(0.05, 0.07, 0.12), in.uv.y);

    // Slab test against the cube, cut by the clip plane on x.
    let high = vec3<f32>(mix(-1.0, 1.0, param(2u)), 1.0, 1.0);
    let a = (vec3<f32>(-1.0) - g.eye) / dir;
    let b = (high - g.eye) / dir;
    let near = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0));
    let far = min(max(a.x, b.x), min(max(a.y, b.y), max(a.z, b.z)));
    if near >= far { return vec4<f32>(tonemap(background), 1.0); }

    let steps = param(3u);
    let step = 3.4641 / steps; // The cube's diagonal.
    // A random start per pixel turns banding into fine grain.
    var t = near + step * hash21(in.pos.xy);
    var light = vec3<f32>(0.0);
    var clear = 1.0;
    let sun = normalize(vec3<f32>(0.5, 0.8, 0.35));
    loop {
        if t >= far || clear < 0.01 { break; }
        let p = g.eye + dir * t;
        let sample = transfer(density(p));
        if sample.a > 0.001 {
            let n = gradient(p);
            let lit = 0.35 + 0.65 * clamp(dot(normalize(-n + 1e-5), sun), 0.0, 1.0);
            // A few steps toward the sun: matter in the way casts a shadow.
            var shade = 0.0;
            for (var i = 1; i <= 4; i++) { shade += transfer(density(p + sun * f32(i) * 0.09)).a; }
            let absorbed = 1.0 - exp(-sample.a * step);
            light += clear * absorbed * sample.rgb * lit * exp(-shade * 0.05) * 1.6;
            clear *= 1.0 - absorbed;
        }
        t += step;
    }
    return vec4<f32>(tonemap(light + background * clear), 1.0);
}
