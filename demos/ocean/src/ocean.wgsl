// An endless sea: rays meet a sum of waves, then Fresnel mixes the sky's reflection with the
// light coming back from the water.
const SUN: vec3<f32> = vec3<f32>(0.0, 0.10, -0.995);

// Waves dragging each other, after afl_ext's "Very fast procedural ocean" (MIT, see NOTICE).
fn wave_height(p: vec2<f32>, octaves: i32) -> f32 {
    var q = p * 0.18;
    var height = 0.0;
    var weight = 1.0;
    var total = 0.0;
    var frequency = 1.0;
    var speed = 1.1;
    for (var i = 0; i < octaves; i++) {
        let angle = f32(i) * 12.9898;
        let dir = vec2<f32>(sin(angle), cos(angle));
        // Wrapped: `sin` of a large number is noise on some GPUs.
        let phase = fract((dot(dir, q) * frequency + g.time * speed) / 6.2831853) * 6.2831853;
        // exp(sin) has sharp crests and flat troughs, as water does.
        let crest = exp(sin(phase) - 1.0);
        // Each wave drags the next ones along.
        q -= dir * crest * cos(phase) * weight * 0.38 / frequency;
        height += crest * weight;
        total += weight;
        weight *= 0.8;
        frequency *= 1.19;
        speed *= 1.07;
    }
    return height / total * param(0u);
}

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0001, 1.0);
    let sun = clamp(dot(dir, normalize(SUN)), 0.0, 1.0);
    var color = mix(vec3<f32>(1.0, 0.48, 0.22), vec3<f32>(0.13, 0.22, 0.45), pow(up, 0.42));
    color += vec3<f32>(1.0, 0.5, 0.2) * pow(sun, 9.0) * 0.45;
    color += vec3<f32>(1.0, 0.82, 0.55) * pow(sun, 900.0) * 9.0;
    // Thin clouds, seen from below.
    let plane = dir.xz / (up + 0.08);
    let cloud = smoothstep(0.42, 0.8, fbm2(plane * 0.9 + g.time * 0.012)) * smoothstep(0.02, 0.3, up);
    return mix(color, vec3<f32>(1.0, 0.68, 0.52) * (0.55 + pow(sun, 4.0)), cloud * 0.6);
}

@fragment
fn ocean_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let eye = g.eye + vec3<f32>(0.0, 1.2, 0.0);
    let dir = ray_dir(in.uv);
    let top = param(0u);
    if dir.y >= -0.002 { return vec4<f32>(tonemap(sky(dir)), 1.0); }

    // March from the plane of the crests to the plane of the troughs.
    let from_t = max((top - eye.y) / dir.y, 0.0);
    let to_t = -eye.y / dir.y;
    var t = from_t;
    for (var i = 0; i < 40; i++) {
        let p = eye + dir * t;
        let above = p.y - wave_height(p.xz, 12);
        if above < 0.004 * t || t > to_t { break; }
        t += max(above, 0.01);
    }
    let p = eye + dir * min(t, to_t);

    // Normals flatten far away, where a pixel covers many waves.
    let e = 0.012 + t * 0.0012;
    let h = wave_height(p.xz, 26);
    let raw = vec3<f32>(h - wave_height(p.xz + vec2<f32>(e, 0.0), 26), e, h - wave_height(p.xz + vec2<f32>(0.0, e), 26));
    let n = normalize(mix(normalize(raw), vec3<f32>(0.0, 1.0, 0.0), 0.85 * min(1.0, sqrt(t * 0.01) * 1.1)));

    let fresnel = 0.02 + 0.98 * pow(1.0 - clamp(dot(-dir, n), 0.0, 1.0), 5.0);
    var bounce = reflect(dir, n);
    bounce.y = abs(bounce.y);
    // Light through a crest is greener than light from the deep.
    let depth = clamp(h / max(top, 0.01), 0.0, 1.0);
    let body = mix(vec3<f32>(0.004, 0.022, 0.05), vec3<f32>(0.02, 0.17, 0.18), depth * param(1u));
    var color = fresnel * sky(bounce) + body;
    // Foam where the crests pinch.
    let foam = smoothstep(0.62, 0.95, depth) * smoothstep(0.35, 0.75, noise2(p.xz * 3.0 + g.time * 0.4)) * param(2u);
    color = mix(color, vec3<f32>(0.95, 0.86, 0.8), foam * exp(-t * 0.03));
    // The horizon melts into the sky.
    color = mix(color, sky(normalize(vec3<f32>(dir.x, 0.01, dir.z))), 1.0 - exp(-t * 0.0045));
    return vec4<f32>(tonemap(color), 1.0);
}
