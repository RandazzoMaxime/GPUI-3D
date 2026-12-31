// The effects, in order: ambient occlusion, depth of field, bloom, then the final image.
@group(1) @binding(0) var image: texture_2d<f32>;
@group(1) @binding(1) var extra: texture_2d<f32>;
@group(1) @binding(2) var depth: texture_depth_2d;
@group(1) @binding(3) var linear: sampler;

const GOLDEN: f32 = 2.39996323;

fn depth_at(uv: vec2<f32>) -> f32 {
    let size = vec2<f32>(textureDimensions(depth));
    return textureLoad(depth, vec2<i32>(clamp(uv * size, vec2<f32>(0.0), size - 1.0)), 0);
}

// Distance along the view axis.
fn distance_at(uv: vec2<f32>) -> f32 {
    return g.near * g.far / (g.far - depth_at(uv) * (g.far - g.near));
}

fn view_position(uv: vec2<f32>) -> vec3<f32> {
    return (g.view * vec4<f32>(world_at(uv, depth_at(uv)), 1.0)).xyz;
}

// SSAO: how much of the half-ball above a point is filled by what the depth buffer knows.
@fragment
fn ssao_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    if depth_at(in.uv) >= 1.0 { return vec4<f32>(1.0); }
    let p = view_position(in.uv);
    let n = normalize(textureSampleLevel(extra, linear, in.uv, 0.0).xyz);
    let reach = 0.55;
    // The reach on screen, in uv.
    let scale = vec2<f32>(g.resolution.y / g.resolution.x, 1.0) * reach * 1.2 / -p.z;
    let turn = hash21(in.pos.xy) * 6.28;
    var hidden = 0.0;
    const TAPS: i32 = 14;
    for (var i = 0; i < TAPS; i++) {
        let r = (f32(i) + 0.5) / f32(TAPS);
        let a = f32(i) * GOLDEN + turn;
        let to = view_position(in.uv + vec2<f32>(cos(a), sin(a)) * r * scale) - p;
        let d = length(to);
        hidden += max(dot(n, to / max(d, 1e-4)) - 0.08, 0.0) * (1.0 - smoothstep(0.0, reach, d));
    }
    let open = pow(clamp(1.0 - hidden / f32(TAPS) * 3.2, 0.0, 1.0), 1.4);
    // Far away the reach is smaller than a pixel: no occlusion to find, only noise.
    return vec4<f32>(vec3<f32>(mix(open, 1.0, smoothstep(12.0, 30.0, -p.z))), 1.0);
}

// Apply the occlusion, blurred over 4 x 4 pixels but not across edges.
@fragment
fn occlude_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let color = textureSampleLevel(image, linear, in.uv, 0.0);
    let here = distance_at(in.uv);
    let texel = 1.0 / vec2<f32>(textureDimensions(extra));
    var sum = 0.0;
    var weights = 1e-4;
    for (var y = -2; y < 2; y++) {
        for (var x = -2; x < 2; x++) {
            let uv = in.uv + (vec2<f32>(f32(x), f32(y)) + 0.5) * texel;
            let w = exp(-abs(distance_at(uv) - here) / here * 40.0);
            sum += textureSampleLevel(extra, linear, uv, 0.0).r * w;
            weights += w;
        }
    }
    let open = mix(1.0, sum / weights, param(0u) * (1.0 - clamp(color.a, 0.0, 1.0)));
    var lit = color.rgb * open;
    if depth_at(in.uv) >= 1.0 {
        lit = mix(vec3<f32>(0.50, 0.58, 0.70), vec3<f32>(0.22, 0.34, 0.55), clamp(ray_dir(in.uv).y * 2.5, 0.0, 1.0));
    }
    return vec4<f32>(lit, 1.0);
}

// Radius of the blur disc, in pixels of a 1080-line image.
fn blur_radius(z: f32) -> f32 {
    return min(abs(1.0 / param(1u) - 1.0 / z) * param(2u) * 90.0, 22.0);
}

// Depth of field: gather a disc, after Dennis Gustafsson's single-pass bokeh (see NOTICE).
// A sharp neighbour does not bleed onto a blurred pixel.
@fragment
fn dof_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let z = distance_at(in.uv);
    let radius = blur_radius(z);
    let texel = g.resolution.y / 1080.0 / g.resolution;
    var sum = textureSampleLevel(image, linear, in.uv, 0.0).rgb;
    var weights = 1.0;
    const TAPS: i32 = 48;
    for (var i = 0; i < TAPS; i++) {
        let r = sqrt((f32(i) + 0.5) / f32(TAPS)) * 22.0;
        let a = f32(i) * GOLDEN;
        let uv = in.uv + vec2<f32>(cos(a), sin(a)) * r * texel;
        let there = distance_at(uv);
        var reach = blur_radius(there);
        // What lies behind blurs no farther than this pixel does.
        if there > z { reach = min(reach, radius); }
        let w = smoothstep(r - 1.0, r + 1.0, reach);
        sum += textureSampleLevel(image, linear, uv, 0.0).rgb * w;
        weights += w;
    }
    return vec4<f32>(sum / weights, 1.0);
}

// Bloom: keep what is brighter than white, shrink it, then grow it back, adding each size.
@fragment
fn bright_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    let color = textureSampleLevel(image, linear, in.uv, 0.0).rgb;
    let peak = max(color.r, max(color.g, color.b));
    return vec4<f32>(color * max(peak - 1.1, 0.0) / max(peak, 1e-4), 1.0);
}

fn tent(uv: vec2<f32>) -> vec3<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(image));
    var sum = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let w = f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
            sum += textureSampleLevel(image, linear, uv + vec2<f32>(f32(x), f32(y)) * texel, 0.0).rgb * w;
        }
    }
    return sum;
}

@fragment
fn shrink_fs(in: Fullscreen) -> @location(0) vec4<f32> { return vec4<f32>(tent(in.uv), 1.0); }

@fragment
fn grow_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    return vec4<f32>(tent(in.uv) + textureSampleLevel(extra, linear, in.uv, 0.0).rgb, 1.0);
}

@fragment
fn final_fs(in: Fullscreen) -> @location(0) vec4<f32> {
    var color = textureSampleLevel(image, linear, in.uv, 0.0).rgb;
    color += textureSampleLevel(extra, linear, in.uv, 0.0).rgb * param(3u) * 0.35;
    let from_centre = in.uv - 0.5;
    color *= 1.0 - dot(from_centre, from_centre) * 0.55;
    return vec4<f32>(tonemap(color), 1.0);
}
