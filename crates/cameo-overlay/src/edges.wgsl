// Edge colours and touch-ups for the frame on the GPU, before it's drawn.
//
// A soft edge pixel is a mix of the subject and the background behind it. For mattes that
// come without the subject's own colour (MatAnyone 2), this estimates it with "blur fusion"
// (Forte and Pitie, "Approximate Fast Foreground Colour Estimation", ICIP 2021), as
// cameo-matte's ForegroundEstimator does on the CPU: local averages of the subject and the
// background, a coarse pass (a 91-pixel box, done here at a quarter of the resolution) and
// a fine one (7 pixels), then the pixel's colour minus the background's share.
//
// Passes: down (frame -> quarter), blur x and y (quarter), est (-> full), blur x and y
// (full), finish (-> out). The intermediate textures hold (alpha, subject * alpha) and
// (background * (1 - alpha), unused).

struct Params {
    // How much of the estimated colour replaces the original at soft edges, 0..1.
    cleanup: f32,
    // -1..1: negative makes edges crisper, positive softer.
    softness: f32,
    // 1 if the frame's colours at soft edges still include the background.
    estimate: f32,
    _pad: f32,
}

struct Blur {
    dir: vec2<i32>,
    radius: i32,
    _pad: i32,
}

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var src1: texture_2d<f32>;
@group(0) @binding(2) var src2: texture_2d<f32>;
@group(0) @binding(3) var dst1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dst2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> blur: Blur;
@group(0) @binding(7) var smp: sampler;
@group(0) @binding(8) var out: texture_storage_2d<rgba8unorm, write>;

const SCALE: i32 = 4;

// The subject's colour at a pixel of colour `img` and alpha `a`, from the blurred
// (alpha, subject * alpha) and (background * (1 - alpha)).
fn subject(img: vec3<f32>, a: f32, b1: vec4<f32>, b2: vec4<f32>) -> vec3<f32> {
    let f = b1.yzw / (b1.x + 1e-5);
    let b = background(b1, b2);
    return clamp(f + a * (img - a * f - (1.0 - a) * b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn background(b1: vec4<f32>, b2: vec4<f32>) -> vec3<f32> {
    return b2.xyz / ((1.0 - b1.x) + 1e-5);
}

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(dst1));
    let q = vec2<i32>(id.xy);
    if q.x >= size.x || q.y >= size.y {
        return;
    }
    let full = vec2<i32>(textureDimensions(frame));
    var s1 = vec4<f32>(0.0);
    var s2 = vec3<f32>(0.0);
    var n = 0.0;
    for (var dy = 0; dy < SCALE; dy++) {
        for (var dx = 0; dx < SCALE; dx++) {
            let p = q * SCALE + vec2<i32>(dx, dy);
            if p.x < full.x && p.y < full.y {
                let c = textureLoad(frame, p, 0);
                s1 += vec4<f32>(c.a, c.rgb * c.a);
                s2 += c.rgb * (1.0 - c.a);
                n += 1.0;
            }
        }
    }
    textureStore(dst1, q, s1 / n);
    textureStore(dst2, q, vec4<f32>(s2 / n, 0.0));
}

// The mean over `blur.radius` pixels either side along `blur.dir`, of those inside.
@compute @workgroup_size(8, 8)
fn blur_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(src1));
    let p = vec2<i32>(id.xy);
    if p.x >= size.x || p.y >= size.y {
        return;
    }
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var n = 0.0;
    for (var k = -blur.radius; k <= blur.radius; k++) {
        let t = p + blur.dir * k;
        if t.x >= 0 && t.y >= 0 && t.x < size.x && t.y < size.y {
            s1 += textureLoad(src1, t, 0);
            s2 += textureLoad(src2, t, 0);
            n += 1.0;
        }
    }
    textureStore(dst1, p, s1 / n);
    textureStore(dst2, p, s2 / n);
}

// The first estimate, from the coarse averages, as the fine pass's input.
@compute @workgroup_size(8, 8)
fn est(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(frame));
    let p = vec2<i32>(id.xy);
    if p.x >= size.x || p.y >= size.y {
        return;
    }
    let c = textureLoad(frame, p, 0);
    // Pixel centres in the quarter-size textures (which round the size up).
    let uv = (vec2<f32>(p) + 0.5) / (f32(SCALE) * vec2<f32>(textureDimensions(src1)));
    let b1 = textureSampleLevel(src1, smp, uv, 0.0);
    let b2 = textureSampleLevel(src2, smp, uv, 0.0);
    let f = subject(c.rgb, c.a, b1, b2);
    let b = background(b1, b2);
    textureStore(dst1, p, vec4<f32>(c.a, f * c.a));
    textureStore(dst2, p, vec4<f32>(b * (1.0 - c.a), 0.0));
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(frame));
    let p = vec2<i32>(id.xy);
    if p.x >= size.x || p.y >= size.y {
        return;
    }
    let c = textureLoad(frame, p, 0);
    let b1 = textureLoad(src1, p, 0);
    let b2 = textureLoad(src2, p, 0);
    var a = c.a;
    let s = params.softness;
    if s > 0.0 {
        // Towards the alpha averaged over 7 x 7 pixels.
        a = mix(c.a, b1.x, s);
    } else if s < 0.0 {
        a = clamp((c.a - 0.5) * (1.0 - 3.0 * s) + 0.5, 0.0, 1.0);
    }
    var rgb = c.rgb;
    if c.a == 0.0 && a > 0.0 {
        // Newly visible by softening: what's there is background, so the estimate.
        rgb = subject(c.rgb, c.a, b1, b2);
    } else if c.a > 0.0 && c.a < 1.0 && params.estimate > 0.5 {
        rgb = mix(c.rgb, subject(c.rgb, c.a, b1, b2), params.cleanup);
    }
    textureStore(out, p, vec4<f32>(rgb, a));
}
