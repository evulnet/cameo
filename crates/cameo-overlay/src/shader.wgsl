struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// One triangle that covers the whole viewport.
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x, 1.0 - xy.y);
    return out;
}

// Straight-alpha RGBA8, sRGB-encoded values (deliberately not an sRGB texture: see gpu.rs).
@group(0) @binding(0) var frame_tex: texture_2d<f32>;

// Keep in sync with `Params` in gpu.rs.
struct Params {
    // 1.0 if the compositor expects premultiplied alpha, 0.0 for straight alpha.
    premultiply: f32,
    opacity: f32,
    // 1.0 to outline the subject (the overlay has focus).
    highlight: f32,
    // 1.0 to draw the seek bar.
    show_bar: f32,
    // Playback position, 0..1.
    progress: f32,
    // Progress towards enough buffered matte to play, 0..1; negative when not buffering.
    buffering: f32,
    paused: f32,
    // The video's width in window pixels.
    video_width: f32,
    // Seek bar track in window pixels: x0, y0, x1, y1.
    bar: vec4<f32>,
    // Volume bar track in window pixels.
    volume_bar: vec4<f32>,
    // 1.0 to draw the volume bar.
    show_volume: f32,
    // 0..1.
    volume: f32,
    muted: f32,
    // 1.0 when repeating: the loop icon in the seek bar lights up.
    looping: f32,
    // Waiting for the first frame: a spinner's centre (window pixels), radius (0 hides
    // it) and how far round it's turned, 0..1.
    spinner: vec4<f32>,
    // Nobody's in the picture: a warning sign's centre (window pixels) and size (0 hides it).
    nobody: vec4<f32>,
    // A shadow under the subject: style (0 none, 1 ground, 2 drop), strength, softness
    // (ground; 0..1) or blur radius (drop; window pixels), the video's height.
    shadow: vec4<f32>,
    // Ground: the oval's centre and half axes; drop: its offset. Window pixels.
    shadow_shape: vec4<f32>,
    // Where the video is in the window (x0, y0, x1, y1), with room around it for the shadow.
    video: vec4<f32>,
    // A line of text: its top left corner (window pixels), width and height (0 for none).
    text: vec4<f32>,
    // The backdrop behind the text: how far it reaches past it across and down, and
    // its corners' radius.
    text_box: vec3<f32>,
    // How much to sharpen the video after scaling it (`sharpened`), 0 (not at all) to 1.
    sharpen: f32,
    // A loop's start and end on the seek bar (fractions; x < 0 for none), and its start
    // alone while the end is still to be marked (negative for none).
    loop_span: vec4<f32>,
};
@group(0) @binding(1) var<uniform> params: Params;

// How much of each slice of the timeline is ready to play (matted), one texel per slice.
@group(0) @binding(2) var ready_tex: texture_2d<f32>;

// Linear, for blurring the subject's alpha into a shadow.
@group(0) @binding(3) var smp: sampler;

// The text's coverage, in its top left corner, one texel per window pixel.
@group(0) @binding(4) var text_tex: texture_2d<f32>;

fn premultiplied(p: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(frame_tex)) - 1;
    let c = textureLoad(frame_tex, clamp(p, vec2<i32>(0), last), 0);
    return vec4<f32>(c.rgb * c.a, c.a);
}

// Bilinear filtering by hand, on premultiplied texels. Hardware filtering would blend
// straight-alpha texels, letting the (meaningless) colour of transparent pixels bleed
// into the subject's edges whenever the overlay is scaled.
fn subject(uv: vec2<f32>) -> vec4<f32> {
    let pos = uv * vec2<f32>(textureDimensions(frame_tex)) - 0.5;
    let base = floor(pos);
    let f = pos - base;
    let i = vec2<i32>(base);
    let top = mix(premultiplied(i), premultiplied(i + vec2<i32>(1, 0)), f.x);
    let bottom = mix(premultiplied(i + vec2<i32>(0, 1)), premultiplied(i + vec2<i32>(1, 1)), f.x);
    return mix(top, bottom, f.y);
}

// A neighbour's straight colour, or `own` (the pixel's) where it's transparent, so the
// meaningless colour there doesn't count as contrast.
fn straight_or(c: vec4<f32>, own: vec3<f32>) -> vec3<f32> {
    return select(own, c.rgb / c.a, c.a > 0.004);
}

// Contrast adaptive sharpening, after AMD's FidelityFX CAS (MIT licence): a negative
// lobe from the four neighbours, weaker where contrast is already high, so detail
// sharpens without ringing. Taken at the window's pixels (the scaled picture one window
// pixel away), so it sharpens what's on screen, after scaling. Only the colour, straight:
// sharpening alpha would put a fringe round the subject. `c` is `subject(uv)`.
fn sharpened(uv: vec2<f32>, c: vec4<f32>) -> vec4<f32> {
    if c.a <= 0.004 {
        return c;
    }
    let px = 1.0 / max(params.video.zw - params.video.xy, vec2<f32>(1.0));
    let e = c.rgb / c.a;
    let a = straight_or(subject(uv + vec2<f32>(-px.x, -px.y)), e);
    let b = straight_or(subject(uv + vec2<f32>(0.0, -px.y)), e);
    let k = straight_or(subject(uv + vec2<f32>(px.x, -px.y)), e);
    let d = straight_or(subject(uv + vec2<f32>(-px.x, 0.0)), e);
    let f = straight_or(subject(uv + vec2<f32>(px.x, 0.0)), e);
    let g = straight_or(subject(uv + vec2<f32>(-px.x, px.y)), e);
    let h = straight_or(subject(uv + vec2<f32>(0.0, px.y)), e);
    let i = straight_or(subject(uv + vec2<f32>(px.x, px.y)), e);
    // The cross's extremes plus the whole 3x3's: CAS's softer minimum and maximum.
    let cross_min = min(min(min(d, e), min(f, b)), h);
    let cross_max = max(max(max(d, e), max(f, b)), h);
    let mn = cross_min + min(cross_min, min(min(a, k), min(g, i)));
    let mx = cross_max + max(cross_max, max(max(a, k), max(g, i)));
    let amp = sqrt(clamp(min(mn, 2.0 - mx) / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
    // At 1, CAS's strongest lobe (-1/5); CAS's weakest (-1/8) is at 0.625.
    let w = amp * (-0.2 * params.sharpen);
    let rgb = clamp(((b + d + f + h) * w + e) / (1.0 + 4.0 * w), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * c.a, c.a);
}

fn alpha_at(p: vec2<f32>) -> f32 {
    let last = vec2<i32>(textureDimensions(frame_tex)) - 1;
    return textureLoad(frame_tex, clamp(vec2<i32>(p), vec2<i32>(0), last), 0).a;
}

// A glow just outside the subject's edge: the strongest alpha nearby, where this pixel
// itself is transparent. Reaches about 4 window pixels out, whatever the overlay's scale.
fn outline(uv: vec2<f32>) -> f32 {
    let dims = vec2<f32>(textureDimensions(frame_tex));
    let step = 2.0 * dims.x / max(params.video_width, 1.0);
    let center = uv * dims;
    var near = 0.0;
    for (var k = 0; k < 12; k++) {
        let angle = f32(k) * 0.5235988;
        let dir = vec2<f32>(cos(angle), sin(angle)) * step;
        near = max(near, max(alpha_at(center + dir), alpha_at(center + dir * 2.0)));
    }
    return clamp(near - alpha_at(center), 0.0, 1.0);
}

fn over(top: vec4<f32>, bottom: vec4<f32>) -> vec4<f32> {
    return top + bottom * (1.0 - top.a);
}

fn rgba(rgb: vec3<f32>, a: f32) -> vec4<f32> {
    return vec4<f32>(rgb * a, a);
}

fn inside(p: vec2<f32>, r: vec4<f32>) -> bool {
    return p.x >= r.x && p.x <= r.z && p.y >= r.y && p.y <= r.w;
}

// Signed distance from `p` to a box with corners rounded by `radius`; negative inside.
fn rounded_box(p: vec2<f32>, r: vec4<f32>, radius: f32) -> f32 {
    let q = abs(p - (r.xy + r.zw) * 0.5) - ((r.zw - r.xy) * 0.5 - radius);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

const ACCENT = vec3<f32>(0.45, 0.8, 1.0);
const AMBER = vec3<f32>(1.0, 0.75, 0.3);
const LOOP = vec3<f32>(0.45, 0.9, 0.55);

// The seek bar on a dark backdrop: track, ready (matted) slices, played part, playhead,
// and to its left a pause icon or a ring that fills up while buffering. Premultiplied.
fn seek_bar(p: vec2<f32>) -> vec4<f32> {
    let b = params.bar;
    let h = b.w - b.y;
    let mid = (b.y + b.w) * 0.5;
    let accent = select(ACCENT, AMBER, params.paused > 0.5);
    let pad = h * 1.2;
    let icon = vec2<f32>(b.x - pad - h, mid);
    // Room on the right for the loop icon and the cog.
    let back = vec4<f32>(icon.x - h - pad, b.y - pad, b.z + pad + 4.4 * h, b.w + pad);
    let edge = rounded_box(p, back, (back.w - back.y) * 0.5);
    var c = rgba(vec3<f32>(0.0), 0.55 * (1.0 - smoothstep(-0.5, 0.5, edge)));
    let q = p - icon;
    if params.buffering >= 0.0 {
        let ring = 1.0 - smoothstep(0.5, 1.5, abs(length(q) - h * 0.8));
        let turn = atan2(q.x, -q.y) / 6.2831853 + 0.5;
        c = over(rgba(AMBER, ring * select(0.3, 1.0, turn <= params.buffering)), c);
    } else if params.paused > 0.5 {
        if abs(abs(q.x) - h * 0.45) < h * 0.2 && abs(q.y) < h * 0.8 {
            c = over(rgba(accent, 1.0), c);
        }
    }
    if inside(p, b) {
        let t = (p.x - b.x) / max(b.z - b.x, 1.0);
        let n = i32(textureDimensions(ready_tex).x);
        let ready = textureLoad(ready_tex, vec2<i32>(clamp(i32(t * f32(n)), 0, n - 1), 0), 0).r;
        c = over(rgba(vec3<f32>(1.0), 0.2 + 0.35 * ready), c);
        if t <= params.progress {
            c = over(rgba(accent, 0.95), c);
        }
        let span = params.loop_span;
        if span.x >= 0.0 && t >= span.x && t <= span.y {
            c = over(rgba(LOOP, 0.45), c);
        }
    }
    {
        // The loop's ends (or its start, marked): handles reaching above and below.
        let span = params.loop_span;
        let at = vec3<f32>(span.x, span.y, span.z);
        let on = vec3<f32>(f32(span.x >= 0.0), f32(span.x >= 0.0), f32(span.z >= 0.0));
        for (var i = 0; i < 3; i++) {
            if on[i] > 0.5 {
                let x = mix(b.x, b.z, clamp(at[i], 0.0, 1.0));
                let handle = vec4<f32>(x - h * 0.3, b.y - h * 0.9, x + h * 0.3, b.w + h * 0.9);
                let d = rounded_box(p, handle, h * 0.3);
                c = over(rgba(LOOP, 1.0 - smoothstep(-0.5, 0.5, d)), c);
            }
        }
    }
    {
        // A ring with an arrowhead: repeat. Bright when on.
        let q = p - vec2<f32>(b.z + pad + 0.9 * h, mid);
        let ring = 1.0 - smoothstep(0.4, 1.2, abs(length(q) - h * 0.75));
        let turn = atan2(q.x, -q.y) / 6.2831853 + 0.5;
        var loop_icon = ring * select(1.0, 0.0, turn > 0.08 && turn < 0.2);
        let tip = q - vec2<f32>(h * 0.25, -h * 0.75);
        if abs(tip.y) < h * 0.45 - abs(tip.x) && tip.x < h * 0.35 {
            loop_icon = 1.0;
        }
        c = over(rgba(select(vec3<f32>(1.0), ACCENT, params.looping > 0.5), loop_icon * select(0.3, 0.95, params.looping > 0.5)), c);
    }
    {
        // A cog: the launcher.
        let q = p - vec2<f32>(b.z + pad + 3.1 * h, mid);
        let d = length(q);
        let tooth = smoothstep(-0.25, 0.25, cos(atan2(q.y, q.x) * 6.0));
        let outer = mix(h * 0.68, h * 1.0, tooth);
        let gear = (1.0 - smoothstep(outer - 0.6, outer + 0.6, d)) * smoothstep(h * 0.3 - 0.6, h * 0.3 + 0.6, d);
        c = over(rgba(vec3<f32>(1.0), gear * 0.75), c);
    }
    let head = vec2<f32>(mix(b.x, b.z, clamp(params.progress, 0.0, 1.0)), mid);
    let knob = 1.0 - smoothstep(h - 1.0, h, length(p - head));
    return over(rgba(vec3<f32>(1.0), knob), c);
}

// The volume bar: a speaker (struck through when muted) and the level, on a backdrop
// like the seek bar's. Premultiplied.
fn volume_bar(p: vec2<f32>) -> vec4<f32> {
    let b = params.volume_bar;
    let h = b.w - b.y;
    let mid = (b.y + b.w) * 0.5;
    let pad = h * 1.2;
    let icon = vec2<f32>(b.x - pad - h, mid);
    let back = vec4<f32>(icon.x - h - pad, b.y - pad, b.z + pad, b.w + pad);
    let edge = rounded_box(p, back, (back.w - back.y) * 0.5);
    var c = rgba(vec3<f32>(0.0), 0.55 * (1.0 - smoothstep(-0.5, 0.5, edge)));
    let muted = params.muted > 0.5;
    // Speaker: a small box and a cone widening to the right.
    let q = p - icon;
    let body = abs(q.x + h * 0.45) < h * 0.25 && abs(q.y) < h * 0.35;
    let cone = q.x > -h * 0.25 && q.x < h * 0.45 && abs(q.y) < h * 0.35 + (q.x + h * 0.25) * 0.9;
    if body || cone {
        c = over(rgba(select(vec3<f32>(1.0), vec3<f32>(0.6), muted), 1.0), c);
    }
    if muted && abs(q.x - q.y) < h * 0.18 && abs(q.x) < h {
        c = over(rgba(AMBER, 1.0), c);
    }
    if inside(p, b) {
        let t = (p.x - b.x) / max(b.z - b.x, 1.0);
        c = over(rgba(vec3<f32>(1.0), 0.25), c);
        if t <= params.volume {
            c = over(rgba(select(ACCENT, vec3<f32>(0.6), muted), 0.95), c);
        }
    }
    let head = vec2<f32>(mix(b.x, b.z, clamp(params.volume, 0.0, 1.0)), mid);
    let knob = 1.0 - smoothstep(h - 1.0, h, length(p - head));
    return over(rgba(vec3<f32>(1.0), knob), c);
}

// A turning arc on a dark disc, filling amber with the buffering progress. Premultiplied.
fn spinner(p: vec2<f32>) -> vec4<f32> {
    let s = params.spinner;
    let r = s.z;
    let q = p - s.xy;
    let d = length(q);
    var c = rgba(vec3<f32>(0.0), 0.45 * (1.0 - smoothstep(r * 1.7 - 0.5, r * 1.7 + 0.5, d)));
    let ring = 1.0 - smoothstep(r * 0.12, r * 0.12 + 1.0, abs(d - r));
    let turn = atan2(q.x, -q.y) / 6.2831853 + 0.5;
    // Bright at the head, fading along the tail.
    let behind = fract(s.w - turn);
    var a = max(0.2, 1.0 - behind / 0.4);
    var color = vec3<f32>(1.0);
    if params.buffering >= 0.0 && turn <= params.buffering {
        color = AMBER;
        a = max(a, 0.7);
    }
    return over(rgba(color, ring * a), c);
}

// White text on a dark backdrop like the seek bar's. Premultiplied.
fn text_label(p: vec2<f32>) -> vec4<f32> {
    let t = params.text;
    let b = params.text_box;
    let back = vec4<f32>(t.x - b.x, t.y - b.y, t.x + t.z + b.x, t.y + t.w + b.y);
    let edge = rounded_box(p, back, b.z);
    var c = rgba(vec3<f32>(0.0), 0.6 * (1.0 - smoothstep(-0.5, 0.5, edge)));
    let q = p - t.xy;
    if all(q >= vec2<f32>(0.0)) && all(q < t.zw) {
        let ink = textureLoad(text_tex, vec2<i32>(q), 0).r;
        c = over(rgba(vec3<f32>(1.0), ink), c);
    }
    return c;
}

// Distance to an upward-pointing equilateral triangle with half-side r, y up.
fn triangle(p: vec2<f32>, r: f32) -> f32 {
    let k = sqrt(3.0);
    var q = vec2<f32>(abs(p.x) - r, p.y + r / k);
    if q.x + k * q.y > 0.0 {
        q = vec2<f32>(q.x - k * q.y, -k * q.x - q.y) / 2.0;
    }
    q.x -= clamp(q.x, -2.0 * r, 0.0);
    return -length(q) * sign(q.y);
}

// Distance to the segment a..b, thickened by w.
fn capsule(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, w: f32) -> f32 {
    let t = clamp(dot(p - a, b - a) / dot(b - a, b - a), 0.0, 1.0);
    return length(p - a - (b - a) * t) - w;
}

fn fill(d: f32) -> f32 {
    return 1.0 - smoothstep(-0.5, 0.5, d);
}

// An amber warning triangle with a "!", on a dark disc like the spinner's. Premultiplied.
fn nobody_sign(p: vec2<f32>) -> vec4<f32> {
    let s = params.nobody;
    let r = s.z;
    // y up, with the triangle's box centred.
    let q = vec2<f32>(p.x - s.x, s.y - p.y + 0.3 * r);
    var c = rgba(vec3<f32>(0.0), 0.45 * fill(length(p - s.xy) - r * 1.7));
    let t = r * 1.05;
    c = over(rgba(AMBER, fill(triangle(q, t - r * 0.12) - r * 0.12)), c);
    let bar = capsule(q, vec2<f32>(0.0, -0.05 * t), vec2<f32>(0.0, 0.55 * t), 0.09 * t);
    let dot_ = length(q - vec2<f32>(0.0, -0.32 * t)) - 0.11 * t;
    return over(rgba(vec3<f32>(0.08), fill(min(bar, dot_))), c);
}

// How dark the shadow is at window pixel `p`, 0..1 (it goes under the subject).
fn shadow(p: vec2<f32>) -> f32 {
    let s = params.shadow;
    let g = params.shadow_shape;
    if s.x < 1.5 {
        // An oval on the ground, darker towards the middle.
        let d = length((p - g.xy) / max(g.zw, vec2<f32>(1.0)));
        let soft = mix(0.15, 1.0, s.z);
        return s.y * (1.0 - smoothstep(1.0 - soft, 1.0, d)) * (1.0 - 0.3 * d);
    }
    // The silhouette moved by the offset, blurred over a disc: a spiral of taps, turned
    // a little differently at each pixel so that a few taps don't show as rings.
    let size = params.video.zw - params.video.xy;
    let base = (p - g.xy - params.video.xy) / size;
    let r = s.z / size;
    let turn = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
    let n = 24;
    var sum = 0.0;
    for (var k = 0; k < n; k++) {
        let t = sqrt((f32(k) + 0.5) / f32(n));
        let a = f32(k) * 2.3999632 + turn;
        let uv = base + vec2<f32>(cos(a), sin(a)) * t * r;
        if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
            sum += textureSampleLevel(frame_tex, smp, uv, 0.0).a;
        }
    }
    return s.y * sum / f32(n);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // The video's part of the window; the rest is room for the shadow.
    let uv = (in.pos.xy - params.video.xy) / (params.video.zw - params.video.xy);
    var c = vec4<f32>(0.0);
    if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
        c = subject(uv);
        if params.sharpen > 0.0 {
            c = sharpened(uv, c);
        }
        if params.highlight > 0.5 {
            c = over(c, rgba(ACCENT, outline(uv) * 0.9));
        }
    }
    if params.shadow.x > 0.5 && c.a < 0.999 {
        c = over(c, rgba(vec3<f32>(0.0), shadow(in.pos.xy)));
    }
    c *= params.opacity;
    if params.show_bar > 0.5 {
        c = over(seek_bar(in.pos.xy), c);
    }
    if params.show_volume > 0.5 {
        c = over(volume_bar(in.pos.xy), c);
    }
    if params.spinner.z > 0.0 {
        c = over(spinner(in.pos.xy), c);
    }
    if params.nobody.z > 0.0 {
        c = over(nobody_sign(in.pos.xy), c);
    }
    if params.text.z > 0.0 {
        c = over(text_label(in.pos.xy), c);
    }
    if params.premultiply > 0.5 {
        return c;
    }
    return vec4<f32>(select(vec3<f32>(0.0), c.rgb / c.a, c.a > 0.0), c.a);
}
