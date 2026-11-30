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

struct Params {
    // 1.0 if the compositor expects premultiplied alpha, 0.0 for straight alpha.
    premultiply: f32,
    opacity: f32,
    _pad: vec2<f32>,
};
@group(0) @binding(1) var<uniform> params: Params;

fn premultiplied(p: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(frame_tex)) - 1;
    let c = textureLoad(frame_tex, clamp(p, vec2<i32>(0), last), 0);
    return vec4<f32>(c.rgb * c.a, c.a);
}

// Bilinear filtering by hand, on premultiplied texels. Hardware filtering would blend
// straight-alpha texels, letting the (meaningless) colour of transparent pixels bleed
// into the subject's edges whenever the overlay is scaled.
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let pos = in.uv * vec2<f32>(textureDimensions(frame_tex)) - 0.5;
    let base = floor(pos);
    let f = pos - base;
    let i = vec2<i32>(base);
    let top = mix(premultiplied(i), premultiplied(i + vec2<i32>(1, 0)), f.x);
    let bottom = mix(premultiplied(i + vec2<i32>(0, 1)), premultiplied(i + vec2<i32>(1, 1)), f.x);
    let c = mix(top, bottom, f.y) * params.opacity;
    if params.premultiply > 0.5 {
        return c;
    }
    return vec4<f32>(select(vec3<f32>(0.0), c.rgb / c.a, c.a > 0.0), c.a);
}
