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

@group(0) @binding(0) var frame_tex: texture_2d<f32>;
@group(0) @binding(1) var frame_smp: sampler;

struct Params {
    // 1.0 if the compositor expects premultiplied alpha, 0.0 for straight alpha.
    premultiply: f32,
    opacity: f32,
    _pad: vec2<f32>,
};
@group(0) @binding(2) var<uniform> params: Params;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(frame_tex, frame_smp, in.uv);
    let a = c.a * params.opacity;
    let rgb = mix(c.rgb, c.rgb * a, params.premultiply);
    return vec4<f32>(rgb, a);
}
