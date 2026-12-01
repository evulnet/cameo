// YUV 4:2:0 (planar, or NV12) and an alpha plane to the frame texture's straight-alpha RGBA, as ffmpeg
// would convert it (in the video's own gamma; no colour management).

struct Params {
    // Rows of the YUV -> RGB matrix, with the offset in w.
    r: vec4<f32>,
    g: vec4<f32>,
    b: vec4<f32>,
    // x: 1 for NV12 (U and V interleaved in uv_tex), 0 for separate U and V planes.
    planes: vec4<f32>,
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var u_tex: texture_2d<f32>;
@group(0) @binding(2) var v_tex: texture_2d<f32>;
@group(0) @binding(3) var a_tex: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var uv_tex: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(y_tex));
    let p = vec2<i32>(id.xy);
    if p.x >= size.x || p.y >= size.y {
        return;
    }
    // Chroma sits with the left pixel of each pair and between the two rows (MPEG-2 and
    // H.264's usual siting), interpolated in between.
    let chroma = vec2<f32>(textureDimensions(u_tex));
    let at = vec2<f32>(f32(p.x) * 0.5 + 0.5, (f32(p.y) + 0.5) * 0.5) / chroma;
    var uv = textureSampleLevel(uv_tex, smp, at, 0.0).rg;
    if params.planes.x < 0.5 {
        uv = vec2<f32>(textureSampleLevel(u_tex, smp, at, 0.0).r, textureSampleLevel(v_tex, smp, at, 0.0).r);
    }
    let yuv = vec4<f32>(textureLoad(y_tex, p, 0).r, uv, 1.0);
    let rgb = clamp(vec3<f32>(dot(params.r, yuv), dot(params.g, yuv), dot(params.b, yuv)), vec3<f32>(0.0), vec3<f32>(1.0));
    textureStore(out, p, vec4<f32>(rgb, textureLoad(a_tex, p, 0).r));
}
