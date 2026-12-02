// Crossfades the frame drawn (`now`, a copy of the target) with the one held from before
// (`held`), into the target: `t` of the new one. In premultiplied terms, so a pixel the
// subject leaves fades out rather than keeping its colour as it goes.

struct Params {
    t: f32,
}

@group(0) @binding(0) var held: texture_2d<f32>;
@group(0) @binding(1) var now: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(now));
    let p = vec2<i32>(id.xy);
    if p.x >= size.x || p.y >= size.y {
        return;
    }
    let a = textureLoad(held, p, 0);
    let b = textureLoad(now, p, 0);
    let pre = mix(vec4<f32>(a.rgb * a.a, a.a), vec4<f32>(b.rgb * b.a, b.a), params.t);
    var rgb = b.rgb;
    if pre.a > 0.0 {
        rgb = clamp(pre.rgb / pre.a, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    textureStore(out, p, vec4<f32>(rgb, pre.a));
}
