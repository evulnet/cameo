//! wgpu only compiles the shader when a window opens; catch WGSL errors in CI instead.

#[test]
fn shader_is_valid_wgsl() {
    let module = naga::front::wgsl::parse_str(include_str!("../src/shader.wgsl")).expect("WGSL parse error");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .expect("WGSL validation error");
}
