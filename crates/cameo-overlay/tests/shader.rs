//! wgpu only compiles the shader when a window opens; catch WGSL errors in CI instead.

#[test]
fn shader_is_valid_wgsl() {
    let module = naga::front::wgsl::parse_str(include_str!("../src/shader.wgsl")).expect("WGSL parse error");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .expect("WGSL validation error");
}

/// gpu.rs writes `Params` as a flat list of f32s: the WGSL struct must be that size.
#[test]
fn params_size_matches_gpu_rs() {
    let module = naga::front::wgsl::parse_str(include_str!("../src/shader.wgsl")).unwrap();
    let ty = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Params")).expect("no Params").1;
    let size = ty.inner.size(module.to_ctx());
    let rust = include_str!("../src/gpu.rs");
    assert!(rust.contains(&format!("const PARAMS_SIZE: u64 = {size};")), "Params is {size} bytes in WGSL");
}
