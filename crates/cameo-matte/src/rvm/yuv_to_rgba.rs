//! Turns YUV 4:2:0 frames into RVM's RGBA input on the GPU, with a CUDA kernel
//! (`yuv_to_rgba.cu`): from NVDEC's frames in CUDA memory, so they never go to the CPU, or
//! from YUV on the CPU, a third the size of RGBA to upload and with no converting for ffmpeg.
//!
//! The kernel ships as PTX (`nvcc -ptx -arch=compute_52 -O3`, with its `.version` lowered
//! to 7.0 so drivers from CUDA 11 on take it), which the driver compiles for the GPU at
//! run time. Uses the driver's nvcuda.dll, found at run time.

use std::ffi::{CString, c_void};

use cameo_core::YuvColour;
use cameo_core::gpu_share::nv12_layout;

use super::d3d_share::{load, symbol};

const PTX: &str = include_str!("yuv_to_rgba.ptx");

type CuResult = i32;
type CuDevicePtr = u64;

/// Where a frame's planes are.
pub(super) enum Source<'a> {
    /// NV12 in CUDA memory, laid out by [`nv12_layout`].
    Cuda(CuDevicePtr),
    /// On the CPU, tightly packed: Y, then U and V (interleaved for NV12, else one plane
    /// after the other).
    Host { planes: &'a [u8], nv12: bool },
}

struct Api {
    push: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pop: unsafe extern "system" fn(*mut *mut c_void) -> CuResult,
    release: unsafe extern "system" fn(i32) -> CuResult,
    unload: unsafe extern "system" fn(*mut c_void) -> CuResult,
    alloc: unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult,
    free: unsafe extern "system" fn(CuDevicePtr) -> CuResult,
    upload: unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    synchronize: unsafe extern "system" fn() -> CuResult,
}

fn check(result: CuResult, what: &str) -> Result<(), String> {
    if result == 0 { Ok(()) } else { Err(format!("{what} failed (CUDA error {result})")) }
}

pub(super) struct Converter {
    api: Api,
    device: i32,
    ctx: *mut c_void,
    module: *mut c_void,
    function: *mut c_void,
    /// Device memory for frames uploaded from the CPU, and its size.
    staging: CuDevicePtr,
    staging_len: usize,
}

// SAFETY: CUDA handles and device addresses, usable from any thread (the context is made
// current for each call).
unsafe impl Send for Converter {}

/// The context made current on this thread, until dropped (by its pop function).
struct Current(unsafe extern "system" fn(*mut *mut c_void) -> CuResult);

impl Drop for Current {
    fn drop(&mut self) {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: pops what `enter` pushed.
        unsafe { (self.0)(&mut ctx) };
    }
}

impl Converter {
    /// On CUDA device 0 (ONNX Runtime's), in its primary context.
    pub fn new() -> Result<Self, String> {
        let nvcuda = load(&["nvcuda.dll"]).ok_or("no nvcuda.dll")?;
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: the field's type matches the CUDA driver API's.
                unsafe { symbol(nvcuda, $name) }.ok_or(concat!("no ", $name))?
            };
        }
        let init: unsafe extern "system" fn(u32) -> CuResult = sym!("cuInit");
        let device_get: unsafe extern "system" fn(*mut i32, i32) -> CuResult = sym!("cuDeviceGet");
        let retain: unsafe extern "system" fn(*mut *mut c_void, i32) -> CuResult = sym!("cuDevicePrimaryCtxRetain");
        let load_data: unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> CuResult =
            sym!("cuModuleLoadData");
        let get_function: unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const u8) -> CuResult =
            sym!("cuModuleGetFunction");
        let api = Api {
            push: sym!("cuCtxPushCurrent_v2"),
            pop: sym!("cuCtxPopCurrent_v2"),
            release: sym!("cuDevicePrimaryCtxRelease_v2"),
            unload: sym!("cuModuleUnload"),
            alloc: sym!("cuMemAlloc_v2"),
            free: sym!("cuMemFree_v2"),
            upload: sym!("cuMemcpyHtoD_v2"),
            launch: sym!("cuLaunchKernel"),
            synchronize: sym!("cuCtxSynchronize"),
        };
        let (mut device, mut ctx) = (0, std::ptr::null_mut());
        // SAFETY: plain calls with out-parameters.
        unsafe {
            check(init(0), "cuInit")?;
            check(device_get(&mut device, 0), "cuDeviceGet")?;
            check(retain(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
        }
        let mut me = Self {
            api,
            device,
            ctx,
            module: std::ptr::null_mut(),
            function: std::ptr::null_mut(),
            staging: 0,
            staging_len: 0,
        };
        let ptx = CString::new(PTX).map_err(|e| e.to_string())?;
        let _current = me.enter()?;
        let (mut module, mut function) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: NUL-terminated PTX; out-parameters. Dropping `me` unloads the module.
        unsafe {
            check(load_data(&mut module, ptx.as_ptr().cast()), "loading the YUV kernel")?;
            me.module = module;
            check(get_function(&mut function, module, c"yuv_to_rgba".as_ptr().cast()), "finding the YUV kernel")?;
        }
        me.function = function;
        drop(_current);
        Ok(me)
    }

    fn enter(&self) -> Result<Current, String> {
        // SAFETY: our retained context.
        check(unsafe { (self.api.push)(self.ctx) }, "cuCtxPushCurrent")?;
        Ok(Current(self.api.pop))
    }

    /// Writes the `width` x `height` frame at `src` to `out` (CUDA memory, `width * height
    /// * 4` bytes) as RGBA, opaque, and waits for it.
    pub fn convert(
        &mut self,
        src: Source,
        width: u32,
        height: u32,
        colour: YuvColour,
        out: *mut c_void,
    ) -> Result<(), String> {
        let (cw, ch) = cameo_core::Yuv::chroma_size(width, height);
        let _current = self.enter()?;
        let (y, y_pitch, u, v, c_pitch, c_step) = match src {
            Source::Cuda(p) => {
                let (pitch, chroma, _) = nv12_layout(width, height);
                (p, pitch, p + chroma, p + chroma + 1, pitch, 2)
            }
            Source::Host { planes, nv12 } => {
                let want = cameo_core::Yuv::planes_len(width, height);
                if planes.len() != want {
                    return Err(format!("a YUV frame of {} bytes, not {want}", planes.len()));
                }
                if self.staging_len < want {
                    if self.staging != 0 {
                        // SAFETY: our allocation, not in use (every use is waited for).
                        unsafe { (self.api.free)(self.staging) };
                        self.staging = 0;
                    }
                    // SAFETY: an out-parameter.
                    check(unsafe { (self.api.alloc)(&mut self.staging, want) }, "cuMemAlloc")?;
                    self.staging_len = want;
                }
                // SAFETY: `staging` has room for `planes`.
                check(unsafe { (self.api.upload)(self.staging, planes.as_ptr().cast(), want) }, "uploading")?;
                let p = self.staging;
                let luma = width as u64 * height as u64;
                if nv12 {
                    (p, width, p + luma, p + luma + 1, 2 * cw, 2)
                } else {
                    (p, width, p + luma, p + luma + (cw * ch) as u64, cw, 1)
                }
            }
        };
        let (m, offset) = colour.to_rgb();
        let mut out = out as u64;
        let (mut y, mut u, mut v) = (y, u, v);
        let (mut y_pitch, mut c_pitch, mut c_step) = (y_pitch, c_pitch, c_step);
        let (mut width_, mut height_, mut cw, mut ch) = (width, height, cw, ch);
        let mut coefficients = [
            m[0][0], m[0][1], m[0][2], offset[0], m[1][0], m[1][1], m[1][2], offset[1], m[2][0], m[2][1], m[2][2],
            offset[2],
        ];
        let mut params: Vec<*mut c_void> = vec![
            (&raw mut y).cast(),
            (&raw mut y_pitch).cast(),
            (&raw mut u).cast(),
            (&raw mut v).cast(),
            (&raw mut c_pitch).cast(),
            (&raw mut c_step).cast(),
            (&raw mut width_).cast(),
            (&raw mut height_).cast(),
            (&raw mut cw).cast(),
            (&raw mut ch).cast(),
            (&raw mut out).cast(),
        ];
        params.extend(coefficients.iter_mut().map(|c| std::ptr::from_mut(c).cast::<c_void>()));
        const BLOCK: u32 = 16;
        // SAFETY: the parameters match the kernel's, in order and type; the planes and `out`
        // hold the frame. Waited for, so the caller can use `out` (and free the source).
        unsafe {
            check(
                (self.api.launch)(
                    self.function,
                    width.div_ceil(BLOCK),
                    height.div_ceil(BLOCK),
                    1,
                    BLOCK,
                    BLOCK,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "launching the YUV kernel",
            )?;
            check((self.api.synchronize)(), "converting YUV")?;
        }
        Ok(())
    }
}

impl Drop for Converter {
    fn drop(&mut self) {
        if let Ok(_current) = self.enter() {
            // SAFETY: ours, and nothing is running (every use is waited for).
            unsafe {
                if self.staging != 0 {
                    (self.api.free)(self.staging);
                }
                if !self.module.is_null() {
                    (self.api.unload)(self.module);
                }
            }
        }
        // SAFETY: releases the retain in `new`.
        unsafe { (self.api.release)(self.device) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cameo_core::YuvMatrix;

    /// What the kernel should give for pixel (x, y), worked out on the CPU in f64.
    fn reference(planes: &[u8], nv12: bool, w: usize, h: usize, colour: YuvColour, x: usize, y: usize) -> [u8; 4] {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let luma = w * h;
        let at = |cx: usize, cy: usize| -> (f64, f64) {
            if nv12 {
                let i = luma + cy * 2 * cw + 2 * cx;
                (planes[i] as f64, planes[i + 1] as f64)
            } else {
                (planes[luma + cy * cw + cx] as f64, planes[luma + cw * ch + cy * cw + cx] as f64)
            }
        };
        let (sx, sy) = (x as f64 * 0.5, y as f64 * 0.5 - 0.25);
        let (fx, fy) = (sx - sx.floor(), sy - sy.floor());
        let clampi = |v: f64, n: usize| (v as i64).clamp(0, n as i64 - 1) as usize;
        let (x0, x1) = (clampi(sx.floor(), cw), clampi(sx.floor() + 1.0, cw));
        let (y0, y1) = (clampi(sy.floor(), ch), clampi(sy.floor() + 1.0, ch));
        let mix = |pick: fn((f64, f64)) -> f64| {
            let row = |cy| pick(at(x0, cy)) * (1.0 - fx) + pick(at(x1, cy)) * fx;
            (row(y0) * (1.0 - fy) + row(y1) * fy) / 255.0
        };
        let (u, v) = (mix(|p| p.0), mix(|p| p.1));
        let luma_v = planes[y * w + x] as f64 / 255.0;
        let (m, o) = colour.to_rgb();
        let c = |r: usize| {
            let v = m[r][0] as f64 * luma_v + m[r][1] as f64 * u + m[r][2] as f64 * v + o[r] as f64;
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        [c(0), c(1), c(2), 255]
    }

    fn convert_on_gpu(conv: &mut Converter, planes: &[u8], nv12: bool, w: u32, h: u32, colour: YuvColour) -> Vec<u8> {
        let api = &conv.api;
        let bytes = (w * h * 4) as usize;
        let mut out = 0;
        let _current = conv.enter().unwrap();
        // SAFETY: an out-parameter.
        check(unsafe { (api.alloc)(&mut out, bytes) }, "alloc").unwrap();
        drop(_current);
        conv.convert(Source::Host { planes, nv12 }, w, h, colour, out as *mut c_void).unwrap();
        let mut host = vec![0u8; bytes];
        let nvcuda = load(&["nvcuda.dll"]).unwrap();
        // SAFETY: the driver API's types.
        let download: unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult =
            unsafe { symbol(nvcuda, "cuMemcpyDtoH_v2") }.unwrap();
        let _current = conv.enter().unwrap();
        // SAFETY: both hold `bytes`.
        unsafe {
            check(download(host.as_mut_ptr().cast(), out, bytes), "download").unwrap();
            (conv.api.free)(out);
        }
        host
    }

    #[test]
    fn converts_like_the_overlay() {
        let mut conv = match Converter::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("no CUDA ({e}); skipping");
                return;
            }
        };
        let mut seed = 1u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        for (w, h) in [(64u32, 36u32), (33, 17), (1920, 1080)] {
            let planes: Vec<u8> = (0..cameo_core::Yuv::planes_len(w, h)).map(|_| next()).collect();
            for nv12 in [false, true] {
                for colour in [
                    YuvColour { matrix: YuvMatrix::Bt709, full_range: false },
                    YuvColour { matrix: YuvMatrix::Bt601, full_range: true },
                ] {
                    let got = convert_on_gpu(&mut conv, &planes, nv12, w, h, colour);
                    let mut worst = 0;
                    for y in 0..h as usize {
                        for x in 0..w as usize {
                            let want = reference(&planes, nv12, w as usize, h as usize, colour, x, y);
                            let i = (y * w as usize + x) * 4;
                            for c in 0..4 {
                                worst = worst.max((got[i + c] as i32 - want[c] as i32).abs());
                            }
                        }
                    }
                    // f32 on the GPU against f64 here: rounding can tip a value over by one.
                    assert!(worst <= 1, "{w}x{h} nv12={nv12} {colour:?}: off by up to {worst}");
                }
            }
        }
    }
}
