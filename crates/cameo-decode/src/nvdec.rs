//! Decoding on NVIDIA's video decoder (NVDEC) straight into GPU memory, so a frame never
//! goes to the CPU: ffmpeg only demuxes (to an MPEG transport stream, which keeps each
//! frame's time), NVDEC decodes, and the NV12 picture is copied on the GPU into a slot of
//! the overlay's shared ring (see `cameo_core::gpu_share`).
//!
//! Uses the driver's nvcuda.dll and nvcuvid.dll, found at run time: nothing here is needed
//! to build or start cameo.

use std::ffi::{CStr, c_char, c_void};
use std::io::Read;
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::Duration;

use cameo_core::gpu_share::{self, FrameRing, PciBus, Slot};

use crate::ts;

type CuResult = i32;
type CuContext = *mut c_void;
type CuDevicePtr = u64;
type Handle = *mut c_void;

/// `cudaVideoCodec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    H264 = 4,
    Hevc = 8,
}

impl Codec {
    /// The codec ffprobe calls `name`, if NVDEC can take it from a transport stream.
    pub(crate) fn from_ffprobe(name: &str) -> Option<Self> {
        match name {
            "h264" => Some(Self::H264),
            "hevc" => Some(Self::Hevc),
            _ => None,
        }
    }
}

// The NVDEC and CUDA driver API structures used, as in cuviddec.h, nvcuvid.h and cuda.h
// (on Windows, where `unsigned long` is 32 bits).

#[repr(C)]
struct VideoFormat {
    codec: i32,
    frame_rate: [u32; 2],
    progressive_sequence: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    min_num_decode_surfaces: u8,
    coded_width: u32,
    coded_height: u32,
    display_area: [i32; 4],
    chroma_format: i32,
    bitrate: u32,
    display_aspect_ratio: [i32; 2],
    video_signal_description: [u8; 4],
    seqhdr_data_length: u32,
}

#[repr(C)]
struct DispInfo {
    picture_index: i32,
    progressive_frame: i32,
    top_field_first: i32,
    repeat_first_field: i32,
    timestamp: i64,
}

#[repr(C)]
struct SourceDataPacket {
    flags: u32,
    payload_size: u32,
    payload: *const u8,
    timestamp: i64,
}

type SequenceCallback = unsafe extern "system" fn(*mut c_void, *mut VideoFormat) -> i32;
type DecodeCallback = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
type DisplayCallback = unsafe extern "system" fn(*mut c_void, *mut DispInfo) -> i32;

#[repr(C)]
struct ParserParams {
    codec: i32,
    max_num_decode_surfaces: u32,
    clock_rate: u32,
    error_threshold: u32,
    max_display_delay: u32,
    flags: u32,
    reserved1: [u32; 4],
    user_data: *mut c_void,
    sequence: Option<SequenceCallback>,
    decode: Option<DecodeCallback>,
    display: Option<DisplayCallback>,
    operating_point: *mut c_void,
    sei: *mut c_void,
    reserved2: [*mut c_void; 5],
    ext_video_info: *mut c_void,
}

#[repr(C)]
struct Rect16 {
    left: i16,
    top: i16,
    right: i16,
    bottom: i16,
}

#[repr(C)]
struct DecodeCreateInfo {
    width: u32,
    height: u32,
    num_decode_surfaces: u32,
    codec: i32,
    chroma_format: i32,
    creation_flags: u32,
    bit_depth_minus8: u32,
    intra_decode_only: u32,
    max_width: u32,
    max_height: u32,
    reserved1: u32,
    display_area: Rect16,
    output_format: i32,
    deinterlace_mode: i32,
    target_width: u32,
    target_height: u32,
    num_output_surfaces: u32,
    vid_lock: *mut c_void,
    target_rect: Rect16,
    enable_histogram: u32,
    reserved2: [u32; 4],
}

#[repr(C)]
struct ProcParams {
    progressive_frame: i32,
    second_field: i32,
    top_field_first: i32,
    unpaired_field: i32,
    reserved_flags: u32,
    reserved_zero: u32,
    raw_input_dptr: u64,
    raw_input_pitch: u32,
    raw_input_format: u32,
    raw_output_dptr: u64,
    raw_output_pitch: u32,
    reserved1: u32,
    output_stream: *mut c_void,
    reserved: [u32; 46],
    histogram_dptr: *mut u64,
    reserved2: [*mut c_void; 1],
    // Room to spare, should a newer driver read further.
    spare: [u64; 16],
}

#[repr(C)]
struct Memcpy2D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: i32,
    src_host: *const c_void,
    src_device: CuDevicePtr,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: i32,
    dst_host: *mut c_void,
    dst_device: CuDevicePtr,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

#[repr(C)]
struct ExternalMemoryHandleDesc {
    kind: i32,
    handle: *mut c_void,
    name: *const c_void,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}

#[repr(C)]
struct ExternalMemoryBufferDesc {
    offset: u64,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}

const MEMORY_HOST: i32 = 1;
const MEMORY_DEVICE: i32 = 2;
const PKT_ENDOFSTREAM: u32 = 0x01;
const PKT_TIMESTAMP: u32 = 0x02;
const CHROMA_420: i32 = 1;
const SURFACE_NV12: i32 = 0;
const DEINTERLACE_WEAVE: i32 = 0;
const DEINTERLACE_ADAPTIVE: i32 = 2;
const CREATE_PREFER_CUVID: u32 = 4;
const HANDLE_TYPE_D3D12_RESOURCE: i32 = 5;
const EXTERNAL_MEMORY_DEDICATED: u32 = 1;

/// Decoded frames waiting to be taken, plus the one being written and the one the matter
/// is reading (when it reads them in CUDA memory).
const POOL: usize = crate::AHEAD + 2;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

/// The functions used, from the driver's DLLs.
#[allow(clippy::type_complexity)]
struct Api {
    cu_init: unsafe extern "system" fn(u32) -> CuResult,
    cu_get_error_name: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
    cu_device_get_count: unsafe extern "system" fn(*mut i32) -> CuResult,
    cu_device_get: unsafe extern "system" fn(*mut i32, i32) -> CuResult,
    cu_device_get_pci_bus_id: unsafe extern "system" fn(*mut c_char, i32, i32) -> CuResult,
    cu_device_primary_ctx_retain: unsafe extern "system" fn(*mut CuContext, i32) -> CuResult,
    cu_ctx_push_current: unsafe extern "system" fn(CuContext) -> CuResult,
    cu_ctx_pop_current: unsafe extern "system" fn(*mut CuContext) -> CuResult,
    cu_ctx_synchronize: unsafe extern "system" fn() -> CuResult,
    cu_mem_alloc: unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "system" fn(CuDevicePtr) -> CuResult,
    cu_memcpy_2d: unsafe extern "system" fn(*const Memcpy2D) -> CuResult,
    cu_memcpy_dtod: unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    cu_import_external_memory: unsafe extern "system" fn(*mut Handle, *const ExternalMemoryHandleDesc) -> CuResult,
    cu_external_memory_get_mapped_buffer:
        unsafe extern "system" fn(*mut CuDevicePtr, Handle, *const ExternalMemoryBufferDesc) -> CuResult,
    create_video_parser: unsafe extern "system" fn(*mut Handle, *mut ParserParams) -> CuResult,
    parse_video_data: unsafe extern "system" fn(Handle, *mut SourceDataPacket) -> CuResult,
    destroy_video_parser: unsafe extern "system" fn(Handle) -> CuResult,
    create_decoder: unsafe extern "system" fn(*mut Handle, *mut DecodeCreateInfo) -> CuResult,
    destroy_decoder: unsafe extern "system" fn(Handle) -> CuResult,
    decode_picture: unsafe extern "system" fn(Handle, *mut c_void) -> CuResult,
    map_video_frame: unsafe extern "system" fn(Handle, i32, *mut CuDevicePtr, *mut u32, *mut ProcParams) -> CuResult,
    unmap_video_frame: unsafe extern "system" fn(Handle, CuDevicePtr) -> CuResult,
}

fn load(name: &str) -> Option<*mut c_void> {
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated name; returns null if it can't be loaded.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    (!module.is_null()).then_some(module)
}

/// # Safety
/// `T` must be the function pointer type of the export `name` (NUL-terminated).
unsafe fn sym<T: Copy>(module: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: a NUL-terminated name in a loaded module.
    let p = unsafe { GetProcAddress(module, name.as_ptr()) };
    // SAFETY: the caller says `T` is this export's function pointer type.
    (!p.is_null()).then(|| unsafe { std::mem::transmute_copy(&p) })
}

impl Api {
    fn load() -> Option<Self> {
        let cuda = load("nvcuda.dll")?;
        let cuvid = load("nvcuvid.dll")?;
        // SAFETY: each type is that of the export, as in cuda.h and nvcuvid.h.
        unsafe {
            Some(Self {
                cu_init: sym(cuda, b"cuInit\0")?,
                cu_get_error_name: sym(cuda, b"cuGetErrorName\0")?,
                cu_device_get_count: sym(cuda, b"cuDeviceGetCount\0")?,
                cu_device_get: sym(cuda, b"cuDeviceGet\0")?,
                cu_device_get_pci_bus_id: sym(cuda, b"cuDeviceGetPCIBusId\0")?,
                cu_device_primary_ctx_retain: sym(cuda, b"cuDevicePrimaryCtxRetain\0")?,
                cu_ctx_push_current: sym(cuda, b"cuCtxPushCurrent_v2\0")?,
                cu_ctx_pop_current: sym(cuda, b"cuCtxPopCurrent_v2\0")?,
                cu_ctx_synchronize: sym(cuda, b"cuCtxSynchronize\0")?,
                cu_mem_alloc: sym(cuda, b"cuMemAlloc_v2\0")?,
                cu_mem_free: sym(cuda, b"cuMemFree_v2\0")?,
                cu_memcpy_2d: sym(cuda, b"cuMemcpy2D_v2\0")?,
                cu_memcpy_dtod: sym(cuda, b"cuMemcpyDtoD_v2\0")?,
                cu_import_external_memory: sym(cuda, b"cuImportExternalMemory\0")?,
                cu_external_memory_get_mapped_buffer: sym(cuda, b"cuExternalMemoryGetMappedBuffer\0")?,
                create_video_parser: sym(cuvid, b"cuvidCreateVideoParser\0")?,
                parse_video_data: sym(cuvid, b"cuvidParseVideoData\0")?,
                destroy_video_parser: sym(cuvid, b"cuvidDestroyVideoParser\0")?,
                create_decoder: sym(cuvid, b"cuvidCreateDecoder\0")?,
                destroy_decoder: sym(cuvid, b"cuvidDestroyDecoder\0")?,
                decode_picture: sym(cuvid, b"cuvidDecodePicture\0")?,
                map_video_frame: sym(cuvid, b"cuvidMapVideoFrame64\0")?,
                unmap_video_frame: sym(cuvid, b"cuvidUnmapVideoFrame64\0")?,
            })
        }
    }

    fn check(&self, result: CuResult, what: &str) -> Result<(), String> {
        if result == 0 {
            return Ok(());
        }
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: an out-parameter for a static string.
        let known = unsafe { (self.cu_get_error_name)(result, &mut name) } == 0 && !name.is_null();
        // SAFETY: CUDA's static, NUL-terminated name for the error.
        let name = if known { unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned() } else { String::new() };
        Err(format!("{what} failed: error {result} {name}"))
    }
}

/// CUDA on the overlay's GPU: the driver API and that GPU's primary context.
pub(crate) struct Cuda {
    api: Api,
    ctx: CuContext,
    /// The device's CUDA ordinal.
    ordinal: i32,
}

// SAFETY: a CUDA context can be made current on any thread, which `enter` does.
unsafe impl Send for Cuda {}
// SAFETY: as above; the API is a table of functions.
unsafe impl Sync for Cuda {}

/// The context made current on this thread, until dropped.
struct Current<'a>(&'a Cuda);

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: pops the context `enter` pushed.
        unsafe { (self.0.api.cu_ctx_pop_current)(&mut ctx) };
    }
}

/// Where getting CUDA going for a ring has got to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Warm {
    Going,
    Ready,
    Failed,
}

/// Starts CUDA and imports `ring` on a thread of its own, as that takes long enough to
/// drop a frame or two if playback waited for it; says how far it's got.
pub(crate) fn warm_up(ring: &Arc<FrameRing>) -> Warm {
    /// The ring, and whether it worked once it's done.
    type Warming = Option<(Weak<FrameRing>, Arc<OnceLock<bool>>)>;
    static WARMING: Mutex<Warming> = Mutex::new(None);
    let mut warming = WARMING.lock().unwrap();
    let done = match &*warming {
        Some((r, done)) if r.upgrade().is_some_and(|r| Arc::ptr_eq(&r, ring)) => done.clone(),
        _ => {
            let done = Arc::new(OnceLock::new());
            *warming = Some((Arc::downgrade(ring), done.clone()));
            let (ring, set) = (ring.clone(), done.clone());
            let spawned = std::thread::Builder::new().name("nvdec-warm-up".into()).spawn(move || {
                let ok = Cuda::get(ring.pci_bus).is_some_and(|cuda| match cuda.ring_pointers(&ring) {
                    Ok(_) => true,
                    Err(e) => {
                        log::debug!("no NVDEC: couldn't import the overlay's buffers: {e}");
                        false
                    }
                });
                let _ = set.set(ok);
            });
            if spawned.is_err() {
                let _ = done.set(false);
            }
            done
        }
    };
    match done.get() {
        None => Warm::Going,
        Some(true) => Warm::Ready,
        Some(false) => Warm::Failed,
    }
}

impl Cuda {
    /// CUDA on the GPU at `pci_bus` (or the first, if unknown), once per run; `None` without
    /// an NVIDIA GPU there.
    pub(crate) fn get(pci_bus: Option<PciBus>) -> Option<&'static Self> {
        static CUDA: OnceLock<Option<Cuda>> = OnceLock::new();
        CUDA.get_or_init(|| match Self::open(pci_bus) {
            Ok(cuda) => Some(cuda),
            Err(e) => {
                log::debug!("no NVDEC: {e}");
                None
            }
        })
        .as_ref()
    }

    fn open(pci_bus: Option<PciBus>) -> Result<Self, String> {
        let api = Api::load().ok_or("the NVIDIA driver's nvcuda.dll or nvcuvid.dll isn't there")?;
        // SAFETY: plain calls with out-parameters.
        unsafe {
            api.check((api.cu_init)(0), "cuInit")?;
            let mut count = 0;
            api.check((api.cu_device_get_count)(&mut count), "cuDeviceGetCount")?;
            let mut chosen = None;
            for ordinal in 0..count {
                let mut device = 0;
                api.check((api.cu_device_get)(&mut device, ordinal), "cuDeviceGet")?;
                let mut id = [0 as c_char; 32];
                api.check((api.cu_device_get_pci_bus_id)(id.as_mut_ptr(), id.len() as i32, device), "PCI bus ID")?;
                let id = CStr::from_ptr(id.as_ptr()).to_string_lossy();
                if pci_bus.is_none() || gpu_share::parse_pci_bus(&id) == pci_bus {
                    chosen = Some((device, ordinal));
                    break;
                }
            }
            let (device, ordinal) = chosen.ok_or("the overlay's GPU isn't an NVIDIA one")?;
            let mut ctx = std::ptr::null_mut();
            api.check((api.cu_device_primary_ctx_retain)(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
            Ok(Self { api, ctx, ordinal })
        }
    }

    pub(crate) fn ordinal(&self) -> i32 {
        self.ordinal
    }

    fn enter(&self) -> Result<Current<'_>, String> {
        // SAFETY: our retained context.
        self.api.check(unsafe { (self.api.cu_ctx_push_current)(self.ctx) }, "cuCtxPushCurrent")?;
        Ok(Current(self))
    }

    /// The ring's buffers as CUDA sees them, imported once per ring.
    fn ring_pointers(&self, ring: &Arc<FrameRing>) -> Result<Vec<CuDevicePtr>, String> {
        static IMPORTED: Mutex<Option<(Weak<FrameRing>, Vec<CuDevicePtr>)>> = Mutex::new(None);
        let mut imported = IMPORTED.lock().unwrap();
        if let Some((r, pointers)) = &*imported
            && r.upgrade().is_some_and(|r| Arc::ptr_eq(&r, ring))
        {
            return Ok(pointers.clone());
        }
        let _current = self.enter()?;
        let mut pointers = Vec::new();
        for &handle in &ring.handles {
            let desc = ExternalMemoryHandleDesc {
                kind: HANDLE_TYPE_D3D12_RESOURCE,
                handle: handle as *mut c_void,
                name: std::ptr::null(),
                size: ring.allocation_size,
                flags: EXTERNAL_MEMORY_DEDICATED,
                reserved: [0; 16],
            };
            let mut memory = std::ptr::null_mut();
            // SAFETY: a D3D12 resource's shared handle, which the overlay keeps open while the
            // ring is published. The imported memory is kept for the rest of the run.
            self.api.check(unsafe { (self.api.cu_import_external_memory)(&mut memory, &desc) }, "importing")?;
            let buffer =
                ExternalMemoryBufferDesc { offset: 0, size: ring.allocation_size, flags: 0, reserved: [0; 16] };
            let mut pointer = 0;
            // SAFETY: maps the memory just imported.
            self.api.check(
                unsafe { (self.api.cu_external_memory_get_mapped_buffer)(&mut pointer, memory, &buffer) },
                "mapping",
            )?;
            pointers.push(pointer);
        }
        *imported = Some((Arc::downgrade(ring), pointers.clone()));
        Ok(pointers)
    }
}

/// GPU buffers for decoded frames, each laid out as [`gpu_share::nv12_layout`] says.
struct Pool {
    cuda: &'static Cuda,
    buffers: Vec<CuDevicePtr>,
    busy: Mutex<Vec<bool>>,
    freed: Condvar,
    width: u32,
    height: u32,
}

impl Pool {
    fn new(cuda: &'static Cuda, width: u32, height: u32) -> Result<Arc<Self>, String> {
        let (.., bytes) = gpu_share::nv12_layout(width, height);
        let mut pool = Self {
            cuda,
            buffers: Vec::new(),
            busy: Mutex::new(vec![false; POOL]),
            freed: Condvar::new(),
            width,
            height,
        };
        for _ in 0..POOL {
            let mut p = 0;
            // SAFETY: allocates in the current context (the caller's).
            cuda.api.check(unsafe { (cuda.api.cu_mem_alloc)(&mut p, bytes as usize) }, "cuMemAlloc")?;
            pool.buffers.push(p);
        }
        Ok(Arc::new(pool))
    }

    /// A free buffer, once there is one.
    fn acquire(self: &Arc<Self>) -> Picture {
        let busy = self.busy.lock().unwrap();
        let mut busy = self.freed.wait_while(busy, |b| b.iter().all(|x| *x)).unwrap();
        let index = busy.iter().position(|x| !*x).expect("a free buffer");
        busy[index] = true;
        Picture { pool: self.clone(), index }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let Ok(_current) = self.cuda.enter() else { return };
        for p in &self.buffers {
            // SAFETY: our allocations, no longer in use (every picture holds the pool).
            unsafe { (self.cuda.api.cu_mem_free)(*p) };
        }
    }
}

/// A decoded frame in GPU memory, as NV12.
pub(crate) struct Picture {
    pool: Arc<Pool>,
    index: usize,
}

impl Drop for Picture {
    fn drop(&mut self) {
        self.pool.busy.lock().unwrap()[self.index] = false;
        self.pool.freed.notify_one();
    }
}

impl Picture {
    fn pointer(&self) -> CuDevicePtr {
        self.pool.buffers[self.index]
    }

    /// Leaves it where it is, for a matter to read in CUDA memory.
    pub(crate) fn into_cuda(self) -> gpu_share::CudaNv12 {
        gpu_share::CudaNv12::new(self.pointer(), Box::new(self))
    }

    /// Copies it into a slot of `ring` (on the GPU), waiting up to `timeout` for one to be free.
    pub(crate) fn to_slot(&self, ring: &Arc<FrameRing>, timeout: Duration) -> Result<Option<Slot>, String> {
        let (w, h) = (self.pool.width, self.pool.height);
        let (.., bytes) = gpu_share::nv12_layout(w, h);
        if (ring.width, ring.height) != (w, h) || bytes > ring.allocation_size {
            return Ok(None);
        }
        let cuda = self.pool.cuda;
        let pointers = cuda.ring_pointers(ring)?;
        let Some(slot) = ring.acquire(timeout) else { return Ok(None) };
        let _current = cuda.enter()?;
        // SAFETY: both buffers hold at least `bytes`; the copy is waited for, so the overlay
        // reads the slot only once it's written.
        unsafe {
            cuda.api
                .check((cuda.api.cu_memcpy_dtod)(pointers[slot.index], self.pointer(), bytes as usize), "copying")?;
            cuda.api.check((cuda.api.cu_ctx_synchronize)(), "cuCtxSynchronize")?;
        }
        Ok(Some(slot))
    }

    /// Copies it to the CPU, as tightly packed NV12.
    pub(crate) fn download(&self) -> Result<Vec<u8>, String> {
        let (w, h) = (self.pool.width, self.pool.height);
        let (pitch, chroma, _) = gpu_share::nv12_layout(w, h);
        let (cw, ch) = cameo_core::Yuv::chroma_size(w, h);
        let mut out = vec![0u8; cameo_core::Yuv::planes_len(w, h)];
        let cuda = self.pool.cuda;
        let _current = cuda.enter()?;
        let luma = (w * h) as usize;
        for (src, dst, width, height) in
            [(self.pointer(), 0, w as usize, h as usize), (self.pointer() + chroma, luma, 2 * cw as usize, ch as usize)]
        {
            let copy = Memcpy2D {
                src_memory_type: MEMORY_DEVICE,
                src_device: src,
                src_pitch: pitch as usize,
                dst_memory_type: MEMORY_HOST,
                dst_host: out[dst..].as_mut_ptr().cast(),
                dst_pitch: width,
                width_in_bytes: width,
                height,
                ..zeroed_copy()
            };
            // SAFETY: the source has `height` rows of `pitch`; the destination has room.
            cuda.api.check(unsafe { (cuda.api.cu_memcpy_2d)(&copy) }, "downloading")?;
        }
        Ok(out)
    }
}

fn zeroed_copy() -> Memcpy2D {
    // SAFETY: all-zero is a valid Memcpy2D (null pointers, zero sizes).
    unsafe { std::mem::zeroed() }
}

/// What to decode.
pub(crate) struct Job {
    pub codec: Codec,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// The transport stream's time (90 kHz) of frame 0: the file's start, which ffmpeg
    /// counts frames from (the video may start a little later).
    pub zero: i64,
    /// Frames before this one are decoded (as they must be) but not given.
    pub first: u64,
}

pub(crate) type Frames = SyncSender<cameo_core::Result<Option<crate::Pixels>>>;

/// Decodes the transport stream ffmpeg writes to `input`, sending frames to `tx` until the
/// end, an error, or `tx`'s receiver going.
pub(crate) fn decode(cuda: &'static Cuda, mut input: impl Read, job: Job, tx: Frames) {
    let fail = |e: String| cameo_core::Error::Decode(format!("NVDEC: {e}"));
    let result = (|| -> Result<bool, String> {
        let _current = cuda.enter()?;
        let next = job.first;
        let mut state =
            State { cuda, job, next, decoder: std::ptr::null_mut(), pool: None, tx: tx.clone(), error: None };
        let mut params = ParserParams {
            codec: state.job.codec as i32,
            max_num_decode_surfaces: 1,
            clock_rate: 90_000,
            error_threshold: 0,
            max_display_delay: 1,
            flags: 0,
            reserved1: [0; 4],
            user_data: (&mut state as *mut State).cast(),
            sequence: Some(on_sequence),
            decode: Some(on_decode),
            display: Some(on_display),
            operating_point: std::ptr::null_mut(),
            sei: std::ptr::null_mut(),
            reserved2: [std::ptr::null_mut(); 5],
            ext_video_info: std::ptr::null_mut(),
        };
        let mut parser = std::ptr::null_mut();
        // SAFETY: `params` points at `state`, which outlives the parser (destroyed below).
        cuda.api.check(unsafe { (cuda.api.create_video_parser)(&mut parser, &mut params) }, "creating the parser")?;
        let mut demux = ts::Demuxer::default();
        let mut buf = vec![0u8; 188 * 1024];
        let parse = |state: &mut State, data: &[u8], pts: Option<i64>, flags: u32| -> Result<bool, String> {
            let mut packet = SourceDataPacket {
                flags: flags | if pts.is_some() { PKT_TIMESTAMP } else { 0 },
                payload_size: data.len() as u32,
                payload: if data.is_empty() { std::ptr::null() } else { data.as_ptr() },
                timestamp: pts.unwrap_or(0),
            };
            // SAFETY: the parser calls back into `state` (through the pointer it was given)
            // only during this call.
            let r = unsafe { (cuda.api.parse_video_data)(parser, &mut packet) };
            match state.error.take() {
                // The receiver has gone (a seek, say): no point going on.
                Some(e) if e == GONE => Ok(false),
                Some(e) => Err(e),
                None => cuda.api.check(r, "parsing").map(|()| true),
            }
        };
        let finished = loop {
            let n = match input.read(&mut buf) {
                Ok(0) => break true,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break false,
            };
            let mut units = Vec::new();
            demux.push(&buf[..n], &mut |u| units.push((u.data.to_vec(), u.pts)))?;
            let mut going = true;
            for (data, pts) in units {
                going = parse(&mut state, &data, pts, 0)?;
                if !going {
                    break;
                }
            }
            if !going {
                break false;
            }
        };
        if finished {
            let mut units = Vec::new();
            demux.finish(&mut |u| units.push((u.data.to_vec(), u.pts)));
            for (data, pts) in units {
                parse(&mut state, &data, pts, 0)?;
            }
            parse(&mut state, &[], None, PKT_ENDOFSTREAM)?;
        }
        // SAFETY: ours, and nothing decodes any more.
        unsafe {
            (cuda.api.destroy_video_parser)(parser);
            if !state.decoder.is_null() {
                (cuda.api.destroy_decoder)(state.decoder);
            }
        }
        Ok(finished)
    })();
    let _ = match result {
        Ok(true) => tx.send(Ok(None)),
        Ok(false) => Ok(()),
        Err(e) => tx.send(Err(fail(e))),
    };
}

/// The parser's callbacks' state.
struct State {
    cuda: &'static Cuda,
    job: Job,
    /// The frame to give next.
    next: u64,
    decoder: Handle,
    pool: Option<Arc<Pool>>,
    tx: Frames,
    error: Option<String>,
}

/// The error a callback gives when the receiver has gone.
const GONE: &str = "gone";

unsafe extern "system" fn on_sequence(user: *mut c_void, format: *mut VideoFormat) -> i32 {
    // SAFETY: the parser gives back the `State` pointer it was given, during a parse call
    // that has it borrowed for us, and a valid format.
    let (state, format) = unsafe { (&mut *user.cast::<State>(), &*format) };
    match state.sequence(format) {
        Ok(surfaces) => surfaces,
        Err(e) => {
            state.error = Some(e);
            0
        }
    }
}

unsafe extern "system" fn on_decode(user: *mut c_void, picture: *mut c_void) -> i32 {
    // SAFETY: as in `on_sequence`.
    let state = unsafe { &mut *user.cast::<State>() };
    if state.decoder.is_null() {
        state.error = Some("a picture before the sequence header".into());
        return 0;
    }
    // SAFETY: the parser's picture parameters, for our decoder.
    let r = unsafe { (state.cuda.api.decode_picture)(state.decoder, picture) };
    match state.cuda.api.check(r, "decoding") {
        Ok(()) => 1,
        Err(e) => {
            state.error = Some(e);
            0
        }
    }
}

unsafe extern "system" fn on_display(user: *mut c_void, info: *mut DispInfo) -> i32 {
    // SAFETY: as in `on_sequence`. `info` is null at the end of the stream.
    let state = unsafe { &mut *user.cast::<State>() };
    let Some(info) = (unsafe { info.as_ref() }) else { return 1 };
    match state.display(info) {
        Ok(()) => 1,
        Err(e) => {
            state.error = Some(e);
            0
        }
    }
}

impl State {
    /// A new sequence: makes the decoder (if it's not made already for one like it).
    fn sequence(&mut self, f: &VideoFormat) -> Result<i32, String> {
        let surfaces = i32::from(f.min_num_decode_surfaces.max(1));
        if f.chroma_format != CHROMA_420 || f.bit_depth_luma_minus8 != 0 || f.bit_depth_chroma_minus8 != 0 {
            return Err(format!(
                "only 8-bit 4:2:0 here, not chroma format {} at {} bits",
                f.chroma_format,
                f.bit_depth_luma_minus8 + 8
            ));
        }
        let [left, top, right, bottom] = f.display_area;
        let (w, h) = ((right - left) as u32, (bottom - top) as u32);
        if (w, h) != (self.job.width, self.job.height) {
            return Err(format!("the stream is {w}x{h}, not {}x{}", self.job.width, self.job.height));
        }
        if !self.decoder.is_null() {
            return Ok(surfaces);
        }
        let mut info = DecodeCreateInfo {
            width: f.coded_width,
            height: f.coded_height,
            num_decode_surfaces: surfaces as u32,
            codec: f.codec,
            chroma_format: f.chroma_format,
            creation_flags: CREATE_PREFER_CUVID,
            bit_depth_minus8: 0,
            intra_decode_only: 0,
            max_width: f.coded_width,
            max_height: f.coded_height,
            reserved1: 0,
            display_area: Rect16 { left: left as i16, top: top as i16, right: right as i16, bottom: bottom as i16 },
            output_format: SURFACE_NV12,
            deinterlace_mode: if f.progressive_sequence != 0 { DEINTERLACE_WEAVE } else { DEINTERLACE_ADAPTIVE },
            target_width: w,
            target_height: h,
            num_output_surfaces: 2,
            vid_lock: std::ptr::null_mut(),
            target_rect: Rect16 { left: 0, top: 0, right: 0, bottom: 0 },
            enable_histogram: 0,
            reserved2: [0; 4],
        };
        let api = &self.cuda.api;
        // SAFETY: a filled-in description; the context is current on this thread.
        api.check(unsafe { (api.create_decoder)(&mut self.decoder, &mut info) }, "creating the decoder")?;
        self.pool = Some(Pool::new(self.cuda, w, h)?);
        Ok(surfaces)
    }

    /// A picture to show: copies it out for each frame it is, as ffmpeg numbers them
    /// (none if it's before the next frame wanted; more than one where there's a gap
    /// before it, as at the start of a video that starts after its sound).
    fn display(&mut self, info: &DispInfo) -> Result<(), String> {
        let job = &self.job;
        let index = ((info.timestamp - job.zero) as f64 * job.fps / 90_000.0).round();
        if index < self.next as f64 {
            return Ok(());
        }
        let count = (index as u64 - self.next + 1) as usize;
        if count as f64 > job.fps * 10.0 {
            return Err(format!("the video's times jump by {count} frames"));
        }
        self.next = index as u64 + 1;
        let pool = self.pool.clone().ok_or("a picture before the sequence header")?;
        let mut proc: ProcParams = {
            // SAFETY: all-zero is valid for these (integers and null pointers).
            unsafe { std::mem::zeroed() }
        };
        proc.progressive_frame = info.progressive_frame;
        proc.top_field_first = info.top_field_first;
        proc.unpaired_field = (info.repeat_first_field < 0) as i32;
        let api = &self.cuda.api;
        let (mut frame, mut pitch) = (0, 0);
        // SAFETY: a picture the parser says is decoded, on our decoder.
        api.check(
            unsafe { (api.map_video_frame)(self.decoder, info.picture_index, &mut frame, &mut pitch, &mut proc) },
            "mapping a frame",
        )?;
        let (w, h) = (pool.width, pool.height);
        let (dst_pitch, dst_chroma, _) = gpu_share::nv12_layout(w, h);
        let planes = [(0, 0, h), (pitch as u64 * h.next_multiple_of(2) as u64, dst_chroma, h.div_ceil(2))];
        let copy_to = |picture: &Picture| {
            planes.into_iter().try_for_each(|(src, dst, rows)| {
                let copy = Memcpy2D {
                    src_memory_type: MEMORY_DEVICE,
                    src_device: frame + src,
                    src_pitch: pitch as usize,
                    dst_memory_type: MEMORY_DEVICE,
                    dst_device: picture.pointer() + dst,
                    dst_pitch: dst_pitch as usize,
                    width_in_bytes: w.next_multiple_of(2) as usize,
                    height: rows as usize,
                    ..zeroed_copy()
                };
                // SAFETY: the mapped frame has these rows at `pitch`; the buffer has room.
                api.check(unsafe { (api.cu_memcpy_2d)(&copy) }, "copying a frame")
            })?;
            api.check(unsafe { (api.cu_ctx_synchronize)() }, "cuCtxSynchronize")
        };
        let given = (0..count).try_for_each(|_| {
            let picture = pool.acquire();
            copy_to(&picture)?;
            self.tx.send(Ok(Some(crate::Pixels::Gpu(picture)))).map_err(|_| GONE.to_string())
        });
        // SAFETY: the copies are waited for; unmaps what was mapped above.
        unsafe { (api.unmap_video_frame)(self.decoder, frame) };
        given
    }
}
