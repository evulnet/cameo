//! Lets CUDA write matted frames straight into the overlay's D3D12 buffers (see
//! `cameo_core::gpu_share`), so they don't go through the CPU.
//!
//! Uses the CUDA runtime that ONNX Runtime loads (cudart64_*.dll) and the driver's
//! nvcuda.dll, both found at run time: nothing here is needed to build or start cameo.

use std::ffi::c_void;
use std::sync::Arc;

use cameo_core::gpu_share::FrameRing;

type CudaError = i32;

#[repr(C)]
struct Win32Handle {
    handle: *mut c_void,
    name: *const c_void,
}

/// `cudaExternalMemoryHandleDesc`. The trailing reserved words are in newer CUDA versions;
/// older ones read only the start, so zeros there are harmless.
#[repr(C)]
struct ExternalMemoryHandleDesc {
    kind: i32,
    handle: Win32Handle,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}

/// `cudaExternalMemoryBufferDesc`.
#[repr(C)]
struct ExternalMemoryBufferDesc {
    offset: u64,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}

const HANDLE_TYPE_D3D12_RESOURCE: i32 = 5;
const EXTERNAL_MEMORY_DEDICATED: u32 = 1;

type ImportFn = unsafe extern "system" fn(*mut *mut c_void, *const ExternalMemoryHandleDesc) -> CudaError;
type MapFn = unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const ExternalMemoryBufferDesc) -> CudaError;
type DestroyFn = unsafe extern "system" fn(*mut c_void) -> CudaError;
type FreeFn = unsafe extern "system" fn(*mut c_void) -> CudaError;
type CuInitFn = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
type CuDeviceGetPciBusIdFn = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

pub(super) fn load(names: &[&str]) -> Option<*mut c_void> {
    names.iter().find_map(|n| {
        let wide: Vec<u16> = n.encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; returns null if it can't be loaded.
        let m = unsafe { LoadLibraryW(wide.as_ptr()) };
        (!m.is_null()).then_some(m)
    })
}

/// # Safety
/// `F` must be the function's real type.
pub(super) unsafe fn symbol<F: Copy>(module: *mut c_void, name: &str) -> Option<F> {
    let name: Vec<u8> = name.bytes().chain([0]).collect();
    // SAFETY: NUL-terminated name; null if missing.
    let p = unsafe { GetProcAddress(module, name.as_ptr()) };
    // SAFETY: the caller promises `F` is right; function pointers are pointer-sized.
    (!p.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, F>(&p) })
}

/// The ring's buffers, as CUDA device pointers.
pub(super) struct Imported {
    pub ring: Arc<FrameRing>,
    pub pointers: Vec<*mut c_void>,
    memories: Vec<*mut c_void>,
    destroy: DestroyFn,
    free: FreeFn,
}

// SAFETY: the pointers are device addresses and CUDA handles, usable from any thread.
unsafe impl Send for Imported {}

impl Drop for Imported {
    fn drop(&mut self) {
        for p in &self.pointers {
            // SAFETY: mapped by us; CUDA says to free mappings with cudaFree.
            unsafe { (self.free)(*p) };
        }
        for m in &self.memories {
            // SAFETY: imported by us, not yet destroyed. The ring's buffers stay alive
            // (the overlay owns them); this only drops CUDA's mapping.
            unsafe { (self.destroy)(*m) };
        }
    }
}

/// The PCI address of CUDA device 0, the one ONNX Runtime uses. (Not the LUID: CUDA's and
/// D3D12's can differ for the same GPU.)
fn cuda_pci_bus() -> Result<cameo_core::gpu_share::PciBus, String> {
    let nvcuda = load(&["nvcuda.dll"]).ok_or("no nvcuda.dll")?;
    // SAFETY: the types match the CUDA driver API.
    let (init, get, bus_id) = unsafe {
        (
            symbol::<CuInitFn>(nvcuda, "cuInit").ok_or("no cuInit")?,
            symbol::<CuDeviceGetFn>(nvcuda, "cuDeviceGet").ok_or("no cuDeviceGet")?,
            symbol::<CuDeviceGetPciBusIdFn>(nvcuda, "cuDeviceGetPCIBusId").ok_or("no cuDeviceGetPCIBusId")?,
        )
    };
    let mut device = 0;
    let mut out = [0u8; 32];
    // SAFETY: out-parameters of the sizes given.
    unsafe {
        if init(0) != 0 || get(&mut device, 0) != 0 || bus_id(out.as_mut_ptr(), out.len() as i32, device) != 0 {
            return Err("CUDA driver calls failed".into());
        }
    }
    let text = String::from_utf8_lossy(out.split(|b| *b == 0).next().unwrap_or_default()).into_owned();
    cameo_core::gpu_share::parse_pci_bus(&text).ok_or_else(|| format!("unexpected PCI bus ID {text:?} from CUDA"))
}

pub(super) fn import(ring: &Arc<FrameRing>) -> Result<Imported, String> {
    // Unknown for the overlay: try anyway, and importing fails if it's elsewhere.
    let cuda = cuda_pci_bus()?;
    if ring.pci_bus.is_some_and(|p| p != cuda) {
        return Err(format!("the overlay is on a different GPU from CUDA (PCI {:?} vs {cuda:?})", ring.pci_bus));
    }
    let cudart = load(&["cudart64_13.dll", "cudart64_12.dll"]).ok_or("no CUDA runtime (cudart64_*.dll) loaded")?;
    // SAFETY: the types match the CUDA runtime API.
    let (import, map, destroy, free) = unsafe {
        (
            symbol::<ImportFn>(cudart, "cudaImportExternalMemory").ok_or("no cudaImportExternalMemory")?,
            symbol::<MapFn>(cudart, "cudaExternalMemoryGetMappedBuffer")
                .ok_or("no cudaExternalMemoryGetMappedBuffer")?,
            symbol::<DestroyFn>(cudart, "cudaDestroyExternalMemory").ok_or("no cudaDestroyExternalMemory")?,
            symbol::<FreeFn>(cudart, "cudaFree").ok_or("no cudaFree")?,
        )
    };
    let bytes = ring.width as u64 * ring.height as u64 * 4;
    let mut out = Imported { ring: ring.clone(), pointers: Vec::new(), memories: Vec::new(), destroy, free };
    for &handle in &ring.handles {
        let desc = ExternalMemoryHandleDesc {
            kind: HANDLE_TYPE_D3D12_RESOURCE,
            handle: Win32Handle { handle: handle as *mut c_void, name: std::ptr::null() },
            size: ring.allocation_size,
            flags: EXTERNAL_MEMORY_DEDICATED,
            reserved: [0; 16],
        };
        let mut memory = std::ptr::null_mut();
        // SAFETY: valid descriptor; `handle` is a live shared handle the overlay keeps open.
        let e = unsafe { import(&mut memory, &desc) };
        if e != 0 {
            return Err(format!("cudaImportExternalMemory failed ({e})"));
        }
        out.memories.push(memory);
        let buffer = ExternalMemoryBufferDesc { offset: 0, size: bytes, flags: 0, reserved: [0; 16] };
        let mut pointer = std::ptr::null_mut();
        // SAFETY: `memory` was just imported and is at least `bytes` long.
        let e = unsafe { map(&mut pointer, memory, &buffer) };
        if e != 0 {
            return Err(format!("cudaExternalMemoryGetMappedBuffer failed ({e})"));
        }
        out.pointers.push(pointer);
    }
    Ok(out)
}
