//! Frames that stay on the GPU: the overlay makes a ring of buffers the matter can write
//! into directly (on Windows, D3D12 buffers that CUDA imports), so a matted frame doesn't
//! go to the CPU and back. A [`Frame`](crate::Frame) carrying a [`Slot`] has its pixels in
//! that slot's buffer instead of in `rgba`.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Buffers of tightly packed RGBA8 frames, `width` x `height`.
pub struct FrameRing {
    pub width: u32,
    pub height: u32,
    /// Shared handles to the buffers (Windows NT handles), one per slot.
    pub handles: Vec<isize>,
    /// Size of each buffer's allocation, which importing APIs need, in bytes.
    pub allocation_size: u64,
    /// The PCI address of the GPU the buffers are on, if known.
    pub pci_bus: Option<PciBus>,
    busy: Mutex<Vec<bool>>,
    freed: Condvar,
}

/// One buffer of a ring, held by whoever is writing or reading it. Dropping it (after the
/// GPU is done with it) frees it for the next frame.
pub struct Slot {
    ring: Arc<FrameRing>,
    pub index: usize,
}

impl FrameRing {
    pub fn new(
        width: u32,
        height: u32,
        handles: Vec<isize>,
        allocation_size: u64,
        pci_bus: Option<PciBus>,
    ) -> Arc<Self> {
        let busy = Mutex::new(vec![false; handles.len()]);
        Arc::new(Self { width, height, handles, allocation_size, pci_bus, busy, freed: Condvar::new() })
    }

    /// A free slot, waiting up to `timeout` for one.
    pub fn acquire(self: &Arc<Self>, timeout: Duration) -> Option<Slot> {
        let busy = self.busy.lock().unwrap();
        let (mut busy, _) = self.freed.wait_timeout_while(busy, timeout, |b| b.iter().all(|x| *x)).unwrap();
        let index = busy.iter().position(|x| !*x)?;
        busy[index] = true;
        Some(Slot { ring: self.clone(), index })
    }
}

impl Slot {
    pub fn ring(&self) -> &Arc<FrameRing> {
        &self.ring
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.ring.busy.lock().unwrap()[self.index] = false;
        self.ring.freed.notify_one();
    }
}

impl std::fmt::Debug for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Slot({})", self.index)
    }
}

/// How an NV12 frame `width` x `height` lies in a ring buffer: rows `pitch` bytes apart (a
/// multiple of 256, as copies into textures need), and the interleaved U and V plane from
/// `chroma` bytes in (a multiple of 512, as D3D12 needs). Returns (pitch, chroma, total bytes).
pub fn nv12_layout(width: u32, height: u32) -> (u32, u64, u64) {
    let pitch = width.next_multiple_of(256);
    let chroma = pitch as u64 * height.next_multiple_of(2) as u64;
    (pitch, chroma, chroma + pitch as u64 * height.div_ceil(2) as u64)
}

/// A decoded frame in CUDA memory, as NV12 laid out by [`nv12_layout`], on CUDA device 0
/// (the one ONNX Runtime uses), in its primary context. Its memory is the decoder's again
/// once this is dropped.
pub struct CudaNv12 {
    /// Its device address.
    pub pointer: u64,
    _keep: Box<dyn Send + Sync>,
}

impl CudaNv12 {
    /// `keep` owns the memory at `pointer`, holding it until dropped.
    pub fn new(pointer: u64, keep: Box<dyn Send + Sync>) -> Self {
        Self { pointer, _keep: keep }
    }
}

/// A decoded frame in an IOSurface (on macOS), as bi-planar 4:2:0 (luma, then interleaved
/// chroma), which Metal can read without copying. The decoder has it back once dropped.
pub struct SurfaceNv12 {
    /// The `IOSurfaceRef`.
    pub surface: *mut std::ffi::c_void,
    _keep: Box<dyn Send + Sync>,
}

// SAFETY: an IOSurface may be used from any thread; `_keep` holds it.
unsafe impl Send for SurfaceNv12 {}
unsafe impl Sync for SurfaceNv12 {}

impl SurfaceNv12 {
    /// `keep` holds `surface` until dropped.
    pub fn new(surface: *mut std::ffi::c_void, keep: Box<dyn Send + Sync>) -> Self {
        Self { surface, _keep: keep }
    }
}

static SURFACES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Says whether the overlay reads frames from IOSurfaces (it does once its Metal GPU is set
/// up), so decoders may hand it those.
pub fn publish_surfaces(wanted: bool) {
    SURFACES.store(wanted, std::sync::atomic::Ordering::Relaxed);
}

/// Whether decoders may hand over frames as IOSurfaces.
pub fn surfaces_wanted() -> bool {
    SURFACES.load(std::sync::atomic::Ordering::Relaxed)
}

/// A GPU's PCI domain, bus, device and function.
pub type PciBus = [u32; 4];

/// Reads "domain:bus:device.function" in hex, which APIs write with different widths
/// ("0000:01:00.0", "00000000:01:00.0").
pub fn parse_pci_bus(s: &str) -> Option<PciBus> {
    let (rest, function) = s.trim().rsplit_once('.')?;
    let mut parts = rest.split(':');
    let mut next = || u32::from_str_radix(parts.next()?, 16).ok();
    let (domain, bus, device) = (next()?, next()?, next()?);
    Some([domain, bus, device, u32::from_str_radix(function, 16).ok()?])
}

static PUBLISHED: Mutex<Option<Arc<FrameRing>>> = Mutex::new(None);

/// Offers a ring to matters (the overlay does this once its GPU is set up).
pub fn publish(ring: Option<Arc<FrameRing>>) {
    *PUBLISHED.lock().unwrap() = ring;
}

/// The ring on offer, if any.
pub fn published() -> Option<Arc<FrameRing>> {
    PUBLISHED.lock().unwrap().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_reused_once_dropped() {
        let ring = FrameRing::new(2, 2, vec![1, 2], 16, None);
        let a = ring.acquire(Duration::ZERO).unwrap();
        let b = ring.acquire(Duration::ZERO).unwrap();
        assert_ne!(a.index, b.index);
        assert!(ring.acquire(Duration::from_millis(10)).is_none());
        let freed = a.index;
        let waiter = {
            let ring = ring.clone();
            std::thread::spawn(move || ring.acquire(Duration::from_secs(5)).map(|s| s.index))
        };
        std::thread::sleep(Duration::from_millis(20));
        drop(a);
        assert_eq!(waiter.join().unwrap(), Some(freed));
    }

    #[test]
    fn lays_out_nv12_for_copying() {
        let (pitch, chroma, total) = nv12_layout(1920, 1080);
        assert_eq!((pitch, chroma, total), (2048, 2048 * 1080, 2048 * 1620));
        let (pitch, chroma, total) = nv12_layout(3840, 2159);
        assert_eq!((pitch, chroma % 512, total), (3840, 0, chroma + 3840 * 1080));
        // At usual sizes it fits in a ring buffer of RGBA frames that size. (NVDEC checks
        // the buffers' real size.)
        for (w, h) in [(1280, 720), (1920, 1080), (3840, 2159), (640, 360)] {
            assert!(nv12_layout(w, h).2 <= w as u64 * h as u64 * 4, "{w}x{h}");
        }
    }

    #[test]
    fn pci_bus_ids_of_any_width_match() {
        assert_eq!(parse_pci_bus("0000:01:00.0"), Some([0, 1, 0, 0]));
        assert_eq!(parse_pci_bus("00000000:01:00.0"), parse_pci_bus("0000:01:00.0"));
        assert_eq!(parse_pci_bus("0000:0a:1f.3"), Some([0, 10, 31, 3]));
        assert_eq!(parse_pci_bus(""), None);
    }
}
