//! Decoding with VideoToolbox (macOS) into IOSurface-backed pixel buffers, which the
//! overlay's GPU reads where they are, so a frame never goes to the CPU: ffmpeg only demuxes
//! (to an MPEG transport stream, which keeps each frame's time), VideoToolbox decodes, and
//! the overlay copies the planes on the GPU (see `cameo_core::gpu_share::SurfaceNv12`).
//!
//! The C APIs of CoreFoundation, CoreMedia, CoreVideo and VideoToolbox, declared here as
//! far as they're needed.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io::Read;
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};

use crate::ts;

type OsStatus = i32;
type CfRef = *const c_void;

/// The codecs VideoToolbox is given here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    H264,
    Hevc,
}

impl Codec {
    /// The codec ffprobe calls `name`, if it's one of these.
    pub(crate) fn from_ffprobe(name: &str) -> Option<Self> {
        match name {
            "h264" => Some(Self::H264),
            "hevc" => Some(Self::Hevc),
            _ => None,
        }
    }

    fn nal_type(self, nal: &[u8]) -> u8 {
        match self {
            Self::H264 => nal[0] & 0x1f,
            Self::Hevc => (nal[0] >> 1) & 0x3f,
        }
    }

    /// Whether a NAL unit of this type is a parameter set (which go in the format
    /// description, not the samples).
    fn is_parameter_set(self, kind: u8) -> bool {
        match self {
            Self::H264 => matches!(kind, 7 | 8),
            Self::Hevc => matches!(kind, 32..=34),
        }
    }

    /// Access unit delimiters, which VideoToolbox doesn't want either.
    fn is_delimiter(self, kind: u8) -> bool {
        match self {
            Self::H264 => kind == 9,
            Self::Hevc => kind == 35,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CmTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

const TIME_VALID: u32 = 1;
const NO_TIME: CmTime = CmTime { value: 0, timescale: 0, flags: 0, epoch: 0 };

#[repr(C)]
struct SampleTiming {
    duration: CmTime,
    pts: CmTime,
    dts: CmTime,
}

type OutputCallback = unsafe extern "C" fn(*mut c_void, *mut c_void, OsStatus, u32, *mut c_void, CmTime, CmTime);

#[repr(C)]
struct OutputCallbackRecord {
    callback: OutputCallback,
    refcon: *mut c_void,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
    static kCFBooleanTrue: CfRef;
    fn CFDictionaryCreateMutable(alloc: CfRef, capacity: isize, keys: *const u8, values: *const u8) -> *mut c_void;
    fn CFDictionarySetValue(dict: *mut c_void, key: CfRef, value: CfRef);
    fn CFNumberCreate(alloc: CfRef, kind: isize, value: *const c_void) -> CfRef;
    fn CFRetain(cf: CfRef) -> CfRef;
    fn CFRelease(cf: CfRef);
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        alloc: CfRef,
        count: usize,
        sets: *const *const u8,
        sizes: *const usize,
        nal_length: i32,
        out: *mut *mut c_void,
    ) -> OsStatus;
    fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        alloc: CfRef,
        count: usize,
        sets: *const *const u8,
        sizes: *const usize,
        nal_length: i32,
        extensions: CfRef,
        out: *mut *mut c_void,
    ) -> OsStatus;
    fn CMBlockBufferCreateWithMemoryBlock(
        alloc: CfRef,
        memory: *mut c_void,
        block_length: usize,
        block_alloc: CfRef,
        custom_source: *const c_void,
        offset: usize,
        data_length: usize,
        flags: u32,
        out: *mut *mut c_void,
    ) -> OsStatus;
    fn CMBlockBufferReplaceDataBytes(
        source: *const c_void,
        dest: *mut c_void,
        offset: usize,
        length: usize,
    ) -> OsStatus;
    fn CMSampleBufferCreateReady(
        alloc: CfRef,
        data: *mut c_void,
        format: *mut c_void,
        samples: isize,
        timings: isize,
        timing: *const SampleTiming,
        sizes: isize,
        size: *const usize,
        out: *mut *mut c_void,
    ) -> OsStatus;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: CfRef;
    static kCVPixelBufferIOSurfacePropertiesKey: CfRef;
    static kCVPixelBufferMetalCompatibilityKey: CfRef;
    fn CVPixelBufferGetIOSurface(buffer: *mut c_void) -> *mut c_void;
    #[cfg(test)]
    fn CVPixelBufferGetPixelFormatType(buffer: *mut c_void) -> u32;
    #[cfg_attr(not(test), allow(dead_code))]
    fn CVPixelBufferLockBaseAddress(buffer: *mut c_void, flags: u64) -> i32;
    #[cfg_attr(not(test), allow(dead_code))]
    fn CVPixelBufferUnlockBaseAddress(buffer: *mut c_void, flags: u64) -> i32;
    #[cfg_attr(not(test), allow(dead_code))]
    fn CVPixelBufferGetBaseAddressOfPlane(buffer: *mut c_void, plane: usize) -> *const u8;
    #[cfg_attr(not(test), allow(dead_code))]
    fn CVPixelBufferGetBytesPerRowOfPlane(buffer: *mut c_void, plane: usize) -> usize;
    #[cfg_attr(not(test), allow(dead_code))]
    fn CVPixelBufferGetWidthOfPlane(buffer: *mut c_void, plane: usize) -> usize;
    #[cfg_attr(not(test), allow(dead_code))]
    fn CVPixelBufferGetHeightOfPlane(buffer: *mut c_void, plane: usize) -> usize;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: CfRef;
    fn VTDecompressionSessionCreate(
        alloc: CfRef,
        format: *mut c_void,
        decoder_spec: CfRef,
        image_attributes: CfRef,
        callback: *const OutputCallbackRecord,
        out: *mut *mut c_void,
    ) -> OsStatus;
    fn VTDecompressionSessionDecodeFrame(
        session: *mut c_void,
        sample: *mut c_void,
        flags: u32,
        frame_refcon: *mut c_void,
        info: *mut u32,
    ) -> OsStatus;
    fn VTDecompressionSessionCanAcceptFormatDescription(session: *mut c_void, format: *mut c_void) -> u8;
    fn VTDecompressionSessionInvalidate(session: *mut c_void);
}

/// A Core Foundation object we hold a reference to.
struct Owned(*mut c_void);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: a reference we own.
            unsafe { CFRelease(self.0) };
        }
    }
}

fn check(status: OsStatus, what: &str) -> Result<(), String> {
    if status == 0 { Ok(()) } else { Err(format!("{what} failed (OSStatus {status})")) }
}

/// A decoded frame: a CoreVideo pixel buffer, NV12, on an IOSurface.
pub(crate) struct PixelBuffer(*mut c_void);

// SAFETY: CoreVideo pixel buffers are reference counted thread-safely, and nothing writes
// a decoded one.
unsafe impl Send for PixelBuffer {}
// SAFETY: as above.
unsafe impl Sync for PixelBuffer {}

impl Drop for PixelBuffer {
    fn drop(&mut self) {
        // SAFETY: the reference taken in the output callback.
        unsafe { CFRelease(self.0) };
    }
}

impl PixelBuffer {
    /// For the overlay to read on the GPU.
    pub(crate) fn surface(self: &Arc<Self>) -> cameo_core::gpu_share::SurfaceNv12 {
        // SAFETY: an IOSurface-backed buffer (as asked for); the surface lives as long as it.
        let surface = unsafe { CVPixelBufferGetIOSurface(self.0) };
        cameo_core::gpu_share::SurfaceNv12::new(surface, Box::new(self.clone()))
    }

    /// Its pixel format and planes' sizes and pitches, for a test's message.
    #[cfg(test)]
    pub(crate) fn describe(&self) -> String {
        let b = self.0;
        // SAFETY: a valid pixel buffer; only its description is read.
        unsafe {
            let format = CVPixelBufferGetPixelFormatType(b).to_be_bytes();
            let planes: Vec<String> = (0..2)
                .map(|p| {
                    let (w, h) = (CVPixelBufferGetWidthOfPlane(b, p), CVPixelBufferGetHeightOfPlane(b, p));
                    format!("{w}x{h} pitch {}", CVPixelBufferGetBytesPerRowOfPlane(b, p))
                })
                .collect();
            format!("'{}', planes {}", String::from_utf8_lossy(&format), planes.join(", "))
        }
    }

    /// Copies it to the CPU, as tightly packed NV12.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn download(&self, width: u32, height: u32) -> Result<Vec<u8>, String> {
        let (cw, ch) = cameo_core::Yuv::chroma_size(width, height);
        let b = self.0;
        // SAFETY: a valid pixel buffer, locked while read (read only).
        unsafe {
            for (plane, w, h) in [(0, width, height), (1, cw, ch)] {
                let (pw, ph) = (CVPixelBufferGetWidthOfPlane(b, plane), CVPixelBufferGetHeightOfPlane(b, plane));
                if pw < w as usize || ph < h as usize {
                    return Err(format!("plane {plane} is {pw}x{ph}, not {w}x{h}"));
                }
            }
            check(CVPixelBufferLockBaseAddress(b, 1), "locking a frame")?;
            let mut out = Vec::with_capacity(cameo_core::Yuv::planes_len(width, height));
            for (plane, row, rows) in [(0, width as usize, height as usize), (1, 2 * cw as usize, ch as usize)] {
                let base = CVPixelBufferGetBaseAddressOfPlane(b, plane);
                let pitch = CVPixelBufferGetBytesPerRowOfPlane(b, plane);
                for r in 0..rows {
                    out.extend_from_slice(std::slice::from_raw_parts(base.add(r * pitch), row));
                }
            }
            CVPixelBufferUnlockBaseAddress(b, 1);
            Ok(out)
        }
    }
}

/// What to decode.
pub(crate) struct Job {
    pub codec: Codec,
    pub fps: f64,
    /// 0..255 rather than 16..235.
    pub full_range: bool,
    /// The transport stream's time (90 kHz) of frame 0 (see `nvdec::Job`).
    pub zero: i64,
    /// Frames before this one are decoded (as they must be) but not given.
    pub first: u64,
}

pub(crate) type Frames = SyncSender<cameo_core::Result<Option<crate::Pixels>>>;

/// Frames held back to put them in order: VideoToolbox gives them in the order they're
/// decoded, B-frames after the frames they come before.
const REORDER: usize = 8;

/// Once this many frames in a row fail, give up.
const MAX_ERRORS: u32 = 30;

const GONE: &str = "the frame reader stopped";

/// Decodes the transport stream ffmpeg writes to `input`, sending frames to `tx` until the
/// end, an error, or `tx`'s receiver going.
pub(crate) fn decode(mut input: impl Read, job: Job, tx: Frames) {
    let mut decoder = Decoder::new(job, tx.clone());
    let result = (|| -> Result<(), String> {
        let mut demux = ts::Demuxer::default();
        let mut buf = vec![0u8; 1 << 16];
        let mut failed = None;
        loop {
            let n = input.read(&mut buf).map_err(|e| format!("reading from ffmpeg: {e}"))?;
            if n == 0 {
                break;
            }
            demux.push(&buf[..n], &mut |unit| {
                if failed.is_none()
                    && let Err(e) = decoder.unit(unit.data, unit.pts)
                {
                    failed = Some(e);
                }
            })?;
            if let Some(e) = failed.take() {
                return Err(e);
            }
        }
        demux.finish(&mut |unit| {
            if failed.is_none()
                && let Err(e) = decoder.unit(unit.data, unit.pts)
            {
                failed = Some(e);
            }
        });
        if let Some(e) = failed {
            return Err(e);
        }
        decoder.flush()
    })();
    let last = match result {
        Ok(()) => Ok(None),
        Err(e) if e == GONE => return,
        Err(e) => Err(cameo_core::Error::Decode(format!("VideoToolbox: {e}"))),
    };
    let _ = tx.send(last);
}

/// What the output callback hands back: each frame's status, pixels and time.
type Decoded = Mutex<Vec<(OsStatus, Option<PixelBuffer>, CmTime)>>;

struct Decoder {
    job: Job,
    tx: Frames,
    /// The parameter sets the format description was made from.
    sets: Vec<Vec<u8>>,
    format: Option<Owned>,
    session: Option<Owned>,
    /// Filled by the output callback; boxed, as VideoToolbox holds its address.
    decoded: Box<Decoded>,
    /// Decoded frames by index, until it's their turn.
    pending: BTreeMap<u64, Arc<PixelBuffer>>,
    /// The next frame to give.
    next: u64,
    errors: u32,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Some(session) = &self.session {
            // SAFETY: our session, finished with.
            unsafe { VTDecompressionSessionInvalidate(session.0) };
        }
    }
}

unsafe extern "C" fn on_output(
    refcon: *mut c_void,
    _frame: *mut c_void,
    status: OsStatus,
    _flags: u32,
    image: *mut c_void,
    pts: CmTime,
    _duration: CmTime,
) {
    // SAFETY: `refcon` is the decoder's boxed `Decoded`, alive while the session is.
    let decoded = unsafe { &*refcon.cast::<Decoded>() };
    let image = (status == 0 && !image.is_null()).then(|| {
        // SAFETY: a valid pixel buffer, which we keep a reference to.
        unsafe { CFRetain(image) };
        PixelBuffer(image)
    });
    decoded.lock().unwrap().push((status, image, pts));
}

impl Decoder {
    fn new(job: Job, tx: Frames) -> Self {
        let next = job.first;
        Self {
            job,
            tx,
            sets: Vec::new(),
            format: None,
            session: None,
            decoded: Box::default(),
            pending: BTreeMap::new(),
            next,
            errors: 0,
        }
    }

    /// Decodes an access unit (Annex B) presented at `pts` (90 kHz).
    fn unit(&mut self, data: &[u8], pts: Option<i64>) -> Result<(), String> {
        let codec = self.job.codec;
        let mut sets = Vec::new();
        let mut sample = Vec::with_capacity(data.len() + 16);
        for nal in nal_units(data) {
            let kind = codec.nal_type(nal);
            if codec.is_parameter_set(kind) {
                sets.push(nal.to_vec());
            } else if !codec.is_delimiter(kind) {
                sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                sample.extend_from_slice(nal);
            }
        }
        if !sets.is_empty() && sets != self.sets {
            self.set_format(sets)?;
        }
        let (Some(pts), false, Some(format)) = (pts, sample.is_empty(), &self.format) else { return Ok(()) };
        let session = self.session.as_ref().ok_or("no session")?.0;
        // SAFETY: Core Media calls with valid arguments; the buffers made are released here.
        unsafe {
            let mut block = std::ptr::null_mut();
            check(
                CMBlockBufferCreateWithMemoryBlock(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    sample.len(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    sample.len(),
                    1, // kCMBlockBufferAssureMemoryNowFlag
                    &mut block,
                ),
                "making a block buffer",
            )?;
            let block = Owned(block);
            check(CMBlockBufferReplaceDataBytes(sample.as_ptr().cast(), block.0, 0, sample.len()), "copying a frame")?;
            let timing = SampleTiming {
                duration: NO_TIME,
                pts: CmTime { value: pts, timescale: 90_000, flags: TIME_VALID, epoch: 0 },
                dts: NO_TIME,
            };
            let mut buffer = std::ptr::null_mut();
            check(
                CMSampleBufferCreateReady(
                    std::ptr::null(),
                    block.0,
                    format.0,
                    1,
                    1,
                    &timing,
                    1,
                    &sample.len(),
                    &mut buffer,
                ),
                "making a sample buffer",
            )?;
            let buffer = Owned(buffer);
            // Synchronous: frames come to the callback before this returns.
            let mut info = 0;
            let status = VTDecompressionSessionDecodeFrame(session, buffer.0, 0, std::ptr::null_mut(), &mut info);
            if status != 0 {
                self.decoded.lock().unwrap().push((status, None, timing.pts));
            }
        }
        self.take_decoded()
    }

    /// Starts a format description, and a session if this one can't take it.
    fn set_format(&mut self, sets: Vec<Vec<u8>>) -> Result<(), String> {
        let pointers: Vec<*const u8> = sets.iter().map(|s| s.as_ptr()).collect();
        let sizes: Vec<usize> = sets.iter().map(Vec::len).collect();
        let mut format = std::ptr::null_mut();
        // SAFETY: `count` parameter sets at `pointers`, of `sizes`; 4-byte lengths in samples.
        let status = unsafe {
            match self.job.codec {
                Codec::H264 => CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    std::ptr::null(),
                    sets.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    &mut format,
                ),
                Codec::Hevc => CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                    std::ptr::null(),
                    sets.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    std::ptr::null(),
                    &mut format,
                ),
            }
        };
        check(status, "reading the parameter sets")?;
        let format = Owned(format);
        self.sets = sets;
        // SAFETY: our session and format.
        let keeps = self
            .session
            .as_ref()
            .is_some_and(|s| unsafe { VTDecompressionSessionCanAcceptFormatDescription(s.0, format.0) } != 0);
        if !keeps {
            if let Some(old) = self.session.take() {
                // SAFETY: our session, finished with (decoding is synchronous).
                unsafe { VTDecompressionSessionInvalidate(old.0) };
            }
            self.session = Some(self.make_session(&format)?);
        }
        self.format = Some(format);
        Ok(())
    }

    fn make_session(&self, format: &Owned) -> Result<Owned, String> {
        // '420f' or '420v': NV12, full or TV range.
        let pixel_format: i32 = if self.job.full_range { 0x3432_3066 } else { 0x3432_3076 };
        // SAFETY: Core Foundation dictionaries of CF values, released when done.
        unsafe {
            let dict = || {
                Owned(CFDictionaryCreateMutable(
                    std::ptr::null(),
                    0,
                    &raw const kCFTypeDictionaryKeyCallBacks,
                    &raw const kCFTypeDictionaryValueCallBacks,
                ))
            };
            let spec = dict();
            CFDictionarySetValue(
                spec.0,
                kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,
                kCFBooleanTrue,
            );
            let attributes = dict();
            let number = Owned(CFNumberCreate(std::ptr::null(), 3, (&raw const pixel_format).cast()) as *mut c_void);
            CFDictionarySetValue(attributes.0, kCVPixelBufferPixelFormatTypeKey, number.0);
            let surface = dict();
            CFDictionarySetValue(attributes.0, kCVPixelBufferIOSurfacePropertiesKey, surface.0);
            CFDictionarySetValue(attributes.0, kCVPixelBufferMetalCompatibilityKey, kCFBooleanTrue);
            let callback = OutputCallbackRecord {
                callback: on_output,
                refcon: std::ptr::from_ref::<Decoded>(&*self.decoded).cast_mut().cast(),
            };
            let mut session = std::ptr::null_mut();
            check(
                VTDecompressionSessionCreate(std::ptr::null(), format.0, spec.0, attributes.0, &callback, &mut session),
                "starting the decoder",
            )?;
            Ok(Owned(session))
        }
    }

    /// Puts what the callback got in order, and gives what's ready.
    fn take_decoded(&mut self) -> Result<(), String> {
        let decoded = std::mem::take(&mut *self.decoded.lock().unwrap());
        for (status, image, pts) in decoded {
            let Some(image) = image else {
                // A frame that can't be decoded (as after a seek into an open GOP) is skipped.
                log::debug!("VideoToolbox couldn't decode a frame (OSStatus {status})");
                self.errors += 1;
                if self.errors >= MAX_ERRORS {
                    return Err(format!("{MAX_ERRORS} frames in a row couldn't be decoded (OSStatus {status})"));
                }
                continue;
            };
            self.errors = 0;
            let index = ((pts.value - self.job.zero) as f64 * self.job.fps / 90_000.0).round();
            if index < self.next as f64 {
                continue;
            }
            self.pending.insert(index as u64, Arc::new(image));
        }
        self.give(false)
    }

    /// Gives frames in order: the next one when it's there, else (with too many held back,
    /// or at the end) the earliest, repeated to fill the gap, as ffmpeg does.
    fn give(&mut self, all: bool) -> Result<(), String> {
        while let Some((&index, _)) = self.pending.first_key_value() {
            if index != self.next && self.pending.len() <= REORDER && !all {
                break;
            }
            let count = index - self.next + 1;
            if count as f64 > self.job.fps * 10.0 {
                return Err(format!("the video's times jump by {count} frames"));
            }
            let image = self.pending.pop_first().expect("there").1;
            for _ in 0..count {
                self.tx.send(Ok(Some(crate::Pixels::Surface(image.clone())))).map_err(|_| GONE.to_string())?;
            }
            self.next = index + 1;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        self.take_decoded()?;
        self.give(true)
    }
}

/// The NAL units of an Annex B access unit, without their start codes.
fn nal_units(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let ends: Vec<usize> = starts.iter().skip(1).map(|&s| s - 3).chain([data.len()]).collect();
    starts.into_iter().zip(ends).filter_map(move |(s, mut e)| {
        // The zero before a 4-byte start code (or trailing zeros) isn't the unit's.
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        (e > s).then(|| &data[s..e])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_nal_units() {
        let data = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 0, 5];
        let units: Vec<&[u8]> = nal_units(&data).collect();
        assert_eq!(units, [&[0x67, 1, 2][..], &[0x68, 3], &[0x65, 4, 0, 5]]);
    }
}
