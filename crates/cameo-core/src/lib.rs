//! Shared types for the Cameo pipeline: decode -> matte -> present.

use std::sync::Arc;
use std::time::Duration;

pub mod gpu_share;

/// A single RGBA8 frame, straight (non-premultiplied) alpha, tightly packed rows.
#[derive(Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Presentation time relative to the start of the stream.
    pub pts: Duration,
    /// The pixels, unless they're on the GPU (`gpu`), when this is empty.
    pub rgba: Vec<u8>,
    /// Set when the pixels are in a GPU buffer shared with the overlay instead.
    pub gpu: Option<Arc<gpu_share::Slot>>,
    /// The colours at soft edges are the video's, background included (the matte came
    /// without the subject's own colour); the overlay estimates the subject's there.
    pub edges: bool,
    /// The pixels as they came from the video (YUV 4:2:0), with the alpha beside them,
    /// for the overlay to turn into RGBA. `rgba` is empty then.
    pub yuv: Option<Box<Yuv>>,
    /// Crossfading from the frame shown before (a loop went back to its start): how much
    /// of this one, 0..1. `None` for none.
    pub fade: Option<f32>,
}

/// A frame's pixels as YUV 4:2:0: planes of Y (one byte per pixel), then U and V (one
/// per 2 x 2 pixels, rounded up), and an alpha plane (one byte per pixel).
#[derive(Clone)]
pub struct Yuv {
    pub planes: Vec<u8>,
    pub alpha: Vec<u8>,
    pub colour: YuvColour,
    /// U and V come interleaved, in one plane of pairs (NV12, as GPU decoders give them),
    /// rather than one after the other. The same size either way.
    pub nv12: bool,
    /// The planes are on the GPU instead, in this slot of the published ring, as NV12 laid
    /// out by [`gpu_share::nv12_layout`]; `planes` is empty.
    pub gpu: Option<std::sync::Arc<gpu_share::Slot>>,
    /// The planes are in CUDA memory instead (for a matter that reads them there); `planes`
    /// is empty.
    pub cuda: Option<std::sync::Arc<gpu_share::CudaNv12>>,
    /// The planes are in an IOSurface instead (for the overlay to read on macOS); `planes`
    /// is empty.
    pub surface: Option<std::sync::Arc<gpu_share::SurfaceNv12>>,
}

impl Yuv {
    /// The size of the U and V planes for a `width` x `height` frame.
    pub fn chroma_size(width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(2), height.div_ceil(2))
    }

    /// Bytes in `planes` for a `width` x `height` frame.
    pub fn planes_len(width: u32, height: u32) -> usize {
        let (cw, ch) = Self::chroma_size(width, height);
        width as usize * height as usize + 2 * cw as usize * ch as usize
    }

    /// The frame (from `planes`) as RGBA, opaque, converted as the overlay converts it
    /// (yuv.wgsl): chroma sited with the left pixel of each pair and between the two rows,
    /// interpolated bilinearly.
    pub fn to_rgba(&self, width: u32, height: u32) -> Vec<u8> {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = Self::chroma_size(width, height);
        let (cw, ch) = (cw as usize, ch as usize);
        let luma = w * h;
        let (m, o) = self.colour.to_rgb();
        let at = |plane: usize, x: usize, y: usize| {
            let i = if self.nv12 { luma + 2 * (y * cw + x) + plane } else { luma + plane * cw * ch + y * cw + x };
            self.planes[i] as f32 / 255.0
        };
        let sample = |plane, x: f32, y: f32| {
            let (x, y) = (x.clamp(0.0, (cw - 1) as f32), y.clamp(0.0, (ch - 1) as f32));
            let (x0, y0) = (x as usize, y as usize);
            let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
            let (tx, ty) = (x - x0 as f32, y - y0 as f32);
            let row = |y| at(plane, x0, y) * (1.0 - tx) + at(plane, x1, y) * tx;
            row(y0) * (1.0 - ty) + row(y1) * ty
        };
        let mut out = Vec::with_capacity(luma * 4);
        for y in 0..h {
            for x in 0..w {
                let (cx, cy) = (x as f32 * 0.5, y as f32 * 0.5 - 0.25);
                let v = [self.planes[y * w + x] as f32 / 255.0, sample(0, cx, cy), sample(1, cx, cy)];
                for i in 0..3 {
                    let rgb = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] + o[i];
                    out.push((rgb.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                out.push(255);
            }
        }
        out
    }

    /// What MatAnyone 2's worker needs to convert the frame as [`to_rgba`](Self::to_rgba)
    /// does: the rows of [`YuvColour::to_rgb`]'s matrix, each with its offset after, then
    /// 1 for NV12 (0 for separate U and V planes); as little-endian f32s.
    pub fn conversion(&self) -> [u8; 52] {
        let (m, o) = self.colour.to_rgb();
        let values = (0..3).flat_map(|i| [m[i][0], m[i][1], m[i][2], o[i]]).chain([if self.nv12 { 1.0 } else { 0.0 }]);
        let mut out = [0; 52];
        for (dst, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *dst = v.to_le_bytes();
        }
        out
    }
}

/// How a video's YUV maps to RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct YuvColour {
    pub matrix: YuvMatrix,
    /// 0..255 rather than 16..235 (TV range, the usual).
    pub full_range: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YuvMatrix {
    /// SD video, and what ffmpeg assumes when a video doesn't say.
    #[default]
    Bt601,
    Bt709,
    Bt2020,
}

impl YuvColour {
    /// RGB (0..1) = `m` * (Y, U, V) (each 0..1, as stored) + `offset`, as rows of `m`.
    pub fn to_rgb(&self) -> ([[f32; 3]; 3], [f32; 3]) {
        let (kr, kb) = match self.matrix {
            YuvMatrix::Bt601 => (0.299, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.0722),
            YuvMatrix::Bt2020 => (0.2627, 0.0593),
        };
        let kg = 1.0 - kr - kb;
        // Y' = (Y - y0) * ys, Cb = (U - 128/255) * cs.
        let (y0, ys, cs) = if self.full_range { (0.0, 1.0, 1.0) } else { (16.0 / 255.0, 255.0 / 219.0, 255.0 / 224.0) };
        let c0 = 128.0 / 255.0;
        let rows: [[f32; 3]; 3] = [
            [ys, 0.0, 2.0 * (1.0 - kr) * cs],
            [ys, -2.0 * kb * (1.0 - kb) / kg * cs, -2.0 * kr * (1.0 - kr) / kg * cs],
            [ys, 2.0 * (1.0 - kb) * cs, 0.0],
        ];
        let offset = rows.map(|r| -(r[0] * y0 + r[1] * c0 + r[2] * c0));
        (rows, offset)
    }
}

impl Frame {
    pub fn new(width: u32, height: u32, pts: Duration) -> Self {
        Self {
            width,
            height,
            pts,
            rgba: vec![0; width as usize * height as usize * 4],
            gpu: None,
            edges: false,
            yuv: None,
            fade: None,
        }
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// Replace the alpha channel with `alpha` (one byte per pixel).
    pub fn set_alpha(&mut self, alpha: &[u8]) {
        assert_eq!(alpha.len(), self.pixel_count(), "alpha size mismatch");
        for (px, a) in self.rgba.as_chunks_mut::<4>().0.iter_mut().zip(alpha) {
            px[3] = *a;
        }
    }
}

impl std::fmt::Debug for Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pts", &self.pts)
            .finish_non_exhaustive()
    }
}

/// Basic properties of a video stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamInfo {
    pub width: u32,
    pub height: u32,
    /// Frames per second. Falls back to 30 if the container doesn't say.
    pub fps: f64,
    /// Number of frames, if known (estimated from the duration for most containers).
    pub frames: Option<u64>,
}

impl StreamInfo {
    pub fn frame_duration(&self) -> Duration {
        Duration::from_secs_f64(1.0 / self.fps)
    }

    /// Presentation time of frame `index`.
    pub fn pts(&self, index: u64) -> Duration {
        Duration::from_secs_f64(index as f64 / self.fps)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("decoder error: {0}")]
    Decode(String),
    #[error("matting error: {0}")]
    Matte(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Produces decoded frames in presentation order.
pub trait FrameSource: Send {
    fn info(&self) -> StreamInfo;
    /// Returns `Ok(None)` at end of stream.
    fn next_frame(&mut self) -> Result<Option<Frame>>;
    /// Continue from frame `index` (0-based); the next `next_frame` returns that frame.
    fn seek(&mut self, index: u64) -> Result<()>;
}

/// Writes a subject matte into a frame's alpha channel.
///
/// Implementations may keep temporal state (e.g. RVM's recurrent memory),
/// so frames must be fed in order and `reset` called on seek.
pub trait Matter: Send {
    fn name(&self) -> &str;
    fn process(&mut self, frame: &mut Frame) -> Result<()>;
    fn reset(&mut self) {}
    /// If set, frames must be exactly this size (width, height), e.g. for
    /// models specialized to one resolution.
    fn fixed_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// The model file it runs, if any: a matter is reused for the next video only if
    /// that wants the same one.
    fn model(&self) -> Option<&std::path::Path> {
        None
    }
    /// What it is and runs on, for people: "RVM on TensorRT".
    fn describe(&self) -> String {
        self.name().to_string()
    }
    /// Optional per-stage timing breakdown, for `cameo bench`.
    fn timing_report(&self) -> Option<String> {
        None
    }
    /// Allows `process` to leave the result on the GPU, in a slot of the
    /// [published](gpu_share::published) ring, where it can. Only for frames going straight
    /// to the overlay: anything else needs `rgba`.
    fn allow_gpu_output(&mut self, _allow: bool) {}
    /// Whether `process` takes frames as YUV ([`Frame::yuv`]: on the CPU, or in CUDA memory
    /// from NVDEC) and turns them into RGB itself, on the GPU. Otherwise frames come as RGBA.
    fn takes_yuv(&self) -> bool {
        false
    }
}

/// Keeps a helper process (ffmpeg, Python) from opening a console window on Windows, which
/// it would when cameo itself has none (`cameow`).
pub fn no_console(cmd: &mut std::process::Command) -> &mut std::process::Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

/// A helper process's stderr, kept out of the way: each line is logged at debug level
/// (`--debug` shows them), and the last few are kept to explain a failure. ffmpeg
/// complains loudly when it's stopped part way, as it is on every seek.
#[derive(Clone, Default)]
pub struct Stderr(std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<String>>>);

impl Stderr {
    const KEEP: usize = 8;

    /// Takes over `child`'s stderr (which must be piped), naming its lines `name`.
    pub fn capture(child: &mut std::process::Child, name: &'static str) -> Self {
        let kept = Self::default();
        let Some(stderr) = child.stderr.take() else { return kept };
        let lines = kept.0.clone();
        let _ = std::thread::Builder::new().name(format!("{name}-stderr")).spawn(move || {
            use std::io::BufRead;
            for line in std::io::BufReader::new(stderr).lines().map_while(std::result::Result::ok) {
                log::debug!(target: "cameo::stderr", "{name}: {line}");
                let mut lines = lines.lock().unwrap();
                if lines.len() == Self::KEEP {
                    lines.pop_front();
                }
                lines.push_back(line);
            }
        });
        kept
    }

    /// The last lines, joined; empty if there were none.
    pub fn tail(&self) -> String {
        self.0.lock().unwrap().iter().map(|l| l.trim()).collect::<Vec<_>>().join(" / ")
    }

    /// `message`, with the last lines if there are any.
    pub fn explain(&self, message: impl std::fmt::Display) -> String {
        match self.tail() {
            t if t.is_empty() => message.to_string(),
            t => format!("{message}: {t}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_alpha_writes_fourth_channel_only() {
        let mut f = Frame::new(2, 1, Duration::ZERO);
        f.rgba = vec![1, 2, 3, 4, 5, 6, 7, 8];
        f.set_alpha(&[100, 200]);
        assert_eq!(f.rgba, vec![1, 2, 3, 100, 5, 6, 7, 200]);
    }

    #[test]
    fn yuv_to_rgb() {
        let rgb = |c: YuvColour, yuv: [f32; 3]| {
            let (m, o) = c.to_rgb();
            let yuv = yuv.map(|v| v / 255.0);
            let mut out = [0.0; 3];
            for i in 0..3 {
                let r = m[i];
                out[i] = ((r[0] * yuv[0] + r[1] * yuv[1] + r[2] * yuv[2] + o[i]) * 255.0).round();
            }
            out
        };
        let tv = YuvColour { matrix: YuvMatrix::Bt709, full_range: false };
        assert_eq!(rgb(tv, [16.0, 128.0, 128.0]), [0.0, 0.0, 0.0]);
        assert_eq!(rgb(tv, [235.0, 128.0, 128.0]), [255.0, 255.0, 255.0]);
        // BT.709's red, in TV range (to within the rounding of those values).
        let red = rgb(tv, [63.0, 102.0, 240.0]);
        assert!(red.iter().zip([255.0, 0.0, 0.0]).all(|(a, b)| (a - b).abs() <= 1.0), "{red:?}");
        let pc = YuvColour { matrix: YuvMatrix::Bt601, full_range: true };
        assert_eq!(rgb(pc, [255.0, 128.0, 128.0]), [255.0, 255.0, 255.0]);
        assert_eq!(Yuv::planes_len(5, 3), 15 + 2 * 3 * 2);
    }

    #[test]
    fn frame_duration_from_fps() {
        let info = StreamInfo { width: 1, height: 1, fps: 25.0, frames: None };
        assert_eq!(info.frame_duration(), Duration::from_millis(40));
        assert_eq!(info.pts(50), Duration::from_secs(2));
    }
}
