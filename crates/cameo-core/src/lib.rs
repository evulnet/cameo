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
}

impl Frame {
    pub fn new(width: u32, height: u32, pts: Duration) -> Self {
        Self { width, height, pts, rgba: vec![0; width as usize * height as usize * 4], gpu: None, edges: false }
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
    /// Optional per-stage timing breakdown, for `cameo bench`.
    fn timing_report(&self) -> Option<String> {
        None
    }
    /// Allows `process` to leave the result on the GPU, in a slot of the
    /// [published](gpu_share::published) ring, where it can. Only for frames going straight
    /// to the overlay: anything else needs `rgba`.
    fn allow_gpu_output(&mut self, _allow: bool) {}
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
    fn frame_duration_from_fps() {
        let info = StreamInfo { width: 1, height: 1, fps: 25.0, frames: None };
        assert_eq!(info.frame_duration(), Duration::from_millis(40));
        assert_eq!(info.pts(50), Duration::from_secs(2));
    }
}
