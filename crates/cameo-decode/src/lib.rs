//! Video decoding by piping raw frames (RGBA, or YUV for the overlay to convert) out of
//! the `ffmpeg` CLI, which can decode on the GPU's video decoder (see [`HwDecode`]).
//!
//! This keeps the build free of libav linking on every platform.

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Duration;

#[cfg(windows)]
mod nvdec;
// Only NVDEC and VideoToolbox need it (on Windows and macOS), but it's tested everywhere.
#[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
mod ts;
#[cfg(target_os = "macos")]
mod vt;

use cameo_core::{Error, Frame, FrameSource, Result, Stderr, StreamInfo, Yuv, YuvColour, YuvMatrix};

#[derive(Debug, Clone, Default)]
pub struct DecodeOptions {
    /// Scale to this width (height keeps aspect ratio, rounded to even).
    /// Ignored if `size` is set.
    pub width: Option<u32>,
    /// Produce frames of exactly this size (width, height). The video is scaled to
    /// fit and centred, with black bars filling the rest.
    pub size: Option<(u32, u32)>,
    /// Restart from the beginning at end of stream.
    pub looping: bool,
    /// Start at this frame instead of the first.
    pub start_frame: u64,
    /// Path to the ffmpeg binary directory; defaults to looking up `PATH`.
    pub ffmpeg_dir: Option<PathBuf>,
    /// Give frames as YUV 4:2:0 ([`Frame::yuv`]) rather than RGBA, for the overlay to
    /// convert: much less work for ffmpeg at 4K. Not for videos with their own alpha.
    pub yuv: bool,
    /// Near the end, start decoding the beginning again, so going back to it (as playing
    /// on a loop does) is instant rather than waiting for ffmpeg to start.
    pub loop_ahead: bool,
    /// Decode on the GPU's video decoder, sparing the CPU.
    pub hwdec: HwDecode,
    /// With `yuv`, NVDEC's frames stay in CUDA memory ([`Yuv::cuda`]), for a matter that
    /// reads them there, rather than going to the overlay's ring.
    pub cuda: bool,
    /// With `yuv`, frames always in CPU memory ([`Yuv::planes`]), never left in GPU
    /// memory by NVDEC or VideoToolbox: for a reader that wants the bytes.
    pub host_memory: bool,
}

/// Whether ffmpeg decodes on the GPU's video decoder (NVDEC, D3D11VA, VideoToolbox,
/// VA-API), which takes most of the work off the CPU. Where the decoder can't do a
/// video's format, ffmpeg decodes it on the CPU instead.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum HwDecode {
    #[default]
    Off,
    /// The first of this platform's usual methods that works here.
    Auto,
    /// An ffmpeg `-hwaccel` method, such as `cuda` or `d3d11va`.
    Method(String),
}

impl std::str::FromStr for HwDecode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "off" | "no" | "none" => Self::Off,
            "auto" | "on" | "yes" => Self::Auto,
            "" => return Err("expected auto, off or an ffmpeg -hwaccel method".into()),
            m => Self::Method(m.to_string()),
        })
    }
}

impl std::fmt::Display for HwDecode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Auto => f.write_str("auto"),
            Self::Method(m) => f.write_str(m),
        }
    }
}

/// The `-hwaccel` methods `HwDecode::Auto` tries, best first. Not ffmpeg's own `auto`,
/// which can crash trying DXVA2 where there's no desktop.
const HW_METHODS: &[&str] = if cfg!(windows) {
    &["cuda", "d3d11va"]
} else if cfg!(target_os = "macos") {
    &["videotoolbox"]
} else {
    &["cuda", "vaapi"]
};

/// The `-hwaccel` method to decode with, if any. For `Auto`, found once per run.
fn hw_method(opts: &DecodeOptions) -> Option<String> {
    static FOUND: OnceLock<Option<&'static str>> = OnceLock::new();
    match &opts.hwdec {
        HwDecode::Off => None,
        HwDecode::Method(m) => Some(m.clone()),
        HwDecode::Auto => FOUND
            .get_or_init(|| {
                let found = HW_METHODS.iter().copied().find(|m| hw_works(opts, m));
                match found {
                    Some(m) => log::info!("decoding video on the GPU ({m})"),
                    None => log::info!("no GPU video decoder found ({}): decoding on the CPU", HW_METHODS.join(", ")),
                }
                found
            })
            .map(str::to_string),
    }
}

/// Whether ffmpeg can open the `method` device here.
fn hw_works(opts: &DecodeOptions, method: &str) -> bool {
    let mut cmd = Command::new(tool(opts, "ffmpeg"));
    cameo_core::no_console(&mut cmd)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-init_hw_device", method])
        .args(["-f", "lavfi", "-i", "nullsrc=s=64x64", "-frames:v", "1", "-f", "null", "-"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    match cmd.output() {
        Ok(out) if out.status.success() => true,
        Ok(out) => {
            log::debug!("no {method} decoder: {}", String::from_utf8_lossy(&out.stderr).trim());
            false
        }
        Err(e) => {
            log::debug!("couldn't try {method}: {e}");
            false
        }
    }
}

/// How ffmpeg is to decode a video, as worked out when it's opened.
#[derive(Debug, Clone, Default)]
struct Plan {
    alpha: Alpha,
    /// For a video with a variable frame rate, its average rate (as ffprobe gives it):
    /// frames are retimed to it, so frame `n` is at `n / fps` and stays in step with the
    /// sound. Left alone, ffmpeg would repeat frames up to the stream's highest rate.
    retime: Option<String>,
    /// How the frames' YUV maps to RGB, when they come as YUV.
    yuv: Option<YuvColour>,
    /// The `-hwaccel` method, decoding on the GPU. Its frames come as NV12 (from YUV).
    hw: Option<String>,
    /// Where it can, NVDEC (or VideoToolbox) decodes straight into GPU memory instead.
    nvdec: Option<NvdecPlan>,
    /// How long after the file's start the video starts, in seconds (see [`seek_point`]).
    video_offset: f64,
}

/// Where ffmpeg is to seek to for frame `start`, as it numbers frames from the start of
/// the file; `None` to decode from the beginning and skip to it.
///
/// ffmpeg numbers frames from the file's start, repeating the first to fill any gap
/// before the video starts (as when the sound starts first), so frame `n` is the
/// video's frame `n - lead`. After a seek, it fills from the seek point the same way:
/// seeking to a time on the file's grid (`n / fps`) puts an extra frame in when the
/// video's frames fall less than half a frame after the grid, and every frame after it is
/// late. So: a little before the video's own frame instead, too close for ffmpeg to fill.
fn seek_point(start: u64, fps: f64, video_offset: f64) -> Option<f64> {
    let lead = (video_offset * fps).round() as i64;
    let own = start as i64 - lead;
    (own > 0).then(|| video_offset + (own as f64 - 0.25) / fps)
}

/// A video NVDEC (on macOS, VideoToolbox) can decode into GPU memory, without ffmpeg's help
/// beyond demuxing.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
struct NvdecPlan {
    #[cfg(windows)]
    codec: nvdec::Codec,
    #[cfg(target_os = "macos")]
    codec: vt::Codec,
    /// The file's first time (its earliest stream's), in seconds: ffmpeg counts frames
    /// from there, so frame 0's.
    file_start: f64,
    /// How long after that the video starts.
    video_offset: f64,
}

#[cfg(windows)]
fn nvdec_plan(stream: &StreamFacts) -> Option<NvdecPlan> {
    Some(NvdecPlan {
        codec: nvdec::Codec::from_ffprobe(&stream.codec)?,
        file_start: stream.file_start,
        video_offset: stream.video_offset(),
    })
}

#[cfg(target_os = "macos")]
fn nvdec_plan(stream: &StreamFacts) -> Option<NvdecPlan> {
    Some(NvdecPlan {
        codec: vt::Codec::from_ffprobe(&stream.codec)?,
        file_start: stream.file_start,
        video_offset: stream.video_offset(),
    })
}

#[cfg(not(any(windows, target_os = "macos")))]
fn nvdec_plan(_: &StreamFacts) -> Option<NvdecPlan> {
    None
}

/// The decoder that decodes into GPU memory, for messages, and the `-hwaccel` method that
/// says the GPU's decoder works.
const DIRECT: (&str, &str) =
    if cfg!(target_os = "macos") { ("VideoToolbox", "videotoolbox") } else { ("NVDEC", "cuda") };

/// A frame's pixels, as they come from a decoding.
enum Pixels {
    Cpu(Vec<u8>),
    #[cfg(windows)]
    Gpu(nvdec::Picture),
    #[cfg(target_os = "macos")]
    Surface(std::sync::Arc<vt::PixelBuffer>),
}

/// How much `-output_ts_offset` moves the transport stream's times (in seconds), so none
/// are negative (which ffmpeg would otherwise shift, but only when starting at the start).
#[cfg(any(windows, target_os = "macos"))]
const TS_OFFSET: f64 = 10.0;

pub struct FfmpegSource {
    path: PathBuf,
    opts: DecodeOptions,
    info: StreamInfo,
    child: Child,
    /// Its messages, to explain it failing.
    stderr: Stderr,
    /// Frames from ffmpeg, read a few ahead on a thread of their own, so decoding goes on
    /// while the caller works on the last one. `None` at the end.
    frames: Frames,
    /// Index of the next frame to be read.
    frame_index: u64,
    /// PTS offset accumulated across loops.
    loop_offset: Duration,
    plan: Plan,
    /// Whether the current ffmpeg has given a frame yet: one decoding on the GPU that
    /// fails before then is started again on the CPU.
    started: bool,
    /// Whether the current decoding is NVDEC's, straight into GPU memory.
    on_nvdec: bool,
    /// Whether it's started again for NVDEC once the overlay's ring was there.
    switched: bool,
    /// With `loop_ahead`, ffmpeg already started from the first frame, near the end.
    /// Also NVDEC started ahead, once the overlay's ring is there. (Where it starts, and it.)
    standby: Option<(u64, Decoding)>,
    /// Gave the end (its reader is gone), so gives it again until a seek.
    ended: bool,
    /// The part of the video played on a loop (frames `.0..1`): its start is decoded
    /// ahead near its end, as the beginning is with `loop_ahead`.
    span: Option<(u64, u64)>,
}

/// Whether a video has its own alpha channel, and the decoder that keeps it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Alpha {
    has: bool,
    /// ffmpeg's own VP8/VP9 decoders drop the alpha that WebM keeps alongside; libvpx's
    /// keep it.
    decoder: Option<&'static str>,
}

/// What a video is, as [`FfmpegSource::open`] with these options would give it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoInfo {
    pub info: StreamInfo,
    /// It has its own transparency.
    pub has_alpha: bool,
    /// It has a variable frame rate, decoded at its average rate (see `FfmpegSource::retimed`).
    pub retimed: bool,
}

/// Looks at a video (with ffprobe) without starting to decode it.
pub fn probe_video(path: impl AsRef<Path>, opts: &DecodeOptions) -> Result<VideoInfo> {
    let (probed, alpha, retime, ..) = probe(path.as_ref(), opts)?;
    Ok(VideoInfo { info: sized(probed, opts), has_alpha: alpha.has, retimed: retime.is_some() })
}

/// The frames' size with `opts`.
fn sized(probed: StreamInfo, opts: &DecodeOptions) -> StreamInfo {
    match (opts.size, opts.width) {
        (Some((width, height)), _) => StreamInfo { width, height, ..probed },
        (None, Some(w)) => {
            let h = ((probed.height as f64 * w as f64 / probed.width as f64) / 2.0).round() as u32 * 2;
            StreamInfo { width: w, height: h.max(2), ..probed }
        }
        (None, None) => probed,
    }
}

impl FfmpegSource {
    pub fn open(path: impl AsRef<Path>, opts: DecodeOptions) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        // Finding a GPU decoder the first time takes a moment: meanwhile, probe.
        let (probed, hw) = std::thread::scope(|s| {
            let hw = s.spawn(|| hw_method(&opts));
            (probe(&path, &opts), hw.join().ok().flatten())
        });
        let (probed, alpha, retime, colour, stream) = probed?;
        let yuv = (opts.yuv && !alpha.has).then_some(colour);
        // Not for videos with their own alpha, which need a decoder that keeps it.
        let hw = hw.filter(|_| !alpha.has);
        let info = sized(probed, &opts);
        // NVDEC for frames going to the overlay as they are: not resized or retimed, and
        // 8-bit 4:2:0, which is what its converter takes.
        let wanted = hw.as_deref() == Some(DIRECT.1)
            && yuv.is_some()
            && retime.is_none()
            && (info.width, info.height) == (probed.width, probed.height)
            && matches!(stream.pix_fmt.as_str(), "yuv420p" | "yuvj420p")
            && !opts.host_memory
            // NVDEC's and VideoToolbox's frames come as stored: ffmpeg turns them.
            && stream.rotation.rem_euclid(360) == 0
            && std::env::var_os("CAMEO_NO_NVDEC").is_none();
        let nvdec = if wanted { nvdec_plan(&stream) } else { None };
        let video_offset = stream.video_offset();
        let plan = Plan { alpha, retime, yuv, hw, nvdec, video_offset };
        let start = opts.start_frame;
        let Decoding { child, frames, stderr, nvdec: on_nvdec } = spawn(&path, &opts, &info, start, &plan)?;
        log::debug!(
            "decoding {} as {}x{} @ {:.3} fps{}{}{}",
            path.display(),
            info.width,
            info.height,
            info.fps,
            if plan.retime.is_some() { " (variable frame rate, retimed)" } else { "" },
            if alpha.has { ", with its alpha" } else { "" },
            plan.hw.as_deref().map(|m| format!(", on the GPU ({m})")).unwrap_or_default(),
        );
        Ok(Self {
            path,
            opts,
            info,
            child,
            stderr,
            frames,
            frame_index: start,
            loop_offset: Duration::ZERO,
            plan,
            started: false,
            on_nvdec,
            switched: false,
            standby: None,
            span: None,
            ended: false,
        })
    }

    /// Whether the video has its own transparency (an alpha channel), so needs no matting.
    pub fn has_alpha(&self) -> bool {
        self.plan.alpha.has
    }

    /// Whether the video has a variable frame rate, decoded at its average rate.
    pub fn retimed(&self) -> bool {
        self.plan.retime.is_some()
    }

    /// Index of the frame the next `next_frame` call returns.
    pub fn position(&self) -> u64 {
        self.frame_index
    }

    fn respawn(&mut self, index: u64) -> Result<()> {
        let standby = self.standby.take();
        let Decoding { mut child, frames, stderr, nvdec } = match standby {
            Some((at, ready)) if at == index => ready,
            other => {
                if let Some((_, mut d)) = other {
                    d.stop();
                }
                spawn(&self.path, &self.opts, &self.info, index, &self.plan)?
            }
        };
        self.started = false;
        self.ended = false;
        self.on_nvdec = nvdec;
        std::mem::swap(&mut self.child, &mut child);
        let _ = child.kill();
        let _ = child.wait();
        self.frames = frames;
        self.stderr = stderr;
        self.frame_index = index;
        Ok(())
    }

    /// Stops decoding with NVDEC (after it failed), for ffmpeg's own decoding.
    fn give_up_nvdec(&mut self, why: &str) -> Result<()> {
        log::warn!("couldn't decode {} with {}, so with ffmpeg: {why}", self.path.display(), DIRECT.0);
        self.plan.nvdec = None;
        if let Some((_, mut d)) = self.standby.take() {
            d.stop();
        }
        self.respawn(self.frame_index)
    }

    /// Whether to start again with NVDEC, now that the overlay's ring (which wasn't there
    /// when the video was opened) is.
    fn nvdec_now_ready(&mut self) -> bool {
        #[cfg(windows)]
        if self.plan.nvdec.is_some()
            && !self.on_nvdec
            && self.standby.is_none()
            && let Some(ring) = nvdec_ring(&self.info)
        {
            // Once CUDA is going, which it does alongside.
            match nvdec::warm_up(&ring) {
                nvdec::Warm::Going => return false,
                nvdec::Warm::Ready => return true,
                nvdec::Warm::Failed => self.switched = true,
            }
        }
        // VideoToolbox needs no warming up.
        #[cfg(target_os = "macos")]
        return self.plan.nvdec.is_some()
            && !self.on_nvdec
            && self.standby.is_none()
            && cameo_core::gpu_share::surfaces_wanted();
        #[cfg(not(target_os = "macos"))]
        false
    }

    /// Plays frames `span.0..span.1` on a loop (or, with `None`, the whole video): going
    /// back to its start from near its end is instant, with `loop_ahead`.
    pub fn set_loop(&mut self, span: Option<(u64, u64)>) {
        if span == self.span {
            return;
        }
        self.span = span;
        // What was started ahead to go back to (behind here; NVDEC's is ahead) is for the old one.
        if let Some((at, _)) = &self.standby
            && *at < self.frame_index
            && let Some((_, mut d)) = self.standby.take()
        {
            d.stop();
        }
    }

    /// With `loop_ahead`, starts ffmpeg from the first frame (or the loop's start) once
    /// the end (or the loop's) is near.
    fn ready_to_loop(&mut self) {
        let (back, end) = match self.span {
            Some((a, b)) => (a, Some(b)),
            None => (0, self.info.frames),
        };
        let near = |end: u64| {
            self.frame_index > back
                && self.frame_index < end
                && self.frame_index + (self.info.fps * LOOP_AHEAD_SECS) as u64 >= end
        };
        if !self.opts.loop_ahead || self.standby.is_some() || !end.is_some_and(near) {
            return;
        }
        match spawn(&self.path, &self.opts, &self.info, back, &self.plan) {
            Ok(ready) => self.standby = Some((back, ready)),
            Err(e) => log::debug!("couldn't start decoding ahead to go back to: {e}"),
        }
    }
}

impl FrameSource for FfmpegSource {
    fn info(&self) -> StreamInfo {
        self.info
    }

    fn next_frame(&mut self) -> Result<Option<Frame>> {
        // Asked again after the end, as the player does when it skips a late last frame.
        if self.ended {
            return Ok(None);
        }
        let pts = self.loop_offset + self.info.pts(self.frame_index);
        if !self.switched && self.nvdec_now_ready() {
            // Started a little ahead, so it's going by the time it takes over.
            self.switched = true;
            let at = self.frame_index + (self.info.fps * NVDEC_AHEAD_SECS).ceil() as u64;
            if self.info.frames.is_none_or(|n| at < n) {
                match spawn(&self.path, &self.opts, &self.info, at, &self.plan) {
                    Ok(d) if d.nvdec => self.standby = Some((at, d)),
                    Ok(mut d) => d.stop(),
                    Err(e) => log::debug!("couldn't start {}: {e}", DIRECT.0),
                }
            }
        }
        if let Some(&(at, _)) = self.standby.as_ref()
            && at > 0
            && at == self.frame_index
        {
            log::debug!("{} takes over at frame {at}", DIRECT.0);
            self.respawn(at)?;
        }
        // The reader only stops without saying so if it panicked.
        let next = self.frames.recv().unwrap_or_else(|_| Err(Error::Decode("lost the frame reader".into())));
        let next = match next {
            Err(e) if self.on_nvdec && !self.started => {
                self.give_up_nvdec(&e.to_string())?;
                return self.next_frame();
            }
            other => other?,
        };
        match next {
            Some(pixels) => {
                self.frame_index += 1;
                self.started = true;
                self.ready_to_loop();
                let mut frame = Frame::new(0, 0, pts);
                (frame.width, frame.height) = (self.info.width, self.info.height);
                let (planes, gpu, cuda, surface) = match pixels {
                    Pixels::Cpu(p) => (p, None, None, None),
                    #[cfg(windows)]
                    Pixels::Gpu(picture) => {
                        let (planes, gpu, cuda) = self.take_nvdec(picture)?;
                        (planes, gpu, cuda, None)
                    }
                    #[cfg(target_os = "macos")]
                    Pixels::Surface(picture) => (Vec::new(), None, None, Some(std::sync::Arc::new(picture.surface()))),
                };
                match self.plan.yuv {
                    Some(colour) => {
                        let nv12 = self.plan.hw.is_some();
                        frame.yuv = Some(Box::new(Yuv { planes, alpha: Vec::new(), colour, nv12, gpu, cuda, surface }));
                    }
                    None => frame.rgba = planes,
                }
                Ok(Some(frame))
            }
            None if self.opts.looping && self.frame_index > 0 => {
                self.loop_offset += self.info.pts(self.frame_index);
                self.respawn(0)?;
                self.next_frame()
            }
            None => {
                let status = self.child.wait()?;
                if !status.success() && !self.started && self.plan.hw.is_some() {
                    let why = self.stderr.explain(format!("ffmpeg exited with {status}"));
                    log::warn!("couldn't decode {} on the GPU, so on the CPU: {why}", self.path.display());
                    self.plan.hw = None;
                    if let Some((_, mut d)) = self.standby.take() {
                        d.stop();
                    }
                    self.respawn(self.frame_index)?;
                    return self.next_frame();
                }
                if !status.success() {
                    return Err(Error::Decode(self.stderr.explain(format!("ffmpeg exited with {status}"))));
                }
                self.ended = true;
                Ok(None)
            }
        }
    }

    fn seek(&mut self, index: u64) -> Result<()> {
        if index != self.frame_index {
            self.respawn(index)?;
        }
        Ok(())
    }
}

impl Drop for FfmpegSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some((_, mut d)) = self.standby.take() {
            d.stop();
        }
    }
}

/// Frames' pixels from the reader thread; `None` at the end.
type Frames = Receiver<Result<Option<Pixels>>>;

/// An ffmpeg decoding, its frames and its messages.
struct Decoding {
    child: Child,
    frames: Frames,
    stderr: Stderr,
    /// NVDEC (or VideoToolbox) decodes, ffmpeg only demuxes.
    nvdec: bool,
}

impl Decoding {
    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The overlay's ring, if NVDEC can put frames of this size in it.
#[cfg(windows)]
fn nvdec_ring(info: &StreamInfo) -> Option<std::sync::Arc<cameo_core::gpu_share::FrameRing>> {
    let ring = cameo_core::gpu_share::published()?;
    let (.., bytes) = cameo_core::gpu_share::nv12_layout(info.width, info.height);
    ((ring.width, ring.height) == (info.width, info.height) && bytes <= ring.allocation_size).then_some(ring)
}

/// CUDA for NVDEC to decode with, if its frames have somewhere to go: the matter (on CUDA
/// device 0, as ONNX Runtime uses), or the overlay's ring.
#[cfg(windows)]
fn nvdec_cuda(opts: &DecodeOptions, info: &StreamInfo) -> Option<&'static nvdec::Cuda> {
    if opts.cuda {
        let bus = cameo_core::gpu_share::published().and_then(|r| r.pci_bus);
        return nvdec::Cuda::get(bus).filter(|c| c.ordinal() == 0);
    }
    nvdec::Cuda::get(nvdec_ring(info)?.pci_bus)
}

/// How long to wait for a slot of the ring before taking a frame through the CPU instead.
#[cfg(windows)]
const SLOT_WAIT: Duration = Duration::from_millis(250);

/// Frames read ahead of the caller.
const AHEAD: usize = 3;

/// How far ahead NVDEC is started, to take over from ffmpeg without a pause.
const NVDEC_AHEAD_SECS: f64 = 0.5;

/// How long before the end `loop_ahead` starts on the beginning.
const LOOP_AHEAD_SECS: f64 = 1.0;

/// Reads exactly `buf.len()` bytes. Returns `false` on a clean EOF at a frame boundary.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..])? {
            0 if filled == 0 => return Ok(false),
            0 => return Err(Error::Decode("truncated frame at end of stream".into())),
            n => filled += n,
        }
    }
    Ok(true)
}

const INSTALL_HINT: &str = if cfg!(windows) {
    "ffmpeg isn't installed: install it with `winget install Gyan.FFmpeg` (then restart Explorer, or sign out and in), or put it in an ffmpeg folder next to cameo"
} else if cfg!(target_os = "macos") {
    "ffmpeg isn't installed: install it with `brew install ffmpeg`"
} else {
    "ffmpeg isn't installed: install it with your package manager, e.g. `sudo apt install ffmpeg`"
};

fn launch_error(name: &str, e: std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        INSTALL_HINT.to_string()
    } else {
        format!("failed to run {name}: {e}")
    }
}

fn tool(opts: &DecodeOptions, name: &str) -> PathBuf {
    match &opts.ffmpeg_dir {
        Some(dir) => dir.join(name),
        None => PathBuf::from(name),
    }
}

/// What else ffprobe says about the video stream.
#[derive(Debug, Default, PartialEq)]
struct StreamFacts {
    codec: String,
    pix_fmt: String,
    /// The video's first time, in seconds.
    video_start: f64,
    /// The file's (its earliest stream's): ffmpeg counts frames from there.
    file_start: f64,
    /// How far the picture is to be turned to show it (phones record that way), in
    /// degrees, as ffprobe says it. ffmpeg turns it as it decodes.
    rotation: i32,
}

impl StreamFacts {
    /// Turned on its side: shown with its width and height swapped.
    fn sideways(&self) -> bool {
        self.rotation.rem_euclid(180) == 90
    }

    fn video_offset(&self) -> f64 {
        (self.video_start - self.file_start).max(0.0)
    }
}

fn parse_facts(text: &str) -> StreamFacts {
    let mut facts = StreamFacts::default();
    let mut seen_start = false;
    for line in text.lines() {
        match line.split_once('=') {
            Some(("codec_name", v)) => facts.codec = v.trim().to_string(),
            Some(("pix_fmt", v)) => facts.pix_fmt = v.trim().to_string(),
            Some(("rotation", v)) => facts.rotation = v.trim().parse::<f64>().map_or(0, |r| r.round() as i32),
            // The stream's comes first, then the file's.
            Some(("start_time", v)) => {
                let t = v.trim().parse().unwrap_or(0.0);
                match seen_start {
                    false => facts.video_start = t,
                    true => facts.file_start = t,
                }
                seen_start = true;
            }
            _ => {}
        }
    }
    facts
}

type Probed = (StreamInfo, Alpha, Option<String>, YuvColour, StreamFacts);

fn probe(path: &Path, opts: &DecodeOptions) -> Result<Probed> {
    let out = cameo_core::no_console(&mut Command::new(tool(opts, "ffprobe")))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,codec_name,pix_fmt,color_space,color_range,start_time:stream_tags=alpha_mode:stream_side_data=rotation:format=duration,start_time",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| Error::Decode(launch_error("ffprobe", e)))?;
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr);
        log::debug!("ffprobe on {}: {}", path.display(), said.trim());
        return Err(Error::Decode(unreadable(path, &said)));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let (mut info, retime) = parse_probe(&text)?;
    let facts = parse_facts(&text);
    // The size it's shown at, which ffmpeg turns it to.
    if facts.sideways() {
        (info.width, info.height) = (info.height, info.width);
    }
    Ok((info, parse_alpha(&text), retime, parse_colour(&text), facts))
}

/// Why ffprobe couldn't read `path`, for people: from what it said (`said`).
fn unreadable(path: &Path, said: &str) -> String {
    match std::fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return "there's no such file".into(),
        Err(e) => return format!("can't read the file: {e}"),
        Ok(m) if m.is_dir() => return "it's a folder, not a video".into(),
        Ok(m) if m.len() == 0 => return "the file is empty".into(),
        Ok(_) => {}
    }
    let damaged = ["Invalid data found", "moov atom not found", "could not find codec parameters", "End of file"];
    if damaged.iter().any(|d| said.contains(d)) {
        return "it isn't a video that can be read: it may be damaged, or not completely downloaded or copied".into();
    }
    // Its last line says it best; the path in it is the caller's to show.
    let last = said.trim().lines().last().unwrap_or("").to_string();
    let last = last.replace(&path.display().to_string(), "").trim_start_matches([':', ' ']).to_string();
    format!("ffprobe couldn't read it: {last}")
}

/// How the video's YUV maps to RGB, as ffmpeg would convert it: BT.601 when it doesn't say.
fn parse_colour(text: &str) -> YuvColour {
    let mut colour = YuvColour::default();
    for line in text.lines() {
        match line.split_once('=').map(|(k, v)| (k, v.trim())) {
            Some(("color_space", "bt709")) => colour.matrix = YuvMatrix::Bt709,
            Some(("color_space", "bt2020nc" | "bt2020c")) => colour.matrix = YuvMatrix::Bt2020,
            Some(("color_range", "pc")) => colour.full_range = true,
            // The old way of saying full range.
            Some(("pix_fmt", f)) if f.starts_with("yuvj") => colour.full_range = true,
            _ => {}
        }
    }
    colour
}

fn parse_alpha(text: &str) -> Alpha {
    let (mut codec, mut pix_fmt, mut alpha_mode) = ("", "", false);
    for line in text.lines() {
        match line.split_once('=') {
            Some(("codec_name", v)) => codec = v.trim(),
            Some(("pix_fmt", v)) => pix_fmt = v.trim(),
            Some((k, v)) if k.eq_ignore_ascii_case("TAG:alpha_mode") => alpha_mode = v.trim() == "1",
            _ => {}
        }
    }
    // Pixel formats with an alpha channel: yuva420p, rgba, bgra, argb, ya8, gbrap...
    let alpha_format = pix_fmt.starts_with("yuva")
        || pix_fmt.starts_with("ya")
        || pix_fmt.starts_with("gbrap")
        || ["rgba", "bgra", "argb", "abgr", "ayuv"].iter().any(|f| pix_fmt.starts_with(f));
    match codec {
        "vp9" if alpha_mode => Alpha { has: true, decoder: Some("libvpx-vp9") },
        "vp8" if alpha_mode => Alpha { has: true, decoder: Some("libvpx") },
        _ => Alpha { has: alpha_format, decoder: None },
    }
}

/// The stream's size, rate and length, and its average rate if the frame rate varies
/// (see `FfmpegSource::retime`).
fn parse_probe(text: &str) -> Result<(StreamInfo, Option<String>)> {
    let (mut width, mut height, mut avg, mut real, mut count, mut duration) = (None, None, None, None, None, None);
    let mut avg_text = "";
    for line in text.lines() {
        match line.split_once('=') {
            Some(("width", v)) => width = v.trim().parse().ok(),
            Some(("height", v)) => height = v.trim().parse().ok(),
            Some(("avg_frame_rate", v)) => {
                avg = parse_rate(v);
                avg_text = v.trim();
            }
            Some(("r_frame_rate", v)) => real = parse_rate(v),
            Some(("nb_frames", v)) => count = v.trim().parse::<u64>().ok().filter(|n| *n > 0),
            Some(("duration", v)) => duration = v.trim().parse::<f64>().ok().filter(|d| *d > 0.0),
            _ => {}
        }
    }
    let fps = avg.or(real).unwrap_or(30.0);
    let frames = count.or(duration.map(|d| (d * fps).round() as u64));
    // r_frame_rate is the lowest rate all timestamps fit; if it's not the average, frames
    // come at varying intervals.
    let retime = match (avg, real) {
        (Some(a), Some(r)) if (a - r).abs() > a * 1e-3 => Some(avg_text.to_string()),
        _ => None,
    };
    match (width, height) {
        (Some(width), Some(height)) => Ok((StreamInfo { width, height, fps, frames }, retime)),
        _ => Err(Error::Decode("there's no video in it (only sound?)".into())),
    }
}

fn parse_rate(s: &str) -> Option<f64> {
    let (n, d) = s.trim().split_once('/')?;
    let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
    (n > 0.0 && d > 0.0).then(|| n / d)
}

fn spawn(path: &Path, opts: &DecodeOptions, info: &StreamInfo, start: u64, plan: &Plan) -> Result<Decoding> {
    #[cfg(windows)]
    if let Some(nv) = plan.nvdec
        && let Some(cuda) = nvdec_cuda(opts, info)
    {
        return spawn_nvdec(path, opts, info, start, nv, cuda);
    }
    #[cfg(target_os = "macos")]
    if let Some(nv) = plan.nvdec
        && cameo_core::gpu_share::surfaces_wanted()
    {
        return spawn_vt(path, opts, info, start, nv, plan.yuv.is_some_and(|c| c.full_range));
    }
    let Plan { alpha, retime, yuv, hw, .. } = plan;
    let mut cmd = Command::new(tool(opts, "ffmpeg"));
    cameo_core::no_console(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    // Frames to read and drop before the one wanted.
    let mut skip = 0;
    if start > 0 {
        // As an input option -ss is frame-accurate: ffmpeg seeks to the keyframe before and
        // discards frames earlier than the target.
        let at = match retime {
            // Retimed to the average rate: half a frame early, so rounding in the
            // container's timestamps can't skip the wanted frame.
            Some(_) => Some((start as f64 - 0.5) / info.fps),
            None => seek_point(start, info.fps, plan.video_offset),
        };
        match at {
            Some(at) => {
                cmd.args(["-ss", &format!("{at:.6}")]);
            }
            None => skip = start,
        }
    }
    if let Some(decoder) = alpha.decoder {
        cmd.args(["-c:v", decoder]);
    }
    if let Some(method) = hw {
        // Its frames come back to the CPU in the decoder's own format (NV12, for 8 bits).
        cmd.args(["-hwaccel", method]);
    }
    cmd.arg("-i").arg(path);
    let (w, h) = (info.width, info.height);
    let scale = match opts.size {
        Some(_) => format!(
            "scale={w}:{h}:flags=bicubic:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={}",
            // Bars around a video with its own alpha are see-through too.
            if alpha.has { "black@0" } else { "black" }
        ),
        None => format!("scale={w}:{h}:flags=bicubic"),
    };
    // Keep full range as it is: plain yuv420p or NV12 would have ffmpeg squeeze it to TV
    // range. (yuvj420p says so itself; NV12 has no such variant.)
    let scale = match yuv {
        Some(c) if c.full_range && hw.is_some() => format!("{scale}:out_range=full"),
        _ => scale,
    };
    let filter = match retime {
        Some(rate) => format!("fps={rate},{scale}"),
        None => scale,
    };
    cmd.args(["-an", "-sn", "-vf", &filter]);
    let pix_fmt = match yuv {
        // As the GPU decoder gives them: NV12's planes are as big, but converting to them
        // takes ffmpeg longer.
        Some(_) if hw.is_some() => "nv12",
        Some(c) if c.full_range => "yuvj420p",
        Some(_) => "yuv420p",
        None => "rgba",
    };
    cmd.args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]);
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| Error::Decode(launch_error("ffmpeg", e)))?;
    let stderr = Stderr::capture(&mut child, "ffmpeg");
    let stdout = child.stdout.take().expect("piped stdout");
    let frame_bytes = match yuv {
        Some(_) => Yuv::planes_len(info.width, info.height),
        None => info.width as usize * info.height as usize * 4,
    };
    let mut reader = BufReader::with_capacity(frame_bytes.clamp(1 << 16, 1 << 22), stdout);
    let (tx, rx) = sync_channel(AHEAD);
    std::thread::Builder::new().name("ffmpeg-frames".into()).spawn(move || {
        let mut rgba = vec![0; frame_bytes];
        for _ in 0..skip {
            if !matches!(read_full(&mut reader, &mut rgba), Ok(true)) {
                break;
            }
        }
        loop {
            let mut rgba = vec![0; frame_bytes];
            let next = read_full(&mut reader, &mut rgba).map(|more| more.then_some(Pixels::Cpu(rgba)));
            let last = !matches!(next, Ok(Some(_)));
            // Stops once the source has moved on (a seek), or at the end.
            if tx.send(next).is_err() || last {
                break;
            }
        }
    })?;
    Ok(Decoding { child, frames: rx, stderr, nvdec: false })
}

/// Starts ffmpeg demuxing to a transport stream, and NVDEC decoding it.
#[cfg(windows)]
fn spawn_nvdec(
    path: &Path,
    opts: &DecodeOptions,
    info: &StreamInfo,
    start: u64,
    plan: NvdecPlan,
    cuda: &'static nvdec::Cuda,
) -> Result<Decoding> {
    let (child, stderr, stdout) = demux(path, opts, info, start, plan)?;
    let job = nvdec::Job {
        codec: plan.codec,
        width: info.width,
        height: info.height,
        fps: info.fps,
        zero: ((TS_OFFSET + plan.file_start) * 90_000.0).round() as i64,
        first: start,
    };
    let (tx, rx) = sync_channel(AHEAD);
    std::thread::Builder::new().name("nvdec".into()).spawn(move || nvdec::decode(cuda, stdout, job, tx))?;
    Ok(Decoding { child, frames: rx, stderr, nvdec: true })
}

/// Starts ffmpeg demuxing to a transport stream, and VideoToolbox decoding it.
#[cfg(target_os = "macos")]
fn spawn_vt(
    path: &Path,
    opts: &DecodeOptions,
    info: &StreamInfo,
    start: u64,
    plan: NvdecPlan,
    full_range: bool,
) -> Result<Decoding> {
    let (child, stderr, stdout) = demux(path, opts, info, start, plan)?;
    let job = vt::Job {
        codec: plan.codec,
        fps: info.fps,
        full_range,
        zero: ((TS_OFFSET + plan.file_start) * 90_000.0).round() as i64,
        first: start,
    };
    let (tx, rx) = sync_channel(AHEAD);
    std::thread::Builder::new().name("videotoolbox".into()).spawn(move || vt::decode(stdout, job, tx))?;
    Ok(Decoding { child, frames: rx, stderr, nvdec: true })
}

/// Starts ffmpeg writing the video stream, as it is, to a transport stream, from the
/// keyframe before frame `start`.
#[cfg(any(windows, target_os = "macos"))]
fn demux(
    path: &Path,
    opts: &DecodeOptions,
    info: &StreamInfo,
    start: u64,
    plan: NvdecPlan,
) -> Result<(Child, Stderr, std::process::ChildStdout)> {
    let mut cmd = Command::new(tool(opts, "ffmpeg"));
    cameo_core::no_console(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    // From the keyframe before; the decoder skips to the frame wanted. (ffmpeg adds the
    // file's start time itself.)
    if let Some(at) = seek_point(start, info.fps, plan.video_offset) {
        cmd.args(["-ss", &format!("{at:.6}")]);
    }
    // Keeping the stream's own times, so each frame's says which it is.
    cmd.arg("-copyts").arg("-i").arg(path);
    cmd.args(["-map", "0:v:0", "-c:v", "copy", "-f", "mpegts", "-output_ts_offset", &TS_OFFSET.to_string()]);
    cmd.args(["-muxdelay", "0", "-muxpreload", "0", "-"]);
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| Error::Decode(launch_error("ffmpeg", e)))?;
    let stderr = Stderr::capture(&mut child, "ffmpeg");
    let stdout = child.stdout.take().expect("piped stdout");
    Ok((child, stderr, stdout))
}

#[cfg(windows)]
impl FfmpegSource {
    /// A frame from NVDEC: left in CUDA memory for the matter, or in a slot of the
    /// overlay's ring (or, failing that, on the CPU).
    fn take_nvdec(&self, picture: nvdec::Picture) -> Result<NvdecFrame> {
        if self.opts.cuda {
            return Ok((Vec::new(), None, Some(std::sync::Arc::new(picture.into_cuda()))));
        }
        if let Some(ring) = nvdec_ring(&self.info) {
            match picture.to_slot(&ring, SLOT_WAIT) {
                Ok(Some(slot)) => return Ok((Vec::new(), Some(std::sync::Arc::new(slot)), None)),
                Ok(None) => log::debug!("no free slot for frame {}: through the CPU", self.frame_index),
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| log::warn!("frames go through the CPU: {e}"));
                }
            }
        }
        Ok((picture.download().map_err(|e| Error::Decode(format!("NVDEC: {e}")))?, None, None))
    }
}

/// A frame's planes on the CPU, or where they are on the GPU instead.
#[cfg(windows)]
type NvdecFrame = (
    Vec<u8>,
    Option<std::sync::Arc<cameo_core::gpu_share::Slot>>,
    Option<std::sync::Arc<cameo_core::gpu_share::CudaNv12>>,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_probe_output() {
        let info = parse_probe(
            "width=1920\nheight=1080\nr_frame_rate=30000/1001\navg_frame_rate=0/0\nnb_frames=N/A\nduration=10.010000\n",
        )
        .unwrap();
        assert_eq!((info.0.width, info.0.height), (1920, 1080));
        assert!((info.0.fps - 29.97).abs() < 0.01);
        assert_eq!(info.0.frames, Some(300));
        assert_eq!(info.1, None);
        let info = parse_probe("width=2\nheight=2\navg_frame_rate=25/1\nnb_frames=7\nduration=1.0\n").unwrap();
        assert_eq!(info.0.frames, Some(7));
        // A steady rate isn't retimed; a variable one is, to its average.
        let steady = "width=2\nheight=2\nr_frame_rate=30000/1001\navg_frame_rate=30000/1001\n";
        assert_eq!(parse_probe(steady).unwrap().1, None);
        let varying = "width=2\nheight=2\nr_frame_rate=60/1\navg_frame_rate=12000/299\n";
        let (info, retime) = parse_probe(varying).unwrap();
        assert!((info.fps - 40.13).abs() < 0.01);
        assert_eq!(retime.as_deref(), Some("12000/299"));
    }

    #[test]
    fn finds_alpha() {
        let vp9 = "codec_name=vp9\npix_fmt=yuv420p\nTAG:alpha_mode=1\n";
        assert_eq!(parse_alpha(vp9), Alpha { has: true, decoder: Some("libvpx-vp9") });
        assert!(!parse_alpha("codec_name=vp9\npix_fmt=yuv420p\n").has);
        assert!(parse_alpha("codec_name=prores\npix_fmt=yuva444p12le\n").has);
        assert!(parse_alpha("codec_name=png\npix_fmt=rgba\n").has);
        assert!(!parse_alpha("codec_name=h264\npix_fmt=yuv420p\n").has);
        assert!(!parse_alpha("codec_name=prores\npix_fmt=yuv444p12le\n").has);
    }

    #[test]
    fn finds_the_colours() {
        assert_eq!(parse_colour("pix_fmt=yuv420p\ncolor_space=unknown\n"), YuvColour::default());
        let hd = parse_colour("pix_fmt=yuv420p\ncolor_space=bt709\ncolor_range=tv\n");
        assert_eq!(hd, YuvColour { matrix: YuvMatrix::Bt709, full_range: false });
        assert!(parse_colour("pix_fmt=yuvj420p\n").full_range);
        assert_eq!(
            parse_colour("color_space=bt2020nc\ncolor_range=pc\n"),
            YuvColour { matrix: YuvMatrix::Bt2020, full_range: true }
        );
    }

    /// NVDEC's frames are the same as ffmpeg's, from the start and after a seek. Needs an
    /// NVIDIA GPU (and ffmpeg with libx264); skipped otherwise.
    #[cfg(windows)]
    #[test]
    fn nvdec_decodes_like_ffmpeg() {
        let Some(cuda) = nvdec::Cuda::get(None) else {
            eprintln!("no NVDEC; skipping");
            return;
        };
        each_test_clip("nvdec", |clip| check_nvdec(cuda, clip));
    }

    /// VideoToolbox's frames are the same as ffmpeg's, from the start and after a seek.
    /// Needs ffmpeg with libx264 and libx265; skipped otherwise.
    #[cfg(target_os = "macos")]
    #[test]
    fn videotoolbox_decodes_like_ffmpeg() {
        let _lock = SURFACES.lock().unwrap_or_else(|e| e.into_inner());
        each_test_clip("vt", |clip| {
            let opts =
                DecodeOptions { yuv: true, hwdec: HwDecode::Method("videotoolbox".into()), ..Default::default() };
            let (info, .., facts) = probe(clip, &opts).unwrap();
            let plan = nvdec_plan(&facts).unwrap();
            for start in [0, 1, 47] {
                let mut ffmpeg =
                    FfmpegSource::open(clip, DecodeOptions { start_frame: start, ..opts.clone() }).unwrap();
                assert!(!ffmpeg.on_nvdec);
                let d = spawn_vt(clip, &opts, &info, start, plan, false).unwrap();
                let mut n = 0;
                while let Some(Pixels::Surface(picture)) = d.frames.recv().unwrap().unwrap() {
                    let want = ffmpeg.next_frame().unwrap().unwrap().yuv.unwrap();
                    assert!(want.nv12);
                    let got = picture.download(info.width, info.height).unwrap();
                    assert!(
                        same_frame(&got, &want.planes, info.width, info.height),
                        "{}: frame {} differs: {} (from {})",
                        clip.display(),
                        start + n,
                        differences(&got, &want.planes, info.width, info.height),
                        picture.describe()
                    );
                    n += 1;
                }
                assert!(start + n >= 120, "{}: only {n} frames from {start}", clip.display());
                assert!(ffmpeg.next_frame().unwrap().is_none(), "{}: VideoToolbox stopped early", clip.display());
            }
            eprintln!("{}: the same as ffmpeg's", clip.file_name().unwrap().to_string_lossy());
        });
    }

    /// Held by tests that open videos with VideoToolbox, as whether it hands over IOSurfaces
    /// is global.
    #[cfg(target_os = "macos")]
    static SURFACES: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Once the overlay wants IOSurfaces, VideoToolbox takes over from ffmpeg mid-play
    /// without losing or repeating a frame.
    #[cfg(target_os = "macos")]
    #[test]
    fn videotoolbox_takes_over() {
        #[link(name = "IOSurface", kind = "framework")]
        unsafe extern "C" {
            fn IOSurfaceLock(s: *mut std::ffi::c_void, options: u32, seed: *mut u32) -> i32;
            fn IOSurfaceUnlock(s: *mut std::ffi::c_void, options: u32, seed: *mut u32) -> i32;
            fn IOSurfaceGetBaseAddressOfPlane(s: *mut std::ffi::c_void, plane: usize) -> *const u8;
            fn IOSurfaceGetBytesPerRowOfPlane(s: *mut std::ffi::c_void, plane: usize) -> usize;
        }
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                cameo_core::gpu_share::publish_surfaces(false);
            }
        }
        let _lock = SURFACES.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("cameo-vt-takeover-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.mp4");
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=322x180:rate=30:duration=4"])
            .args(["-c:v", "libx264", "-g", "30", "-bf", "2", "-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status()
            .is_ok_and(|s| s.success());
        if !made {
            eprintln!("ffmpeg (with libx264) not found; skipping");
            return;
        }
        let opts = DecodeOptions { yuv: true, hwdec: HwDecode::Method("videotoolbox".into()), ..Default::default() };
        // All of them first, before VideoToolbox would take over here too.
        let mut want = Vec::new();
        let mut reference = FfmpegSource::open(&clip, opts.clone()).unwrap();
        while let Some(frame) = reference.next_frame().unwrap() {
            want.push(frame.yuv.unwrap().planes);
        }
        let mut got = FfmpegSource::open(&clip, opts).unwrap();
        let _off = Off;
        let (w, h) = (322, 180);
        let (cw, ch) = Yuv::chroma_size(w, h);
        let (mut n, mut on_surfaces) = (0, 0);
        while let Some(frame) = got.next_frame().unwrap() {
            if n == 3 {
                cameo_core::gpu_share::publish_surfaces(true);
            }
            let yuv = frame.yuv.unwrap();
            let planes = match &yuv.surface {
                None => yuv.planes.clone(),
                Some(surface) => {
                    on_surfaces += 1;
                    let s = surface.surface;
                    let mut out = Vec::new();
                    // SAFETY: the frame holds the surface; read while locked.
                    unsafe {
                        assert_eq!(IOSurfaceLock(s, 1, std::ptr::null_mut()), 0);
                        for (plane, row, rows) in [(0, w as usize, h as usize), (1, 2 * cw as usize, ch as usize)] {
                            let base = IOSurfaceGetBaseAddressOfPlane(s, plane);
                            let pitch = IOSurfaceGetBytesPerRowOfPlane(s, plane);
                            for y in 0..rows {
                                out.extend_from_slice(std::slice::from_raw_parts(base.add(y * pitch), row));
                            }
                        }
                        IOSurfaceUnlock(s, 1, std::ptr::null_mut());
                    }
                    out
                }
            };
            assert!(
                want.get(n).is_some_and(|want| same_frame(&planes, want, w, h)),
                "frame {n} differs: {}",
                differences(&planes, want.get(n).map_or(&[][..], |p| &p[..]), w, h)
            );
            n += 1;
        }
        assert_eq!((n, want.len()), (120, 120));
        assert!(on_surfaces > 60, "only {on_surfaces} frames from VideoToolbox");
        eprintln!("{} frames from ffmpeg, then {on_surfaces} from VideoToolbox", n - on_surfaces);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whether VideoToolbox's frame `got` is ffmpeg's `want` (both NV12). The same, on a
    /// Mac; in a virtual machine (as CI's are), where the decoder gives another format for
    /// VideoToolbox to convert, the same luma and chroma close to it.
    #[cfg(target_os = "macos")]
    fn same_frame(got: &[u8], want: &[u8], w: u32, h: u32) -> bool {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const i8,
                out: *mut std::ffi::c_void,
                len: *mut usize,
                new: *const std::ffi::c_void,
                new_len: usize,
            ) -> i32;
        }
        if got == want {
            return true;
        }
        let mut vm = 0i32;
        let mut len = size_of::<i32>();
        // SAFETY: an int out-parameter, its size given.
        let read = unsafe {
            sysctlbyname(c"kern.hv_vmm_present".as_ptr(), (&raw mut vm).cast(), &mut len, std::ptr::null(), 0)
        };
        let luma = (w * h) as usize;
        if read != 0 || vm == 0 || got.len() != want.len() || got[..luma] != want[..luma] {
            return false;
        }
        let off: u64 = got[luma..].iter().zip(&want[luma..]).map(|(a, b)| a.abs_diff(*b) as u64).sum();
        (off as f64 / (got.len() - luma) as f64) < 4.0
    }

    /// How NV12 frames `a` and `b` differ, for a test's message.
    #[cfg(target_os = "macos")]
    fn differences(a: &[u8], b: &[u8], w: u32, h: u32) -> String {
        if a.len() != b.len() {
            return format!("{} bytes rather than {}", a.len(), b.len());
        }
        let luma = (w * h) as usize;
        let count = |r: std::ops::Range<usize>| {
            let d: Vec<u8> = a[r.clone()].iter().zip(&b[r]).map(|(x, y)| x.abs_diff(*y)).collect();
            let first = d.iter().position(|d| *d > 0);
            let n = d.iter().filter(|d| **d > 0).count();
            format!("{n} bytes, by up to {}, first at {first:?}", d.iter().max().unwrap_or(&0))
        };
        format!("luma {}; chroma {}", count(0..luma), count(luma..a.len()))
    }

    /// Makes clips of a few sizes in H.264 and HEVC, each also with sound and the video
    /// starting a little late, for `check`.
    #[cfg(any(windows, target_os = "macos"))]
    fn each_test_clip(name: &str, mut check: impl FnMut(&Path)) {
        let dir = std::env::temp_dir().join(format!("cameo-{name}-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Rows that aren't a multiple of 256 bytes; 1080 rows, coded as 1088 and cropped;
        // an odd number of chroma columns.
        let runs = ["1280x720", "1920x1080", "854x480"]
            .into_iter()
            .flat_map(|size| [("libx264", "-bf", size), ("libx265", "-x265-params", size)]);
        for (encoder, extra, size) in runs {
            let clip = dir.join(format!("{encoder}-{size}.mp4"));
            // B-frames, and a keyframe every 30.
            let made = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=size={size}:rate=30:duration=4")])
                .args(["-c:v", encoder, "-g", "30", extra, if extra == "-bf" { "2" } else { "log-level=error" }])
                .args(["-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .is_ok_and(|s| s.success());
            if !made {
                eprintln!("ffmpeg (with {encoder}) not found; skipping it");
                continue;
            }
            check(&clip);
            // With sound, and the video starting a little after it (as it often does):
            // ffmpeg counts frames from the sound's start, repeating the first to fill
            // the gap. (Two frames and a bit, here.)
            let sound = dir.join("sound.m4a");
            let late = dir.join(format!("{encoder}-{size}-late.mp4"));
            let made = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=4", "-c:a", "aac"])
                .arg(&sound)
                .status()
                .is_ok_and(|s| s.success())
                && Command::new("ffmpeg")
                    .args(["-v", "error", "-y", "-itsoffset", "0.07", "-i"])
                    .arg(&clip)
                    .arg("-i")
                    .arg(&sound)
                    .args(["-map", "0:v", "-map", "1:a", "-c", "copy"])
                    .arg(&late)
                    .status()
                    .is_ok_and(|s| s.success());
            assert!(made, "couldn't make {}", late.display());
            check(&late);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    fn check_nvdec(cuda: &'static nvdec::Cuda, clip: &Path) {
        let opts = DecodeOptions { yuv: true, hwdec: HwDecode::Method("cuda".into()), ..Default::default() };
        let (info, .., facts) = probe(clip, &opts).unwrap();
        let plan = nvdec_plan(&facts).unwrap();
        for start in [0, 1, 47] {
            let mut ffmpeg = FfmpegSource::open(clip, DecodeOptions { start_frame: start, ..opts.clone() }).unwrap();
            assert!(!ffmpeg.on_nvdec);
            let d = spawn_nvdec(clip, &opts, &info, start, plan, cuda).unwrap();
            let mut n = 0;
            while let Some(Pixels::Gpu(picture)) = d.frames.recv().unwrap().unwrap() {
                let want = ffmpeg.next_frame().unwrap().unwrap().yuv.unwrap();
                assert!(want.nv12);
                assert!(picture.download().unwrap() == want.planes, "{}: frame {} differs", clip.display(), start + n);
                n += 1;
            }
            assert!(start + n >= 120, "{}: only {n} frames from {start}", clip.display());
            assert!(ffmpeg.next_frame().unwrap().is_none(), "{}: NVDEC stopped early", clip.display());
        }
        eprintln!("{}: the same as ffmpeg's", clip.file_name().unwrap().to_string_lossy());
    }

    /// CPU time decoding the video at CAMEO_DECODE_BENCH: ffmpeg on the GPU (frames back to
    /// the CPU as NV12) against NVDEC into GPU memory. `cargo test --release -- --ignored
    /// --nocapture decode_bench`.
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn decode_bench() {
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetProcessTimes(p: *mut std::ffi::c_void, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
        }
        let cpu = |h: *mut std::ffi::c_void| {
            let (mut c, mut e, mut k, mut u) = (0, 0, 0, 0);
            // SAFETY: a process handle and out-parameters.
            unsafe { GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) };
            (k + u) as f64 / 1e7
        };
        let Some(clip) = std::env::var_os("CAMEO_DECODE_BENCH").map(PathBuf::from) else { return };
        let cuda = nvdec::Cuda::get(None).expect("NVDEC");
        let opts = DecodeOptions { yuv: true, hwdec: HwDecode::Method("cuda".into()), ..Default::default() };
        let (info, .., facts) = probe(&clip, &opts).unwrap();
        for nv in [false, true] {
            // SAFETY: the current process's pseudo-handle.
            let me = unsafe { GetCurrentProcess() };
            let mine = cpu(me);
            let t = std::time::Instant::now();
            let mut d = if nv {
                spawn_nvdec(&clip, &opts, &info, 0, nvdec_plan(&facts).unwrap(), cuda).unwrap()
            } else {
                let plan = Plan { yuv: Some(YuvColour::default()), hw: Some("cuda".into()), ..Default::default() };
                spawn(&clip, &opts, &info, 0, &plan).unwrap()
            };
            let (mut n, mut child_cpu) = (0, 0.0);
            while let Ok(Ok(Some(_))) = d.frames.recv() {
                n += 1;
                child_cpu = cpu(d.child.as_raw_handle().cast());
            }
            let wall = t.elapsed().as_secs_f64();
            let mine = cpu(me) - mine;
            let _ = d.child.wait();
            eprintln!(
                "{}: {n} frames in {wall:.2} s ({:.0} fps); CPU {:.2} s here + {child_cpu:.2} s ffmpeg = {:.1} ms per frame",
                if nv { "NVDEC into GPU memory" } else { "ffmpeg -hwaccel cuda, NV12 to the CPU" },
                n as f64 / wall,
                mine,
                (mine + child_cpu) * 1000.0 / n as f64
            );
        }
    }

    /// CPU time decoding the video at CAMEO_DECODE_BENCH: ffmpeg with VideoToolbox (frames
    /// back to the CPU as NV12) against VideoToolbox into IOSurfaces. `cargo test --release
    /// -- --ignored --nocapture decode_bench`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore]
    fn decode_bench() {
        unsafe extern "C" {
            fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
        }
        // (RUSAGE_SELF, RUSAGE_CHILDREN): user and system time, the first four words.
        let cpu = |who: i32| {
            let mut u = [0i64; 18];
            // SAFETY: an out-parameter as large as `struct rusage`.
            unsafe { getrusage(who, &mut u) };
            (u[0] + u[2]) as f64 + (u[1] + u[3]) as f64 / 1e6
        };
        let Some(clip) = std::env::var_os("CAMEO_DECODE_BENCH").map(PathBuf::from) else { return };
        let opts = DecodeOptions { yuv: true, hwdec: HwDecode::Method("videotoolbox".into()), ..Default::default() };
        let (info, .., facts) = probe(&clip, &opts).unwrap();
        for vt in [false, true] {
            let (mine, theirs) = (cpu(0), cpu(-1));
            let t = std::time::Instant::now();
            let mut d = if vt {
                spawn_vt(&clip, &opts, &info, 0, nvdec_plan(&facts).unwrap(), false).unwrap()
            } else {
                let plan =
                    Plan { yuv: Some(YuvColour::default()), hw: Some("videotoolbox".into()), ..Default::default() };
                spawn(&clip, &opts, &info, 0, &plan).unwrap()
            };
            let mut n = 0;
            while let Ok(Ok(Some(_))) = d.frames.recv() {
                n += 1;
            }
            let wall = t.elapsed().as_secs_f64();
            let _ = d.child.wait();
            let (mine, theirs) = (cpu(0) - mine, cpu(-1) - theirs);
            eprintln!(
                "{}: {n} frames in {wall:.2} s ({:.0} fps); CPU {mine:.2} s here + {theirs:.2} s ffmpeg = {:.1} ms per frame",
                if vt { "VideoToolbox into IOSurfaces" } else { "ffmpeg -hwaccel videotoolbox, NV12 to the CPU" },
                n as f64 / wall,
                (mine + theirs) * 1000.0 / n as f64
            );
        }
    }

    #[test]
    fn parses_hardware_decoding() {
        assert_eq!("auto".parse(), Ok(HwDecode::Auto));
        assert_eq!(" Off ".parse(), Ok(HwDecode::Off));
        assert_eq!("cuda".parse(), Ok(HwDecode::Method("cuda".into())));
        assert!("".parse::<HwDecode>().is_err());
        assert_eq!(HwDecode::Method("d3d11va".into()).to_string(), "d3d11va");
    }

    #[test]
    fn missing_stream_is_an_error() {
        assert!(parse_probe("").is_err());
    }

    #[test]
    fn read_full_detects_clean_eof_and_truncation() {
        let mut buf = [0u8; 4];
        assert!(!read_full(&mut &[][..], &mut buf).unwrap());
        assert!(read_full(&mut &[1, 2, 3][..], &mut buf).is_err());
        assert!(read_full(&mut &[1, 2, 3, 4][..], &mut buf).unwrap());
    }

    /// Starting at frame `k`, or seeking to it, gives what counting from the start gives
    /// there, whether or not the video starts a little after the sound. (ffmpeg's own
    /// seeking puts an extra frame in for some of these.) Skipped without ffmpeg.
    #[test]
    fn seeks_land_like_counting() {
        let dir = std::env::temp_dir().join(format!("cameo-seek-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.mp4");
        let sound = dir.join("sound.m4a");
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=3"])
            .args(["-g", "20", "-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status()
            .is_ok_and(|s| s.success())
            && Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=3", "-c:a", "aac"])
                .arg(&sound)
                .status()
                .is_ok_and(|s| s.success());
        if !made {
            eprintln!("ffmpeg not found; skipping");
            return;
        }
        let pixels = |f: Frame| f.yuv.map_or(f.rgba, |y| y.planes);
        for offset in ["0", "0.03", "0.05", "0.07", "0.12", "0.4"] {
            let late = dir.join(format!("late-{offset}.mp4"));
            let made = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-itsoffset", offset, "-i"])
                .arg(&clip)
                .arg("-i")
                .arg(&sound)
                .args(["-map", "0:v", "-map", "1:a", "-c", "copy"])
                .arg(&late)
                .status()
                .is_ok_and(|s| s.success());
            assert!(made, "couldn't make the clip {offset} s late");
            for yuv in [false, true] {
                let opts = DecodeOptions { yuv, ..Default::default() };
                let mut counted = Vec::new();
                let mut src = FfmpegSource::open(&late, opts.clone()).unwrap();
                while let Some(f) = src.next_frame().unwrap() {
                    counted.push(pixels(f));
                }
                assert!(counted.len() >= 90, "{offset} s late: {} frames", counted.len());
                for k in [1u64, 2, 3, 5, 12, 40, 41, 47, 60] {
                    let mut started =
                        FfmpegSource::open(&late, DecodeOptions { start_frame: k, ..opts.clone() }).unwrap();
                    src.seek(k).unwrap();
                    for i in 0..3 {
                        let want = &counted[k as usize + i];
                        let at = k as usize + i;
                        assert!(
                            pixels(started.next_frame().unwrap().unwrap()) == *want,
                            "{offset} s late: frame {at} started at {k}"
                        );
                        assert!(
                            pixels(src.next_frame().unwrap().unwrap()) == *want,
                            "{offset} s late: frame {at} after seeking to {k}"
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn seeks_to_just_before_the_videos_own_frame() {
        // On time: just before the frame.
        assert_eq!(seek_point(40, 30.0, 0.0), Some(39.75 / 30.0));
        // Two frames and a bit late: frame 40 is the video's 38th.
        let at = seek_point(40, 30.0, 0.07).unwrap();
        assert!((at - (0.07 + 37.75 / 30.0)).abs() < 1e-9);
        // Inside the gap, or the video's first frame: from the beginning.
        assert_eq!(seek_point(2, 30.0, 0.07), None);
        assert_eq!(seek_point(0, 30.0, 0.0), None);
    }

    #[test]
    fn says_why_a_file_cant_be_read() {
        let dir = std::env::temp_dir().join(format!("cameo-unreadable-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (empty, junk) = (dir.join("empty.mp4"), dir.join("junk.mp4"));
        std::fs::write(&empty, b"").unwrap();
        std::fs::write(&junk, b"not a video").unwrap();
        assert_eq!(unreadable(&dir.join("gone.mp4"), ""), "there's no such file");
        assert_eq!(unreadable(&empty, ""), "the file is empty");
        assert_eq!(unreadable(&dir, ""), "it's a folder, not a video");
        let said = format!(
            "[mov,mp4 @ 0x1] moov atom not found\n{}: Invalid data found when processing input",
            junk.display()
        );
        assert!(unreadable(&junk, &said).contains("may be damaged"));
        let said = format!("{}: Something else", junk.display());
        assert_eq!(unreadable(&junk, &said), "ffprobe couldn't read it: Something else");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A video recorded on its side (a phone's) comes out turned the way it's shown.
    /// Skipped without ffmpeg.
    #[test]
    fn turns_rotated_videos() {
        let dir = std::env::temp_dir().join(format!("cameo-rotation-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (flat, turned) = (dir.join("flat.mp4"), dir.join("turned.mp4"));
        let made = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x36:rate=10:duration=1"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&flat)
            .status()
            .is_ok_and(|s| s.success())
            && Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-display_rotation", "90", "-i"])
                .arg(&flat)
                .args(["-c", "copy"])
                .arg(&turned)
                .status()
                .is_ok_and(|s| s.success());
        if !made {
            eprintln!("ffmpeg (with -display_rotation) not found; skipping");
            return;
        }
        for yuv in [false, true] {
            let opts = DecodeOptions { yuv, ..Default::default() };
            let info = probe_video(&turned, &opts).unwrap().info;
            assert_eq!((info.width, info.height), (36, 64));
            let mut src = FfmpegSource::open(&turned, opts).unwrap();
            let frame = src.next_frame().unwrap().unwrap();
            assert_eq!((frame.width, frame.height), (36, 64));
            let mut n = 1;
            while src.next_frame().unwrap().is_some() {
                n += 1;
            }
            assert_eq!(n, 10);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With loop_ahead, going back to the start after the end gives the first frame again,
    /// from the ffmpeg started ahead. Skipped without ffmpeg.
    #[test]
    fn loops_ahead() {
        let dir = std::env::temp_dir().join(format!("cameo-loop-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.mp4");
        let made = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x36:rate=10:duration=2"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status()
            .is_ok_and(|s| s.success());
        if !made {
            eprintln!("ffmpeg not found; skipping");
            return;
        }
        for yuv in [false, true] {
            let mut src =
                FfmpegSource::open(&clip, DecodeOptions { loop_ahead: true, yuv, ..Default::default() }).unwrap();
            let pixels = |f: Frame| f.yuv.map_or(f.rgba, |y| y.planes);
            let first = pixels(src.next_frame().unwrap().unwrap());
            let mut n = 1;
            while src.next_frame().unwrap().is_some() {
                n += 1;
            }
            assert_eq!(n, 20);
            // Asked again, as the player does after skipping a late last frame.
            assert!(src.next_frame().unwrap().is_none());
            assert!(src.standby.is_some(), "nothing started ahead");
            src.seek(0).unwrap();
            assert!(src.standby.is_none());
            assert_eq!(pixels(src.next_frame().unwrap().unwrap()), first);
            // Elsewhere, it's started afresh.
            src.seek(5).unwrap();
            assert_eq!(src.position(), 5);
            let loop_start = pixels(src.next_frame().unwrap().unwrap());
            // On a loop (frames 5..15), its start is started ahead near its end instead.
            src.set_loop(Some((5, 15)));
            while src.position() < 15 {
                src.next_frame().unwrap().unwrap();
            }
            assert!(matches!(src.standby, Some((5, _))), "the loop's start wasn't started ahead");
            src.seek(5).unwrap();
            assert!(src.standby.is_none());
            assert!(pixels(src.next_frame().unwrap().unwrap()) == loop_start, "not the loop's start");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
