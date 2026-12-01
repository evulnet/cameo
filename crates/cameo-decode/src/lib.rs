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
}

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
    /// With `loop_ahead`, ffmpeg already started from the first frame, near the end.
    standby: Option<Decoding>,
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
}

/// Looks at a video (with ffprobe) without starting to decode it.
pub fn probe_video(path: impl AsRef<Path>, opts: &DecodeOptions) -> Result<VideoInfo> {
    let (probed, alpha, _, _) = probe(path.as_ref(), opts)?;
    Ok(VideoInfo { info: sized(probed, opts), has_alpha: alpha.has })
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
        let (probed, alpha, retime, colour) = probed?;
        let yuv = (opts.yuv && !alpha.has).then_some(colour);
        // Not for videos with their own alpha, which need a decoder that keeps it.
        let hw = hw.filter(|_| !alpha.has);
        let plan = Plan { alpha, retime, yuv, hw };
        let info = sized(probed, &opts);
        let start = opts.start_frame;
        let (child, frames, stderr) = spawn(&path, &opts, &info, start, &plan)?;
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
            standby: None,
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
        let (mut child, frames, stderr) = match standby {
            Some(ready) if index == 0 => ready,
            other => {
                if let Some((mut c, ..)) = other {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                spawn(&self.path, &self.opts, &self.info, index, &self.plan)?
            }
        };
        self.started = false;
        std::mem::swap(&mut self.child, &mut child);
        let _ = child.kill();
        let _ = child.wait();
        self.frames = frames;
        self.stderr = stderr;
        self.frame_index = index;
        Ok(())
    }

    /// With `loop_ahead`, starts ffmpeg from the first frame once the end is near.
    fn ready_to_loop(&mut self) {
        let near = |total: u64| self.frame_index + (self.info.fps * LOOP_AHEAD_SECS) as u64 >= total;
        if !self.opts.loop_ahead
            || self.standby.is_some()
            || self.frame_index == 0
            || !self.info.frames.is_some_and(near)
        {
            return;
        }
        match spawn(&self.path, &self.opts, &self.info, 0, &self.plan) {
            Ok(ready) => self.standby = Some(ready),
            Err(e) => log::debug!("couldn't start decoding the beginning ahead: {e}"),
        }
    }
}

impl FrameSource for FfmpegSource {
    fn info(&self) -> StreamInfo {
        self.info
    }

    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let pts = self.loop_offset + self.info.pts(self.frame_index);
        // The reader only stops without saying so if it panicked.
        let next = self.frames.recv().unwrap_or_else(|_| Err(Error::Decode("lost the frame reader".into())))?;
        match next {
            Some(pixels) => {
                self.frame_index += 1;
                self.started = true;
                self.ready_to_loop();
                let mut frame = Frame::new(0, 0, pts);
                (frame.width, frame.height) = (self.info.width, self.info.height);
                match self.plan.yuv {
                    Some(colour) => {
                        let nv12 = self.plan.hw.is_some();
                        frame.yuv = Some(Box::new(Yuv { planes: pixels, alpha: Vec::new(), colour, nv12 }));
                    }
                    None => frame.rgba = pixels,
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
                    if let Some((mut c, ..)) = self.standby.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                    self.respawn(self.frame_index)?;
                    return self.next_frame();
                }
                if !status.success() {
                    return Err(Error::Decode(self.stderr.explain(format!("ffmpeg exited with {status}"))));
                }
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
        for child in std::iter::once(&mut self.child).chain(self.standby.as_mut().map(|(c, ..)| c)) {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Frames' pixels from the reader thread; `None` at the end.
type Frames = Receiver<Result<Option<Vec<u8>>>>;

/// An ffmpeg decoding, its frames and its messages.
type Decoding = (Child, Frames, Stderr);

/// Frames read ahead of the caller.
const AHEAD: usize = 3;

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

fn probe(path: &Path, opts: &DecodeOptions) -> Result<(StreamInfo, Alpha, Option<String>, YuvColour)> {
    let out = cameo_core::no_console(&mut Command::new(tool(opts, "ffprobe")))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,codec_name,pix_fmt,color_space,color_range:stream_tags=alpha_mode:format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| Error::Decode(launch_error("ffprobe", e)))?;
    if !out.status.success() {
        return Err(Error::Decode(format!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let (info, retime) = parse_probe(&text)?;
    Ok((info, parse_alpha(&text), retime, parse_colour(&text)))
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
        _ => Err(Error::Decode("no video stream found".into())),
    }
}

fn parse_rate(s: &str) -> Option<f64> {
    let (n, d) = s.trim().split_once('/')?;
    let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
    (n > 0.0 && d > 0.0).then(|| n / d)
}

fn spawn(path: &Path, opts: &DecodeOptions, info: &StreamInfo, start: u64, plan: &Plan) -> Result<Decoding> {
    let Plan { alpha, retime, yuv, hw } = plan;
    let mut cmd = Command::new(tool(opts, "ffmpeg"));
    cameo_core::no_console(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if start > 0 {
        // As an input option -ss is frame-accurate: ffmpeg seeks to the keyframe before and
        // discards frames earlier than the target. Aim half a frame early so rounding in the
        // container's timestamps can't skip the wanted frame.
        cmd.args(["-ss", &format!("{:.6}", (start as f64 - 0.5) / info.fps)]);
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
        loop {
            let mut rgba = vec![0; frame_bytes];
            let next = read_full(&mut reader, &mut rgba).map(|more| more.then_some(rgba));
            let last = !matches!(next, Ok(Some(_)));
            // Stops once the source has moved on (a seek), or at the end.
            if tx.send(next).is_err() || last {
                break;
            }
        }
    })?;
    Ok((child, rx, stderr))
}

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
            assert!(src.standby.is_some(), "nothing started ahead");
            src.seek(0).unwrap();
            assert!(src.standby.is_none());
            assert_eq!(pixels(src.next_frame().unwrap().unwrap()), first);
            // Elsewhere, it's started afresh.
            src.seek(5).unwrap();
            assert_eq!(src.position(), 5);
            assert!(src.next_frame().unwrap().is_some());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
