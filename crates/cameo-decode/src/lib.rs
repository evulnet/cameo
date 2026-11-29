//! Video decoding by piping raw RGBA frames out of the `ffmpeg` CLI.
//!
//! This keeps the build free of libav linking on every platform. A native
//! hardware-decode backend (NVDEC / D3D11VA / VideoToolbox) can implement
//! the same `FrameSource` trait later.

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::Duration;

use cameo_core::{Error, Frame, FrameSource, Result, StreamInfo};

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
    /// Path to the ffmpeg binary directory; defaults to looking up `PATH`.
    pub ffmpeg_dir: Option<PathBuf>,
}

pub struct FfmpegSource {
    path: PathBuf,
    opts: DecodeOptions,
    info: StreamInfo,
    child: Child,
    reader: BufReader<ChildStdout>,
    frame_index: u64,
    /// PTS offset accumulated across loops.
    loop_offset: Duration,
}

impl FfmpegSource {
    pub fn open(path: impl AsRef<Path>, opts: DecodeOptions) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let probed = probe(&path, &opts)?;
        let info = match (opts.size, opts.width) {
            (Some((width, height)), _) => StreamInfo { width, height, fps: probed.fps },
            (None, Some(w)) => {
                let h = ((probed.height as f64 * w as f64 / probed.width as f64) / 2.0).round() as u32 * 2;
                StreamInfo { width: w, height: h.max(2), fps: probed.fps }
            }
            (None, None) => probed,
        };
        let (child, reader) = spawn(&path, &opts, &info)?;
        log::info!("decoding {} as {}x{} @ {:.3} fps", path.display(), info.width, info.height, info.fps);
        Ok(Self { path, opts, info, child, reader, frame_index: 0, loop_offset: Duration::ZERO })
    }

    fn restart(&mut self) -> Result<()> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let (child, reader) = spawn(&self.path, &self.opts, &self.info)?;
        self.child = child;
        self.reader = reader;
        self.loop_offset += self.info.frame_duration() * self.frame_index as u32;
        self.frame_index = 0;
        Ok(())
    }
}

impl FrameSource for FfmpegSource {
    fn info(&self) -> StreamInfo {
        self.info
    }

    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let pts = self.loop_offset + self.info.frame_duration() * self.frame_index as u32;
        let mut frame = Frame::new(self.info.width, self.info.height, pts);
        match read_full(&mut self.reader, &mut frame.rgba)? {
            true => {
                self.frame_index += 1;
                Ok(Some(frame))
            }
            false if self.opts.looping && self.frame_index > 0 => {
                self.restart()?;
                self.next_frame()
            }
            false => {
                let status = self.child.wait()?;
                if !status.success() {
                    return Err(Error::Decode(format!("ffmpeg exited with {status}")));
                }
                Ok(None)
            }
        }
    }
}

impl Drop for FfmpegSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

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

fn tool(opts: &DecodeOptions, name: &str) -> PathBuf {
    match &opts.ffmpeg_dir {
        Some(dir) => dir.join(name),
        None => PathBuf::from(name),
    }
}

fn probe(path: &Path, opts: &DecodeOptions) -> Result<StreamInfo> {
    let out = Command::new(tool(opts, "ffprobe"))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| Error::Decode(format!("failed to run ffprobe (is ffmpeg installed?): {e}")))?;
    if !out.status.success() {
        return Err(Error::Decode(format!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    parse_probe(&String::from_utf8_lossy(&out.stdout))
}

fn parse_probe(text: &str) -> Result<StreamInfo> {
    let (mut width, mut height, mut avg, mut real) = (None, None, None, None);
    for line in text.lines() {
        match line.split_once('=') {
            Some(("width", v)) => width = v.trim().parse().ok(),
            Some(("height", v)) => height = v.trim().parse().ok(),
            Some(("avg_frame_rate", v)) => avg = parse_rate(v),
            Some(("r_frame_rate", v)) => real = parse_rate(v),
            _ => {}
        }
    }
    match (width, height) {
        (Some(width), Some(height)) => Ok(StreamInfo { width, height, fps: avg.or(real).unwrap_or(30.0) }),
        _ => Err(Error::Decode("no video stream found".into())),
    }
}

fn parse_rate(s: &str) -> Option<f64> {
    let (n, d) = s.trim().split_once('/')?;
    let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
    (n > 0.0 && d > 0.0).then(|| n / d)
}

fn spawn(path: &Path, opts: &DecodeOptions, info: &StreamInfo) -> Result<(Child, BufReader<ChildStdout>)> {
    let mut cmd = Command::new(tool(opts, "ffmpeg"));
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"]).arg(path);
    let (w, h) = (info.width, info.height);
    let filter = match opts.size {
        Some(_) => format!(
            "scale={w}:{h}:flags=bicubic:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black"
        ),
        None => format!("scale={w}:{h}:flags=bicubic"),
    };
    cmd.args(["-an", "-sn", "-vf", &filter]);
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"]);
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| Error::Decode(format!("failed to run ffmpeg (is it installed?): {e}")))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let frame_bytes = info.width as usize * info.height as usize * 4;
    Ok((child, BufReader::with_capacity(frame_bytes.max(1 << 16), stdout)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_probe_output() {
        let info = parse_probe("width=1920\nheight=1080\nr_frame_rate=30000/1001\navg_frame_rate=0/0\n").unwrap();
        assert_eq!((info.width, info.height), (1920, 1080));
        assert!((info.fps - 29.97).abs() < 0.01);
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
}
