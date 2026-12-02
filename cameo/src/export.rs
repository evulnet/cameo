//! Writes RGBA frames to a file with an alpha channel by piping them into ffmpeg, with
//! the source's sound: copied as it is where the container takes its codec, else
//! re-encoded.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};

use anyhow::{Context, bail};
use cameo_core::{Frame, StreamInfo};

pub struct Sink {
    child: Child,
    stdin: Option<ChildStdin>,
    /// The frame being written, with its see-through parts cleared.
    buf: Vec<u8>,
    /// The last thing ffmpeg said (its errors), to say why it stopped.
    said: Arc<Mutex<Option<String>>>,
}

/// Alpha below this is taken as none: the matte's faint noise over the background.
const CLEAR_BELOW: u8 = 4;

/// Makes the (nearly) see-through parts of straight-alpha RGBA black and fully see-through.
/// Their colour is still the background's, which players that ignore alpha (most of them)
/// would show: this way they show the subject on black. It compresses better too.
fn clear_background(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        if px[3] < CLEAR_BELOW {
            *px = [0; 4];
        }
    }
}

impl Sink {
    /// Writes to `path`, with the sound from `source` (if it has any).
    pub fn create(path: &Path, info: StreamInfo, source: &Path) -> anyhow::Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        let codec: &[&str] = match ext.as_deref() {
            Some("mov") => &["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"],
            // libvpx's default speed (cpu-used 0) made encoding most of the time a save
            // took: 4 is about 3 times as fast (62 s to 21 s for 20 s of 1080p), for files
            // about a tenth bigger.
            Some("webm") => &[
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-b:v",
                "0",
                "-crf",
                "30",
                "-row-mt",
                "1",
                "-deadline",
                "good",
                "-cpu-used",
                "4",
            ],
            None => &[],
            Some(other) => bail!("unsupported output type .{other}; use .mov, .webm, or a directory"),
        };
        // PNG frames have nowhere to put sound.
        let audio = ext.as_deref().and_then(|ext| audio_codec(source).map(|c| audio_args(ext, &c)));
        let target = if codec.is_empty() {
            std::fs::create_dir_all(path).with_context(|| format!("creating {}", path.display()))?;
            path.join("%06d.png")
        } else {
            path.to_path_buf()
        };
        let mut cmd = Command::new("ffmpeg");
        cameo_core::no_console(&mut cmd);
        cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{}x{}", info.width, info.height)]);
        cmd.args(["-r", &format!("{}", info.fps), "-i", "-"]);
        if audio.is_some() {
            cmd.arg("-i").arg(source).args(["-map", "0:v", "-map", "1:a:0", "-shortest"]);
        }
        cmd.args(codec).args(audio.unwrap_or_default()).arg(&target);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("failed to run ffmpeg (is it installed?)")?;
        let stdin = child.stdin.take();
        // Passed on as it was, and the last line kept.
        let said = Arc::new(Mutex::new(None));
        if let Some(stderr) = child.stderr.take() {
            let said = said.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    eprintln!("{line}");
                    if !line.trim().is_empty() {
                        *said.lock().unwrap() = Some(line.trim().to_string());
                    }
                }
            });
        }
        Ok(Self { child, stdin, buf: Vec::new(), said })
    }

    /// Why ffmpeg stopped, after it has.
    fn why(&mut self) -> String {
        let _ = self.child.wait();
        // Its last words may still be on their way.
        for _ in 0..20 {
            if let Some(said) = self.said.lock().unwrap().clone() {
                return said;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        "it didn't say why".into()
    }

    pub fn write(&mut self, frame: &Frame) -> anyhow::Result<()> {
        let stdin = self.stdin.as_mut().expect("sink already finished");
        self.buf.clear();
        self.buf.extend_from_slice(&frame.rgba);
        clear_background(&mut self.buf);
        if stdin.write_all(&self.buf).is_err() {
            bail!("ffmpeg couldn't write the video: {}", self.why());
        }
        Ok(())
    }

    pub fn finish(mut self) -> anyhow::Result<()> {
        drop(self.stdin.take());
        let status = self.child.wait()?;
        if !status.success() {
            bail!("ffmpeg couldn't finish the video ({status}): {}", self.why());
        }
        Ok(())
    }
}

/// The codec of `source`'s first audio stream; `None` if it has none.
fn audio_codec(source: &Path) -> Option<String> {
    let mut cmd = Command::new("ffprobe");
    cmd.args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0"]);
    let out = cameo_core::no_console(cmd.arg(source)).output().ok()?;
    let codec = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !codec.is_empty()).then_some(codec)
}

/// How to write audio in `codec` into a file of type `ext` (mov or webm): a copy if it
/// takes that codec, else Opus (WebM) or AAC (MOV).
fn audio_args(ext: &str, codec: &str) -> Vec<&'static str> {
    let copy = match ext {
        "webm" => matches!(codec, "opus" | "vorbis"),
        _ => matches!(codec, "aac" | "alac" | "mp3" | "ac3" | "eac3" | "flac") || codec.starts_with("pcm_"),
    };
    match (copy, ext) {
        (true, _) => vec!["-c:a", "copy"],
        (false, "webm") => vec!["-c:a", "libopus", "-b:a", "160k"],
        (false, _) => vec!["-c:a", "aac", "-b:a", "256k"],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clears_the_background_only() {
        let mut px = [9, 9, 9, 0, 9, 9, 9, 3, 9, 9, 9, 4, 9, 9, 9, 255];
        clear_background(&mut px);
        assert_eq!(px, [0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9, 4, 9, 9, 9, 255]);
    }

    #[test]
    fn copies_audio_the_container_takes() {
        assert_eq!(audio_args("webm", "opus"), ["-c:a", "copy"]);
        assert_eq!(audio_args("webm", "aac")[1], "libopus");
        assert_eq!(audio_args("mov", "aac"), ["-c:a", "copy"]);
        assert_eq!(audio_args("mov", "pcm_s16le"), ["-c:a", "copy"]);
        assert_eq!(audio_args("mov", "opus")[1], "aac");
    }
}
