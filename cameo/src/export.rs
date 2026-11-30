//! Writes RGBA frames to a file with an alpha channel by piping them into ffmpeg.

use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

use anyhow::{Context, bail};
use cameo_core::{Frame, StreamInfo};

pub struct Sink {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl Sink {
    pub fn create(path: &Path, info: StreamInfo) -> anyhow::Result<Self> {
        let codec: &[&str] = match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("mov") => &["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"],
            Some("webm") => &["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "30", "-row-mt", "1"],
            None => &[],
            Some(other) => bail!("unsupported output type .{other}; use .mov, .webm, or a directory"),
        };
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
        cmd.args(["-r", &format!("{}", info.fps), "-i", "-"]).args(codec).arg(&target);
        let mut child = cmd.stdin(Stdio::piped()).spawn().context("failed to run ffmpeg (is it installed?)")?;
        let stdin = child.stdin.take();
        Ok(Self { child, stdin })
    }

    pub fn write(&mut self, frame: &Frame) -> anyhow::Result<()> {
        let stdin = self.stdin.as_mut().expect("sink already finished");
        stdin.write_all(&frame.rgba).context("ffmpeg stopped accepting frames")
    }

    pub fn finish(mut self) -> anyhow::Result<()> {
        drop(self.stdin.take());
        let status = self.child.wait()?;
        if !status.success() {
            bail!("ffmpeg exited with {status}");
        }
        Ok(())
    }
}
