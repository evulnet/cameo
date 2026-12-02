//! Runs the MatAnyone 2 Python worker (scripts/matanyone2_worker.py) and speaks its
//! stdin/stdout protocol.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{Context, bail};

const SCRIPT: &str = include_str!("../../../scripts/matanyone2_worker.py");
const PROTOCOL: u32 = 3;

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Python interpreter with PyTorch and MatAnyone 2's dependencies.
    pub python: PathBuf,
    /// A MatAnyone 2 source checkout, put on PYTHONPATH (not needed if it's installed).
    pub source: Option<PathBuf>,
    /// Where the model weights are cached (`HF_HOME`), if not the default.
    pub hf_home: Option<PathBuf>,
    /// Shorter side of the frames the model sees.
    pub max_size: u32,
    pub memory: Memory,
    /// Watch with RVM, and start again from its mask when MatAnyone 2 loses part of the
    /// subject (see `--ma2-recover`). Not the worker's, but part of how the matte is made.
    pub recover: bool,
    /// Where to write the worker script.
    pub script_dir: PathBuf,
    /// Run this script instead of the built-in worker (tests use a fake one).
    pub script: Option<PathBuf>,
}

/// How MatAnyone 2 remembers the subject from earlier frames: the run's first frame and
/// the latest few others, one every `every` frames. MatAnyone 2's own are 5, one every 5
/// ([`Memory::ORIGINAL`]), which reach back under a second: a face covered for longer
/// than that could drop out for the rest of a run. The default reaches back about 5 s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// Frames in the memory, counting the run's first.
    pub frames: u32,
    /// Add a frame to it every this many frames.
    pub every: u32,
}

impl Default for Memory {
    fn default() -> Self {
        Memory { frames: 15, every: 10 }
    }
}

impl Memory {
    /// MatAnyone 2's own, and Cameo's default before 1.1.
    pub const ORIGINAL: Memory = Memory { frames: 5, every: 5 };

    /// Within what the worker takes.
    pub fn new(frames: u32, every: u32) -> Self {
        Memory { frames: frames.clamp(2, 50), every: every.clamp(1, 50) }
    }

    /// For the matte cache's key: empty for [`Memory::ORIGINAL`] (the default when
    /// memory wasn't part of the key yet), so caches made with it stay valid.
    pub fn cache_tag(&self) -> String {
        if *self == Memory::ORIGINAL {
            return String::new();
        }
        format!("|memory {}/{}", self.frames, self.every)
    }
}

/// Sends work to the worker.
pub struct WorkerInput {
    child: Child,
    stdin: BufWriter<ChildStdin>,
}

/// Receives the worker's results.
pub struct WorkerOutput {
    stdout: BufReader<ChildStdout>,
}

/// Starts the worker and waits for it to load the model (which downloads it the first time).
/// Starts the worker for frames of `size` (width, height); it says it's ready once it has
/// made what they need the first time (compiled code), so that isn't counted as matting
/// time. TensorRT engines it doesn't have yet are built in the background, by a process of
/// its own that carries on if Cameo quits, and used once they're there.
pub fn spawn(cfg: &WorkerConfig, size: (u32, u32)) -> anyhow::Result<(WorkerInput, WorkerOutput)> {
    let script = match &cfg.script {
        Some(s) => s.clone(),
        None => {
            std::fs::create_dir_all(&cfg.script_dir)?;
            let script = cfg.script_dir.join("matanyone2_worker.py");
            if std::fs::read_to_string(&script).ok().as_deref() != Some(SCRIPT) {
                std::fs::write(&script, SCRIPT).with_context(|| format!("writing {}", script.display()))?;
            }
            script
        }
    };
    let mut cmd = Command::new(&cfg.python);
    cameo_core::no_console(&mut cmd);
    // -u: unbuffered, so results arrive as soon as they're written.
    cmd.arg("-u").arg(&script).args(["--max-size", &cfg.max_size.to_string()]);
    cmd.args(["--refine-max", &super::REFINE_MAX.to_string()]);
    cmd.args(["--mem-frames", &cfg.memory.frames.to_string(), "--mem-every", &cfg.memory.every.to_string()]);
    cmd.args(["--prepare", &format!("{}x{}", size.0, size.1)]);
    if let Some(src) = &cfg.source {
        let mut paths = vec![src.clone()];
        paths.extend(std::env::split_paths(&std::env::var_os("PYTHONPATH").unwrap_or_default()));
        cmd.env("PYTHONPATH", std::env::join_paths(paths)?);
    }
    if let Some(hf) = &cfg.hf_home {
        cmd.env("HF_HOME", hf);
    }
    log::info!("starting MatAnyone 2 with {}", cfg.python.display());
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("running {} (see --ma2-python)", cfg.python.display()))?;
    let stdin = BufWriter::with_capacity(1 << 20, child.stdin.take().unwrap());
    let mut stdout = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
    let mut hello = [0u8; 12];
    if stdout.read_exact(&mut hello).is_err() {
        let status = child.wait()?;
        bail!("the MatAnyone 2 worker exited during start-up ({status}); see its messages above");
    }
    if &hello[..8] != b"CAMEOMA2" || u32::from_le_bytes(hello[8..].try_into().unwrap()) != PROTOCOL {
        let _ = child.kill();
        bail!("unexpected reply from the MatAnyone 2 worker");
    }
    Ok((WorkerInput { child, stdin }, WorkerOutput { stdout }))
}

impl WorkerInput {
    /// Starts a new run; `mask` (0 or 255 per pixel) marks the subject in its first frame.
    pub fn start(&mut self, width: u32, height: u32, mask: &[u8]) -> anyhow::Result<()> {
        self.message(b'S', width, height, &[mask])
    }

    /// Queues an RGB frame; its alpha comes back through [`WorkerOutput::read`].
    pub fn frame(&mut self, width: u32, height: u32, rgb: &[u8]) -> anyhow::Result<()> {
        self.message(b'F', width, height, &[rgb])
    }

    /// Queues a YUV frame (in CPU memory), which the worker converts to RGB as the overlay
    /// would; its alpha comes back through [`WorkerOutput::read`].
    pub fn yuv_frame(&mut self, width: u32, height: u32, yuv: &cameo_core::Yuv) -> anyhow::Result<()> {
        anyhow::ensure!(
            yuv.planes.len() == cameo_core::Yuv::planes_len(width, height),
            "a YUV frame not in CPU memory"
        );
        self.message(b'Y', width, height, &[&yuv.conversion(), &yuv.planes])
    }

    /// Goes back over the run's last `n` frames before the latest one, from the latest
    /// one's matte; their alphas come back newest first, after those already queued.
    pub fn refine(&mut self, width: u32, height: u32, n: u32) -> anyhow::Result<()> {
        self.message(b'R', width, height, &[&n.to_le_bytes()])
    }

    fn message(&mut self, kind: u8, width: u32, height: u32, data: &[&[u8]]) -> anyhow::Result<()> {
        let w = &mut self.stdin;
        let result = (|| {
            w.write_all(&[kind])?;
            w.write_all(&width.to_le_bytes())?;
            w.write_all(&height.to_le_bytes())?;
            for part in data {
                w.write_all(part)?;
            }
            w.flush()
        })();
        result.context("the MatAnyone 2 worker stopped")
    }
}

impl Drop for WorkerInput {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"Q");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl WorkerOutput {
    /// Reads the next alpha plane. `false` if the worker has gone.
    pub fn read(&mut self, alpha: &mut [u8]) -> bool {
        self.stdout.read_exact(alpha).is_ok()
    }
}
