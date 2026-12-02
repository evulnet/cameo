//! Cameo: plays video with the background removed, as a floating overlay on the desktop.
//! `cameo` (and, on Windows, the console-less `cameow`) both start at [`main`].

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use cameo_core::{Frame, FrameSource, Matter, StreamInfo};
use cameo_decode::{DecodeOptions, FfmpegSource, HwDecode};
use cameo_overlay::{OnScreen, Overlay, OverlayOptions, Stand};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

mod buffered;
mod diagnostics;
mod export;
pub mod install;
mod instance;
mod launcher;
mod loops;
mod ma2;
mod now_playing;
mod player;
pub mod playlist;
pub mod settings;
mod update;
mod ytdlp;

use player::{Outcome, Provider, Readiness, Session};
use settings::{Settings, find_resource};

#[derive(Parser)]
#[command(
    version,
    about = "Play video with the background removed, floating on your desktop",
    after_help = "With no arguments, opens the launcher. `cameo VIDEO...` is short for `cameo play VIDEO...`."
)]
struct Cli {
    /// Log in detail, including ffmpeg's own messages (for bug reports). Also the
    /// launcher's "Log in detail" setting.
    #[arg(long, global = true)]
    debug: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play videos as a transparent desktop overlay. Options not given here come from the
    /// launcher's settings.
    Play(PlayArgs),
    /// Open the launcher: a window to pick videos and change settings.
    Launch,
    /// Add "Play with Cameo" to the right-click menu of videos and folders, and a Start
    /// menu shortcut to the launcher (Windows; for the current user only).
    Install,
    /// Undo `install`.
    Uninstall,
    /// Download what `--matte matanyone2` needs (Python, PyTorch, MatAnyone 2 and its
    /// weights; about 6 GB) into a folder of its own.
    #[command(name = "setup-matanyone2")]
    SetupMatanyone2 {
        /// Where to put it [default: the per-user data folder, where cameo looks].
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Install TensorRT too (NVIDIA only; about 3 GB more), which makes matting a little
        /// faster again and start sooner. Cameo uses it when it's there.
        #[arg(long)]
        tensorrt: bool,
    },
    /// Decode and matte as fast as possible, and report throughput. No window.
    Bench(BenchArgs),
    /// Get RVM ready on this GPU: open each model made for one video size (1080p, 720p),
    /// so TensorRT builds what it needs for them now (and keeps it), rather than when a
    /// video of that size first plays. The launcher runs this after getting the NVIDIA
    /// libraries.
    #[command(name = "warm-up")]
    WarmUp(MatteArgs),
    /// Save a video with its background removed: matte it all and write a video with an
    /// alpha channel (transparency), and the sound.
    Render(RenderArgs),
    /// Matte videos with MatAnyone 2 ahead of time, into the matte cache, so they play
    /// without buffering later. Stopped part way, it carries on from there next time.
    Prepare(PrepareArgs),
    /// Download videos from websites (YouTube and many others) to play, with yt-dlp, which
    /// it gets the first time if it isn't installed (with Deno, which YouTube needs). Saves
    /// at most 1080p, and prints where each video went. Only download what you have the
    /// right to.
    #[cfg(not(feature = "store"))]
    Download {
        /// Web addresses of the videos.
        #[arg(required = true)]
        urls: Vec<String>,
        /// Folder to save them in [default: the launcher's setting, Videos/Cameo].
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

#[derive(Args)]
struct Input {
    /// Video file to read.
    video: PathBuf,
    /// Resize the video to this width before matting (keeps aspect ratio).
    #[arg(long)]
    width: Option<u32>,
    /// Decode on the GPU's video decoder: auto, off, or an ffmpeg -hwaccel method
    /// [default: the launcher's setting, auto].
    #[arg(long)]
    hwdec: Option<HwDecode>,
    #[command(flatten)]
    matte: MatteArgs,
}

#[derive(Args)]
struct MatteArgs {
    /// How to separate the subject from the background [default: rvm].
    #[arg(long, value_enum)]
    matte: Option<MatteKind>,
    /// ONNX model file for `--matte rvm` [default: models/rvm_mobilenetv3_fp32.onnx].
    #[arg(long)]
    model: Option<PathBuf>,
    /// Inference accelerator for model-based matting. Falls back to CPU if unavailable
    /// [default: auto].
    #[arg(long, value_enum)]
    accel: Option<Accel>,
    /// RVM downsample ratio. Lower is faster and coarser; picked from the frame size if unset.
    #[arg(long)]
    ratio: Option<f32>,
    /// Chroma key colour for `--matte chroma`, as hex RGB.
    #[arg(long, default_value = "00b140")]
    key: String,
    #[command(flatten)]
    ma2: Ma2Args,
}

/// Options for `--matte matanyone2`.
#[derive(Args)]
struct Ma2Args {
    /// Python with PyTorch and MatAnyone 2. Defaults to the one `cameo setup-matanyone2`
    /// makes.
    #[arg(long, env = "CAMEO_MA2_PYTHON")]
    ma2_python: Option<PathBuf>,
    /// MatAnyone 2 source checkout to import from (defaults to matanyone2-env/MatAnyone2).
    #[arg(long, env = "CAMEO_MA2_SOURCE")]
    ma2_source: Option<PathBuf>,
    /// Shorter side of the frames MatAnyone 2 sees. 720 is nearly as sharp as 1080 at
    /// more than twice the speed [default: 720].
    #[arg(long)]
    ma2_size: Option<u32>,
    /// Matte videos of more than 40 fps (50 and 60) at half their frame rate: MatAnyone 2
    /// sees every other frame, and the frames between get the average of the mattes either
    /// side. About 1.6 times as fast; edges can look a little doubled in fast movement. The
    /// matte is cached apart from the full-rate one [default: the launcher's setting, off].
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_name = "BOOL")]
    ma2_half_rate: Option<bool>,
    /// How many frames MatAnyone 2 remembers the subject from: the run's first (where it
    /// started matting) and the latest others. With the default, 15, one every 10 frames,
    /// a face covered for more than about 140 frames (5 seconds at 30 fps) is remembered
    /// only from the run's first frame. More reaches further back, but each frame takes a
    /// little longer; MatAnyone 2's own 5, one every 5, is about a fifth faster. The matte
    /// is cached apart for each [default: the launcher's setting, 15].
    #[arg(long, value_name = "FRAMES")]
    ma2_memory: Option<u32>,
    /// Add a frame to MatAnyone 2's memory every this many frames. More reaches further
    /// back at the same speed, but adapts more slowly to changes [default: the launcher's
    /// setting, 10].
    #[arg(long, value_name = "FRAMES")]
    ma2_memory_every: Option<u32>,
    /// Watch with RVM as well, and when MatAnyone 2 loses part of the subject that RVM
    /// still sees (a face, after something passed in front of it) for a few frames, start
    /// matting again from there with RVM's mask, as after a seek. RVM looks at every third
    /// frame, which costs a little speed; someone else coming into view next to the
    /// subject can start it too. The matte is cached apart from the one without it
    /// [default: the launcher's setting, on].
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_name = "BOOL")]
    ma2_recover: Option<bool>,
    /// Start playing after matting ahead for this many seconds at most, even if playback
    /// will have to stop and matte ahead again later. Without it, playback waits until it
    /// can play to the end without stopping, which for a long video matting a little
    /// slower than real time can be many minutes [default: the launcher's setting, none].
    #[arg(long, value_name = "SECONDS")]
    buffer_max: Option<f64>,
    /// Where to keep matted frames (default: the user cache directory, or $CAMEO_CACHE).
    #[arg(long)]
    cache_dir: Option<PathBuf>,
}

#[derive(Args)]
struct PlayArgs {
    /// Videos to play, in order. Folders play the videos in them, sorted by name, and
    /// .m3u playlists play their entries.
    #[arg(required = true)]
    videos: Vec<PathBuf>,
    /// Resize the video to this width before matting (keeps aspect ratio).
    #[arg(long)]
    width: Option<u32>,
    #[command(flatten)]
    matte: MatteArgs,
    /// Repeat the video (or the whole playlist) when it ends.
    #[arg(long = "loop", overrides_with = "no_loop")]
    looping: bool,
    /// Don't repeat, even if the launcher's settings say to.
    #[arg(long, overrides_with = "looping")]
    no_loop: bool,
    /// Volume, 0 to 100 [default: the last volume used].
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    volume: Option<u8>,
    /// Start muted.
    #[arg(long)]
    mute: bool,
    /// Take all mouse input over the window. By default clicks on transparent parts
    /// pass through to the windows underneath, and clicking the subject focuses it.
    #[arg(long)]
    interactive: bool,
    /// Global hotkey that focuses the overlay, for its playback controls. "none" for none
    /// [default: ctrl+alt+C].
    #[arg(long)]
    hotkey: Option<String>,
    /// Where S saves screengrabs of the subject, as PNGs with transparency
    /// [default: Pictures/Cameo].
    #[arg(long)]
    snapshot_dir: Option<PathBuf>,
    /// How much of the background's colour to take out of the subject's soft edges, 0 to
    /// 1, for MatAnyone 2 (whose matte comes without the subject's colour) [default: 1].
    #[arg(long, value_parser = unit(0.0))]
    edge_cleanup: Option<f32>,
    /// Make the matte's edges softer (up to 1) or crisper (down to -1) [default: 0].
    #[arg(long, value_parser = unit(-1.0), allow_hyphen_values = true)]
    edge_softness: Option<f32>,
    /// A soft shadow under the subject, on screen only: off, ground (an oval under their
    /// feet) or drop (their silhouette, away from the light) [default: drop].
    #[arg(long)]
    shadow: Option<cameo_overlay::ShadowStyle>,
    /// How dark the shadow is, 0 to 1 [default: 0.5].
    #[arg(long, value_parser = unit(0.0))]
    shadow_strength: Option<f32>,
    /// How blurred the shadow's edge is, 0 to 1 [default: 0.5].
    #[arg(long, value_parser = unit(0.0))]
    shadow_softness: Option<f32>,
    /// Drop shadow: where the light comes from, in degrees clockwise from straight above
    /// (-45 is the top left) [default: -45].
    #[arg(long, allow_hyphen_values = true)]
    shadow_angle: Option<f32>,
    /// Drop shadow: how far it falls, as a share of the video's height, 0 to 0.5
    /// [default: 0.03].
    #[arg(long)]
    shadow_distance: Option<f32>,
    /// Start the first video at this time, in seconds or as M:SS / H:MM:SS.
    #[arg(long, value_parser = parse_time)]
    start: Option<f64>,
    /// Window size relative to the video [default: 1].
    #[arg(long)]
    scale: Option<f64>,
    /// Decode on the GPU's video decoder, sparing the CPU: auto, off, or an ffmpeg
    /// -hwaccel method such as cuda or d3d11va [default: auto].
    #[arg(long)]
    hwdec: Option<HwDecode>,
    /// Where along the taskbar the subject stands: "start" (over the Start button),
    /// "left" or "right" (the whole video against that edge of the screen, so a subject
    /// that walks around stays on screen), "center", or a percentage across the screen
    /// [default: start].
    #[arg(long, value_parser = clap::value_parser!(Stand))]
    stand: Option<Stand>,
    /// Which screen to stand on: "main", "mouse" (the one with the mouse pointer), or a
    /// number, counting screens from 1 left to right [default: main].
    #[arg(long, value_parser = clap::value_parser!(OnScreen))]
    screen: Option<OnScreen>,
    /// Window position as X,Y in pixels, instead of standing the subject on the taskbar.
    #[arg(long, value_parser = parse_pos)]
    pos: Option<(i32, i32)>,
    /// If cameo is already playing (one started with --enqueue), add the videos to its
    /// playlist and play them there, instead of opening another overlay. Videos given to
    /// several instances started together are played as one playlist.
    #[arg(long)]
    enqueue: bool,
    /// Overall opacity, 0 to 1 [default: 1].
    #[arg(long)]
    opacity: Option<f32>,
    /// Sharpen the video after scaling it (contrast adaptive sharpening), 0 (not at all)
    /// to 1; a touch is 0.3 or so [default: the launcher's setting, 0].
    #[arg(long, value_parser = unit(0.0))]
    sharpen: Option<f32>,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    input: Input,
    /// Stop after this many frames.
    #[arg(long, default_value_t = 300)]
    frames: u64,
}

#[derive(Args)]
struct RenderArgs {
    #[command(flatten)]
    input: Input,
    /// Output file: .webm (VP9 with alpha: small, plays in browsers and OBS), .mov (ProRes
    /// 4444: big, for video editors), or a directory for PNG frames
    /// [default: VIDEO (transparent).webm, next to the video].
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Print `progress FRAMES TOTAL` lines on stdout, for the launcher.
    #[arg(long, hide = true)]
    progress: bool,
}

#[derive(Args)]
struct PrepareArgs {
    /// Videos to matte: files, folders of them, or .m3u playlists.
    #[arg(required = true)]
    videos: Vec<PathBuf>,
    /// The `--width` they'll be played with, if any (the matte is kept per size).
    #[arg(long)]
    width: Option<u32>,
    #[command(flatten)]
    matte: MatteArgs,
    /// Print `video I COUNT` and `progress FRAMES TOTAL` lines on stdout, for the launcher.
    #[arg(long, hide = true)]
    progress: bool,
}

/// Where `render` writes without an `-o`.
pub fn default_render_output(video: &Path, ext: &str) -> PathBuf {
    let stem = video.file_stem().unwrap_or_default().to_string_lossy();
    video.with_file_name(format!("{stem} (transparent).{ext}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MatteKind {
    /// Robust Video Matting (neural network, needs a model file).
    Rvm,
    /// Chroma key for green-screen footage.
    Chroma,
    /// MatAnyone 2: much cleaner edges than RVM, but slower than real time on most GPUs,
    /// so playback buffers first. Needs Python and PyTorch (scripts/setup-matanyone2.*).
    /// Non-commercial license.
    Matanyone2,
    /// No matting; keep the source's own alpha.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Accel {
    Auto,
    Cpu,
    Cuda,
    Tensorrt,
    Coreml,
    Directml,
}

/// [`MatteArgs`] with what wasn't given filled in from the settings.
#[derive(Clone)]
struct Matte {
    kind: MatteKind,
    /// `kind` was asked for on the command line: use it even on videos with their own
    /// alpha, which otherwise play as they are.
    chosen: bool,
    model: PathBuf,
    /// `model` is the default (any size): a video of a size there's a specialized model
    /// for is matted with that instead (see `model_for`).
    auto_model: bool,
    accel: Accel,
    ratio: Option<f32>,
    key: String,
    ma2_python: Option<PathBuf>,
    ma2_source: Option<PathBuf>,
    ma2_size: u32,
    ma2_half_rate: bool,
    ma2_memory: buffered::Memory,
    ma2_recover: bool,
    buffer_max: Option<f64>,
    cache_dir: Option<PathBuf>,
    cache_limit_gb: f64,
}

impl MatteArgs {
    fn resolve(&self, s: &Settings) -> Matte {
        Matte {
            kind: self.matte.unwrap_or(s.matte),
            chosen: self.matte.is_some(),
            model: find_resource(self.model.as_ref().unwrap_or(&s.model)),
            auto_model: self.model.is_none() && s.model == Settings::default().model,
            accel: self.accel.unwrap_or(s.accel),
            ratio: self.ratio,
            key: self.key.clone(),
            ma2_python: self.ma2.ma2_python.clone().or_else(|| s.ma2_python.clone()),
            ma2_source: self.ma2.ma2_source.clone().or_else(|| s.ma2_source.clone()),
            ma2_size: self.ma2.ma2_size.unwrap_or(s.ma2_size),
            ma2_half_rate: self.ma2.ma2_half_rate.unwrap_or(s.ma2_half_rate),
            ma2_memory: buffered::Memory::new(
                self.ma2.ma2_memory.unwrap_or(s.ma2_memory_frames),
                self.ma2.ma2_memory_every.unwrap_or(s.ma2_memory_every),
            ),
            ma2_recover: self.ma2.ma2_recover.unwrap_or(s.ma2_recover),
            buffer_max: self.ma2.buffer_max.or(s.buffer_max).filter(|b| *b > 0.0),
            cache_dir: self.ma2.cache_dir.clone().or_else(|| s.cache_dir.clone()),
            cache_limit_gb: s.cache_limit_gb,
        }
    }
}

fn parse_pos(s: &str) -> Result<(i32, i32), String> {
    let (x, y) = s.split_once(',').ok_or("expected X,Y")?;
    Ok((x.trim().parse().map_err(|e| format!("{e}"))?, y.trim().parse().map_err(|e| format!("{e}"))?))
}

fn parse_time(s: &str) -> Result<f64, String> {
    let mut secs = 0.0;
    for part in s.split(':') {
        let v: f64 = part.trim().parse().map_err(|_| format!("invalid time {s:?}"))?;
        secs = secs * 60.0 + v;
    }
    if secs < 0.0 || s.split(':').count() > 3 {
        return Err(format!("invalid time {s:?}"));
    }
    Ok(secs)
}

fn parse_hex_rgb(s: &str) -> anyhow::Result<[u8; 3]> {
    let s = s.trim_start_matches('#');
    if s.len() != 6 {
        bail!("expected 6 hex digits, got {s:?}");
    }
    let v = u32::from_str_radix(s, 16)?;
    Ok([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// The matter for `matte`, loaded when it's first needed.
struct LazyMatter {
    matte: Matte,
    loaded: Option<Box<dyn Matter>>,
}

impl LazyMatter {
    fn new(matte: Matte) -> Self {
        Self { matte, loaded: None }
    }
}

impl Matter for LazyMatter {
    fn name(&self) -> &str {
        self.loaded.as_ref().map_or("rvm", |m| m.name())
    }

    fn process(&mut self, frame: &mut Frame) -> cameo_core::Result<()> {
        if self.loaded.is_none() {
            let m = build_matter(&self.matte).map_err(|e| cameo_core::Error::Matte(format!("{e:#}")))?;
            self.loaded = Some(m);
        }
        self.loaded.as_mut().expect("just loaded").process(frame)
    }

    fn reset(&mut self) {
        if let Some(m) = &mut self.loaded {
            m.reset();
        }
    }

    /// Unknown until loaded.
    fn fixed_size(&self) -> Option<(u32, u32)> {
        self.loaded.as_ref().and_then(|m| m.fixed_size())
    }

    fn takes_yuv(&self) -> bool {
        self.loaded.as_ref().is_some_and(|m| m.takes_yuv())
    }
}

/// With the default model on a GPU, a model specialized to `width`x`height` if there's
/// one next to it (`rvm_mobilenetv3_1920x1080_r0.267_fp16_rgba.onnx`, made by
/// scripts/prepare_model.py): several times faster than the one for any size.
fn model_for(matte: &Matte, width: u32, height: u32) -> Option<PathBuf> {
    // CoreML runs the fp16 ones slower than the original.
    if !matte.auto_model || matte.accel == Accel::Cpu || matte.ratio.is_some() || cfg!(target_os = "macos") {
        return None;
    }
    let prefix = format!("rvm_mobilenetv3_{width}x{height}_");
    specialized_models(matte.model.parent()?)
        .into_iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&prefix)))
}

/// The fp16 RGBA models made for one size in `dir`, by name.
fn specialized_models(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("rvm_mobilenetv3_") && n.ends_with("_fp16_rgba.onnx"))
        })
        .collect();
    found.sort();
    found
}

/// Says the models in `dir` are warmed up (by this version, as its models may differ).
fn warm_up_marker(model: &Path) -> Option<PathBuf> {
    Some(rvm_cache_dir(model)?.join("warmed-up"))
}

/// Whether the launcher should run `cameo warm-up`: there's TensorRT to build for, and it
/// hasn't been done for this version.
pub(crate) fn warm_up_wanted() -> bool {
    #[cfg(all(windows, feature = "tensorrt"))]
    {
        let s = Settings::load();
        if gpu_runtime_dir().is_none() || !matches!(s.accel, Accel::Auto | Accel::Tensorrt) {
            return false;
        }
        let model = find_resource(&s.model);
        let Some(marker) = warm_up_marker(&model) else { return false };
        let done = std::fs::read_to_string(marker).is_ok_and(|v| v.trim() == env!("CARGO_PKG_VERSION"));
        !done && model.parent().is_some_and(|d| !specialized_models(d).is_empty())
    }
    #[cfg(not(all(windows, feature = "tensorrt")))]
    false
}

/// `cameo warm-up`.
fn warm_up(args: &MatteArgs) -> anyhow::Result<()> {
    let matte = args.resolve(&Settings::load());
    let dir = matte.model.parent().context("no models folder")?;
    let models = specialized_models(dir);
    anyhow::ensure!(!models.is_empty(), "no models made for one size in {}", dir.display());
    let count = models.len();
    for (i, model) in models.into_iter().enumerate() {
        let name = model.file_name().unwrap_or_default().to_string_lossy().to_string();
        // "==> [1/2] ...": the launcher shows how far along it is.
        let size = name.strip_prefix("rvm_mobilenetv3_").and_then(|n| n.split('_').next()).unwrap_or(&name);
        println!("==> [{}/{count}] Getting the model for {size} ready", i + 1);
        let started = Instant::now();
        match rvm(&Matte { kind: MatteKind::Rvm, model: model.clone(), ..matte.clone() }) {
            Ok(m) => println!("{}: {} ({:.0} s)", name, m.describe(), started.elapsed().as_secs_f64()),
            // Playback will use something else for it; nothing to get ready.
            Err(e) => println!("{name}: {e:#}"),
        }
    }
    if let Some(marker) = warm_up_marker(&matte.model) {
        let _ = std::fs::write(marker, env!("CARGO_PKG_VERSION"));
    }
    Ok(())
}

/// The matter for live matting, or for `matanyone2` the one that seeds each run.
fn build_matter(args: &Matte) -> anyhow::Result<Box<dyn Matter>> {
    Ok(match args.kind {
        MatteKind::None => Box::new(cameo_matte::Passthrough),
        MatteKind::Chroma => Box::new(cameo_matte::ChromaKey::new(parse_hex_rgb(&args.key)?)),
        MatteKind::Rvm | MatteKind::Matanyone2 => rvm(args)?,
    })
}

#[cfg(feature = "onnx")]
/// Where RVM's accelerators keep what they build: next to the model if they did before
/// (so older installs don't build it all again), else in the data folder, as a Store
/// install's own folder can't be written to.
fn rvm_cache_dir(model: &Path) -> Option<PathBuf> {
    let beside = model.parent()?;
    if ["trt-cache", "coreml-cache"].iter().any(|d| beside.join(d).is_dir()) {
        return Some(beside.to_path_buf());
    }
    Some(settings::data_dir().join("model-cache"))
}

fn rvm(args: &Matte) -> anyhow::Result<Box<dyn Matter>> {
    use cameo_matte::{Accelerator, Rvm, RvmOptions};
    let accelerator = match args.accel {
        Accel::Auto => Accelerator::Auto,
        Accel::Cpu => Accelerator::Cpu,
        Accel::Cuda => Accelerator::Cuda,
        Accel::Tensorrt => Accelerator::TensorRt,
        Accel::Coreml => Accelerator::CoreMl,
        Accel::Directml => Accelerator::DirectMl,
    };
    let opts = RvmOptions {
        accelerator,
        downsample_ratio: args.ratio,
        cache_dir: rvm_cache_dir(&args.model),
        ..Default::default()
    };
    match Rvm::load(&args.model, opts.clone()) {
        Ok(rvm) => Ok(Box::new(rvm)),
        // For MatAnyone 2, RVM only finds the subject in one frame per run, so any
        // accelerator will do.
        Err(e) if args.kind == MatteKind::Matanyone2 && accelerator != Accelerator::Auto => {
            log::warn!("{e:#}; finding the subject for MatAnyone 2 with the automatic accelerator instead");
            Ok(Box::new(Rvm::load(&args.model, RvmOptions { accelerator: Accelerator::Auto, ..opts })?))
        }
        Err(e) => Err(e.into()),
    }
}

#[cfg(not(feature = "onnx"))]
fn rvm(_: &Matte) -> anyhow::Result<Box<dyn Matter>> {
    bail!("this build has no ONNX support; rebuild with `--features onnx` or use `--matte chroma`")
}

/// Where to start `video`: at `start` if that's given (more than 0), or else at its loop's
/// start, if it has one.
fn begin_at(start: f64, video: &Path) -> f64 {
    if start > 0.0 { start } else { loops::get(video).map_or(0.0, |l| l.start) }
}

/// How to open a video.
struct OpenOptions<'a> {
    matte: &'a Matte,
    width: Option<u32>,
    /// Make frames exactly this size (to match the window, for later playlist items).
    size: Option<(u32, u32)>,
    /// Seconds in.
    start: f64,
    /// A matter to reuse (from the last video), instead of loading a new one.
    matter: Option<Box<dyn Matter>>,
    /// The overlay estimates edge colours on the GPU, so the frames needn't come with them.
    gpu_edges: bool,
    hwdec: HwDecode,
}

/// The settings' choice of hardware decoding.
fn hwdec(settings: &Settings) -> HwDecode {
    settings.hwdec.parse().unwrap_or_else(|e| {
        log::warn!("ignoring hwdec = {:?} in the settings: {e}", settings.hwdec);
        HwDecode::Auto
    })
}

/// Opens the video with the configured matting.
fn open(video: &Path, o: OpenOptions) -> anyhow::Result<Box<dyn Provider>> {
    let mut decode = DecodeOptions { width: o.width, size: o.size, hwdec: o.hwdec, ..Default::default() };
    let probe = cameo_decode::probe_video(video, &decode).with_context(|| format!("opening {}", video.display()))?;
    let info = probe.info;
    decode.start_frame = (o.start * info.fps).round() as u64;
    if let Some(n) = info.frames {
        decode.start_frame = decode.start_frame.min(n.saturating_sub(1));
    }
    let own_alpha = probe.has_alpha;
    // When playing (the overlay does the edges), looping back to the start shouldn't stall.
    decode.loop_ahead = o.gpu_edges;
    // A video with its own transparency (one Cameo saved, say) needs no matting.
    if own_alpha && o.matte.kind != MatteKind::None && !o.matte.chosen {
        log::info!("{} has its own transparency: playing it as it is, without matting", video.display());
        let source = FfmpegSource::open(video, decode)?;
        return Ok(Box::new(player::Live::passthrough(source, o.matter)));
    }
    if o.matte.kind == MatteKind::Matanyone2
        && let Some(mut opts) = buffer_options(o.matte)
    {
        opts.gpu_edges = o.gpu_edges;
        // RVM only finds the subject where a run of matting starts (at any size: see
        // `seed_mask`), so it's loaded then, not at all for a video matted already.
        let seed: Box<dyn Matter> = match o.matter {
            Some(m) => m,
            None => Box::new(LazyMatter::new(o.matte.clone())),
        };
        // Recovering, RVM watches too, on small frames: one of its own, as its state is for
        // their size.
        let watch: Option<Box<dyn Matter>> =
            opts.worker.recover.then(|| Box::new(LazyMatter::new(o.matte.clone())) as Box<dyn Matter>);
        return Ok(Box::new(buffered::Buffered::new(video, decode, seed, watch, opts)?));
    }
    let specialized = model_for(o.matte, info.width, info.height);
    let wanted = specialized.as_deref().unwrap_or(&o.matte.model);
    let matter = match o.matter.filter(|m| m.model().is_none_or(|p| p == wanted)) {
        Some(mut m) => {
            m.reset();
            m
        }
        None => match specialized {
            Some(model) => {
                log::info!("matting with {}, made for {}x{}", model.display(), info.width, info.height);
                build_matter(&Matte { model, ..o.matte.clone() }).or_else(|e| {
                    log::warn!("{e:#}; using {} instead", o.matte.model.display());
                    build_matter(o.matte)
                })?
            }
            None => build_matter(o.matte)?,
        },
    };
    // Models specialized to one resolution get frames of exactly that size (letterboxed).
    decode.size = matter.fixed_size().or(o.size);
    // RVM on CUDA takes NVDEC's frames where they are, and others as YUV, a third the size.
    if matter.takes_yuv() {
        decode.yuv = true;
        decode.cuda = true;
    }
    if o.matte.kind == MatteKind::Matanyone2 {
        // RVM still plays it, without the wait: better than nothing on screen.
        log::warn!("MatAnyone 2 isn't set up (run `cameo setup-matanyone2`, or Set up in the launcher); using RVM");
    }
    let source = FfmpegSource::open(video, decode)?;
    Ok(Box::new(player::Live::new(source, matter)))
}

/// How to run MatAnyone 2; `None` if it isn't set up.
fn buffer_options(args: &Matte) -> Option<buffered::BufferOptions> {
    let env = ma2::locate(args.ma2_python.as_deref(), args.ma2_source.as_deref())?;
    let cache_root = args.cache_dir.clone().unwrap_or_else(buffered::default_cache_root);
    Some(buffered::BufferOptions {
        worker: buffered::WorkerConfig {
            python: env.python,
            source: env.source,
            hf_home: env.hf_home,
            max_size: args.ma2_size,
            memory: args.ma2_memory,
            recover: args.ma2_recover,
            script_dir: cache_root.join("worker"),
            script: None,
        },
        cache_root,
        cache_limit: (args.cache_limit_gb > 0.0).then_some((args.cache_limit_gb * 1e9) as u64),
        max_wait: args.buffer_max.map(Duration::from_secs_f64),
        half_rate: args.ma2_half_rate,
        gpu_edges: false,
    })
}

/// Runs cameo with the command line `args` (without the program name). `gui` is set for
/// `cameow`, which has no console: it logs to a file and shows errors in a dialog.
pub fn main(args: Vec<OsString>, gui: bool) -> std::process::ExitCode {
    // Read before parsing, so parsing itself can log.
    let debug = args.iter().any(|a| a == "--debug") || settings::Settings::load().debug_log;
    init_logging(gui, debug);
    #[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
    add_gpu_runtime_to_path();
    add_ffmpeg_to_path();
    let result = match parse(args) {
        Ok(cmd) => run(cmd),
        Err(e) if gui && e.use_stderr() => Err(anyhow::anyhow!("{e}")),
        Err(e) => e.exit(),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            log::error!("{e:#}");
            if gui {
                show_error(&format!("{e:#}"));
            }
            std::process::ExitCode::FAILURE
        }
    }
}

/// Reads the command line; no arguments means the launcher.
fn parse(mut args: Vec<OsString>) -> Result<Command, clap::Error> {
    if args.is_empty() {
        return Ok(Command::Launch);
    }
    // `cameo VIDEO...` (from "Open with", or dropping files on the executable) plays them.
    let first = args[0].to_string_lossy();
    let known = first == "help" || <Cli as clap::CommandFactory>::command().find_subcommand(first.as_ref()).is_some();
    let is_flag = first.starts_with('-');
    let meta = ["-h", "--help", "-V", "--version"].contains(&first.as_ref());
    if !known && !meta && (!is_flag || args.len() > 1) {
        args.insert(0, "play".into());
    }
    args.insert(0, "cameo".into());
    Cli::try_parse_from(args).map(|c| c.command)
}

fn run(command: Command) -> anyhow::Result<()> {
    match command {
        Command::Play(args) => play(args),
        Command::Launch => launcher::run(),
        Command::Install => install::install(),
        Command::Uninstall => install::uninstall(),
        Command::SetupMatanyone2 { dest, tensorrt } => ma2::setup(dest.as_deref(), tensorrt),
        Command::Bench(args) => bench(args),
        Command::WarmUp(args) => warm_up(&args),
        Command::Render(args) => render(args),
        Command::Prepare(args) => prepare(args),
        #[cfg(not(feature = "store"))]
        Command::Download { urls, output } => ytdlp::download_command(&urls, output),
    }
}

fn init_logging(gui: bool, debug: bool) {
    // Detail from cameo itself (and the helpers' messages), only warnings from its
    // libraries (ONNX Runtime, wgpu, egui), which say a lot at info. ("cameo" covers its
    // crates too: cameo_decode and so on.) RUST_LOG still overrides it.
    // ONNX Runtime's warnings (nodes left on the CPU, copies added) come every time a
    // model loads and are harmless, so only with --debug.
    let default = if debug { "warn,cameo=debug" } else { "warn,ort=error,cameo=info" };
    let mut builder = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default));
    if gui {
        // No console: append to a log file instead.
        let path = settings::config_dir().join("cameo.log");
        let _ = std::fs::create_dir_all(settings::config_dir());
        // Start afresh when it gets big.
        if std::fs::metadata(&path).is_ok_and(|m| m.len() > 4 << 20) {
            let _ = std::fs::remove_file(&path);
        }
        if let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            builder.target(env_logger::Target::Pipe(Box::new(file)));
        }
    }
    builder.init();
}

/// A message box (or stderr, where there's no way to show one).
fn show_error(message: &str) {
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("Cameo")
        .set_description(message)
        .set_buttons(rfd::MessageButtons::Ok)
        .show();
}

/// The folder with the NVIDIA DLLs from scripts/fetch-gpu-runtime.ps1: `$CAMEO_GPU_RUNTIME`,
/// then `gpu-runtime` in the current directory or next to the executable, then in the data
/// folder (where the launcher's "Get NVIDIA libraries" puts it).
#[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
fn gpu_runtime_dir() -> Option<PathBuf> {
    let candidates = [
        std::env::var_os("CAMEO_GPU_RUNTIME").map(PathBuf::from),
        Some(find_resource(Path::new("gpu-runtime"))),
        Some(settings::data_dir().join("gpu-runtime")),
    ];
    // The script fetches this one last, so it's there only once the rest are.
    candidates.into_iter().flatten().find(|d| d.join("cudart64_13.dll").exists())
}

/// Whether to offer to get the NVIDIA libraries: a Windows build with CUDA, on a PC with an
/// NVIDIA driver (its nvcuda.dll), that doesn't have them yet.
pub(crate) fn gpu_runtime_missing() -> bool {
    #[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
    {
        let system = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        system.join(r"System32\nvcuda.dll").exists() && gpu_runtime_dir().is_none()
    }
    #[cfg(not(all(windows, any(feature = "cuda", feature = "tensorrt"))))]
    false
}

/// Where the launcher puts the NVIDIA libraries.
pub(crate) fn gpu_runtime_default_dir() -> PathBuf {
    settings::data_dir().join("gpu-runtime")
}

/// The command that downloads the NVIDIA libraries into [`gpu_runtime_default_dir`],
/// writing scripts/fetch-gpu-runtime.ps1 out first.
pub(crate) fn fetch_gpu_runtime_command() -> anyhow::Result<std::process::Command> {
    const SCRIPT: &str = include_str!("../../scripts/fetch-gpu-runtime.ps1");
    let dir = settings::data_dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("making {}", dir.display()))?;
    let script = dir.join("fetch-gpu-runtime.ps1");
    std::fs::write(&script, SCRIPT).with_context(|| format!("writing {}", script.display()))?;
    let mut c = std::process::Command::new("powershell");
    c.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-Dest")
        .arg(gpu_runtime_default_dir());
    Ok(c)
}

/// Puts the NVIDIA DLLs on PATH (see [`gpu_runtime_dir`]), so the CUDA and TensorRT
/// providers can load them.
#[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
fn add_gpu_runtime_to_path() {
    let Some(dir) = gpu_runtime_dir() else {
        log::debug!("no gpu-runtime folder found; relying on PATH for the NVIDIA DLLs");
        return;
    };
    log::info!("using NVIDIA runtime from {}", dir.display());
    if install::packaged() {
        log::debug!("a Store install: loading the NVIDIA runtime itself");
        load_gpu_runtime(&dir);
    }
    prepend_to_path(dir);
}

/// A Store install doesn't look on PATH for DLLs, only in its own folder and Windows'. So
/// the gpu-runtime folder is added to where DLLs are looked for by name (the cuDNN and
/// TensorRT parts loaded later), and the libraries the CUDA and TensorRT providers link to
/// are loaded now, from there: Windows then uses those.
#[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
fn load_gpu_runtime(dir: &Path) {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetDefaultDllDirectories(flags: u32) -> i32;
        fn AddDllDirectory(dir: *const u16) -> *mut c_void;
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    }
    // The application's folder, System32 and the folders added with AddDllDirectory.
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x1000;
    // And the folder of the DLL being loaded, for what it links to.
    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
    let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>();
    let dir_w = wide(dir);
    // SAFETY: `dir_w` is a NUL-terminated path that outlives the calls.
    unsafe {
        if SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) == 0 || AddDllDirectory(dir_w.as_ptr()).is_null()
        {
            log::warn!("couldn't add {} to where DLLs are found: {}", dir.display(), std::io::Error::last_os_error());
        }
    }
    let names = [
        "cudart64_13.dll",
        "cublasLt64_13.dll",
        "cublas64_13.dll",
        "cufft64_12.dll",
        "curand64_10.dll",
        "nvrtc64_130_0.dll",
        "cudnn64_9.dll",
        #[cfg(feature = "tensorrt")]
        "nvinfer_10.dll",
        #[cfg(feature = "tensorrt")]
        "nvinfer_plugin_10.dll",
        #[cfg(feature = "tensorrt")]
        "nvonnxparser_10.dll",
    ];
    for name in names {
        let path = dir.join(name);
        if !path.exists() {
            continue;
        }
        let path_w = wide(&path);
        // SAFETY: as above; the module stays loaded for the life of the process.
        let module = unsafe {
            LoadLibraryExW(
                path_w.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        if module.is_null() {
            log::warn!("couldn't load {}: {}", path.display(), std::io::Error::last_os_error());
        } else {
            log::debug!("loaded {name}");
        }
    }
}

/// Uses ffmpeg from an `ffmpeg` folder next to cameo (or its `bin` folder), if there is one.
/// On macOS, also Homebrew's, which isn't on the PATH of apps opened from Finder.
fn add_ffmpeg_to_path() {
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let dir = find_resource(Path::new("ffmpeg"));
    if let Some(dir) = [dir.join("bin"), dir].into_iter().find(|d| d.join(exe).is_file()) {
        log::debug!("using ffmpeg from {}", dir.display());
        prepend_to_path(dir);
        return;
    }
    if cfg!(target_os = "macos") {
        let path = std::env::var_os("PATH").unwrap_or_default();
        if !std::env::split_paths(&path).any(|d| d.join(exe).is_file())
            && let Some(dir) =
                ["/opt/homebrew/bin", "/usr/local/bin"].map(PathBuf::from).into_iter().find(|d| d.join(exe).is_file())
        {
            log::debug!("using ffmpeg from {}", dir.display());
            let mut paths: Vec<PathBuf> = std::env::split_paths(&path).collect();
            paths.push(dir);
            if let Ok(path) = std::env::join_paths(paths) {
                // SAFETY: called at the top of main, before any other threads exist.
                unsafe { std::env::set_var("PATH", path) };
            }
        }
    }
}

fn prepend_to_path(dir: PathBuf) {
    let dir = std::path::absolute(&dir).unwrap_or(dir);
    let mut paths = vec![dir];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
    if let Ok(path) = std::env::join_paths(paths) {
        // SAFETY: called at the top of main, before any other threads exist.
        unsafe { std::env::set_var("PATH", path) };
    }
}

fn play(args: PlayArgs) -> anyhow::Result<()> {
    let settings = Settings::load();
    let mut videos = args.videos.clone();
    let mut later = None;
    if args.enqueue {
        match instance::claim(&videos) {
            instance::Claim::Handed => return Ok(()),
            instance::Claim::First(v) => {
                // Explorer starts one instance per selected file, in no useful order.
                let others = v.gather(Duration::from_millis(700));
                if !others.is_empty() {
                    videos.extend(others);
                    playlist::sort_by_name(&mut videos);
                }
                later = Some(v);
            }
            instance::Claim::Alone => {}
        }
    }
    // This one plays: what it's playing goes once it stops.
    let _now_playing = now_playing::ClearOnDrop;
    let mut items = playlist::expand(&videos)?;
    let matte = args.matte.resolve(&settings);
    let start = args.start.unwrap_or(0.0);
    let hwdec = args.hwdec.clone().unwrap_or_else(|| hwdec(&settings));

    // Open the first video that works: its size is the window's.
    let mut failures = 0;
    let (mut index, provider) = loop {
        let Some(video) = items.get(failures) else {
            bail!("couldn't play any of the {} videos", items.len());
        };
        let opts = OpenOptions {
            matte: &matte,
            width: args.width,
            size: None,
            start: begin_at(start, video),
            matter: None,
            gpu_edges: true,
            hwdec: hwdec.clone(),
        };
        now_playing::opening(video, failures + 1, items.len());
        match open(video, opts) {
            Ok(p) => break (failures, p),
            Err(e) if items.len() > 1 => {
                log::error!("skipping {}: {e:#}", video.display());
                failures += 1;
            }
            Err(e) => return Err(e),
        }
    };
    let info = provider.info();
    let mut size = (info.width, info.height);

    let overlay = Overlay::new()?;
    let handle = overlay.handle();
    let (controls, control_rx) = std::sync::mpsc::channel();
    // Videos opened while playing, until the worker takes them.
    let added = Arc::new(std::sync::Mutex::new(Vec::new()));
    if let Some(later) = later {
        let (added, controls) = (added.clone(), controls.clone());
        later.forward(move |videos| match playlist::expand(&videos) {
            Ok(v) => {
                added.lock().unwrap().extend(v);
                let _ = controls.send(player::Input::Added);
            }
            Err(e) => log::error!("{e:#}"),
        });
    }

    let looping = if args.looping {
        true
    } else if args.no_loop {
        false
    } else {
        settings.looping
    };
    let mut session = Session {
        volume: args.volume.map_or(settings.volume, |v| v as f32 / 100.0),
        muted: args.mute || (settings.muted && args.volume.is_none()),
        looping,
        scale: None,
        placed: None,
        index,
        items: items.len(),
        title: String::new(),
        video: PathBuf::new(),
        span: None,
        loop_quiet: settings.loop_quiet,
        loop_fade: settings.loop_fade,
        on_change: Box::new(|_| {}),
        on_loop: Box::new(loops::set),
    };
    let saver = Saver::default();
    session.on_change = Box::new(saver.clone().into_callback());

    // Decoding, matting and pacing run on their own thread; the window owns the main one.
    let worker = std::thread::spawn(move || -> anyhow::Result<()> {
        let mut provider = Some(provider);
        let mut start = start;
        let mut matter: Option<Box<dyn Matter>> = None;
        // Videos in a row that failed to open or play; stop when they all have.
        let mut failed = 0;
        let result = loop {
            session.index = index;
            session.title = items[index].file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let video = items[index].clone();
            session.video = video.clone();
            session.span = loops::get(&video);
            let video = &video;
            let begin = begin_at(start, video);
            let opened = match provider.take() {
                Some(p) => Ok(p),
                None => {
                    // Each at its own size (so it's matted as Matte ahead does, and as
                    // it would play on its own): the overlay gets ready for it first.
                    // Models made for one size take frames of that size, whatever the video's.
                    // (Unless the model is picked for each video's size.)
                    let fixed = matter
                        .as_ref()
                        .and_then(|m| m.fixed_size())
                        .filter(|_| matte.kind != MatteKind::Matanyone2 && !matte.auto_model);
                    let decode = cameo_decode::DecodeOptions { width: args.width, ..Default::default() };
                    let next = match fixed {
                        Some(_) => None,
                        None => cameo_decode::probe_video(video, &decode).ok().map(|p| p.info),
                    };
                    if let Some(next) = next
                        && (next.width, next.height) != size
                    {
                        handle.video(next);
                        size = (next.width, next.height);
                    }
                    let opts = OpenOptions {
                        matte: &matte,
                        width: args.width,
                        size: fixed.or(Some(size)),
                        start: begin,
                        matter: matter.take(),
                        gpu_edges: true,
                        hwdec: hwdec.clone(),
                    };
                    now_playing::opening(video, index + 1, items.len());
                    open(video, opts).inspect(|p| {
                        // In case the frames aren't the size probing said.
                        let info = p.info();
                        if (info.width, info.height) != size {
                            handle.video(info);
                            size = (info.width, info.height);
                        }
                    })
                }
            };
            let outcome = opened.and_then(|mut p| {
                log::info!("playing {} ({} of {})", video.display(), index + 1, items.len());
                let audio =
                    cameo_audio::Audio::open(video, None, begin, session.volume, session.muted).unwrap_or_else(|e| {
                        log::warn!("playing without sound: {e:#}");
                        None
                    });
                let outcome = player::run(&mut p, audio, &control_rx, &handle, &mut session);
                matter = p.take_matter();
                outcome
            });
            start = 0.0;
            let outcome = match outcome {
                Ok(o) => {
                    failed = 0;
                    o
                }
                Err(e) if items.len() > 1 => {
                    log::error!("skipping {}: {e:#}", video.display());
                    failed += 1;
                    if failed >= items.len() {
                        break Err(e.context("no video in the playlist would play"));
                    }
                    Outcome::Next
                }
                Err(e) => break Err(e),
            };
            let n = items.len();
            index = match outcome {
                Outcome::Closed => break Ok(()),
                Outcome::Added => {
                    let new = std::mem::take(&mut *added.lock().unwrap());
                    log::info!("added {} video(s) to the playlist", new.len());
                    items.extend(new);
                    session.items = items.len();
                    if n < items.len() { n } else { index }
                }
                Outcome::Ended | Outcome::Next if index + 1 < n => index + 1,
                Outcome::Ended | Outcome::Next if session.looping => 0,
                Outcome::Ended | Outcome::Next => break Ok(()),
                Outcome::Previous if index > 0 => index - 1,
                Outcome::Previous => n - 1,
            };
        };
        saver.flush(&session);
        handle.finish();
        result
    });

    let opts = OverlayOptions {
        click_through: !args.interactive && settings.click_through,
        scale: args.scale.unwrap_or(settings.scale),
        position: args.pos,
        opacity: args.opacity.unwrap_or(settings.opacity),
        sharpen: args.sharpen.unwrap_or(settings.sharpen),
        hotkey: Some(args.hotkey.unwrap_or(settings.hotkey))
            .filter(|h| !h.is_empty() && !h.eq_ignore_ascii_case("none")),
        // Where the user left it, unless told where to stand it this time.
        stand_at: settings.placed.filter(|_| args.stand.is_none() && args.screen.is_none()).map(|[x, y]| (x, y)),
        stand: match args.stand {
            Some(s) => s,
            None => settings.stand.parse().unwrap_or_else(|e| {
                log::warn!("ignoring stand = {:?} in the settings: {e}", settings.stand);
                Stand::default()
            }),
        },
        screen: match args.screen {
            Some(s) => s,
            None => settings.screen.parse().unwrap_or_else(|e| {
                log::warn!("ignoring screen = {:?} in the settings: {e}", settings.screen);
                OnScreen::default()
            }),
        },
        nobody_sign: settings.nobody_sign,
        edges: cameo_overlay::EdgeOptions {
            cleanup: args.edge_cleanup.unwrap_or(settings.edge_cleanup).clamp(0.0, 1.0),
            softness: args.edge_softness.unwrap_or(settings.edge_softness).clamp(-1.0, 1.0),
        },
        shadow: cameo_overlay::ShadowOptions {
            style: match args.shadow {
                Some(s) => s,
                None => settings.shadow.parse().unwrap_or_else(|e| {
                    log::warn!("ignoring shadow = {:?} in the settings: {e}", settings.shadow);
                    Default::default()
                }),
            },
            strength: args.shadow_strength.unwrap_or(settings.shadow_strength).clamp(0.0, 1.0),
            softness: args.shadow_softness.unwrap_or(settings.shadow_softness).clamp(0.0, 1.0),
            angle: args.shadow_angle.unwrap_or(settings.shadow_angle),
            distance: args.shadow_distance.unwrap_or(settings.shadow_distance).clamp(0.0, 0.5),
        },
        snapshot_dir: Some(
            args.snapshot_dir.clone().or(settings.snapshot_dir.clone()).unwrap_or_else(settings::default_snapshot_dir),
        ),
    };
    log::info!(
        "click the subject (or press the hotkey) for controls: Space pause, Left/Right seek 5 s \
         (Shift: 30 s), 0-9 jump, the wheel volume, Up/Down size, M mute, R repeat, N/P next/previous, \
         S screengrab, ? all controls, Esc unfocus, Q quit; double-click the subject for the seek bar"
    );
    let ui = overlay.run(info, opts, move |c| {
        let _ = controls.send(player::Input::Control(c));
    });
    let work = worker.join().map_err(|_| anyhow::anyhow!("worker thread panicked"))?;
    ui.and(work)
}

/// Saves volume, mute and repeat as they change, but at most twice a second (dragging the
/// volume changes it many times); [`Saver::flush`] saves the last change.
#[derive(Clone, Default)]
struct Saver {
    pending: Arc<AtomicBool>,
}

impl Saver {
    const EVERY: Duration = Duration::from_millis(500);

    fn into_callback(self) -> impl FnMut(&Session) + Send {
        let mut last: Option<Instant> = None;
        move |s: &Session| {
            if last.is_some_and(|t| t.elapsed() < Self::EVERY) {
                self.pending.store(true, Ordering::Relaxed);
                return;
            }
            last = Some(Instant::now());
            self.pending.store(false, Ordering::Relaxed);
            save_session(s);
        }
    }

    fn flush(&self, s: &Session) {
        if self.pending.swap(false, Ordering::Relaxed) {
            save_session(s);
        }
    }
}

fn save_session(s: &Session) {
    let (volume, muted, looping, scale, placed) = (s.volume, s.muted, s.looping, s.scale, s.placed);
    Settings::update(|saved| {
        saved.volume = volume;
        saved.muted = muted;
        saved.looping = looping;
        if let Some(scale) = scale {
            saved.scale = scale;
        }
        if let Some((x, y)) = placed {
            saved.placed = Some([x, y]);
        }
    });
}

/// Waits until `provider` has frame `index` (for offline use of a buffered matte).
/// A parser for a number from `min` to 1.
fn unit(min: f32) -> impl Fn(&str) -> Result<f32, String> + Clone {
    move |s| match s.trim().parse::<f32>() {
        Ok(v) if (min..=1.0).contains(&v) => Ok(v),
        _ => Err(format!("expected a number from {min} to 1")),
    }
}

fn wait_ready(provider: &mut dyn Provider, index: u64) -> anyhow::Result<()> {
    while let Readiness::Buffering(_) = provider.readiness(index, false)? {
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

impl Input {
    /// With `gpu_edges`, edge colours are left to the overlay, as when playing.
    fn open(&self, matte: &Matte, gpu_edges: bool) -> anyhow::Result<Box<dyn Provider>> {
        // Not RVM instead, as playback does: that wouldn't be what was asked for.
        if matte.kind == MatteKind::Matanyone2 && buffer_options(matte).is_none() {
            bail!("MatAnyone 2 isn't set up: run `cameo setup-matanyone2` (or give --ma2-python)");
        }
        let hwdec = self.hwdec.clone().unwrap_or_else(|| hwdec(&Settings::load()));
        open(
            &self.video,
            OpenOptions { matte, width: self.width, size: None, start: 0.0, matter: None, gpu_edges, hwdec },
        )
    }
}

fn bench(args: BenchArgs) -> anyhow::Result<()> {
    let mut matte = args.input.matte.resolve(&Settings::load());
    if let MatteKind::Matanyone2 = matte.kind {
        return bench_buffered(args, &matte);
    }
    // The model playing would pick.
    let probe = DecodeOptions { width: args.input.width, ..Default::default() };
    if let Ok(p) = cameo_decode::probe_video(&args.input.video, &probe)
        && let Some(model) = model_for(&matte, p.info.width, p.info.height)
    {
        log::info!("matting with {}, made for {}x{}", model.display(), p.info.width, p.info.height);
        matte.model = model;
    }
    let matter = build_matter(&matte)?;
    let decode = DecodeOptions {
        width: args.input.width,
        size: matter.fixed_size(),
        looping: true,
        hwdec: args.input.hwdec.clone().unwrap_or_else(|| hwdec(&Settings::load())),
        // As when playing (see `open`).
        yuv: matter.takes_yuv(),
        cuda: matter.takes_yuv(),
        ..Default::default()
    };
    let mut source = FfmpegSource::open(&args.input.video, decode)?;
    let mut matter = matter;
    let StreamInfo { width, height, fps, .. } = source.info();
    let (mut decode, mut matte, mut n) = (Duration::ZERO, Duration::ZERO, 0u64);
    // The first frame includes one-off setup (e.g. TensorRT engine build), so time it separately.
    let mut warmup = None;
    while n < args.frames + 1 {
        let t0 = Instant::now();
        let Some(mut frame) = source.next_frame()? else { break };
        let t1 = Instant::now();
        matter.process(&mut frame)?;
        let t2 = Instant::now();
        if warmup.is_none() {
            warmup = Some(t2 - t0);
        } else {
            decode += t1 - t0;
            matte += t2 - t1;
        }
        n += 1;
    }
    let n = n.saturating_sub(1).max(1) as f64;
    let ms = |d: Duration| d.as_secs_f64() * 1000.0 / n;
    println!("{width}x{height} source @ {fps:.2} fps, matte={}, {} frames", matter.name(), n as u64);
    println!("first frame (warm-up): {:.1} ms", warmup.unwrap_or_default().as_secs_f64() * 1000.0);
    println!("decode: {:.2} ms/frame", ms(decode));
    println!("matte:  {:.2} ms/frame", ms(matte));
    if let Some(report) = matter.timing_report() {
        println!("{report}");
    }
    println!(
        "total:  {:.1} fps ({})",
        1000.0 / (ms(decode) + ms(matte)),
        if 1000.0 / (ms(decode) + ms(matte)) >= fps { "real-time" } else { "slower than real-time" }
    );
    Ok(())
}

/// Throughput of the buffered matte: mattes `--frames` frames from the start into the cache.
fn bench_buffered(args: BenchArgs, matte: &Matte) -> anyhow::Result<()> {
    // As when playing: the overlay does the edge colours.
    let mut provider = args.input.open(matte, true)?;
    let info = provider.info();
    let n = info.frames.map_or(args.frames, |t| t.min(args.frames));
    let start = Instant::now();
    wait_ready(provider.as_mut(), 0)?;
    let first = start.elapsed();
    wait_ready(provider.as_mut(), n.saturating_sub(1))?;
    let all = start.elapsed();
    println!("{}x{} source @ {:.2} fps, matte=matanyone2, {n} frames", info.width, info.height, info.fps);
    if all < Duration::from_secs(2) && (all - first) * 100 < Duration::from_secs(n.max(1)) {
        // Faster than any model: it was all in the cache already.
        println!("matting: already matted (in the cache); use another --cache-dir to time it");
    } else {
        println!("start-up and first frame: {:.1} s", first.as_secs_f64());
        let fps = (n.saturating_sub(1)) as f64 / (all - first).as_secs_f64().max(1e-9);
        println!(
            "matting: {fps:.1} fps ({})",
            if fps >= info.fps { "real-time" } else { "slower than real-time: playback buffers" }
        );
    }
    // Then what playing those frames back costs, as fast as it goes.
    provider.seek(0)?;
    let t = Instant::now();
    let mut played = 0u64;
    while played < n {
        let Some(_) = provider.next()? else { break };
        played += 1;
    }
    let per = t.elapsed().as_secs_f64() * 1000.0 / played.max(1) as f64;
    if let Some(report) = provider.timing_report() {
        println!("{report}");
    }
    println!(
        "playback: {:.0} fps at most ({})",
        1000.0 / per,
        if 1000.0 / per >= info.fps { "keeps up" } else { "too slow: frames are dropped" }
    );
    Ok(())
}

fn prepare(args: PrepareArgs) -> anyhow::Result<()> {
    use std::io::Write;
    if args.matte.matte.is_some_and(|m| m != MatteKind::Matanyone2) {
        bail!("only MatAnyone 2 is matted ahead: the others are quick enough to do while playing");
    }
    let mut matte = args.matte.resolve(&Settings::load());
    matte.kind = MatteKind::Matanyone2;
    if buffer_options(&matte).is_none() {
        bail!("MatAnyone 2 isn't set up: run `cameo setup-matanyone2` (or give --ma2-python)");
    }
    let videos = playlist::expand(&args.videos)?;
    anyhow::ensure!(!videos.is_empty(), "no videos there");
    let mut failed = 0;
    for (i, video) in videos.iter().enumerate() {
        if args.progress {
            println!("video {} {}", i + 1, videos.len());
            let _ = std::io::stdout().flush();
        }
        let start = Instant::now();
        let result = (|| -> anyhow::Result<()> {
            // As playing would, so it's the same matte: only its loop, for one on a loop.
            let span = loops::get(video);
            let opts = OpenOptions {
                matte: &matte,
                width: args.width,
                size: None,
                start: span.map_or(0.0, |l| l.start),
                matter: None,
                gpu_edges: true,
                hwdec: hwdec(&Settings::load()),
            };
            let mut provider = open(video, opts)?;
            if let Some(l) = span {
                provider.set_loop(Some(l.frames(provider.info().fps)));
            }
            let mut last = None;
            loop {
                let Some(p) = provider.prepared()? else {
                    log::info!("{}: has its own transparency; nothing to do", video.display());
                    return Ok(());
                };
                if args.progress && last != Some(p) {
                    println!("progress {} {}", p.frames, p.total.unwrap_or(0));
                    let _ = std::io::stdout().flush();
                    last = Some(p);
                }
                if p.done {
                    log::info!("{}: {} frames matted ({:.0?})", video.display(), p.frames, start.elapsed());
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        })();
        if let Err(e) = result {
            // The rest may be fine.
            log::error!("{}: {e:#}", video.display());
            failed += 1;
        }
    }
    anyhow::ensure!(failed == 0, "{failed} of {} videos couldn't be matted", videos.len());
    Ok(())
}

fn render(args: RenderArgs) -> anyhow::Result<()> {
    let mut provider = args.input.open(&args.input.matte.resolve(&Settings::load()), false)?;
    let info = provider.info();
    let output = args.output.clone().unwrap_or_else(|| default_render_output(&args.input.video, "webm"));
    let mut sink = export::Sink::create(&output, info, &args.input.video)?;
    let start = Instant::now();
    let total = info.frames.unwrap_or(0);
    let mut n = 0u64;
    loop {
        wait_ready(provider.as_mut(), n)?;
        let Some(frame) = provider.next()? else { break };
        anyhow::ensure!(!frame.rgba.is_empty(), "got a frame without its pixels");
        sink.write(&frame)?;
        n += 1;
        if args.progress && n.is_multiple_of(10) {
            use std::io::Write;
            println!("progress {n} {total}");
            let _ = std::io::stdout().flush();
        }
        if n.is_multiple_of(100) {
            log::info!("{n} frames ({:.1} fps)", n as f64 / start.elapsed().as_secs_f64());
        }
    }
    sink.finish()?;
    log::info!("wrote {n} frames to {} in {:.1?}", output.display(), start.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RVM on CUDA mattes the same whether frames come from NVDEC in CUDA memory (as YUV),
    /// or as RGBA from ffmpeg. Needs CAMEO_TEST_RGBA_MODEL, an RGBA-I/O model for 1920x1080.
    #[test]
    #[ignore]
    #[cfg(all(windows, feature = "cuda"))]
    fn yuv_and_rgba_frames_matte_alike() {
        use cameo_matte::{Accelerator, Rvm, RvmOptions};
        let model = std::env::var("CAMEO_TEST_RGBA_MODEL").expect("CAMEO_TEST_RGBA_MODEL");
        let dir = std::env::temp_dir().join(format!("cameo-yuv-rgba-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.mp4");
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=2"])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-colorspace", "bt709"])
            .arg(&clip)
            .status()
            .unwrap();
        assert!(made.success());
        let opts = RvmOptions { accelerator: Accelerator::Cuda, ..Default::default() };
        let mut runs = Vec::new();
        for yuv in [true, false] {
            // SAFETY: nothing else in this test process reads it meanwhile.
            unsafe {
                if yuv {
                    std::env::remove_var("CAMEO_RGBA_INPUT");
                } else {
                    std::env::set_var("CAMEO_RGBA_INPUT", "1");
                }
            }
            let mut rvm = Rvm::load(&model, opts.clone()).unwrap();
            assert_eq!(rvm.takes_yuv(), yuv);
            let hwdec = cameo_decode::HwDecode::Method("cuda".into());
            let decode = DecodeOptions { yuv, cuda: yuv, hwdec, ..Default::default() };
            let mut source = FfmpegSource::open(&clip, decode).unwrap();
            let mut frames = Vec::new();
            while let Some(mut frame) = source.next_frame().unwrap() {
                if yuv {
                    assert!(frame.yuv.as_ref().unwrap().cuda.is_some(), "not from NVDEC");
                }
                rvm.process(&mut frame).unwrap();
                frames.push(frame.rgba);
            }
            runs.push(frames);
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(runs[0].len(), 60);
        assert_eq!(runs[0].len(), runs[1].len());
        // ffmpeg converts colours a little differently (its chroma is bicubic, the GPU's
        // bilinear, as in the overlay), which shows at this pattern's sharp colour edges; the
        // matte should hardly change.
        let (mut sum, mut n, mut hist) = ([0u64; 4], 0u64, [0u64; 4]);
        for (a, b) in runs[0].iter().zip(&runs[1]) {
            for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
                for c in 0..4 {
                    let d = (x[c] as i32 - y[c] as i32).unsigned_abs();
                    sum[c] += d as u64;
                    if c == 3 {
                        hist[match d {
                            0..=1 => 0,
                            2..=8 => 1,
                            9..=64 => 2,
                            _ => 3,
                        }] += 1;
                    }
                }
                n += 1;
            }
        }
        let means = sum.map(|s| s as f64 / n as f64);
        eprintln!("mean difference per channel {means:.3?}; alpha off by <=1, <=8, <=64, more: {hist:?}");
        assert!(means[..3].iter().all(|m| *m < 4.0) && means[3] < 0.2, "{means:?}");
    }

    fn parse_strs(args: &[&str]) -> Result<Command, clap::Error> {
        parse(args.iter().map(OsString::from).collect())
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn picks_the_model_made_for_the_video_size() {
        let models = std::env::temp_dir().join(format!("cameo-models-test-{}", std::process::id()));
        std::fs::create_dir_all(&models).unwrap();
        for name in [
            "rvm_mobilenetv3_fp32.onnx",
            "rvm_mobilenetv3_1920x1080_r0.267_fp32.onnx",
            "rvm_mobilenetv3_1920x1080_r0.267_fp16_rgba.onnx",
            "rvm_mobilenetv3_1280x720_r0.4_fp16.onnx",
        ] {
            std::fs::write(models.join(name), b"").unwrap();
        }
        let Ok(Command::Play(p)) = parse_strs(&["a.mp4"]) else { panic!() };
        let mut matte = p.matte.resolve(&Settings::default());
        assert!(matte.auto_model);
        matte.model = models.join("rvm_mobilenetv3_fp32.onnx");
        let picked = model_for(&matte, 1920, 1080);
        assert_eq!(picked, Some(models.join("rvm_mobilenetv3_1920x1080_r0.267_fp16_rgba.onnx")));
        // Only fp16 RGBA ones, and only for exactly that size.
        assert_eq!(model_for(&matte, 1280, 720), None);
        assert_eq!(model_for(&matte, 1080, 1920), None);
        assert_eq!(model_for(&Matte { accel: Accel::Cpu, ..matte.clone() }, 1920, 1080), None);
        // A model asked for is used as it is.
        let Ok(Command::Play(p)) = parse_strs(&["--model", "mine.onnx", "a.mp4"]) else { panic!() };
        assert!(!p.matte.resolve(&Settings::default()).auto_model);
        std::fs::remove_dir_all(&models).unwrap();
    }

    #[test]
    fn bare_videos_play_and_nothing_launches() {
        assert!(matches!(parse_strs(&[]), Ok(Command::Launch)));
        let Ok(Command::Play(p)) = parse_strs(&["a.mp4", "b dir"]) else { panic!() };
        assert_eq!(p.videos, [PathBuf::from("a.mp4"), PathBuf::from("b dir")]);
        let Ok(Command::Play(p)) = parse_strs(&["--matte", "chroma", "--loop", "a.mp4"]) else { panic!() };
        assert_eq!(p.matte.matte, Some(MatteKind::Chroma));
        assert!(p.looping);
        // Settings fill in what isn't given.
        let s = Settings { matte: MatteKind::Matanyone2, ..Default::default() };
        assert_eq!(p.matte.resolve(&s).kind, MatteKind::Chroma);
        let Ok(Command::Play(p)) = parse_strs(&["play", "a.mp4"]) else { panic!() };
        assert_eq!(p.matte.resolve(&s).kind, MatteKind::Matanyone2);
        assert!(matches!(parse_strs(&["install"]), Ok(Command::Install)));
        assert!(matches!(
            parse_strs(&["setup-matanyone2"]),
            Ok(Command::SetupMatanyone2 { dest: None, tensorrt: false })
        ));
        assert!(parse_strs(&["--help"]).is_err()); // shows help
        assert!(parse_strs(&["play"]).is_err()); // needs a video
        let Ok(Command::Prepare(p)) = parse_strs(&["prepare", "dir", "--progress"]) else { panic!() };
        assert!(p.progress && p.videos == [PathBuf::from("dir")]);
    }
}
