use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use cameo_core::{FrameSource, Matter, StreamInfo};
use cameo_decode::{DecodeOptions, FfmpegSource};
use cameo_overlay::{Overlay, OverlayOptions, Stand};
use clap::{Args, Parser, Subcommand, ValueEnum};

mod buffered;
mod export;
mod player;

use player::{Provider, Readiness};

#[derive(Parser)]
#[command(version, about = "Play video with the background removed, floating on your desktop")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play a video as a transparent desktop overlay.
    Play(PlayArgs),
    /// Decode and matte as fast as possible, and report throughput. No window.
    Bench(BenchArgs),
    /// Matte a whole video offline and write a video with an alpha channel.
    Render(RenderArgs),
}

#[derive(Args)]
struct Input {
    /// Video file to read.
    video: PathBuf,
    /// Resize the video to this width before matting (keeps aspect ratio).
    #[arg(long)]
    width: Option<u32>,
    #[command(flatten)]
    matte: MatteArgs,
}

#[derive(Args)]
struct MatteArgs {
    /// How to separate the subject from the background.
    #[arg(long, value_enum, default_value_t = MatteKind::Rvm)]
    matte: MatteKind,
    /// ONNX model file for `--matte rvm`.
    #[arg(long, default_value = "models/rvm_mobilenetv3_fp32.onnx")]
    model: PathBuf,
    /// Inference accelerator for model-based matting. Falls back to CPU if unavailable.
    #[arg(long, value_enum, default_value_t = Accel::Auto)]
    accel: Accel,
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
    /// Python with PyTorch and MatAnyone 2 (see scripts/setup-matanyone2.*). Defaults to
    /// matanyone2-env/ in the current directory or next to cameo, then `python`.
    #[arg(long, env = "CAMEO_MA2_PYTHON")]
    ma2_python: Option<PathBuf>,
    /// MatAnyone 2 source checkout to import from (defaults to matanyone2-env/MatAnyone2).
    #[arg(long, env = "CAMEO_MA2_SOURCE")]
    ma2_source: Option<PathBuf>,
    /// Shorter side of the frames MatAnyone 2 sees. 720 is nearly as sharp as 1080 at
    /// three times the speed.
    #[arg(long, default_value_t = 720)]
    ma2_size: u32,
    /// Start playing after buffering this many seconds at most, even if playback will
    /// have to stop and buffer again later. By default it waits until it can play to the
    /// end without stopping.
    #[arg(long)]
    buffer_max: Option<f64>,
    /// Where to keep matted frames (default: the user cache directory, or $CAMEO_CACHE).
    #[arg(long)]
    cache_dir: Option<PathBuf>,
}

#[derive(Args)]
struct PlayArgs {
    #[command(flatten)]
    input: Input,
    /// Restart from the beginning at the end of the video.
    #[arg(long = "loop")]
    looping: bool,
    /// Take all mouse input over the window. By default clicks on transparent parts
    /// pass through to the windows underneath, and clicking the subject focuses it.
    #[arg(long)]
    interactive: bool,
    /// Global hotkey that focuses the overlay, for its playback controls. "none" for none.
    #[arg(long, default_value = "ctrl+alt+C")]
    hotkey: String,
    /// Start at this time, in seconds or as M:SS / H:MM:SS.
    #[arg(long, value_parser = parse_time)]
    start: Option<f64>,
    /// Window size relative to the video.
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
    /// Where along the taskbar the subject stands: "start" (over the Start button),
    /// "left" or "right" (the whole video against that edge of the screen, so a subject
    /// that walks around stays on screen), "center", or a percentage across the screen.
    #[arg(long, default_value = "start", value_parser = clap::value_parser!(Stand))]
    stand: Stand,
    /// Window position as X,Y in pixels, instead of standing the subject on the taskbar.
    #[arg(long, value_parser = parse_pos)]
    pos: Option<(i32, i32)>,
    /// Overall opacity, 0 to 1.
    #[arg(long, default_value_t = 1.0)]
    opacity: f32,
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
    /// Output file: .mov (ProRes 4444), .webm (VP9 with alpha), or a directory for PNG frames.
    #[arg(short, long)]
    output: PathBuf,
}

#[derive(Clone, Copy, ValueEnum)]
enum MatteKind {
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

#[derive(Clone, Copy, ValueEnum)]
enum Accel {
    Auto,
    Cpu,
    Cuda,
    Tensorrt,
    Coreml,
    Directml,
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

/// The matter for live matting, or for `matanyone2` the one that seeds each run.
fn build_matter(args: &MatteArgs) -> anyhow::Result<Box<dyn Matter>> {
    Ok(match args.matte {
        MatteKind::None => Box::new(cameo_matte::Passthrough),
        MatteKind::Chroma => Box::new(cameo_matte::ChromaKey::new(parse_hex_rgb(&args.key)?)),
        MatteKind::Rvm | MatteKind::Matanyone2 => rvm(args)?,
    })
}

#[cfg(feature = "onnx")]
fn rvm(args: &MatteArgs) -> anyhow::Result<Box<dyn Matter>> {
    use cameo_matte::{Accelerator, Rvm, RvmOptions};
    let accelerator = match args.accel {
        Accel::Auto => Accelerator::Auto,
        Accel::Cpu => Accelerator::Cpu,
        Accel::Cuda => Accelerator::Cuda,
        Accel::Tensorrt => Accelerator::TensorRt,
        Accel::Coreml => Accelerator::CoreMl,
        Accel::Directml => Accelerator::DirectMl,
    };
    let opts = RvmOptions { accelerator, downsample_ratio: args.ratio, ..Default::default() };
    Ok(Box::new(Rvm::load(&args.model, opts)?))
}

#[cfg(not(feature = "onnx"))]
fn rvm(_: &MatteArgs) -> anyhow::Result<Box<dyn Matter>> {
    bail!("this build has no ONNX support; rebuild with `--features onnx` or use `--matte chroma`")
}

/// Opens the video with the configured matting, starting at frame `start`.
fn open(input: &Input, start: f64) -> anyhow::Result<Box<dyn Provider>> {
    let matter = build_matter(&input.matte)?;
    // Models specialized to one resolution get frames of exactly that size (letterboxed).
    let mut decode = DecodeOptions { width: input.width, size: matter.fixed_size(), ..Default::default() };
    let probe = FfmpegSource::open(&input.video, decode.clone())
        .with_context(|| format!("opening {}", input.video.display()))?;
    let info = probe.info();
    decode.start_frame = (start * info.fps).round() as u64;
    if let Some(n) = info.frames {
        decode.start_frame = decode.start_frame.min(n.saturating_sub(1));
    }
    drop(probe);
    Ok(match input.matte.matte {
        MatteKind::Matanyone2 => {
            let opts = buffer_options(&input.matte.ma2)?;
            Box::new(buffered::Buffered::new(&input.video, decode, matter, opts)?)
        }
        _ => {
            let source = FfmpegSource::open(&input.video, decode)?;
            Box::new(player::Live::new(source, matter))
        }
    })
}

fn buffer_options(args: &Ma2Args) -> anyhow::Result<buffered::BufferOptions> {
    // A matanyone2-env/ made by scripts/setup-matanyone2.*, here or next to the executable.
    let env_dir = [Some(PathBuf::from(".")), std::env::current_exe().ok().and_then(|p| p.parent().map(PathBuf::from))]
        .into_iter()
        .flatten()
        .map(|d| d.join("matanyone2-env"))
        .find(|d| d.is_dir());
    let venv_python = |env: &PathBuf| {
        [env.join("venv/Scripts/python.exe"), env.join("venv/bin/python")].into_iter().find(|p| p.exists())
    };
    let python = args
        .ma2_python
        .clone()
        .or_else(|| env_dir.as_ref().and_then(venv_python))
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" }));
    let source = args
        .ma2_source
        .clone()
        .or_else(|| env_dir.map(|d| d.join("MatAnyone2")))
        .filter(|d| d.join("matanyone2").is_dir());
    let cache_root = args.cache_dir.clone().unwrap_or_else(buffered::default_cache_root);
    Ok(buffered::BufferOptions {
        worker: buffered::WorkerConfig {
            python,
            source,
            max_size: args.ma2_size,
            script_dir: cache_root.join("worker"),
            script: None,
        },
        cache_root,
        max_wait: args.buffer_max.map(Duration::from_secs_f64),
    })
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    #[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
    add_gpu_runtime_to_path();
    match Cli::parse().command {
        Command::Play(args) => play(args),
        Command::Bench(args) => bench(args),
        Command::Render(args) => render(args),
    }
}

/// Puts the NVIDIA DLLs from scripts/fetch-gpu-runtime.ps1 on PATH, so the CUDA and
/// TensorRT providers can load them. Looks in `$CAMEO_GPU_RUNTIME`, then `gpu-runtime`
/// next to the executable, then in the current directory.
#[cfg(all(windows, any(feature = "cuda", feature = "tensorrt")))]
fn add_gpu_runtime_to_path() {
    use std::path::PathBuf;
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("gpu-runtime")));
    let candidates = [std::env::var_os("CAMEO_GPU_RUNTIME").map(PathBuf::from), exe_dir, Some("gpu-runtime".into())];
    let Some(dir) = candidates.into_iter().flatten().find(|d| d.join("cudart64_13.dll").exists()) else {
        log::debug!("no gpu-runtime folder found; relying on PATH for the NVIDIA DLLs");
        return;
    };
    let dir = std::path::absolute(&dir).unwrap_or(dir);
    log::info!("using NVIDIA runtime from {}", dir.display());
    let mut paths = vec![dir];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
    if let Ok(path) = std::env::join_paths(paths) {
        // SAFETY: called at the top of main, before any other threads exist.
        unsafe { std::env::set_var("PATH", path) };
    }
}

fn play(args: PlayArgs) -> anyhow::Result<()> {
    let provider = open(&args.input, args.start.unwrap_or(0.0))?;
    let info = provider.info();
    let overlay = Overlay::new()?;
    let handle = overlay.handle();
    let (controls, control_rx) = std::sync::mpsc::channel();

    // Decoding, matting and pacing run on their own thread; the window owns the main one.
    let looping = args.looping;
    let worker = std::thread::spawn(move || -> anyhow::Result<()> {
        let result = player::run(provider, control_rx, handle.clone(), player::Options { looping });
        handle.finish();
        result
    });

    let opts = OverlayOptions {
        click_through: !args.interactive,
        scale: args.scale,
        position: args.pos,
        opacity: args.opacity,
        hotkey: Some(args.hotkey).filter(|h| !h.eq_ignore_ascii_case("none")),
        stand: args.stand,
    };
    log::info!(
        "click the subject (or press the hotkey) for controls: Space pause, Left/Right seek 5 s \
         (Shift: 30 s), 0-9 jump, click the bar to seek, Esc unfocus, Q quit"
    );
    let ui = overlay.run(info, opts, move |c| {
        let _ = controls.send(c);
    });
    let work = worker.join().map_err(|_| anyhow::anyhow!("worker thread panicked"))?;
    ui.and(work)
}

/// Waits until `provider` has frame `index` (for offline use of a buffered matte).
fn wait_ready(provider: &mut dyn Provider, index: u64) -> anyhow::Result<()> {
    while let Readiness::Buffering(_) = provider.readiness(index, false)? {
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

fn bench(args: BenchArgs) -> anyhow::Result<()> {
    if let MatteKind::Matanyone2 = args.input.matte.matte {
        return bench_buffered(args);
    }
    let matter = build_matter(&args.input.matte)?;
    let decode =
        DecodeOptions { width: args.input.width, size: matter.fixed_size(), looping: true, ..Default::default() };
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
fn bench_buffered(args: BenchArgs) -> anyhow::Result<()> {
    let mut provider = open(&args.input, 0.0)?;
    let info = provider.info();
    let n = info.frames.map_or(args.frames, |t| t.min(args.frames));
    let start = Instant::now();
    wait_ready(provider.as_mut(), 0)?;
    let first = start.elapsed();
    wait_ready(provider.as_mut(), n.saturating_sub(1))?;
    let all = start.elapsed();
    println!("{}x{} source @ {:.2} fps, matte=matanyone2, {n} frames", info.width, info.height, info.fps);
    println!("start-up and first frame: {:.1} s", first.as_secs_f64());
    let fps = (n.saturating_sub(1)) as f64 / (all - first).as_secs_f64().max(1e-9);
    println!(
        "matting: {fps:.1} fps ({})",
        if fps >= info.fps { "real-time" } else { "slower than real-time: playback buffers" }
    );
    Ok(())
}

fn render(args: RenderArgs) -> anyhow::Result<()> {
    let mut provider = open(&args.input, 0.0)?;
    let info = provider.info();
    let mut sink = export::Sink::create(&args.output, info)?;
    let start = Instant::now();
    let mut n = 0u64;
    loop {
        wait_ready(provider.as_mut(), n)?;
        let Some(frame) = provider.next()? else { break };
        sink.write(&frame)?;
        n += 1;
        if n.is_multiple_of(100) {
            log::info!("{n} frames ({:.1} fps)", n as f64 / start.elapsed().as_secs_f64());
        }
    }
    sink.finish()?;
    log::info!("wrote {n} frames to {} in {:.1?}", args.output.display(), start.elapsed());
    Ok(())
}
