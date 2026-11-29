use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use cameo_core::{FrameSource, Matter, StreamInfo};
use cameo_decode::{DecodeOptions, FfmpegSource};
use cameo_overlay::{Overlay, OverlayOptions};
use clap::{Args, Parser, Subcommand, ValueEnum};

mod export;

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
}

#[derive(Args)]
struct PlayArgs {
    #[command(flatten)]
    input: Input,
    /// Restart from the beginning at the end of the video.
    #[arg(long = "loop")]
    looping: bool,
    /// Catch mouse input so you can drag the subject and press Esc to quit.
    /// By default clicks pass through to the windows underneath.
    #[arg(long)]
    interactive: bool,
    /// Window size relative to the video.
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
    /// Window position as X,Y in pixels (default: centred).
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

fn parse_hex_rgb(s: &str) -> anyhow::Result<[u8; 3]> {
    let s = s.trim_start_matches('#');
    if s.len() != 6 {
        bail!("expected 6 hex digits, got {s:?}");
    }
    let v = u32::from_str_radix(s, 16)?;
    Ok([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

fn build_matter(args: &MatteArgs) -> anyhow::Result<Box<dyn Matter>> {
    Ok(match args.matte {
        MatteKind::None => Box::new(cameo_matte::Passthrough),
        MatteKind::Chroma => Box::new(cameo_matte::ChromaKey::new(parse_hex_rgb(&args.key)?)),
        MatteKind::Rvm => rvm(args)?,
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

fn open(input: &Input, looping: bool) -> anyhow::Result<(FfmpegSource, Box<dyn Matter>)> {
    let opts = DecodeOptions { width: input.width, looping, ..Default::default() };
    let source =
        FfmpegSource::open(&input.video, opts).with_context(|| format!("opening {}", input.video.display()))?;
    let matter = build_matter(&input.matte)?;
    Ok((source, matter))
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
    let (mut source, mut matter) = open(&args.input, args.looping)?;
    let info = source.info();
    let overlay = Overlay::new()?;
    let handle = overlay.handle();

    // Decode + matte on a worker thread, paced to the video's frame rate.
    // If matting can't keep up, frames are dropped to stay in sync.
    let worker = std::thread::spawn(move || -> anyhow::Result<()> {
        let start = Instant::now();
        let mut dropped = 0u64;
        let result = (|| {
            while let Some(mut frame) = source.next_frame()? {
                let late = start.elapsed().saturating_sub(frame.pts);
                if late > info.frame_duration() * 2 {
                    dropped += 1;
                    if dropped.is_power_of_two() {
                        log::warn!("can't keep up: dropped {dropped} frames so far");
                    }
                    continue;
                }
                matter.process(&mut frame)?;
                if let Some(wait) = frame.pts.checked_sub(start.elapsed()) {
                    std::thread::sleep(wait);
                }
                if !handle.send(frame) {
                    break; // window closed
                }
            }
            Ok(())
        })();
        handle.finish();
        result
    });

    let opts = OverlayOptions {
        click_through: !args.interactive,
        scale: args.scale,
        position: args.pos,
        opacity: args.opacity,
    };
    let ui = overlay.run(info, opts);
    let work = worker.join().map_err(|_| anyhow::anyhow!("worker thread panicked"))?;
    ui.and(work)
}

fn bench(args: BenchArgs) -> anyhow::Result<()> {
    let (mut source, mut matter) = open(&args.input, true)?;
    let StreamInfo { width, height, fps } = source.info();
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

fn render(args: RenderArgs) -> anyhow::Result<()> {
    let (mut source, mut matter) = open(&args.input, false)?;
    let info = source.info();
    let mut sink = export::Sink::create(&args.output, info)?;
    let start = Instant::now();
    let mut n = 0u64;
    while let Some(mut frame) = source.next_frame()? {
        matter.process(&mut frame)?;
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
