//! Robust Video Matting (https://github.com/PeterL1n/RobustVideoMatting) via ONNX Runtime.
//!
//! Works with two kinds of model, detected from the model's inputs:
//!
//! * The released dynamic models (`rvm_mobilenetv3_fp32.onnx`): any resolution.
//!   Inputs `src` f32 [1,3,H,W], `r1i`..`r4i`, `downsample_ratio`; outputs `fgr`, `pha`, `r1o`..`r4o`.
//! * Models specialized by `scripts/prepare_model.py`: one fixed resolution and ratio,
//!   which accelerators run much faster. With `--rgba-io` they take `rgba` u8 [1,H,W,4]
//!   and return `rgba_out` u8 [1,H,W,4], so no per-pixel work happens on the CPU.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use cameo_core::{Error, Frame, Matter, Result};
use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorRef};

#[cfg(feature = "cuda")]
mod cuda_io;
#[cfg(all(windows, feature = "cuda"))]
mod d3d_share;
#[cfg(all(windows, feature = "cuda"))]
mod yuv_to_rgba;

const STATE_INPUTS: [&str; 4] = ["r1i", "r2i", "r3i", "r4i"];
const STATE_OUTPUTS: [&str; 4] = ["r1o", "r2o", "r3o", "r4o"];

/// Which ONNX Runtime execution provider to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Accelerator {
    /// Best available for this build, falling back to CPU.
    #[default]
    Auto,
    Cpu,
    Cuda,
    TensorRt,
    CoreMl,
    DirectMl,
}

#[derive(Debug, Clone)]
pub struct RvmOptions {
    pub accelerator: Accelerator,
    /// RVM's internal downsampling, for dynamic models. `None` picks one from the
    /// frame size (roughly 0.25 at 1080p, 0.4 at 720p), which suits portrait shots.
    /// Specialized models have the ratio baked in.
    pub downsample_ratio: Option<f32>,
    /// Use RVM's predicted foreground colours, not the source pixels.
    /// Removes background colour spill around hair and edges. RGBA models always do this.
    pub use_foreground: bool,
    /// Where TensorRT and CoreML keep what they build for a model (`trt-cache`,
    /// `coreml-cache`). `None`: next to the model, which must then be writable.
    pub cache_dir: Option<PathBuf>,
}

impl Default for RvmOptions {
    fn default() -> Self {
        Self { accelerator: Accelerator::Auto, downsample_ratio: None, use_foreground: true, cache_dir: None }
    }
}

/// How frames go in and out of the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Io {
    /// f32 planar `src` in, `fgr` + `pha` out; converted on the CPU.
    Planar,
    /// u8 interleaved `rgba` in, `rgba_out` out; converted inside the model.
    Rgba,
}

/// Recurrent state tensor, copied out of one run and fed into the next.
struct State {
    shape: Vec<i64>,
    data: Vec<f32>,
}

impl State {
    /// Zeros of the model's declared shape if it's static, else RVM's 1x1 "no state yet".
    fn initial(shape: Option<&[i64]>) -> Self {
        match shape {
            Some(s) => Self { shape: s.to_vec(), data: vec![0.0; s.iter().product::<i64>() as usize] },
            None => Self { shape: vec![1, 1, 1, 1], data: vec![0.0] },
        }
    }
}

/// Cumulative time spent in each stage of [`Rvm::process`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RvmTimings {
    pub frames: u32,
    /// Converting the frame into the model's input.
    pub prepare: Duration,
    /// `Session::run`, including any device transfers ONNX Runtime does.
    pub inference: Duration,
    /// Copying outputs back into the frame.
    pub finish: Duration,
}

pub struct Rvm {
    pub timings: RvmTimings,
    model: PathBuf,
    /// What it runs on (`Cpu` when no accelerator would).
    accelerator: Accelerator,
    /// GPU-resident state for CUDA / TensorRT; declared first so it drops before the session.
    #[cfg(feature = "cuda")]
    cuda_io: Option<cuda_io::CudaIo>,
    /// The overlay's frame buffers, imported into CUDA.
    #[cfg(all(windows, feature = "cuda"))]
    shared: Option<d3d_share::Imported>,
    /// Importing them failed; don't try again.
    #[cfg(all(windows, feature = "cuda"))]
    share_failed: bool,
    /// Turns YUV frames into the model's input on the GPU, with `cuda_io`.
    #[cfg(all(windows, feature = "cuda"))]
    yuv: Option<yuv_to_rgba::Converter>,
    gpu_output: bool,
    // Sessions must not outlive their environment.
    session: Session,
    _env: Environment,
    opts: RvmOptions,
    io: Io,
    /// Set for specialized models: the only frame size they accept.
    fixed_size: Option<(u32, u32)>,
    has_ratio_input: bool,
    static_state_shapes: [Option<Vec<i64>>; 4],
    states: [State; 4],
    src: Vec<f32>,
    warmed_up: bool,
}

impl Rvm {
    pub fn load(model: impl AsRef<Path>, opts: RvmOptions) -> Result<Self> {
        let model = model.as_ref();
        if !model.exists() {
            return Err(Error::Matte(format!("model not found at {} (run scripts/fetch-models.sh)", model.display())));
        }
        let fail = |e: String| Error::Matte(format!("failed to load {}: {e}", model.display()));
        let env = environment().map_err(|e| fail(e.to_string()))?;
        let (session, accelerator) =
            open_session(&env, opts.accelerator, model, opts.cache_dir.as_deref()).map_err(|e| fail(e.to_string()))?;

        let input_shape = |name: &str| -> Option<Vec<i64>> {
            let input = session.inputs().iter().find(|i| i.name() == name)?;
            let shape: Vec<i64> = input.dtype().tensor_shape()?.iter().copied().collect();
            shape.iter().all(|d| *d > 0).then_some(shape)
        };
        let has_input = |name: &str| session.inputs().iter().any(|i| i.name() == name);
        let (io, fixed_size) = if has_input("rgba") {
            let s = input_shape("rgba").ok_or_else(|| fail("`rgba` input must have a fixed shape".into()))?;
            (Io::Rgba, Some((s[2] as u32, s[1] as u32)))
        } else if has_input("src") {
            (Io::Planar, input_shape("src").map(|s| (s[3] as u32, s[2] as u32)))
        } else {
            return Err(fail("not an RVM model: no `src` or `rgba` input".into()));
        };
        let has_ratio_input = has_input("downsample_ratio");
        if !has_ratio_input && opts.downsample_ratio.is_some() {
            log::warn!("this model has a fixed downsample ratio; ignoring the requested one");
        }
        let static_state_shapes = STATE_INPUTS.map(input_shape);
        let states = std::array::from_fn(|i| State::initial(static_state_shapes[i].as_deref()));

        match fixed_size {
            Some((w, h)) => log::info!("loaded RVM model {} (fixed {w}x{h}, {io:?} I/O)", model.display()),
            None => log::info!("loaded RVM model {} (any size)", model.display()),
        }
        #[cfg(feature = "cuda")]
        let cuda_io = match (fixed_size, &static_state_shapes) {
            (Some(size), [Some(a), Some(b), Some(c), Some(d)])
                if io == Io::Rgba
                    && matches!(opts.accelerator, Accelerator::Auto | Accelerator::Cuda | Accelerator::TensorRt)
                    && std::env::var_os("CAMEO_HOST_STATES").is_none() =>
            {
                match cuda_io::CudaIo::new(&session, size, &[a.clone(), b.clone(), c.clone(), d.clone()]) {
                    Ok(cuda_io) => {
                        log::info!("keeping recurrent state on the GPU");
                        Some(cuda_io)
                    }
                    // Automatic may well have picked something other than CUDA.
                    Err(e) if opts.accelerator == Accelerator::Auto => {
                        log::debug!("not using CUDA buffers: {e}");
                        None
                    }
                    Err(e) => {
                        log::warn!("couldn't set up GPU-resident state, copying it through the host: {e}");
                        None
                    }
                }
            }
            _ => None,
        };
        #[cfg(all(windows, feature = "cuda"))]
        let yuv = match &cuda_io {
            Some(_) if std::env::var_os("CAMEO_RGBA_INPUT").is_none() => match yuv_to_rgba::Converter::new() {
                Ok(c) => Some(c),
                Err(e) => {
                    log::info!("frames come as RGBA: couldn't convert YUV on the GPU: {e}");
                    None
                }
            },
            _ => None,
        };
        Ok(Self {
            timings: RvmTimings::default(),
            model: model.to_path_buf(),
            accelerator,
            #[cfg(feature = "cuda")]
            cuda_io,
            #[cfg(all(windows, feature = "cuda"))]
            shared: None,
            #[cfg(all(windows, feature = "cuda"))]
            share_failed: false,
            #[cfg(all(windows, feature = "cuda"))]
            yuv,
            gpu_output: false,
            session,
            _env: env,
            opts,
            io,
            fixed_size,
            has_ratio_input,
            static_state_shapes,
            states,
            src: Vec::new(),
            warmed_up: false,
        })
    }

    /// A slot of the overlay's frame ring to write this frame to, and its CUDA address.
    #[cfg(all(windows, feature = "cuda"))]
    fn shared_slot(&mut self, width: u32, height: u32) -> Option<(cameo_core::gpu_share::Slot, *mut std::ffi::c_void)> {
        if !self.gpu_output || self.share_failed || self.cuda_io.is_none() {
            return None;
        }
        let ring = cameo_core::gpu_share::published()?;
        if (ring.width, ring.height) != (width, height) {
            return None;
        }
        if !self.shared.as_ref().is_some_and(|s| std::sync::Arc::ptr_eq(&s.ring, &ring)) {
            self.shared = None;
            match d3d_share::import(&ring) {
                Ok(s) => {
                    log::info!("matted frames go straight to the overlay on the GPU");
                    self.shared = Some(s);
                }
                Err(e) => {
                    log::info!("matted frames go through the CPU: {e}");
                    self.share_failed = true;
                    return None;
                }
            }
        }
        // The overlay frees a slot once it has copied it; if it's stalled, skip the GPU path.
        let slot = ring.acquire(Duration::from_millis(250))?;
        let pointer = self.shared.as_ref()?.pointers[slot.index];
        Some((slot, pointer))
    }

    /// `process` for a frame that came as YUV (see `takes_yuv`).
    #[cfg(all(windows, feature = "cuda"))]
    fn process_yuv(&mut self, frame: &mut Frame, yuv: cameo_core::Yuv, t0: Instant) -> Result<()> {
        let err = |e: String| Error::Matte(e);
        let slot = self.shared_slot(frame.width, frame.height);
        let (Some(cuda_io), Some(converter)) = (self.cuda_io.as_mut(), self.yuv.as_mut()) else {
            return Err(err("a YUV frame, which only RVM on CUDA takes".into()));
        };
        let source = match (&yuv.cuda, &yuv.gpu) {
            (Some(cuda), _) => yuv_to_rgba::Source::Cuda(cuda.pointer),
            (None, None) => yuv_to_rgba::Source::Host { planes: &yuv.planes, nv12: yuv.nv12 },
            (None, Some(_)) => return Err(err("a YUV frame in the overlay's ring, which RVM can't read".into())),
        };
        let input = cuda_io.gpu_input().map_err(|e| err(e.to_string()))?;
        converter.convert(source, frame.width, frame.height, yuv.colour, input).map_err(err)?;
        // Frees the decoder's buffer.
        drop(yuv);
        cuda_io.prepare_gpu().map_err(|e| err(e.to_string()))?;
        let t1 = Instant::now();
        match slot {
            Some((slot, pointer)) => {
                // SAFETY: `pointer` is the slot's buffer, frame-sized, which we hold until the
                // overlay has drawn it.
                unsafe { cuda_io.run_into(&mut self.session, pointer) }.map_err(|e| err(e.to_string()))?;
                frame.rgba = Vec::new();
                frame.gpu = Some(std::sync::Arc::new(slot));
            }
            None => {
                cuda_io.run(&mut self.session).map_err(|e| err(e.to_string()))?;
                frame.rgba = cuda_io.output().to_vec();
            }
        }
        self.record(t0, t1, Instant::now());
        Ok(())
    }

    fn ratio(&self, w: u32, h: u32) -> f32 {
        self.opts.downsample_ratio.unwrap_or_else(|| (512.0 / w.max(h) as f32).min(1.0))
    }
}

/// ONNX Runtime allows one environment per process; share it between models.
fn environment() -> ort::Result<Environment> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = &*env {
        return Ok(env.clone());
    }
    let created = ort::init().with_name("cameo").build()?;
    *env = Some(created.clone());
    Ok(created)
}

/// A session on the requested accelerator. Automatic tries each kind in turn, fastest first,
/// rather than registering them all at once: ONNX Runtime won't mix DirectML with CUDA.
/// Returns which it opened on.
fn open_session(
    env: &Environment,
    acc: Accelerator,
    model: &Path,
    cache: Option<&Path>,
) -> ort::Result<(Session, Accelerator)> {
    let open = |eps: Vec<ExecutionProviderDispatch>| {
        Session::builder(env)?.with_execution_providers(eps)?.commit_from_file(model)
    };
    if acc != Accelerator::Auto {
        return open(providers(acc, model, cache)).map(|s| (s, acc)).map_err(|e| {
            if acc == Accelerator::TensorRt && e.to_string().contains("has no shape specified") {
                ort::Error::new(format!(
                    "TensorRT needs a model made for one resolution (scripts/prepare_model.py --width W --height H \
                     --rgba-io), or use --accel cuda. ({e})"
                ))
            } else {
                e
            }
        });
    }
    let mut tries: Vec<Accelerator> = Vec::new();
    // TensorRT only takes models made for one size, and fails on others with pages of
    // errors (the released model takes any size), so it isn't tried for those.
    if cfg!(feature = "tensorrt") {
        if fixed_shape(env, model) {
            tries.push(Accelerator::TensorRt);
        } else {
            log::debug!("not trying TensorRT: the model takes any size");
        }
    }
    if cfg!(feature = "cuda") {
        tries.push(Accelerator::Cuda);
    }
    if cfg!(feature = "directml") {
        tries.push(Accelerator::DirectMl);
    }
    if cfg!(feature = "coreml") {
        tries.push(Accelerator::CoreMl);
    }
    for a in tries {
        match open(providers(a, model, cache)) {
            Ok(session) => {
                log::info!("matting with {a:?}");
                return Ok((session, a));
            }
            Err(e) => log::debug!("{a:?} isn't available: {e}"),
        }
    }
    log::info!("matting on the CPU");
    Ok((open(Vec::new())?, Accelerator::Cpu))
}

/// Whether the model's frame input has a fixed shape (a CPU session, only to look).
fn fixed_shape(env: &Environment, model: &Path) -> bool {
    let Ok(session) = Session::builder(env).and_then(|mut b| b.commit_from_file(model)) else { return false };
    session
        .inputs()
        .iter()
        .filter(|i| i.name() == "rgba" || i.name() == "src")
        .any(|i| i.dtype().tensor_shape().is_some_and(|s| s.iter().all(|d| *d > 0)))
}

/// The execution providers for `acc` (not `Auto`), which fail rather than fall back to the CPU.
#[allow(unused_variables)]
fn providers(acc: Accelerator, model: &Path, cache: Option<&Path>) -> Vec<ExecutionProviderDispatch> {
    #[allow(unused_imports)]
    use ort::ep::*;
    #[allow(unused_mut)]
    let mut list: Vec<ExecutionProviderDispatch> = Vec::new();
    #[allow(unused)]
    let strict = |ep: ExecutionProviderDispatch| ep.error_on_failure();
    #[allow(unused)]
    let want = |a: Accelerator| acc == a;
    #[allow(unused)]
    let cache_dir = |name: &str| {
        let dir = cache.or(model.parent()).unwrap_or(Path::new(".")).join(name);
        // The providers make only the last folder.
        if let Err(e) = std::fs::create_dir_all(&dir) {
            log::debug!("couldn't make {}: {e}", dir.display());
        }
        dir
    };
    #[cfg(feature = "tensorrt")]
    if want(Accelerator::TensorRt) {
        // Building a TensorRT engine takes a while; cache it.
        list.push(strict(
            TensorRT::default()
                .with_fp16(true)
                .with_engine_cache(true)
                .with_engine_cache_path(cache_dir("trt-cache").display())
                .with_timing_cache(true)
                .with_timing_cache_path(cache_dir("trt-cache").display())
                .build(),
        ));
    }
    // TensorRT hands any parts it can't run to CUDA, so register both.
    #[cfg(feature = "cuda")]
    if want(Accelerator::Cuda) || acc == Accelerator::TensorRt {
        list.push(strict(CUDA::default().build()));
    }
    #[cfg(feature = "directml")]
    if want(Accelerator::DirectMl) {
        list.push(strict(DirectML::default().build()));
    }
    #[cfg(feature = "coreml")]
    if want(Accelerator::CoreMl) {
        list.push(strict(
            CoreML::default()
                .with_model_format(coreml::ModelFormat::MLProgram)
                .with_compute_units(coreml_units())
                .with_model_cache_dir(cache_dir("coreml-cache").display())
                .build(),
        ));
    }
    list
}

/// Where CoreML runs the model. The Neural Engine is fastest for RVM at 1080p on an M4
/// Pro (fp32 RGBA model: 31 ms a frame, against 68 on the GPU and 73 left to CoreML);
/// CAMEO_COREML_UNITS (all, gpu, ane or cpu) picks another, to compare.
#[cfg(feature = "coreml")]
fn coreml_units() -> ort::ep::coreml::ComputeUnits {
    use ort::ep::coreml::ComputeUnits;
    match std::env::var("CAMEO_COREML_UNITS").as_deref() {
        Ok("all") => ComputeUnits::All,
        Ok("gpu") => ComputeUnits::CPUAndGPU,
        Ok("cpu") => ComputeUnits::CPUOnly,
        _ => ComputeUnits::CPUAndNeuralEngine,
    }
}

impl Matter for Rvm {
    fn name(&self) -> &str {
        "rvm"
    }

    fn model(&self) -> Option<&Path> {
        Some(&self.model)
    }

    fn describe(&self) -> String {
        let on = match self.accelerator {
            Accelerator::Auto | Accelerator::Cpu => "the processor",
            Accelerator::Cuda => "CUDA",
            Accelerator::TensorRt => "TensorRT",
            Accelerator::CoreMl => "Core ML",
            Accelerator::DirectMl => "DirectML",
        };
        match self.fixed_size {
            Some((w, h)) => format!("RVM on {on}, with the model made for {w}x{h}"),
            None => format!("RVM on {on}"),
        }
    }

    fn fixed_size(&self) -> Option<(u32, u32)> {
        self.fixed_size
    }

    fn takes_yuv(&self) -> bool {
        #[cfg(all(windows, feature = "cuda"))]
        return self.yuv.is_some();
        #[cfg(not(all(windows, feature = "cuda")))]
        false
    }

    fn allow_gpu_output(&mut self, allow: bool) {
        self.gpu_output = allow;
    }

    fn reset(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(cuda_io) = &mut self.cuda_io
            && let Err(e) = cuda_io.reset()
        {
            log::warn!("failed to reset GPU state: {e}");
        }
        self.states = std::array::from_fn(|i| State::initial(self.static_state_shapes[i].as_deref()));
    }

    fn timing_report(&self) -> Option<String> {
        let t = self.timings;
        let n = t.frames.max(1);
        let ms = |d: Duration| d.as_secs_f64() * 1000.0 / n as f64;
        Some(format!(
            "  prepare {:.2} ms, inference {:.2} ms, finish {:.2} ms (average of {} frames after warm-up)",
            ms(t.prepare),
            ms(t.inference),
            ms(t.finish),
            t.frames
        ))
    }

    fn process(&mut self, frame: &mut Frame) -> Result<()> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        if let Some((fw, fh)) = self.fixed_size
            && (fw, fh) != (frame.width, frame.height)
        {
            return Err(Error::Matte(format!("this model only accepts {fw}x{fh} frames, got {w}x{h}")));
        }
        let plane = w * h;
        let err = |e: ort::Error| Error::Matte(e.to_string());

        let t0 = Instant::now();
        #[cfg(all(windows, feature = "cuda"))]
        if let Some(yuv) = frame.yuv.take() {
            return self.process_yuv(frame, *yuv, t0);
        }
        #[cfg(all(windows, feature = "cuda"))]
        if let Some((slot, pointer)) = self.shared_slot(frame.width, frame.height)
            && let Some(cuda_io) = &mut self.cuda_io
        {
            cuda_io.prepare(&frame.rgba).map_err(err)?;
            let t1 = Instant::now();
            // SAFETY: `pointer` is the slot's buffer, frame-sized, which we hold until the
            // overlay has drawn it.
            unsafe { cuda_io.run_into(&mut self.session, pointer) }.map_err(err)?;
            let t2 = Instant::now();
            frame.rgba = Vec::new();
            frame.gpu = Some(std::sync::Arc::new(slot));
            self.record(t0, t1, t2);
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda_io) = &mut self.cuda_io {
            cuda_io.prepare(&frame.rgba).map_err(err)?;
            let t1 = Instant::now();
            cuda_io.run(&mut self.session).map_err(err)?;
            let t2 = Instant::now();
            frame.rgba.copy_from_slice(cuda_io.output());
            self.record(t0, t1, t2);
            return Ok(());
        }
        if self.io == Io::Planar {
            // RGBA8 interleaved -> RGB f32 planar (NCHW), 0..1.
            const SCALE: f32 = 1.0 / 255.0;
            self.src.resize(plane * 3, 0.0);
            let (r, rest) = self.src.split_at_mut(plane);
            let (g, b) = rest.split_at_mut(plane);
            for (i, px) in frame.rgba.as_chunks::<4>().0.iter().enumerate() {
                r[i] = px[0] as f32 * SCALE;
                g[i] = px[1] as f32 * SCALE;
                b[i] = px[2] as f32 * SCALE;
            }
        }

        let mut inputs: Vec<(Cow<str>, SessionInputValue)> = Vec::with_capacity(6);
        match self.io {
            Io::Rgba => inputs.push((
                "rgba".into(),
                TensorRef::from_array_view(([1usize, h, w, 4], frame.rgba.as_slice())).map_err(err)?.into(),
            )),
            Io::Planar => inputs.push((
                "src".into(),
                TensorRef::from_array_view(([1usize, 3, h, w], self.src.as_slice())).map_err(err)?.into(),
            )),
        }
        for (name, state) in STATE_INPUTS.iter().zip(&self.states) {
            let value = TensorRef::from_array_view((state.shape.clone(), state.data.as_slice())).map_err(err)?;
            inputs.push(((*name).into(), value.into()));
        }
        if self.has_ratio_input {
            let ratio = self.ratio(frame.width, frame.height);
            inputs.push(("downsample_ratio".into(), Tensor::from_array(([1usize], vec![ratio])).map_err(err)?.into()));
        }
        let t1 = Instant::now();
        let outputs = self.session.run(inputs).map_err(err)?;
        let t2 = Instant::now();

        for (name, state) in STATE_OUTPUTS.iter().zip(&mut self.states) {
            let (shape, data) = outputs[*name].try_extract_tensor::<f32>().map_err(err)?;
            if state.data.len() == data.len() {
                state.data.copy_from_slice(data);
            } else {
                state.data = data.to_vec();
            }
            state.shape.clear();
            state.shape.extend_from_slice(shape);
        }

        match self.io {
            Io::Rgba => {
                let (_, out) = outputs["rgba_out"].try_extract_tensor::<u8>().map_err(err)?;
                if out.len() != frame.rgba.len() {
                    return Err(Error::Matte(format!("unexpected output size {} for {w}x{h}", out.len())));
                }
                frame.rgba.copy_from_slice(out);
            }
            Io::Planar => {
                let (_, pha) = outputs["pha"].try_extract_tensor::<f32>().map_err(err)?;
                if pha.len() != plane {
                    return Err(Error::Matte(format!("unexpected alpha size {} for {w}x{h}", pha.len())));
                }
                // `as u8` saturates (and maps NaN to 0), so no clamp is needed. Avoid
                // f32::round here: it isn't inlined on every target and this runs per channel.
                let to_u8 = |v: f32| (v * 255.0 + 0.5) as u8;
                let pixels = frame.rgba.as_chunks_mut::<4>().0;
                if self.opts.use_foreground {
                    let (_, fgr) = outputs["fgr"].try_extract_tensor::<f32>().map_err(err)?;
                    let (fr, rest) = fgr.split_at(plane);
                    let (fg, fb) = rest.split_at(plane);
                    for (i, px) in pixels.iter_mut().enumerate() {
                        *px = [to_u8(fr[i]), to_u8(fg[i]), to_u8(fb[i]), to_u8(pha[i])];
                    }
                } else {
                    for (px, a) in pixels.iter_mut().zip(pha) {
                        px[3] = to_u8(*a);
                    }
                }
            }
        }
        drop(outputs);
        self.record(t0, t1, t2);
        Ok(())
    }
}

impl Rvm {
    /// Adds one frame's stage times (start, inputs ready, inference done; finish is now).
    fn record(&mut self, t0: Instant, t1: Instant, t2: Instant) {
        let t3 = Instant::now();
        // The first frame includes one-off setup, which would skew the averages.
        if self.warmed_up {
            self.timings.frames += 1;
            self.timings.prepare += t1 - t0;
            self.timings.inference += t2 - t1;
            self.timings.finish += t3 - t2;
            if self.timings.frames.is_multiple_of(250)
                && let Some(report) = self.timing_report()
            {
                log::debug!("time per frame:{report}");
            }
        }
        self.warmed_up = true;
    }
}
