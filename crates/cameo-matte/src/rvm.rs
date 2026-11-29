//! Robust Video Matting (https://github.com/PeterL1n/RobustVideoMatting) via ONNX Runtime.
//!
//! Expects the fp32 ONNX export (`rvm_mobilenetv3_fp32.onnx` or `rvm_resnet50_fp32.onnx`).
//! Inputs: src [1,3,H,W], r1i..r4i recurrent state, downsample_ratio [1].
//! Outputs: fgr [1,3,H,W], pha [1,1,H,W], r1o..r4o.

use std::path::Path;
use std::time::{Duration, Instant};

use cameo_core::{Error, Frame, Matter, Result};
use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::value::{Tensor, TensorRef};

/// Which ONNX Runtime execution provider to try first. Falls back to CPU if unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Accelerator {
    /// Best available for this build and platform.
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
    /// RVM's internal downsampling. `None` picks one from the frame size
    /// (roughly 0.25 at 1080p, 0.4 at 720p), which suits portrait shots.
    pub downsample_ratio: Option<f32>,
    /// Use RVM's predicted foreground colours, not the source pixels.
    /// Removes background colour spill around hair and edges.
    pub use_foreground: bool,
}

impl Default for RvmOptions {
    fn default() -> Self {
        Self { accelerator: Accelerator::Auto, downsample_ratio: None, use_foreground: true }
    }
}

/// Recurrent state tensor, copied out of one run and fed into the next.
#[derive(Clone)]
struct State {
    shape: Vec<i64>,
    data: Vec<f32>,
}

impl State {
    fn empty() -> Self {
        Self { shape: vec![1, 1, 1, 1], data: vec![0.0] }
    }
}

/// Cumulative time spent in each stage of [`Rvm::process`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RvmTimings {
    pub frames: u32,
    /// RGBA -> planar float conversion.
    pub prepare: Duration,
    /// `Session::run`, including any device transfers ONNX Runtime does.
    pub inference: Duration,
    /// Copying outputs back into the frame.
    pub finish: Duration,
}

pub struct Rvm {
    pub timings: RvmTimings,
    // Sessions must not outlive their environment.
    session: Session,
    _env: Environment,
    opts: RvmOptions,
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
        let env = ort::init().with_name("cameo").build().map_err(|e| fail(e.to_string()))?;
        let session = Session::builder(&env)
            .map_err(|e| fail(e.to_string()))?
            .with_execution_providers(providers(opts.accelerator, model))
            .map_err(|e| fail(e.to_string()))?
            .commit_from_file(model)
            .map_err(|e| fail(e.to_string()))?;
        log::info!("loaded RVM model {}", model.display());
        Ok(Self {
            timings: RvmTimings::default(),
            session,
            _env: env,
            opts,
            states: std::array::from_fn(|_| State::empty()),
            src: Vec::new(),
            warmed_up: false,
        })
    }

    fn ratio(&self, w: u32, h: u32) -> f32 {
        self.opts.downsample_ratio.unwrap_or_else(|| (512.0 / w.max(h) as f32).min(1.0))
    }
}

#[allow(unused_variables)]
fn providers(acc: Accelerator, model: &Path) -> Vec<ExecutionProviderDispatch> {
    #[allow(unused_imports)]
    use ort::ep::*;
    #[allow(unused_mut)]
    let mut list: Vec<ExecutionProviderDispatch> = Vec::new();
    let want = |a: Accelerator| acc == a || acc == Accelerator::Auto;
    #[cfg(feature = "tensorrt")]
    if want(Accelerator::TensorRt) {
        // Building a TensorRT engine takes a while; cache it next to the model.
        let cache = model.parent().unwrap_or(Path::new(".")).join("trt-cache");
        list.push(
            TensorRT::default()
                .with_fp16(true)
                .with_engine_cache(true)
                .with_engine_cache_path(cache.display())
                .with_timing_cache(true)
                .build(),
        );
    }
    #[cfg(feature = "cuda")]
    if want(Accelerator::Cuda) {
        list.push(CUDA::default().build());
    }
    #[cfg(feature = "directml")]
    if want(Accelerator::DirectMl) {
        list.push(DirectML::default().build());
    }
    #[cfg(feature = "coreml")]
    if want(Accelerator::CoreMl) {
        let cache = model.parent().unwrap_or(Path::new(".")).join("coreml-cache");
        list.push(
            CoreML::default()
                .with_model_format(coreml::ModelFormat::MLProgram)
                .with_compute_units(coreml::ComputeUnits::All)
                .with_model_cache_dir(cache.display())
                .build(),
        );
    }
    let _ = want;
    list
}

impl Matter for Rvm {
    fn name(&self) -> &str {
        "rvm"
    }

    fn reset(&mut self) {
        self.states = std::array::from_fn(|_| State::empty());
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
        let plane = w * h;
        let err = |e: ort::Error| Error::Matte(e.to_string());

        let t0 = Instant::now();
        // RGBA8 interleaved -> RGB f32 planar (NCHW), 0..1.
        self.src.resize(plane * 3, 0.0);
        let (r, rest) = self.src.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        const SCALE: f32 = 1.0 / 255.0;
        for (i, px) in frame.rgba.as_chunks::<4>().0.iter().enumerate() {
            r[i] = px[0] as f32 * SCALE;
            g[i] = px[1] as f32 * SCALE;
            b[i] = px[2] as f32 * SCALE;
        }

        let state = |s: &State| Tensor::from_array((s.shape.clone(), s.data.clone()));
        let ratio = self.ratio(frame.width, frame.height);
        let inputs = ort::inputs![
            "src" => TensorRef::from_array_view(([1usize, 3, h, w], self.src.as_slice())).map_err(err)?,
            "r1i" => state(&self.states[0]).map_err(err)?,
            "r2i" => state(&self.states[1]).map_err(err)?,
            "r3i" => state(&self.states[2]).map_err(err)?,
            "r4i" => state(&self.states[3]).map_err(err)?,
            "downsample_ratio" => Tensor::from_array(([1usize], vec![ratio])).map_err(err)?,
        ];
        let t1 = Instant::now();
        let outputs = self.session.run(inputs).map_err(err)?;
        let t2 = Instant::now();

        for (i, name) in ["r1o", "r2o", "r3o", "r4o"].iter().enumerate() {
            let (shape, data) = outputs[*name].try_extract_tensor::<f32>().map_err(err)?;
            self.states[i] = State { shape: shape.to_vec(), data: data.to_vec() };
        }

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
        drop(outputs);
        let t3 = Instant::now();
        // The first frame includes one-off setup, which would skew the averages.
        if self.warmed_up {
            self.timings.frames += 1;
            self.timings.prepare += t1 - t0;
            self.timings.inference += t2 - t1;
            self.timings.finish += t3 - t2;
        }
        self.warmed_up = true;
        Ok(())
    }
}
