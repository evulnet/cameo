//! Checks that specialized models give the same matte as the original dynamic model.
//! Needs models in ../../models (see scripts/fetch-models.sh and scripts/prepare_model.py);
//! skipped otherwise.
#![cfg(feature = "onnx")]

use std::path::PathBuf;
use std::time::Duration;

use cameo_core::{Frame, Matter};
use cameo_matte::{Accelerator, Rvm, RvmOptions};

fn model(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models").join(name);
    p.exists().then_some(p)
}

/// A synthetic head-and-shoulders figure moving over a textured background (same as
/// scripts/prepare_model.py). RVM only mattes person-like shapes, so plain test patterns
/// would give an all-transparent matte and a meaningless comparison.
fn clip(w: u32, h: u32, n: usize) -> Vec<Frame> {
    let s = h as f32 / 720.0;
    let to_u8 = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    (0..n)
        .map(|t| {
            let t = t as f32;
            let mut f = Frame::new(w, h, Duration::ZERO);
            let cx = w as f32 / 2.0 + t * 6.0 * s;
            for (i, px) in f.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = ((i as u32 % w) as f32, (i as u32 / w) as f32);
                let sq = |v: f32| v * v;
                let head = sq((x - cx) / (95.0 * s)) + sq((y - 250.0 * s) / (125.0 * s)) < 1.0;
                let neck = (x - cx).abs() < 45.0 * s && y > 350.0 * s && y < 420.0 * s;
                let shoulders = y > 400.0 * s && (x - cx).abs() < 180.0 * s + (y - 400.0 * s) * 0.6;
                let hair = sq((x - cx) / (100.0 * s)) + sq((y - 200.0 * s) / (105.0 * s)) < 1.0 && y < 190.0 * s;
                let eye = [-35.0, 35.0].iter().any(|ex| sq(x - (cx + ex * s)) + sq(y - 230.0 * s) < sq(10.0 * s));
                let rgb = if eye {
                    [0.1, 0.1, 0.1]
                } else if hair {
                    [0.2, 0.12, 0.08]
                } else if shoulders {
                    [0.15, 0.2, 0.55]
                } else if head || neck {
                    [0.87, 0.68, 0.57]
                } else {
                    [
                        0.35 + 0.15 * (x / 41.0 + t * 0.2).sin(),
                        0.45 + 0.1 * (y / 29.0).sin(),
                        0.3 + 0.1 * ((x + y) / 63.0).sin(),
                    ]
                };
                *px = [to_u8(rgb[0]), to_u8(rgb[1]), to_u8(rgb[2]), 255];
            }
            f
        })
        .collect()
}

fn run(path: &PathBuf, frames: &[Frame]) -> Vec<Frame> {
    let opts = RvmOptions { accelerator: Accelerator::Cpu, ..Default::default() };
    process_all(&mut Rvm::load(path, opts).expect("load model"), frames)
}

fn process_all(rvm: &mut Rvm, frames: &[Frame]) -> Vec<Frame> {
    frames
        .iter()
        .map(|f| {
            let mut f = f.clone();
            rvm.process(&mut f).expect("process");
            f
        })
        .collect()
}

/// (max, mean) absolute alpha difference, in 0..255 units.
fn alpha_diff(a: &[Frame], b: &[Frame]) -> (u8, f64) {
    let diffs: Vec<u8> = a
        .iter()
        .zip(b)
        .flat_map(|(fa, fb)| {
            fa.rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(fb.rgba.as_chunks::<4>().0.iter())
                .map(|(pa, pb)| pa[3].abs_diff(pb[3]))
        })
        .collect();
    let mean = diffs.iter().map(|d| *d as f64).sum::<f64>() / diffs.len() as f64;
    (*diffs.iter().max().unwrap(), mean)
}

#[test]
fn specialized_models_match_dynamic() {
    let Some(dynamic) = model("rvm_mobilenetv3_fp32.onnx") else {
        eprintln!("dynamic model missing; skipping");
        return;
    };
    let frames = clip(1280, 720, 3);
    let reference = run(&dynamic, &frames);
    let alphas: Vec<u8> = reference.iter().flat_map(|f| f.rgba.as_chunks::<4>().0.iter().map(|p| p[3])).collect();
    let partial = alphas.iter().filter(|a| (5..250).contains(*a)).count() as f64 / alphas.len() as f64;
    let (lo, hi) = (alphas.iter().min().unwrap(), alphas.iter().max().unwrap());
    let opaque = alphas.iter().filter(|a| **a > 128).count() as f64 / alphas.len() as f64;
    eprintln!("reference alpha range {lo}..{hi}, {:.1}% opaque, {:.1}% partial", opaque * 100.0, partial * 100.0);
    assert!((0.05..0.6).contains(&opaque), "test figure wasn't matted sensibly; the comparison would mean nothing");
    // (model, max allowed, mean allowed). fp32 must match to within rounding. fp16 is
    // allowed small soft-edge differences (see prepare_model.py) but must agree on average.
    for (name, max_allowed, mean_allowed) in [
        ("rvm_mobilenetv3_1280x720_r0.4_fp32.onnx", 1, 0.1),
        ("rvm_mobilenetv3_1280x720_r0.4_fp32_rgba.onnx", 1, 0.1),
        ("rvm_mobilenetv3_1280x720_r0.4_fp16_rgba.onnx", 40, 1.0),
    ] {
        let Some(path) = model(name) else {
            eprintln!("{name} missing; skipping");
            continue;
        };
        let out = run(&path, &frames);
        let (max, mean) = alpha_diff(&reference, &out);
        eprintln!("{name}: alpha difference max {max}/255, mean {mean:.3}/255");
        assert!(max <= max_allowed && mean <= mean_allowed, "{name}: alpha differs too much");
    }
}

#[test]
fn rejects_wrong_frame_size() {
    let Some(path) = model("rvm_mobilenetv3_1280x720_r0.4_fp32_rgba.onnx") else {
        eprintln!("model missing; skipping");
        return;
    };
    let mut rvm = Rvm::load(&path, RvmOptions { accelerator: Accelerator::Cpu, ..Default::default() }).unwrap();
    assert_eq!(rvm.fixed_size(), Some((1280, 720)));
    let mut f = Frame::new(640, 360, Duration::ZERO);
    assert!(rvm.process(&mut f).is_err());
}

/// CUDA keeps the recurrent state on the GPU (see rvm/cuda_io.rs); it must match the
/// CPU over several frames, so the state really carries over, and again after a reset.
/// Needs a working CUDA setup; skipped otherwise.
#[cfg(feature = "cuda")]
#[test]
fn cuda_device_state_matches_cpu() {
    let Some(path) = model("rvm_mobilenetv3_1280x720_r0.4_fp32_rgba.onnx") else {
        eprintln!("model missing; skipping");
        return;
    };
    let mut cuda = match Rvm::load(&path, RvmOptions { accelerator: Accelerator::Cuda, ..Default::default() }) {
        Ok(rvm) => rvm,
        Err(e) => {
            eprintln!("CUDA unavailable ({e}); skipping");
            return;
        }
    };
    let frames = clip(1280, 720, 6);
    let reference = run(&path, &frames);
    for pass in ["first pass", "after reset"] {
        let out = process_all(&mut cuda, &frames);
        let (max, mean) = alpha_diff(&reference, &out);
        eprintln!("CUDA vs CPU, {pass}: alpha difference max {max}/255, mean {mean:.3}/255");
        // GPU convolutions round differently, so allow a little more than fp32-vs-fp32 on the CPU.
        assert!(max <= 8 && mean <= 0.2, "{pass}: CUDA alpha differs too much from CPU");
        cuda.reset();
    }
}
