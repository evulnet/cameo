# Cameo

Play a video with the background removed, so the subject floats on your desktop
in a transparent, always-on-top, click-through window.

Cameo separates the subject with [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting)
(or a simple chroma key) and renders the result with `wgpu`. It works in two modes:

- **Real time** (`cameo play`): decode, matte, and show each frame live.
- **Offline** (`cameo render`): matte the whole video once, at any speed, and write a
  file with an alpha channel. Play that back later with `--matte none`, at no inference cost.

> Status: early prototype. The pipeline works end to end. The transparent window
> still needs testing on each platform (see [Platform notes](#platform-notes)).

## Quick start

You need [Rust](https://rustup.rs) and `ffmpeg`/`ffprobe` on your `PATH`.

```sh
./scripts/fetch-models.sh            # or scripts\fetch-models.ps1 on Windows
cargo run --release -- play my-video.mp4 --loop
```

By default clicks pass through the overlay. To move it, pass `--interactive`; then you
can drag the subject around and press Esc to quit. Otherwise press Ctrl+C in the terminal.

```sh
# How fast is matting on this machine? (no window, works over SSH)
cargo run --release -- bench my-video.mp4 --width 1280

# Offline: matte once, then replay the result for free
cargo run --release -- render my-video.mp4 -o subject.mov     # ProRes 4444 with alpha
cargo run --release -- play subject.mov --matte none --loop

# Green-screen footage, no model needed
cargo run --release -- play greenscreen.mp4 --matte chroma --key 00b140
```

Run `cameo <command> --help` for all options (`--scale`, `--pos X,Y`, `--opacity`, `--ratio`, ...).

## GPU acceleration

Model inference uses [ONNX Runtime](https://onnxruntime.ai) through the [`ort`](https://ort.pyke.io) crate.
The default build runs on the CPU. Enable accelerators with Cargo features, then pick one with
`--accel`. The default, `--accel auto`, uses the best one available and falls back to the CPU.
An accelerator you name explicitly is required: if it can't load, Cameo exits with the error.

| Feature | Hardware | Notes |
|---|---|---|
| `tensorrt` | NVIDIA (Windows, Linux) | Fastest on NVIDIA. Builds an engine on the first run with each model, then caches it in `models/trt-cache` |
| `cuda` | NVIDIA (Windows, Linux) | |
| `directml` | Any DirectX 12 GPU (Windows) | No extra downloads; close to TensorRT on an RTX 5070 Ti |
| `coreml` | Apple Silicon (macOS) | Compiled model cached in `models/coreml-cache` |

```sh
cargo build --release --features tensorrt,cuda,directml
target/release/cameo bench my-video.mp4 --accel tensorrt --model models/<specialized model>.onnx
```

### NVIDIA libraries on Windows

CUDA and TensorRT need CUDA 13, cuDNN 9 and TensorRT 10 DLLs. Rather than installing
the CUDA toolkit, fetch just the DLLs (~2.8 GB, from NVIDIA's official Python wheels):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch-gpu-runtime.ps1
$env:ORT_CUDA_VERSION = "13"   # when building: use ONNX Runtime's CUDA 13 build
cargo build --release --features tensorrt,cuda,directml
```

That creates `gpu-runtime\`. Cameo finds it in the current directory or next to `cameo.exe`
(or set `CAMEO_GPU_RUNTIME`). RTX 50-series (Blackwell) cards need CUDA 12.8 or newer, so
older system-wide CUDA installs won't do.

### Specialized models: much faster on GPUs

The released RVM model accepts any resolution, which stops accelerators from optimizing
it well. `scripts/prepare_model.py` makes a copy for one resolution, with the downsample
ratio baked in. With `--rgba-io` the model also takes and returns 8-bit RGBA, so the
CPU does no per-pixel work:

```sh
pip install -r scripts/requirements.txt
python scripts/prepare_model.py --width 1920 --height 1080 --rgba-io          # fp32
python scripts/prepare_model.py --width 1920 --height 1080 --rgba-io --fp16   # half precision
```

The script checks the result against the original model and refuses to write it if
they disagree. Videos of other sizes are scaled and letterboxed to fit. fp32 matches
the original model to within rounding. fp16 is slightly faster, but about 0.1% of soft-edge
pixels (hair, motion blur) differ by up to ~10% opacity.

With CUDA or TensorRT and an RGBA model, RVM's recurrent state stays on the GPU between
frames, and only the frame itself crosses the bus.

### Benchmarks

1080p, `cameo bench`, matting time per frame (decode runs alongside and isn't included):

| Machine | Accelerator | Original model | Specialized fp32 RGBA | Specialized fp16 RGBA |
|---|---|---|---|---|
| RTX 5070 Ti, Windows 11 | TensorRT | | 5.7 ms | 5.7 ms |
| RTX 5070 Ti, Windows 11 | DirectML | 25.5 ms | 8.0 ms | 7.5 ms |
| RTX 5070 Ti, Windows 11 | CUDA | | 12.0 ms | 11.7 ms |
| M4 Pro, macOS | CPU / CoreML | 51 ms / 53 ms | not yet measured | |

With TensorRT the whole pipeline, decode included, runs at about 110 fps. About half of
the 5.7 ms is copying the frame to and from the GPU, which a zero-copy pipeline
(see the roadmap) would remove.

## How it works

```
cameo-decode    ffmpeg CLI -> raw RGBA frames
     |
cameo-matte     writes the subject matte into the alpha channel (RVM via ONNX Runtime, or chroma key)
     |
cameo-overlay   winit window (transparent, borderless, always on top, click-through) + wgpu
```

Decoding and matting run on a worker thread, paced to the video's frame rate. If matting
can't keep up, frames are dropped so playback stays in sync.

## Platform notes

| Platform | Transparent overlay |
|---|---|
| macOS | Expected to work (Metal) |
| Windows | Needs testing. wgpu surfaces may report opaque-only alpha on some backends; DirectComposition support may be needed |
| Linux X11 | Needs a running compositor |
| Linux Wayland | Works on compositors that allow transparent windows; GNOME doesn't keep it always on top |

## Roadmap

- [ ] Verify the overlay on Windows, macOS, and Linux
- [ ] Global hotkey to show/hide and toggle click-through
- [ ] Zero-copy GPU path (hardware decode -> inference -> present without CPU copies)
- [ ] Higher-quality offline models (BiRefNet / BEN2) with temporal smoothing
- [ ] Wallpaper mode (render behind desktop icons)
- [ ] Multi-monitor placement and per-monitor DPI

## License

Cameo is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The Robust Video Matting models are **not** included. They are downloaded separately by
`scripts/fetch-models.*` and are licensed under GPL-3.0 by their authors. The NVIDIA
libraries fetched by `scripts/fetch-gpu-runtime.ps1` are under NVIDIA's licenses.
