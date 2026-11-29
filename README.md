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
The default build runs on the CPU. Enable an accelerator with a Cargo feature, and Cameo falls
back to the CPU if the accelerator isn't available at runtime:

| Feature | Hardware | Example |
|---|---|---|
| `cuda` | NVIDIA (Windows, Linux) | `cargo run --release --features cuda -- play ...` |
| `tensorrt` | NVIDIA, fastest; builds an engine on first run, cached in `models/trt-cache` | `--features tensorrt,cuda` |
| `directml` | Any DirectX 12 GPU (Windows) | `--features directml` |
| `coreml` | Apple Silicon (macOS) | `--features coreml` |

CUDA and TensorRT need the matching NVIDIA libraries installed. RTX 50-series (Blackwell)
cards need CUDA 12.8 or newer.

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
`scripts/fetch-models.*` and are licensed under GPL-3.0 by their authors.
