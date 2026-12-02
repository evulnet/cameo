# Cameo

![The sample video playing over a browser on a Windows desktop, with its background removed, next to the launcher](assets/screenshot.jpg)

Play a video with the background removed, so the subject floats on your desktop
in a transparent, always-on-top, click-through window. Think a hi-res Clippy or Bonzi
Buddy, but it's the host of your favorite podcast or YouTube video.

Cameo separates the subject with [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting)
(fast, real time), [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) (much cleaner
edges, slower than real time, so playback buffers first), or a simple chroma key. It
renders the result with `wgpu`. Ways to use it:

- **Play** (`cameo play`): show the video as an overlay, with its sound, matting as it
  goes, with pause, seeking, volume and playlists.
- **Launcher** (`cameo` with no arguments): a window to make a playlist (and open or
  save it as `.m3u8`; drag a row to move it), press play or **Shuffle** (its videos in a random
  order, the list left as it is), or play one video of it with its ▶ (or a double-click). Each row's ☰ menu
  (or a right-click) mattes that video or folder ahead, or saves it transparent.
  With MatAnyone 2 each video shows how much of it is matted ahead. The options stay folded
  away under **Options** (with a line saying what they're set to) until you open them;
  what you change, there or while playing (the volume, the size), is remembered.
  The first time it opens, a short setup guide shows what this PC has (graphics card, its
  memory), explains RVM and MatAnyone 2 (speed, matting ahead, downloads, license), says
  whether MatAnyone 2 will run well here, and gets what the choice needs (MatAnyone 2, the
  NVIDIA libraries, TensorRT). **Setup guide…** in About runs it again.
  While a video plays, the launcher says what it is, how it's being matted (such as RVM
  on TensorRT, with the model made for 1920x1080), and, with MatAnyone 2, how far it is from
  starting and why it waits.
  What it's downloading or getting ready shows above the playlist: each step, how much has
  come, what's next, and what Play does meanwhile. Closing the launcher asks first, and it
  carries on from where it got to next time it opens.
- **Save transparent** (`cameo render`, or **Save transparent…** in a video's menu in the launcher): matte
  the whole video and save it with its background removed, as a video with an alpha
  channel and the original sound: WebM (VP9, small; browsers, OBS) or MOV (ProRes 4444,
  large; video editors). The sound is copied as it is when the format takes it. Videos
  with their own transparency, like these, play as they are, with no matting (unless
  `--matte` says otherwise).

> Status: 1.1 release candidate. Windows and macOS are tested. The Linux build is a
> preview: it builds and passes the tests, but the transparent overlay hasn't been tried on
> it yet (see [Platform notes](#platform-notes)).

## Download

On a Mac (Apple silicon), install it with [Homebrew](https://brew.sh), which brings ffmpeg
too, and run `cameo`:

```sh
brew install evulnet/tap/cameo
```

That puts `cameo` on the PATH (in `/opt/homebrew/bin`), with the rest of it (models, the
sample video, the setup scripts) in `/opt/homebrew/opt/cameo/libexec`. No quarantine to
clear: Homebrew's download isn't quarantined. `brew upgrade cameo` gets new releases and
`brew uninstall cameo` removes it. Your settings and MatAnyone 2 (set up from the launcher)
live in `~/Library/Application Support/cameo`, and the matte cache in `~/Library/Caches`,
so they stay through upgrades.

Packages for Windows, macOS (Apple silicon) and Linux are on the
[releases page](https://github.com/evulnet/cameo/releases). Unzip one anywhere. Cameo
also needs [ffmpeg](https://ffmpeg.org): `winget install Gyan.FFmpeg` on Windows, `brew install
ffmpeg` on macOS, your package manager on Linux (or put it in an `ffmpeg` folder next to
Cameo). Then run `cameo` (on Windows, `cameow.exe`) for the launcher, and on Windows press
**Add to Start and right-click menus** there. The builds aren't signed: on macOS, clear the download
quarantine of the package first with `xattr -dr com.apple.quarantine cameo-macos-arm64`, and on Windows,
SmartScreen may ask you to confirm the first run.

To try it straight away, press **Try the sample video** in the launcher's empty playlist (or
leave "Add a sample video" ticked at the end of the first-start guide): a short clip of
someone signing the alphabet, which comes with Cameo.

The packages include the RVM model (GPL-3.0, see `models/LICENSE-RVM.txt`). On Windows,
matting runs on any GPU through DirectML; for NVIDIA's faster CUDA/TensorRT, run
`scripts\fetch-gpu-runtime.ps1` in the Cameo folder.

A Microsoft Store version, **Cameo Player**, is on the way. It's the same Cameo, signed, installed and
updated by the Store, with ffmpeg included and **Play with Cameo** on videos from the start (not on folders), but
it can't download from websites (**Add link…**, `cameo download`): the Store doesn't allow
that. For those, use a package from the releases page. See [Microsoft Store
build](#microsoft-store-build).

## Quick start (from source)

You need [Rust](https://rustup.rs) and `ffmpeg`/`ffprobe` on your `PATH`.

```sh
./scripts/fetch-models.sh            # or scripts\fetch-models.ps1 on Windows
cargo run --release -- play my-video.mp4 --loop
cargo run --release                  # or open the launcher
```

`cameo play` (or just `cameo`) takes any number of videos, folders (the videos in them,
sorted by name) and `.m3u`/`.m3u8` playlists (which can list folders and other playlists), and plays them in turn. `--loop` repeats the video, or
the whole playlist. Options you don't give come from the launcher's settings, kept in
`settings.toml` (`%APPDATA%\cameo` on Windows, `~/Library/Application Support/cameo` on
macOS, `~/.config/cameo` on Linux). The volume is remembered from one video to the next.

On Windows, `cameo install` adds **Play with Cameo** to the right-click menu of videos and
folders, and Cameo to the Start menu (for the current user; `cameo uninstall` removes
them, and the launcher has a button for both). On Windows 11 the entries are under **Show
more options**. They run `cameow.exe`, which is Cameo without a console window: it logs to
`cameo.log` next to the settings, and shows errors in a dialog. For a bug report, turn on
the launcher's detailed log (or pass `--debug`): it adds what Cameo and ffmpeg were doing.
Then **About → Copy diagnostics** in the launcher copies the versions, GPU, settings and the
end of the log, with your videos' names and folders masked, to paste into the report.
About also frees up space: the matte cache, and MatAnyone 2's environment (about 6 GB).
The right-click menu, the Start menu entry and the launcher's Play button all run the same
`cameow.exe play`, so they all use the launcher's current settings: a change there applies
to the next video you open any of those ways. Options given on a command line win over the
settings for that run, but aren't saved.
When it opens, the launcher asks GitHub which release is the newest (one request, with the
system's `curl`) and says so above the playlist if there's a newer one; turn that off in About.
Cameo collects no data: see the [privacy policy](PRIVACY.md).

To play something from YouTube, Vimeo and [many other
sites](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md), press **Add link…** in
the launcher and paste its link (or run `cameo download URL...`). It's downloaded, at most
1080p, to Videos/Cameo (Movies/Cameo on macOS; change it under Downloads in the launcher's
advanced settings, or with `-o`), and added to the playlist. This uses
[yt-dlp](https://github.com/yt-dlp/yt-dlp), with [Deno](https://deno.com) for YouTube. They
aren't part of Cameo: the first time, Cameo offers to get them from their GitHub releases
(about 75 MB, checked against the releases' checksums) into a folder of its own, and updates
them at most once a day, before a download. Only download videos you have the right to.
(Not in the Microsoft Store version.)

The subject starts out standing on the taskbar, over the Start button (on Windows; elsewhere,
at the bottom middle of the screen). `--stand` picks another spot along the bottom: `left` or
`right` put the whole video against that edge, so a subject that walks around stays on
screen; `center` or a percentage like `30%` centre the subject there. With more than one
screen, `--screen` picks which: `main` (the default), `mouse` (the one with the mouse
pointer, so the right-click menu plays on the screen you clicked on) or a number, counting
from 1 left to right; on Windows each screen's own taskbar is used. Moved to a screen with
a different scaling, the overlay keeps its size on screen. Drag the subject somewhere else
and it stands there from then on, its feet where you left them (as **Where you last put it**
under Stands in the launcher; picking another place there forgets it). `--pos X,Y` places
the window anywhere. Each video in a playlist plays at its own size, the overlay changing
size between them. Clicks on the
transparent parts of the overlay go to the windows underneath. Click the subject (or press
**Ctrl+Alt+C**, see `--hotkey`) to focus it: it gets an outline and these controls work. A
seek bar appears over its head while it's paused, seeking or buffering, with the volume
under it and a repeat toggle at its end; double-click the subject to bring them up while
it plays.

| Input | Action |
|---|---|
| Space or K | Pause / play |
| Left / Right | Back / forward 5 s (with Shift: 30 s) |
| J / L | Back / forward 10 s |
| 0-9, Home | Jump to 0%-90%, to the start |
| Click or drag on the seek bar | Seek |
| Mouse wheel, or drag the volume bar | Volume |
| Up / Down, or Ctrl + wheel | Make the subject bigger / smaller; remembered, as Size in the launcher |
| M | Mute |
| R, or click the repeat icon | Repeat on / off |
| B | Loop part of the video (A-B repeat): press at its start, again at its end, and again to stop looping (see below) |
| Drag either end of the loop on the seek bar | Move it |
| N / P, or the media keys | Next / previous video (P restarts the video if it's past 3 s) |
| S | Save a screengrab of the subject: a PNG with transparency, cropped to them, in Pictures/Cameo (`--snapshot-dir`, or Screengrabs in the launcher) |
| Double-click the subject | Show the seek bar and volume for a few seconds (they stay up while the mouse is over them) |
| Click the ⚠ (shown while nobody's in the picture) | Show the seek bar |
| Drag the subject | Move the overlay; remembered for next time |
| ? (or F1) | Show the controls on the overlay; again (or Esc) to hide them |
| Esc or the hotkey, or click anywhere else | Unfocus |
| O, or ⚙ at the end of the seek bar | Bring up the launcher: the open one, or a new one (only one is open at a time; opening it again brings that one to the front) |
| Q | Quit (or Ctrl+C in the terminal) |

### Loop part of a video

Press **B** where the part you want starts and again where it ends (half a second at least;
if the video ends first, the loop ends there):
from then on only that part plays, round and round, so a few seconds of someone waving
becomes a companion that idles on your desktop. The seek bar shows the loop in green, with
handles at its ends to drag. Its end moves (by up to half a second) to the frame that looks
most like its start, and the end fades into the start (**Fade round**, in Options >
Playback), so going round is smooth. It plays without sound until you press **M**
(**Without sound**, there too). Each video remembers its loop, and starts on it next time.
In the launcher it shows as 🔁 with its times, and its ☰ menu has **Clear loop**; press B
again while it plays to stop it. With MatAnyone 2 only the loop is matted, matting ahead
too. Repeat doesn't apply while a video loops part of itself; **Next** goes on to the next
video as usual.

`--interactive` makes the whole window take the mouse instead. `--start 1:30` starts part-way
in, and `--volume 50` / `--mute` set the sound.
On Linux the overlay can't see where the mouse is while clicks pass through, so use the hotkey.

```sh
# How fast is matting on this machine? (no window, works over SSH)
cargo run --release -- bench my-video.mp4 --width 1280

# Offline: matte once, then replay the result for free
cargo run --release -- render my-video.mp4                    # "my-video (transparent).webm"
cargo run --release -- render my-video.mp4 -o subject.mov     # ProRes 4444 with alpha
cargo run --release -- play subject.mov --loop               # its own alpha: no matting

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
| `tensorrt` | NVIDIA (Windows, Linux) | Fastest on NVIDIA. Builds an engine on the first run with each model, then caches it (see below) |
| `cuda` | NVIDIA (Windows, Linux) | |
| `directml` | Any DirectX 12 GPU (Windows) | No extra downloads; close to TensorRT on an RTX 5070 Ti |
| `coreml` | Apple Silicon (macOS) | Caches the compiled model (see below) |

TensorRT's engines and CoreML's compiled models go in `model-cache` in Cameo's data folder
(`%LOCALAPPDATA%\cameo` on Windows, `~/Library/Application Support/cameo` on macOS,
`~/.local/share/cameo` on Linux), or in `trt-cache`/`coreml-cache` next to the model if an older
version made one there.

```sh
cargo build --release --features tensorrt,cuda,directml
target/release/cameo bench my-video.mp4 --accel tensorrt --model models/<specialized model>.onnx
```

### NVIDIA libraries on Windows

CUDA and TensorRT need CUDA 13, cuDNN 9 and TensorRT 10 DLLs. Rather than installing
the CUDA toolkit, cameo fetches just the DLLs (~2.8 GB, from NVIDIA's official Python
wheels): on a PC with an NVIDIA card and without them, the launcher shows **Get NVIDIA
libraries** under the matting options, which puts them in `%LOCALAPPDATA%\cameo\gpu-runtime`.
New videos then play with TensorRT (or CUDA). By hand, or when building:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch-gpu-runtime.ps1
$env:ORT_CUDA_VERSION = "13"   # when building: use ONNX Runtime's CUDA 13 build
cargo build --release --features tensorrt,cuda,directml
```

That creates `gpu-runtime\`. Cameo finds it in the current directory, next to `cameo.exe`
or in its data folder (`%LOCALAPPDATA%\cameo\gpu-runtime`, where the launcher puts it), or
set `CAMEO_GPU_RUNTIME`. RTX 50-series (Blackwell) cards need CUDA 12.8 or newer, so older
system-wide CUDA installs won't do.

### Microsoft Store build

The Store version is built with the `store` feature, which leaves out downloading from
websites (**Add link…**, the Downloads setting and `cameo download`) and the check for new
versions (the Store updates it). It also doesn't offer
**Add to Start and right-click menus**: its package declares those. The package includes
ffmpeg (a GPL build from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds), pinned
with its checksum in the script; its license and source are in the package's `ffmpeg` folder).
Everything else is the same. To build it and make the `.msix` (needs makeappx and signtool, from the Windows SDK):

```powershell
$env:ORT_CUDA_VERSION = "13"
cargo build --release --locked -p cameo --features cuda,tensorrt,directml,store
powershell -ExecutionPolicy Bypass -File scripts\fetch-models.ps1
powershell -ExecutionPolicy Bypass -File scripts\package-msix.ps1 -TestSign
```

`-TestSign` signs it with a self-signed certificate, to install and try it on your own PC (the
script says how); the Store signs what's uploaded to it. The package's manifest is
`packaging/msix/AppxManifest.xml`. The release workflow builds the `.msix` as well, as an
artifact (`store-msix`), not in the GitHub release.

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

The Windows and Linux downloads (and Cameo Player) include fp16 RGBA models made this way for
1080p and 720p. With the default model and a GPU, cameo uses one of these for videos of
their size by itself, and the any-size model for the rest (on a Mac it keeps to the original,
which CoreML runs faster). Put more next to them, such as
`rvm_mobilenetv3_3840x2160_r0.125_fp16_rgba.onnx`, and it picks those too.

TensorRT builds an engine for each model the first time it opens it (a minute or two
before the first video of that size). On Windows, once the NVIDIA libraries are in place,
the launcher builds them in the background ahead of time (once per version of cameo);
`cameo warm-up` does the same from the command line.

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
| M4 Pro, macOS | CoreML | 50 ms | 32 ms | 146 ms |
| M4 Pro, macOS | CPU | 51 ms | | |

On macOS CoreML runs the model on the Neural Engine, which is fastest for the fp32 model
(68 ms on the GPU) but slow for fp16. `CAMEO_COREML_UNITS` (`all`, `gpu`, `ane` or `cpu`)
picks another, to compare.

With TensorRT the whole pipeline, decode included, runs at about 110 fps.

When playing (not in `cameo bench`) on Windows with CUDA or TensorRT and a specialized
model, the matted frame doesn't come back to the CPU: TensorRT writes it into a D3D12
buffer the overlay shares with CUDA, and the overlay copies it into place on the GPU.
That takes the 1080p TensorRT time from 6.3 to 5.2 ms per frame, with about a quarter
less CPU use. The overlay reads a frame back a few times a second, for clicks and placement.
It needs the video width to be a multiple of 64 pixels; otherwise, or with
`CAMEO_NO_GPU_SHARE=1`, frames go through the CPU as before.

The decoded frame doesn't come to the CPU either: with CUDA or TensorRT and a specialized
model, NVDEC decodes into GPU memory and a CUDA kernel turns it into the model's RGBA
input there. Where ffmpeg decodes instead (resizing for the model, say), frames come as
YUV, a third the size of RGBA, for the same kernel. At 1080p with TensorRT that takes the
CPU use of `cameo bench` down by 70%, and matting from 6.8 to 4.2 ms a frame.
`CAMEO_RGBA_INPUT=1` goes back to RGBA from ffmpeg, to compare.

Videos decode on the GPU's video decoder where there is one (NVDEC through CUDA, else
D3D11VA on Windows, VideoToolbox on macOS, VA-API on Linux), and ffmpeg falls back to the
CPU for formats the decoder can't do. For a 4K60 video that's about 1.2 CPU cores of
decoding rather than 3.3. **Decoding on the GPU** in the launcher, or `--hwdec off`, turns
it off; `--hwdec cuda` (or another ffmpeg `-hwaccel` method) picks one.

On Windows with an NVIDIA GPU, a video whose matte is cached (or that has its own alpha)
doesn't touch the CPU at all once playing: ffmpeg only takes the H.264 or HEVC stream out
of its file, NVDEC decodes it, and each frame is copied on the GPU into the overlay's
memory, where its colours are converted. For 4K that's 0.35 ms of CPU per frame rather
than 14 (about half the whole app's CPU use while playing), and 0.2 ms rather than 3.6 for
1080p. Playback starts the usual way and NVDEC takes over within a second, once the
overlay is up. It doesn't for videos played resized, at a varying frame rate, or not in
8-bit 4:2:0; `CAMEO_NO_NVDEC=1` turns it off.

On macOS it's the same with VideoToolbox: it decodes into IOSurfaces, which Metal reads
as they are, rather than ffmpeg copying each frame back for the overlay to upload again.
On an M4 Pro that's 0.9 ms of CPU per 4K60 frame rather than 5.7, and 0.3 rather than 3.6
for 1080p (for decoding; the upload saved is on top). It takes over the same way, and
`CAMEO_NO_NVDEC=1` turns it off too.

## High-quality matting: MatAnyone 2

RVM is fast but its edges are soft: a pale halo of background shows around the subject,
most visibly on a busy desktop. [MatAnyone 2](https://github.com/pq-yang/MatAnyone2)
(CVPR 2026) gives much tighter edges, but it's heavier. With `--matte matanyone2`, Cameo
mattes ahead of playback into a cache on disk and starts playing once it can play through
to the end without stopping:

```powershell
cameo setup-matanyone2      # once; or "Set up MatAnyone 2" in the launcher
cameo play my-video.mp4 --matte matanyone2
```

Setting up downloads its own Python, PyTorch, MatAnyone 2 and its weights (about 6 GB)
into one folder, `%LOCALAPPDATA%\cameo\matanyone2-env` (`~/Library/Application Support/cameo/`
on macOS, `~/.local/share/cameo/` on Linux); nothing needs installing first, and deleting
the folder removes it. Until it's set up, playing with MatAnyone 2 uses RVM instead. To use
a Python environment of your own, give `--ma2-python` and `--ma2-source` (or set them in
the launcher).

- Each frame is matted once. The cache (about 40 KB per 1080p frame, in the user cache
  directory or `--cache-dir`) is reused when you seek back or play the video again.
  The seek bar shows which parts are ready.
- While it buffers, a line under the spinner says what it's waiting for: MatAnyone 2
  starting, getting ready for a new video size (the first time with TensorRT or compiled),
  or about how long is left.
- Seeking into an unmatted part restarts matting there and buffers again. MatAnyone 2
  needs to be told who to follow, so RVM (`--model`, `--accel`) finds the subject in the first frame.
  That first mask is rough, so after about 3 seconds MatAnyone 2 goes back over them,
  starting from its own matte by then (`CAMEO_MA2_NO_REFINE=1` turns this off).
- When matting is slower than the video, how long the first wait is depends on the
  video's length: with matting at 70% of real time, playing to the end needs about a third
  of the remaining video matted first. Even a little slower than real time adds up on a
  long video: 90% of real time, on a 100-minute 60 fps video, is about a 9-minute wait. Two
  advanced options, both off by default, help (see [Speed and quality](#speed-and-quality-what-to-adjust)):
  matting 50 and 60 fps videos at half their frame rate, and a limit on the wait.
- `--ma2-size` sets the resolution MatAnyone 2 works at (the shorter side, default 720).
- **Matte ahead** in a video's or folder's menu in the launcher (or `cameo prepare VIDEOS...`,
  with files, folders or playlists) mattes it now, so it plays without buffering later.
  Stopped part way, it carries on from there next time. Videos are kept up to the
  cache's size limit (50 GB by default, or none; in Options, Advanced, and the first-start guide), dropping the ones played longest ago.
  With **Always matte ahead** (Options, Matting, or on the setup guide's MatAnyone 2 page; off by default),
  the launcher mattes the playlist's videos by itself whenever nothing's playing, or while a
  video already matted plays (the next to play first; it stops when playing gets to one that
  isn't, which mattes as it plays); without it,
  adding videos offers to.
- MatAnyone 2 gives only the matte, so at soft edges the video's pixels still hold some of
  the old background, which shows as a faint halo. Cameo estimates the subject's own colour
  there instead (blur fusion, Forte and Pitié 2021), on the GPU as each frame is drawn
  (on the CPU for saved videos). **Edge clean-up** in the launcher (`--edge-cleanup`, 0
  to 1) sets how much; `CAMEO_NO_FOREGROUND=1` turns it off, to compare.
- Playing from the cache, frames come from ffmpeg as YUV and the GPU turns them into
  RGB, so even 4K60 plays without dropping frames: about 5 ms of work per 4K frame and
  1.3 ms per 1080p one (RTX 5070 Ti, i5-14600KF). Looping back to the start is seamless.

RTX 5070 Ti, 1080p source at 25 fps:

| `--ma2-size` | Matting speed | Compiled or with TensorRT | Wait before playing a 10-minute video |
|---|---|---|---|
| 1080 | 21 fps | 28–30 fps | about 1.5 min (none when compiled) |
| 720 (default) | 49 fps | 67–69 fps | none |
| 540 | 83 fps | 108–114 fps | none |

On an M4 Pro (PyTorch on the GPU through Metal) it's 1.2 fps at 1080, 4.0 at 720 and 9.8
at 540, so a video plays after waiting for most of it to be matted.

At 720 the edges look nearly as sharp as at 1080; at 540 they're slightly softer.

On NVIDIA GPUs the worker replays each part of the network as a recorded CUDA graph,
keeps the weights in fp16 and uses a faster memory read-out; the mattes match the
original code's to within fp16 rounding. On top of that, its convolutional parts (all but
the object transformer) run as TensorRT engines if `torch_tensorrt` is installed, or
otherwise are compiled with `torch.compile` if Triton is: either is about 40% faster again
(49 to 67 fps compiled and 69 with TensorRT at 720p on an RTX 5070 Ti, with mattes within
one level of the plain ones). The setup script installs Triton with CUDA PyTorch; for
TensorRT too (about 3 GB more), run `cameo setup-matanyone2 --tensorrt` (or **Add TensorRT** in the launcher, which also
says which of these MatAnyone 2 is using). TensorRT
starts matting sooner (the first frames after a seek aren't slower) and uses the least CPU,
but a little more GPU memory (2.9 GB at 720p, to 2.7 compiled and 2.3 plain).
`CAMEO_MA2_TENSORRT=0` or `CAMEO_MA2_COMPILE=0` turns either off, to compare.

Compiled, the first time for each frame size takes a minute or two (shown as starting
MatAnyone 2); later, the code loads from PyTorch's cache in about 5 s. TensorRT engines
don't hold up playback: a new frame size starts at once without them, at about the plain
speed, while a background process builds them (two to five minutes, slower while matting
shares the GPU), and they're swapped in as they're ready. That process carries on if you
quit, and its messages go to `worker/tensorrt/build.log`. The engines go in Cameo's cache
directory under `worker/tensorrt` (about 300 MB for each size) and load in about a second
later. Other GPUs and the CPU run the original code.

Frames go to the worker as the video's own YUV, which it converts to RGB on its GPU the
way the overlay does, rather than as RGB from ffmpeg: half the bytes, and no conversion
on the CPU. On the 5070 Ti that's about 12% less CPU for the whole app while matting
1080p at 60 fps; the mattes are the same to within rounding (99% of pixels within one
level). `CAMEO_MA2_RGB=1` sends RGB, to compare.

MatAnyone 2 is under the [NTU S-Lab License 1.0](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt):
**non-commercial use only**. It isn't bundled with Cameo; the setup script downloads it.

## Speed and quality: what to adjust

Everything that trades speed for quality, in one place. Most are launcher settings (in
its Advanced section unless the table says Playback or Matting) as well as command-line
options (see `cameo play --help`); options you don't give on the command line come from
the launcher's settings.
The defaults suit an NVIDIA RTX card; on a slower GPU, or a Mac, the first few are the
ones that matter.

**Either kind of matting**

| Lever | Faster or lighter when | What it costs |
|---|---|---|
| **Matting** (Matting; `--matte`) | `rvm` is real time almost anywhere; `matanyone2` is far sharper but needs a strong GPU and mattes ahead; `chroma` (green screen) costs nothing | RVM leaves a soft halo of background around the subject |
| **Decoding: On the GPU** (Playback; `--hwdec auto`, the default) | On: the GPU's video decoder decodes, leaving the CPU free | Nothing, normally. Turn it off (`--hwdec off`) if a video shows glitches, or if a GPU's decoder doesn't handle the codec |
| **Width** (`--width W`) | A smaller width decodes and mattes fewer pixels | The video itself plays at that resolution, so the subject is softer on screen |
| **Sharpen** (`--sharpen 1`; off by default, or 100% if ticked in the first-start guide) | Contrast adaptive sharpening (as in AMD's FidelityFX CAS) after the video is scaled to the overlay's size, crisping up a video played larger or smaller than it is. It holds back where there's contrast already, so even 100% stays subtle; it costs a little GPU time per window pixel | Too much shows as grain or thin bright lines along edges. It sharpens the colour only, not the subject's outline |

**RVM**

| Lever | Faster or lighter when | What it costs |
|---|---|---|
| **Accelerator** (`--accel`) | `auto` picks the first that works of TensorRT, CUDA, DirectML (Windows) and Core ML (macOS), then the CPU | TensorRT needs a specialized model (below), and builds an engine the first time for each (a minute or two). See [GPU acceleration](#gpu-acceleration) |
| **Model** (`--model`) | A [specialized model](#specialized-models-much-faster-on-gpus) for one resolution is several times faster on GPUs, and fp16 slightly faster again | Other video sizes are scaled to fit it. fp16 differs a little at about 0.1% of soft-edge pixels |
| **Downsample ratio** (`--ratio`) | Lower finds the subject at a coarser resolution, then refines the edges at full size | Too low misses thin things (fingers, hair); picked from the frame size by default |

**MatAnyone 2**

| Lever | Faster or lighter when | What it costs |
|---|---|---|
| **Detail** (Matting; `--ma2-size`) | Lower: 720 (the default) is more than twice as fast as 1080, and 540 about 1.7× faster again | Below 720, edges get slightly softer. It's the shorter side of the frames MatAnyone 2 sees; the video still plays at its own resolution |
| **TensorRT** (**Add TensorRT** under Matting; `cameo setup-matanyone2 --tensorrt`) | Installed: about 40% faster on NVIDIA, and it uses the least CPU | About 3 GB to download, 300 MB of engines per frame size (built in the background the first time), and a little more GPU memory |
| **50/60 fps videos: Matte at half the frame rate** (`--ma2-half-rate`) | On: MatAnyone 2 mattes every other frame of videos over 40 fps, and the frames between get the average of the mattes either side. About 1.6× faster (40 s of 1080p60 on an RTX 5070 Ti: 30 s instead of 49 s), which is often the difference between starting at once and waiting minutes | In fast movement (a hand waved quickly), an edge can look slightly doubled for a frame. Videos of 30 fps or less aren't affected. The matte is cached apart from the full-rate one, so switching mattes the video again |
| **MA2 memory** (`--ma2-memory FRAMES`, `--ma2-memory-every FRAMES`) | By default MatAnyone 2 remembers the subject from the frame where it started matting and the latest 14 others, one every 10 frames: about 5 seconds of video at 25 or 30 fps, 2.5 at 60. Fewer frames is faster: MatAnyone 2's own 5, one every 5 (Cameo's default before 1.1), is about a fifth faster (76 fps instead of 63 at 720 on an RTX 5070 Ti) | If a face (or anything) is covered for longer than that, it's remembered only from where matting started, and may drop out until a new start (see [When part of the subject goes missing](#when-part-of-the-subject-goes-missing)). More frames, or further apart, reach further back. More frames are slower: 25 about a fifth slower than 15, 40 nearly a third. Further apart costs nothing, but follows changes (lighting, a turn of the head) more slowly. The matte is cached apart, so changing these mattes the video again. Settings from before 1.1 with the old default move to the new one |
| **Recover with RVM** (Advanced; `--ma2-recover`; on by default, and in the first-start guide) | Off is about 9% faster (66 fps instead of 60 at 720 on an RTX 5070 Ti). On, RVM looks at every third frame too, and when MatAnyone 2 has lost part of the subject that RVM still sees (a face, after something passed in front of it) for a few frames, MatAnyone 2 starts again from there with RVM's mask, as after a seek. It only counts what looks as it did when both last had it as the subject (remembering a few looks, so arms crossing in front of a face don't make the face unfamiliar), so something in front of the subject doesn't start it; and only where RVM sees about as much of the subject as MatAnyone 2 has, at least, so it seldom starts again in cartoons, which RVM sees poorly | A second copy of RVM in GPU memory. It helps only where a seek to the same spot would. A new start can bring in someone who came into view touching the subject, as a seek there would. It waits 3 seconds after each start before looking, and longer each time if it keeps starting again. The lost part still drops out for a moment (a few frames) before it comes back. The matte is cached apart, so turning it on mattes the video again, except one already matted to the end without it, which plays as it is (to matte it again with it, delete its folder, named after the video, in the cache folder). See [When part of the subject goes missing](#when-part-of-the-subject-goes-missing) |
| **Matting ahead: Wait at most** (`--buffer-max SECONDS`) | On: playback starts after at most that long instead of waiting until it can play to the end without stopping | When the lead runs out, playback stops to matte ahead again: on a video matted at 90% of real time with a 30 s limit, a pause of about 30 s every five minutes or so |
| **Matte ahead** (a video's menu in the playlist; `cameo prepare`) | Matting before you watch: it then plays with no wait at all | The time to matte it, and disk space: about 40 KB per 1080p frame (over 8 GB for an hour at 60 fps) |
| **Matte cache: Keep up to** (`cache_limit_gb` in `settings.toml`, 0 for no limit; 50 GB by default, and in the first-start guide) | Bigger keeps more videos matted for next time (an hour of 1080p at 30 fps is about 4 GB) | Disk space |
| **Matte cache: made with other settings** (Advanced, under the cache's size, when there are any) | Each video's matte is kept for each combination of the settings it depends on (Quality, half rate, MA2 memory, Recover with RVM), so after changing one, the old mattes stay behind unused. **Delete** frees their space | They're used again if you change back, and have to be matted again once deleted. Mattes from before 1.1 count once the launcher has seen their video in the playlist with the matte it uses now; others are left to the size limit. A video with the same file name that isn't in the playlist could have its matte counted as one of these |
| **Going back over a run's start** (`CAMEO_MA2_NO_REFINE=1` turns it off) | Off saves matting about 3 seconds of frames again after each seek | The first frames after a seek keep RVM's rougher first guess |
| **Edge clean-up** (Matting; `--edge-cleanup`) | Free when playing (it runs on the GPU as frames are drawn) | Slower to save a transparent video, where it runs on the CPU |

Other settings (the size on screen, the shadow, the edge softness) are drawn by the
overlay on the GPU and cost next to nothing.

### When part of the subject goes missing

MatAnyone 2 follows the subject it was shown when matting started, from what it remembers
of the last few seconds (see MA2 memory in [Speed and quality](#speed-and-quality-what-to-adjust)). If something covers part of the subject for longer than that (both
arms in front of a face, say), it can stop counting that part as the subject: the face is
transparent until it's uncovered, and sometimes part of it (a mask, glasses, a beard, anything
that looks unlike the rest) stays transparent for the rest of the video. RVM doesn't have this
problem, as it looks at each frame afresh, though its edges are rougher.

What helps, best first:

1. **Recover with RVM** (on by default; Matting > Advanced; `--ma2-recover`). When MatAnyone 2 has lost a
   part that RVM still sees, it starts again there from RVM's mask. The part drops out for a
   moment, then comes back for good. It costs about 9% of the matting speed and the matte is
   made again (it's cached apart). Each time it starts again, it logs `MatAnyone 2 is missing
   part of the subject RVM sees at 1:23: starting again from there`, so you can check it
   noticed:

   ```powershell
   cameo render clip.mp4 --matte matanyone2 --ma2-recover -o out.webm 2>&1 | Select-String "missing part"
   ```

   It doesn't start again for things in front of the subject, for a subject that's merely
   moved, or (mostly) in cartoons, which RVM sees poorly.
2. **Seek** past the spot: MatAnyone 2 starts again wherever you seek to, from RVM's mask.
3. **MA2 memory** (Matting > Advanced; `--ma2-memory 25`, or `--ma2-memory-every 20`, say):
   remembers further back than the default 5 seconds or so, so a longer cover-up is bridged
   without starting again. Further apart is free, but follows changes more slowly.
4. **RVM** (`--matte rvm`) for that video.

## Touch-ups

On screen (and in screengrabs, but not in saved videos):

- **Edges** (`--edge-softness`, -1 to 1): below 0 makes the subject's outline crisper,
  above 0 softer.
- **Shadow** (`--shadow drop`, the default; `--shadow ground`, or `--shadow off`): a soft
  shadow under the subject, so they look like they're standing on something. *Under the feet* is an
  oval on the ground; *drop shadow* is their silhouette, blurred and moved away from the
  light. `--shadow-strength` and `--shadow-softness` (0 to 1) set how dark and blurred it
  is; for a drop shadow, `--shadow-angle` is where the light comes from (degrees from
  straight above; -45, the default, is the top left) and `--shadow-distance` how far it
  falls (a share of the video's height, 0.03 by default). The window leaves room around
  the video for it, so it isn't cut off where the subject reaches the edge of the frame.

## How it works

```
cameo-decode    ffmpeg CLI (on the GPU's decoder) -> raw RGBA frames (YUV when the overlay converts them;
                on Windows, NVDEC straight into the overlay's GPU memory; on macOS, VideoToolbox
                into IOSurfaces)
     |
cameo-matte     writes the subject matte into the alpha channel (RVM via ONNX Runtime, or chroma key)
     |
cameo-overlay   winit window (transparent, borderless, always on top, click-through) + wgpu

cameo-audio     ffmpeg CLI -> PCM -> cpal; the sound is the clock video frames follow
```

Decoding and matting run on a worker thread, paced to the video's frame rate. If live
matting can't keep up, frames are dropped so playback stays in sync. MatAnyone 2 runs in
a Python process that Cameo feeds frames to; its mattes go into the disk cache, and
playback reads them from there.

## Platform notes

| Platform | Transparent overlay |
|---|---|
| macOS | Works (Metal) |
| Windows | Works (DX12 presenting through DirectComposition) |
| Linux X11 | Needs a running compositor |
| Linux Wayland | Works on compositors that allow transparent windows; GNOME doesn't keep it always on top |

## Roadmap

- [x] Overlay on Windows
- [x] Verify the overlay on macOS
- [ ] Verify the overlay on Linux
- [x] Global hotkey, click-to-focus, pause and seeking
- [x] Higher-quality matting (MatAnyone 2) with buffered playback
- [x] Sound, volume, playlists, a launcher and Windows right-click menu entries
- [x] Faster MatAnyone 2 (CUDA graphs, fp16 weights): real time at 720p
- [x] Matted frames stay on the GPU (CUDA -> D3D12) on Windows
- [x] Matte ahead of time; edge touch-ups and a shadow under the subject
- [x] 4K60 playback (YUV to RGB on the GPU)
- [x] Hardware decoding (NVDEC, D3D11VA, VideoToolbox, VA-API)
- [x] Decoded frames straight into the overlay's GPU memory (NVDEC, VideoToolbox), and into RVM (NVDEC)
- [ ] The same on Linux (VA-API)
- [x] Multi-monitor placement and per-monitor DPI
- [x] Loop part of a video (A-B repeat), with a smooth way round

## License

Cameo is free software under the [GNU General Public License, version 3](LICENSE) or (at
your option) any later version. Releases up to v0.1.3 were under MIT or Apache-2.0; from
then on it's GPL, like the Robust Video Matting model it ships with.

The Robust Video Matting models are licensed under GPL-3.0 by their authors. They aren't
in this repository (`scripts/fetch-models.*` downloads them); the release packages include
the standard model, with its license note in `models/LICENSE-RVM.txt`. MatAnyone 2,
downloaded by `cameo setup-matanyone2`, is for non-commercial use only (NTU S-Lab License 1.0). The NVIDIA
libraries fetched by `scripts/fetch-gpu-runtime.ps1` are under NVIDIA's licenses.

The sample video, `samples/sign-language-alphabet.mp4`, is "Alphabets - Ghanaian Sign
Language" by Uprising Man from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Alphabets_-_Ghanaian_Sign_Language.webm),
dedicated to the public domain (CC0); see `samples/CREDIT.txt`.
