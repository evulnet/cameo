//! A video's soundtrack: decoded by the `ffmpeg` CLI (like the video) and played on the
//! default output device. Its playback position is the clock the video follows.

use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};

/// How far ahead of playback to decode.
const AHEAD: Duration = Duration::from_millis(500);

/// Plays a file's first audio stream. Dropping it stops playback.
pub struct Audio {
    shared: Arc<Shared>,
    rate: u32,
    channels: u16,
    _stream: StreamHolder,
    decoder: Option<std::thread::JoinHandle<()>>,
}

struct Shared {
    path: PathBuf,
    ffmpeg: PathBuf,
    queue: Mutex<Queue>,
    /// Wakes the decoder: there's room in the queue, or it must seek or stop.
    wake: Condvar,
    playing: AtomicBool,
    /// Volume 0..1 as f32 bits.
    volume: AtomicU32,
    muted: AtomicBool,
    stop: AtomicBool,
    /// Output latency estimate in microseconds.
    latency_us: AtomicU64,
}

struct Queue {
    samples: VecDeque<f32>,
    /// Bumped by every seek; data decoded for an older one is dropped.
    generation: u64,
    /// Media time, in seconds, of the start of this generation.
    base: f64,
    /// Frames (samples per channel) played since `base`.
    played: u64,
    /// When the last callback took data, and how many frames had been played before it.
    last: Option<(Instant, u64)>,
    /// The decoder reached the end of the sound for this generation.
    ended: bool,
    /// Decoding failed; playback continues without sound.
    failed: bool,
}

impl Audio {
    /// Starts at `start` seconds, paused. `Ok(None)` if the file has no sound or there's
    /// no output device; the video then plays silently by the wall clock.
    pub fn open(
        path: &Path,
        ffmpeg_dir: Option<&Path>,
        start: f64,
        volume: f32,
        muted: bool,
    ) -> anyhow::Result<Option<Self>> {
        let tool = |name: &str| ffmpeg_dir.map_or_else(|| PathBuf::from(name), |d| d.join(name));
        if !has_audio(&tool("ffprobe"), path)? {
            log::info!("{} has no sound", path.display());
            return Ok(None);
        }
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            log::warn!("no audio output device; playing without sound");
            return Ok(None);
        };
        let supported = device.default_output_config().context("querying the audio output device")?;
        let config = supported.config();
        let (rate, channels) = (config.sample_rate, config.channels);
        let shared = Arc::new(Shared {
            path: path.to_path_buf(),
            ffmpeg: tool("ffmpeg"),
            queue: Mutex::new(Queue {
                samples: VecDeque::new(),
                generation: 0,
                base: start.max(0.0),
                played: 0,
                last: None,
                ended: false,
                failed: false,
            }),
            wake: Condvar::new(),
            playing: AtomicBool::new(false),
            volume: AtomicU32::new(volume.clamp(0.0, 1.0).to_bits()),
            muted: AtomicBool::new(muted),
            stop: AtomicBool::new(false),
            latency_us: AtomicU64::new(0),
        });
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => build::<f32>(&device, config, shared.clone()),
            cpal::SampleFormat::I16 => build::<i16>(&device, config, shared.clone()),
            cpal::SampleFormat::U16 => build::<u16>(&device, config, shared.clone()),
            cpal::SampleFormat::I32 => build::<i32>(&device, config, shared.clone()),
            other => bail!("unsupported audio sample format {other:?}"),
        }?;
        stream.play().context("starting audio output")?;
        log::info!("playing sound at {rate} Hz, {channels} channels");
        let decoder = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("audio-decode".into())
                .spawn(move || decode_loop(&shared, rate, channels))?
        };
        Ok(Some(Self { shared, rate, channels, _stream: StreamHolder(stream), decoder: Some(decoder) }))
    }

    /// Continue from `secs` seconds into the file.
    pub fn seek(&self, secs: f64) {
        let mut q = self.shared.queue.lock().unwrap();
        q.generation += 1;
        q.base = secs.max(0.0);
        q.played = 0;
        q.last = None;
        q.samples.clear();
        q.ended = false;
        drop(q);
        self.shared.wake.notify_all();
    }

    pub fn set_playing(&self, playing: bool) {
        if self.shared.playing.swap(playing, Ordering::Relaxed) != playing {
            // Restart the interpolation from the next callback.
            self.shared.queue.lock().unwrap().last = None;
        }
    }

    pub fn set_volume(&self, volume: f32) {
        self.shared.volume.store(volume.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn set_muted(&self, muted: bool) {
        self.shared.muted.store(muted, Ordering::Relaxed);
    }

    /// Where playback is, in seconds into the file: what's coming out of the speakers
    /// now. `None` once the sound can't serve as the clock: it has ended or failed.
    pub fn position(&self) -> Option<f64> {
        let q = self.shared.queue.lock().unwrap();
        if q.failed || (q.ended && q.samples.is_empty()) {
            return None;
        }
        let rate = self.rate as f64;
        let latency = self.shared.latency_us.load(Ordering::Relaxed) as f64 / 1e6;
        let played = q.played as f64 / rate;
        let now = match q.last {
            // Between callbacks, move on with the wall clock, up to what's been handed over.
            Some((at, before)) if self.shared.playing.load(Ordering::Relaxed) => {
                (before as f64 / rate + at.elapsed().as_secs_f64()).min(played)
            }
            _ => played,
        };
        Some(q.base + (now - latency).max(0.0))
    }

    /// Whether there's sound decoded to play from the current position (or there won't be).
    pub fn primed(&self) -> bool {
        let q = self.shared.queue.lock().unwrap();
        q.failed || q.ended || q.samples.len() >= (self.rate as usize * self.channels as usize) / 10
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.shared.playing.store(false, Ordering::Relaxed);
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.wake.notify_all();
        if let Some(d) = self.decoder.take() {
            let _ = d.join();
        }
    }
}

/// Keeps the output stream alive. It's created on the player thread and only dropped,
/// never used, after that.
struct StreamHolder(#[allow(dead_code)] cpal::Stream);
// SAFETY: the stream is only ever dropped after creation, on the same thread that made
// it (the player thread owns `Audio` throughout).
unsafe impl Send for StreamHolder {}

fn build<T>(device: &cpal::Device, config: cpal::StreamConfig, shared: Arc<Shared>) -> anyhow::Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let stream = device.build_output_stream::<T, _, _>(
        config,
        move |out, info| {
            let ts = info.timestamp();
            let latency = ts.playback.duration_since(ts.callback);
            shared.latency_us.store(latency.as_micros() as u64, Ordering::Relaxed);
            if !shared.playing.load(Ordering::Relaxed) {
                return; // the buffer comes filled with silence
            }
            let gain = if shared.muted.load(Ordering::Relaxed) {
                0.0
            } else {
                // Squared, so the volume steps sound even.
                let v = f32::from_bits(shared.volume.load(Ordering::Relaxed));
                v * v
            };
            let mut q = shared.queue.lock().unwrap();
            let frames = (out.len() / channels).min(q.samples.len() / channels);
            let before = q.played;
            for (o, s) in out[..frames * channels].iter_mut().zip(q.samples.drain(..frames * channels)) {
                *o = T::from_sample(s * gain);
            }
            q.played += frames as u64;
            if frames > 0 {
                q.last = Some((Instant::now(), before));
            }
            drop(q);
            shared.wake.notify_all();
        },
        |e| log::warn!("audio output: {e}"),
        None,
    )?;
    Ok(stream)
}

fn has_audio(ffprobe: &Path, path: &Path) -> anyhow::Result<bool> {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0"]).arg(path);
    cameo_core::no_console(&mut cmd);
    let out = cmd.output().context("running ffprobe")?;
    Ok(out.status.success() && !String::from_utf8_lossy(&out.stdout).trim().is_empty())
}

/// Decodes from the current position into the queue, keeping `AHEAD` of playback, and
/// starts over whenever there's a seek.
fn decode_loop(shared: &Shared, rate: u32, channels: u16) {
    let frame_bytes = 4 * channels as usize;
    let ahead = (AHEAD.as_secs_f64() * rate as f64) as usize * channels as usize;
    let mut buf = vec![0u8; 4096 * frame_bytes];
    let stopped = || shared.stop.load(Ordering::Relaxed);
    while !stopped() {
        let (generation, base) = {
            let q = shared.queue.lock().unwrap();
            (q.generation, q.base)
        };
        let mut child = match spawn(shared, base, rate, channels) {
            Ok(c) => c,
            Err(e) => {
                log::warn!("can't decode the sound: {e:#}");
                shared.queue.lock().unwrap().failed = true;
                return;
            }
        };
        let mut out = child.stdout.take().unwrap();
        let mut carry = Vec::new();
        loop {
            // Wait for room, a seek, or the end.
            {
                let q = shared.queue.lock().unwrap();
                let q = shared
                    .wake
                    .wait_while(q, |q| q.generation == generation && q.samples.len() >= ahead && !stopped())
                    .unwrap();
                if q.generation != generation || stopped() {
                    break;
                }
            }
            let n = match out.read(&mut buf) {
                Ok(0) | Err(_) => {
                    let mut q = shared.queue.lock().unwrap();
                    if q.generation == generation {
                        q.ended = true;
                    }
                    // Nothing more to do until a seek (or stop).
                    let _q = shared.wake.wait_while(q, |q| q.generation == generation && !stopped()).unwrap();
                    break;
                }
                Ok(n) => n,
            };
            carry.extend_from_slice(&buf[..n]);
            let whole = carry.len() / frame_bytes * frame_bytes;
            let mut q = shared.queue.lock().unwrap();
            if q.generation != generation {
                break;
            }
            q.samples.extend(carry[..whole].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
            drop(q);
            carry.drain(..whole);
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn spawn(shared: &Shared, start: f64, rate: u32, channels: u16) -> anyhow::Result<Child> {
    let mut cmd = Command::new(&shared.ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if start > 0.0 {
        cmd.args(["-ss", &format!("{start:.6}")]);
    }
    cmd.arg("-i").arg(&shared.path);
    cmd.args([
        "-vn",
        "-sn",
        "-map",
        "0:a:0",
        "-f",
        "f32le",
        "-ac",
        &channels.to_string(),
        "-ar",
        &rate.to_string(),
        "-",
    ]);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    cameo_core::no_console(&mut cmd);
    let mut child = cmd.spawn().context("running ffmpeg for the sound")?;
    // It's stopped part way on every seek, which it complains about: only for --debug.
    cameo_core::Stderr::capture(&mut child, "ffmpeg (sound)");
    Ok(child)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(dir: &Path) -> PathBuf {
        let path = dir.join("tone.mkv");
        let ok = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2"])
            .args(["-f", "lavfi", "-i", "color=c=red:s=32x32:d=2", "-shortest"])
            .arg(&path)
            .status()
            .is_ok_and(|s| s.success());
        assert!(ok, "making the test video failed");
        path
    }

    #[test]
    fn detects_sound() {
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("skipping: no ffmpeg");
            return;
        }
        let dir = std::env::temp_dir().join(format!("cameo-audio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let with = tone(&dir);
        assert!(has_audio(Path::new("ffprobe"), &with).unwrap());
        let without = dir.join("silent.mkv");
        assert!(
            Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=32x32:d=1"])
                .arg(&without)
                .status()
                .unwrap()
                .success()
        );
        assert!(!has_audio(Path::new("ffprobe"), &without).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
