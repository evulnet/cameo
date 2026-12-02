//! Playback with a matting model too slow for real time (MatAnyone 2): a producer mattes
//! ahead of the playhead into a disk cache, and playback waits until enough is ready to
//! play to the end without stopping (or for `--buffer-max` seconds at most).
//!
//! Seeking into matted parts is instant. Seeking elsewhere restarts the producer there,
//! seeded with a mask from RVM, and buffers again.

mod cache;
pub mod housekeeping;
mod worker;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context;
use cameo_core::{Frame, FrameSource, Matter, StreamInfo};
use cameo_decode::{DecodeOptions, FfmpegSource};

use cache::AlphaCache;
pub use worker::{Memory, WorkerConfig};

use crate::player::{Prepared, Provider, Readiness, format_time};

#[derive(Debug, Clone)]
pub struct BufferOptions {
    pub worker: WorkerConfig,
    /// Directory for the matte cache.
    pub cache_root: PathBuf,
    /// Keep the cache under this many bytes, deleting what was played longest ago.
    pub cache_limit: Option<u64>,
    /// Start playing after at most this long, even if playback will have to stop and
    /// buffer again later. `None` waits until it can play to the end without stopping.
    pub max_wait: Option<Duration>,
    /// Matte videos above `HALF_RATE_ABOVE` fps at half their frame rate (every other
    /// frame), the frames between getting the average of the mattes either side: about
    /// 1.6 times as fast (decoding is still every frame), at the cost of edges that can look a little doubled in fast movement.
    pub half_rate: bool,
    /// Leave estimating the subject's colour at soft edges to the overlay (on the GPU):
    /// frames are marked `edges` instead.
    pub gpu_edges: bool,
}

pub struct Buffered {
    source: FfmpegSource,
    shared: Arc<Shared>,
    info: StreamInfo,
    max_wait: Option<Duration>,
    alpha: Vec<u8>,
    /// MatAnyone 2 gives only alpha; this works out the subject's colour at soft edges,
    /// unless the overlay does (`gpu_edges`). Neither with CAMEO_NO_FOREGROUND=1, to compare.
    foreground: Option<cameo_matte::ForegroundEstimator>,
    gpu_edges: bool,
    /// Last time a buffering message was logged.
    logged: Option<Instant>,
    /// What buffering waits for, to show (see `Provider::status_text`).
    waiting_for: Option<String>,
    /// Playing on from a lead buffered earlier (see `keeps_playing`).
    flowing: bool,
    /// Time spent reading frames, their alpha and estimating edge colours, and how many.
    timing: [Duration; 3],
    timed: u64,
    producer: Option<JoinHandle<()>>,
}

struct Shared {
    cache: AlphaCache,
    /// The last measured matting speed for this video, so the next time it plays it
    /// can start at once if enough is matted, without measuring first.
    rate_file: PathBuf,
    total: Option<u64>,
    state: Mutex<State>,
    wake: Condvar,
}

#[derive(Default)]
struct State {
    /// Where the player wants frames from (set on seek); taken by the producer.
    request: Option<u64>,
    /// The part played on a loop: matting stops at its end, rather than the video's.
    span: Option<(u64, u64)>,
    loading: bool,
    /// Since when `loading` has been set.
    loading_since: Option<Instant>,
    /// The thread reading the worker's results has ended (it stopped, or failed).
    reader_done: bool,
    error: Option<String>,
    /// Where the video really ends, once the producer has decoded that far. The frame
    /// count from the container is only an estimate.
    end: Option<u64>,
    stop: bool,
    /// Matting speed while playback waits, and while it plays: slower then, as the two
    /// share the GPU. The lead to play from is planned with the second.
    rate: Rate,
    playing_rate: Rate,
    /// When playback last took a frame, so the matted ones can be told apart.
    played: Option<Instant>,
    was_playing: bool,
    /// The start of the run in progress, until it has been gone back over (see
    /// `REFINE_SECONDS`): matted, but not as well as it will be.
    refining: Option<std::ops::Range<u64>>,
    /// Frames gone back over so far.
    refined: u64,
    /// Lead-in frames matted so far (see `warm_until`).
    led_in: u64,
    /// The run (by its first frame) in which MatAnyone 2 lost part of the subject RVM
    /// sees, and the frame where that was noticed: set by the reader, for the producer to
    /// start a new run (`recover`).
    lost: Option<(u64, u64)>,
}

impl Buffered {
    /// `seed` gives a rough first-frame mask for each run (RVM). `decode` must give frames
    /// of the size `seed` accepts. `watch` (RVM too, on small frames) is for
    /// `WorkerConfig::recover`.
    pub fn new(
        video: &Path,
        decode: DecodeOptions,
        seed: Box<dyn Matter>,
        watch: Option<Box<dyn Matter>>,
        mut opts: BufferOptions,
    ) -> anyhow::Result<Self> {
        // Played frames go to the overlay, which can convert them from YUV itself. The
        // producer's go to the model's worker, as YUV it converts on its GPU (half the
        // bytes of RGB, and no conversion for ffmpeg); `CAMEO_MA2_RGB=1` sends RGB instead.
        let source = FfmpegSource::open(video, DecodeOptions { yuv: opts.gpu_edges, ..decode.clone() })?;
        let yuv = std::env::var_os("CAMEO_MA2_RGB").is_none();
        let decode = DecodeOptions { yuv, cuda: false, host_memory: true, loop_ahead: false, ..decode };
        let info = source.info();
        let half = opts.half_rate && info.fps > HALF_RATE_ABOVE;
        if half {
            log::info!("matting at half the frame rate ({:.0} fps)", info.fps / 2.0);
        }
        let key = cache_key(
            video,
            &info,
            source.retimed(),
            opts.worker.max_size,
            half,
            opts.worker.memory,
            opts.worker.recover,
        )?;
        let mut path = opts.cache_root.join(key).join("alpha.cache");
        if opts.worker.recover
            && cache::count(&path, info.width, info.height).ok().flatten().unwrap_or(0) == 0
            && let Some(plain) = finished_without_recover(
                video,
                &info,
                source.retimed(),
                opts.worker.max_size,
                half,
                opts.worker.memory,
                &opts.cache_root,
            )
            .ok()
            .flatten()
        {
            log::info!("playing the matte made without Recover with RVM, finished, as there's none with it yet");
            path = plain;
            opts.worker.recover = false;
        }
        let cache = AlphaCache::open(&path, info.width, info.height)?;
        housekeeping::touch(&path);
        if let Some(dir) = path.parent() {
            let memory = opts.worker.memory;
            housekeeping::note(dir, made_with(&info, opts.worker.max_size, half, memory, opts.worker.recover));
        }
        if let Some(limit) = opts.cache_limit {
            housekeeping::trim(&opts.cache_root, limit, &path);
        }
        if cache.len() > 0 {
            log::info!("matte cache has {} frames already ({})", cache.len(), path.display());
        }
        let rate_file = path.with_file_name("rate");
        let (previous, playing) = read_rates(&rate_file);
        // Where an earlier run found the video ends: the container's frame count is only
        // an estimate, and going by it, the last few frames would look unmatted (starting
        // MatAnyone 2 for nothing, on a video matted to the end).
        let end = read_end(&path);
        let rate = Rate { previous, ..Default::default() };
        let playing_rate = Rate { previous: playing, ..Default::default() };
        let shared = Arc::new(Shared {
            cache,
            rate_file,
            total: info.frames,
            state: Mutex::new(State {
                request: Some(decode.start_frame),
                end,
                loading: true,
                rate,
                playing_rate,
                ..Default::default()
            }),
            wake: Condvar::new(),
        });
        let producer = {
            let shared = shared.clone();
            let video = video.to_path_buf();
            let worker = opts.worker.clone();
            std::thread::Builder::new().name("matanyone2".into()).spawn(move || {
                let result = produce(&shared, &video, decode, seed, watch, &worker, half);
                let mut st = shared.state.lock().unwrap();
                st.loading = false;
                if let Err(e) = result {
                    // Logged here too: what's cached still plays, so it may not show otherwise.
                    log::warn!("MatAnyone 2 stopped: {e:#}");
                    st.error = Some(format!("{e:#}"));
                }
                drop(st);
                shared.wake.notify_all();
            })?
        };
        Ok(Self {
            source,
            shared,
            info,
            max_wait: opts.max_wait,
            alpha: vec![0; info.width as usize * info.height as usize],
            logged: None,
            waiting_for: None,
            flowing: false,
            timing: Default::default(),
            timed: 0,
            foreground: (std::env::var_os("CAMEO_NO_FOREGROUND").is_none() && !opts.gpu_edges)
                .then(cameo_matte::ForegroundEstimator::new),
            gpu_edges: opts.gpu_edges && std::env::var_os("CAMEO_NO_FOREGROUND").is_none(),
            producer: Some(producer),
        })
    }
}

impl Drop for Buffered {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().stop = true;
        self.shared.wake.notify_all();
        // Don't wait for the producer: it may be in the middle of a slow model call. It
        // stops at its next step, and the worker exits when its input closes.
        drop(self.producer.take());
    }
}

impl Provider for Buffered {
    fn info(&self) -> StreamInfo {
        self.info
    }

    fn seek(&mut self, index: u64) -> anyhow::Result<()> {
        self.source.seek(index)?;
        self.flowing = false;
        self.shared.state.lock().unwrap().request = Some(index);
        self.shared.wake.notify_all();
        Ok(())
    }

    fn position(&self) -> u64 {
        self.source.position()
    }

    fn set_loop(&mut self, span: Option<(u64, u64)>) {
        self.source.set_loop(span);
        self.shared.state.lock().unwrap().span = span;
        self.shared.wake.notify_all();
    }

    fn readiness(&mut self, index: u64, lead: bool) -> anyhow::Result<Readiness> {
        let (rate, waiting_rate, loading, error, end, refining, span) = {
            let st = self.shared.state.lock().unwrap();
            let loading = st.loading.then(|| st.loading_since.map_or(Duration::ZERO, |t| t.elapsed()));
            (st.planning_rate(), st.rate.fps(), loading, st.error.clone(), st.end, st.refining.clone(), st.span)
        };
        self.waiting_for = None;
        if end.is_some_and(|e| index >= e) {
            return Ok(Readiness::Ready); // the end: the next frame is None
        }
        let mut have = self.shared.cache.first_missing(index) - index;
        // Frames about to be matted again better don't count (unless the producer's gone).
        if let Some(r) = refining.filter(|_| error.is_none())
            && r.end > index
        {
            have = have.min(r.start.saturating_sub(index));
        }
        // On a loop, to its end: it goes round, already matted, after that.
        let end_here = match span {
            Some((_, b)) if index < b => Some(end.map_or(b, |e| e.min(b))),
            _ => end.or(self.shared.total),
        };
        let remaining = end_here.map(|t| t.saturating_sub(index));
        if let Some(e) = error {
            // Without the producer, only what's cached can play.
            if have == 0 && remaining != Some(0) {
                anyhow::bail!("MatAnyone 2 failed: {e}");
            }
            return Ok(Readiness::Ready);
        }
        if !lead || remaining.is_some_and(|r| have >= r) {
            return Ok(if have > 0 { Readiness::Ready } else { Readiness::Buffering(0.0) });
        }
        let need = needed_lead(remaining, rate, self.info.fps, self.max_wait);
        let ready = keeps_playing(self.flowing, have, self.info.fps) || need.is_some_and(|n| have >= n);
        self.flowing = ready;
        if !ready {
            let log_now = self.logged.is_none_or(|t| t.elapsed() > Duration::from_secs(5));
            if log_now {
                self.logged = Some(Instant::now());
            }
            self.waiting_for = Some(match (rate, need) {
                (Some(r), Some(n)) => {
                    // It mattes at the waiting speed meanwhile.
                    let now = waiting_rate.unwrap_or(r);
                    let left = format_time((n.saturating_sub(have)) as f64 / now);
                    if log_now {
                        log::info!(
                            "buffering: matting at {now:.1} fps ({r:.1} while playing; the video is {:.0} fps), {} of {} ready; about {left} to go",
                            self.info.fps,
                            format_time(have as f64 / self.info.fps),
                            format_time(n as f64 / self.info.fps),
                        );
                    }
                    format!("Matting ahead so it plays without stopping: about {left} to go")
                }
                _ if loading.is_some() && have == 0 => {
                    if log_now {
                        log::info!("buffering: starting MatAnyone 2...");
                    }
                    // Past a few seconds, it's making what this frame size needs for
                    // the first time (see the worker's --prepare).
                    if loading.is_some_and(|t| t > Duration::from_secs(20)) {
                        "Getting MatAnyone 2 ready for this video size (only the first time: a minute or two)…"
                            .to_string()
                    } else {
                        "Starting MatAnyone 2…".to_string()
                    }
                }
                _ => {
                    if log_now {
                        log::info!("buffering: measuring matting speed...");
                    }
                    "Measuring how fast this computer mattes…".to_string()
                }
            });
        }
        Ok(match need {
            _ if ready => {
                self.logged = None;
                Readiness::Ready
            }
            Some(n) => Readiness::Buffering((have as f32 / n.max(1) as f32).min(0.99)),
            None => Readiness::Buffering(0.0),
        })
    }

    fn next(&mut self) -> anyhow::Result<Option<Frame>> {
        let index = self.source.position();
        let t0 = Instant::now();
        self.shared.state.lock().unwrap().played = Some(t0);
        let Some(mut frame) = self.source.next_frame()? else { return Ok(None) };
        let t1 = Instant::now();
        // Straight into the frame's alpha plane when it's YUV.
        let mut alpha = match &mut frame.yuv {
            Some(_) => vec![0; self.alpha.len()],
            None => std::mem::take(&mut self.alpha),
        };
        // Readiness said it's there; if it isn't (a race with a seek, or it was damaged
        // on disk), have it matted and wait for it.
        if !self.shared.cache.get(index, &mut alpha)? {
            self.shared.state.lock().unwrap().request = Some(index);
            self.shared.wake.notify_all();
            if !self.shared.cache.wait_for(index, Duration::from_secs(30)) {
                anyhow::bail!("frame {index} never got matted");
            }
            self.shared.cache.get(index, &mut alpha)?;
        }
        match &mut frame.yuv {
            Some(yuv) => yuv.alpha = alpha,
            None => {
                frame.set_alpha(&alpha);
                self.alpha = alpha;
            }
        }
        frame.edges = self.gpu_edges;
        let t2 = Instant::now();
        if let Some(f) = &mut self.foreground {
            f.apply(&mut frame);
        }
        let t3 = Instant::now();
        for (sum, d) in self.timing.iter_mut().zip([t1 - t0, t2 - t1, t3 - t2]) {
            *sum += d;
        }
        self.timed += 1;
        Ok(Some(frame))
    }

    fn skip(&mut self) -> anyhow::Result<bool> {
        Ok(self.source.next_frame()?.is_some())
    }

    fn timing_report(&self) -> Option<String> {
        let n = self.timed.max(1) as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1000.0 / n;
        let [decode, alpha, edges] = self.timing;
        Some(format!(
            "playback: {:.2} ms/frame (decoded frame {:.2}, matte from the cache {:.2}, edge colours {:.2})",
            ms(decode + alpha + edges),
            ms(decode),
            ms(alpha),
            ms(edges)
        ))
    }

    fn prepared(&self) -> anyhow::Result<Option<Prepared>> {
        let st = self.shared.state.lock().unwrap();
        if let Some((a, b)) = st.span {
            // Only the loop: done once it's all matted, and gone back over.
            let b = st.end.map_or(b, |e| e.min(b));
            let frames = self.shared.cache.first_missing(a).min(b).saturating_sub(a);
            let done = frames >= b.saturating_sub(a) && st.refining.is_none();
            if let Some(e) = &st.error
                && !done
            {
                anyhow::bail!("MatAnyone 2 failed: {e}");
            }
            return Ok(Some(Prepared { frames, total: Some(b.saturating_sub(a)), done }));
        }
        // The producer always decodes to the end, so `end` is known once it's got there.
        let total = st.end.or(self.shared.total);
        let frames = self.shared.cache.len().min(total.unwrap_or(u64::MAX));
        let all = |n: u64| self.shared.cache.first_missing(0) >= n;
        let mut done = st.end.is_some_and(all) && st.refining.is_none();
        if let Some(e) = &st.error {
            // Matted in full before, as far as the container says, is good enough then.
            done |= st.refining.is_none() && self.shared.total.is_some_and(all);
            if !done {
                anyhow::bail!("MatAnyone 2 failed: {e}");
            }
        }
        Ok(Some(Prepared { frames, total, done }))
    }

    fn status_text(&self) -> Option<String> {
        self.waiting_for.clone()
    }

    fn describe(&self) -> String {
        "MatAnyone 2".into()
    }

    fn ready_slices(&self, slices: usize) -> Vec<u8> {
        match self.shared.total {
            Some(t) => self.shared.cache.coverage(t, slices),
            None => Vec::new(),
        }
    }
}

/// How many frames must be matted ahead before playing from a point with `remaining`
/// frames left, if matting runs at `rate` fps and the video at `fps`. `None` while the
/// rate is unknown. Playback consumes `fps` frames a second while matting adds `rate`,
/// so with a lead of `L` frames it runs dry after `L / (fps - rate)` seconds; playing
/// `remaining` frames without stopping needs `L = remaining * (1 - rate / fps)`.
fn needed_lead(remaining: Option<u64>, rate: Option<f64>, fps: f64, max_wait: Option<Duration>) -> Option<u64> {
    let rate = rate?;
    // A couple of seconds' margin for speed changes (memory frames, other GPU users).
    let margin = 2.0 * fps;
    let shortfall = (1.0 - rate / fps).max(0.0) * 1.1;
    let mut need = match remaining {
        Some(r) => r as f64 * shortfall + margin,
        // Unknown length: buffer a minute's worth of the shortfall.
        None => 60.0 * fps * shortfall + margin,
    };
    if let Some(w) = max_wait {
        need = need.min((rate * w.as_secs_f64()).max(margin));
    }
    if let Some(r) = remaining {
        need = need.min(r as f64);
    }
    Some(need.ceil() as u64)
}

/// Once playing, playback carries on until the lead is nearly gone (`LOW_WATER`) rather
/// than stopping as soon as it's short of `needed_lead`. Matting slows while the video
/// plays (they share the GPU), so a lead that was just enough when buffering is short a
/// frame later: without this, playback stops and starts many times a second.
fn keeps_playing(flowing: bool, have: u64, fps: f64) -> bool {
    flowing && have as f64 >= LOW_WATER * fps
}

/// Seconds of matte left ahead when playback stops to buffer again.
const LOW_WATER: f64 = 1.0;

impl State {
    /// A frame came back from the worker at `now`: counts it towards the speed while
    /// playing or while not, whichever playback is doing.
    fn matted(&mut self, now: Instant) {
        let playing = self.played.is_some_and(|t| now.saturating_duration_since(t) < PLAYING_GAP);
        if playing != self.was_playing {
            // The other speed from here: measured afresh, not across the time between.
            self.was_playing = playing;
            if playing { self.playing_rate.restart() } else { self.rate.restart() }
        }
        if playing { self.playing_rate.add(now) } else { self.rate.add(now) }
    }

    /// The matting speed to plan playback with: while playing, once that's known.
    fn planning_rate(&self) -> Option<f64> {
        self.playing_rate.fps().or(self.rate.fps())
    }
}

/// Playback that hasn't taken a frame for this long isn't playing.
const PLAYING_GAP: Duration = Duration::from_millis(250);

/// The speeds saved for a video: while waiting, and while playing (once measured).
fn read_rates(path: &Path) -> (Option<f64>, Option<f64>) {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut words = text.split_whitespace().map(|w| w.parse().ok().filter(|r: &f64| *r > 0.0));
    (words.next().flatten(), words.next().flatten())
}

/// Throughput over the last few seconds.
#[derive(Default)]
struct Rate {
    done: VecDeque<Instant>,
    /// The measurement before the last restart, used until there's a new one.
    previous: Option<f64>,
}

impl Rate {
    const WINDOW: Duration = Duration::from_secs(6);
    /// Frames to see before trusting the measurement.
    const MIN_FRAMES: usize = 12;

    fn add(&mut self, t: Instant) {
        self.done.push_back(t);
        while self.done.len() > Self::MIN_FRAMES && t.duration_since(self.done[0]) > Self::WINDOW {
            self.done.pop_front();
        }
    }

    /// Start measuring afresh (a new run's first frame is slow), keeping the last
    /// measurement as an estimate meanwhile.
    fn restart(&mut self) {
        self.previous = self.measured().or(self.previous);
        self.done.clear();
    }

    fn fps(&self) -> Option<f64> {
        self.measured().or(self.previous)
    }

    fn measured(&self) -> Option<f64> {
        let (first, last) = (self.done.front()?, self.done.back()?);
        let span = last.duration_since(*first).as_secs_f64();
        (self.done.len() >= Self::MIN_FRAMES && span > 0.0).then(|| (self.done.len() - 1) as f64 / span)
    }
}

/// How far a run of MatAnyone 2 goes before going back over its start: its first frames
/// come from RVM's rough mask and are the worst of it, while by then it has a good matte
/// of the subject and has seen the scene. At most `REFINE_MAX` frames (the worker keeps
/// them on the GPU meanwhile); runs shorter than `REFINE_MIN` are left as they are.
const REFINE_SECONDS: f64 = 3.0;
pub(crate) const REFINE_MAX: u64 = 150;
const REFINE_MIN: u64 = 12;

/// MatAnyone 2 fails on frames smaller than this each way (64 x 64 does; 128 x 72 works).
const MA2_MIN_SIDE: u32 = 72;

/// What the worker's next result is for.
enum Sent {
    /// A frame of the run; with `fill`, the one before it was skipped (half rate), and gets
    /// the average of this one's matte and the one before that.
    /// `watch`: RVM's view of the frame, to compare with MatAnyone 2's (`recover`).
    Frame { index: u64, fill: bool, watch: Option<Watch> },
    /// A frame before the gap a run is for, sent only to settle the model (see `warm_until`).
    LeadIn,
    /// A frame of the start of the run from `run`, gone back over; `run` itself comes last.
    /// With `fill`, the one after it was skipped (half rate), and gets the average of this
    /// one's matte and the one after that.
    Refined { index: u64, run: u64, fill: bool },
}

/// `half_rate` applies to videos faster than this (50 and 60 fps, not 30).
pub(crate) const HALF_RATE_ABOVE: f64 = 40.0;

/// Puts the average of `alpha` and frame `other`'s matte in as frame `index` (between
/// them), or `alpha` itself if `other` isn't there.
fn fill_between(cache: &AlphaCache, index: u64, other: u64, alpha: &[u8], scratch: &mut [u8]) -> anyhow::Result<()> {
    if cache.get(other, scratch)? {
        for (s, a) in scratch.iter_mut().zip(alpha) {
            *s = (*s as u16 + *a as u16).div_ceil(2) as u8;
        }
        cache.insert(index, scratch)
    } else {
        cache.insert(index, alpha)
    }
}

/// The producer: keeps the worker busy matting frames from the last requested position
/// onwards, skipping frames already in the cache.
fn produce(
    shared: &Arc<Shared>,
    video: &Path,
    decode: DecodeOptions,
    mut seed: Box<dyn Matter>,
    watcher: Option<Box<dyn Matter>>,
    cfg: &WorkerConfig,
    half: bool,
) -> anyhow::Result<()> {
    let mut source = FfmpegSource::open(video, decode)?;
    let info = source.info();
    let (w, h) = (info.width, info.height);
    let fps = info.fps;
    if w.min(h) < MA2_MIN_SIDE {
        anyhow::bail!(
            "the video is too small for MatAnyone 2 ({w}x{h}; it needs at least {MA2_MIN_SIDE} pixels each way): \
             play it with RVM instead"
        );
    }
    // CAMEO_MA2_NO_REFINE=1 leaves runs' starts as they are, to compare.
    let refine_len = match std::env::var_os("CAMEO_MA2_NO_REFINE") {
        Some(_) => 0,
        None => ((REFINE_SECONDS * info.fps).round() as u64).clamp(REFINE_MIN, REFINE_MAX),
    };
    // RVM watching, on a thread of its own so it runs alongside (`recover`).
    let watch_tx = match watcher.filter(|_| cfg.recover) {
        Some(watcher) => Some(spawn_watcher(watcher)?),
        None => None,
    };
    // Started when there's something to matte (not at all for a video matted already).
    shared.state.lock().unwrap().loading = false;
    let start_worker = || -> anyhow::Result<Running> {
        {
            let mut st = shared.state.lock().unwrap();
            st.loading = true;
            st.loading_since = Some(Instant::now());
        }
        let started = worker::spawn(cfg, (w, h));
        shared.state.lock().unwrap().loading = false;
        let (input, mut output) = started?;
        log::info!("MatAnyone 2 ready");
        // What's been sent to the worker, in order, so results can be matched up.
        let (sent_tx, sent_rx) = std::sync::mpsc::channel::<Sent>();
        let shared = shared.clone();
        shared.state.lock().unwrap().reader_done = false;
        let reader = std::thread::Builder::new().name("matanyone2-out".into()).spawn(move || {
            let read = || -> anyhow::Result<()> {
                let mut alpha = vec![0; w as usize * h as usize];
                let mut scratch = alpha.clone();
                let mut detector = Detector::new(w, h, fps);
                for sent in sent_rx {
                    if !output.read(&mut alpha) {
                        anyhow::bail!("the MatAnyone 2 worker stopped; see its messages above");
                    }
                    match sent {
                        Sent::Frame { index, fill, watch } => {
                            if fill {
                                fill_between(&shared.cache, index - 1, index - 2, &alpha, &mut scratch)?;
                            }
                            shared.cache.insert(index, &alpha)?;
                            // (Nothing if RVM failed: matting carries on without it.)
                            let lost = watch
                                .and_then(|watch| Some((watch.run, watch.view.recv().ok()?)))
                                .filter(|(run, view)| detector.lost(index, *run, view, &alpha))
                                .map(|(run, _)| run);
                            let mut st = shared.state.lock().unwrap();
                            if let Some(run) = lost {
                                st.lost = Some((run, index));
                                shared.wake.notify_all();
                            }
                            // In frames of the video, so it compares with its frame rate.
                            st.matted(Instant::now());
                            if fill {
                                st.matted(Instant::now());
                            }
                            if index.is_multiple_of(100)
                                && let Some(fps) = st.rate.fps()
                            {
                                let text = match st.playing_rate.fps() {
                                    Some(p) => format!("{fps:.2} {p:.2}"),
                                    None => format!("{fps:.2}"),
                                };
                                let _ = std::fs::write(&shared.rate_file, text);
                            }
                        }
                        Sent::LeadIn => {
                            let mut st = shared.state.lock().unwrap();
                            st.led_in += 1;
                            st.matted(Instant::now());
                        }
                        Sent::Refined { index, run, fill } => {
                            shared.cache.insert(index, &alpha)?;
                            if fill {
                                fill_between(&shared.cache, index + 1, index + 2, &alpha, &mut scratch)?;
                            }
                            let mut st = shared.state.lock().unwrap();
                            st.refined += 1;
                            if index == run && st.refining.as_ref().is_some_and(|r| r.start == run) {
                                st.refining = None;
                            }
                        }
                    }
                }
                Ok(())
            };
            let result = read();
            // The producer may be waiting for a request, with everything sent.
            shared.state.lock().unwrap().reader_done = true;
            shared.wake.notify_all();
            result
        })?;
        Ok(Running { input, sent_tx, reader })
    };
    let mut running: Option<Running> = None;

    // Next frame to send, and whether the worker is in a run that continues to it.
    let mut next: Option<u64> = None;
    let mut seeded = false;
    // Where the worker's current run started, and whether its start is still to be gone
    // back over.
    let mut run_start = 0;
    let mut to_refine = false;
    // Frames before this are a lead-in to a short gap: matted only so the model has settled
    // by the gap, and thrown away (the gap's own frames are matted well from the start, so
    // aren't gone back over). A run going back over its start needs more frames than a
    // short gap has.
    let mut warm_until = 0;
    // Frames of a run lost track of (`recover`), matted again by the one started after:
    // in the cache (or on their way to it), but not to be carried on after.
    let mut redo = 0..0;
    // The frames of the run sent so far, while its start is still to be gone back over.
    let mut run_sent: Vec<u64> = Vec::new();
    // Frames of the run sent (not counting lead-ins), for watching every few (`recover`).
    let mut run_frames = 0u64;
    // At half rate, a frame of the run skipped, until the next one's sent; sent itself if
    // the run ends first (so it doesn't end in a gap).
    let mut skipped: Option<(u64, Frame)> = None;
    let mut rgb = vec![0u8; w as usize * h as usize * 3];
    let lost = || anyhow::anyhow!("lost the MatAnyone 2 reader");
    // Ends the run from `run_start`, which sent `sent`: goes back over its start if it's still to be.
    let finish = |running: &mut Option<Running>,
                  to_refine: &mut bool,
                  run_start: u64,
                  sent: &mut Vec<u64>|
     -> anyhow::Result<()> {
        let sent = std::mem::take(sent);
        if !std::mem::take(to_refine) {
            return Ok(());
        }
        let Some(Running { input, sent_tx, .. }) = running else { return Ok(()) };
        let last = sent.last().copied().unwrap_or(run_start);
        // All but the last, which the worker goes back from.
        let n = sent.len().saturating_sub(1) as u64;
        if n < REFINE_MIN {
            let mut st = shared.state.lock().unwrap();
            if st.refining.as_ref().is_some_and(|r| r.start == run_start) {
                st.refining = None;
            }
            return Ok(());
        }
        log::debug!(
            "going back over {} to {}",
            format_time(run_start as f64 / info.fps),
            format_time(last as f64 / info.fps)
        );
        shared.state.lock().unwrap().refining = Some(run_start..last);
        input.refine(w, h, n as u32)?;
        for pair in sent.windows(2).rev() {
            let (index, after) = (pair[0], pair[1]);
            sent_tx.send(Sent::Refined { index, run: run_start, fill: after == index + 2 }).map_err(|_| lost())?;
        }
        Ok(())
    };
    // Sends `frame` (number `index`) to the worker.
    let send = |input: &mut worker::WorkerInput, rgb: &mut Vec<u8>, frame: &Frame| -> anyhow::Result<()> {
        match &frame.yuv {
            Some(yuv) => input.yuv_frame(w, h, yuv),
            // (A video with its own alpha comes as RGBA.)
            None => {
                for (dst, src) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(frame.rgba.as_chunks::<4>().0) {
                    dst.copy_from_slice(&src[..3]);
                }
                input.frame(w, h, rgb)
            }
        }
    };
    // Sends the skipped frame, if there is one: the run ends before the frame after it.
    let flush = |running: &mut Option<Running>,
                 skipped: &mut Option<(u64, Frame)>,
                 rgb: &mut Vec<u8>,
                 run_sent: &mut Vec<u64>,
                 to_refine: bool|
     -> anyhow::Result<()> {
        let Some((index, frame)) = skipped.take() else { return Ok(()) };
        let Some(Running { input, sent_tx, .. }) = running else { return Ok(()) };
        send(input, rgb, &frame)?;
        sent_tx.send(Sent::Frame { index, fill: false, watch: None }).map_err(|_| lost())?;
        if to_refine {
            run_sent.push(index);
        }
        Ok(())
    };
    let result = loop {
        // Follow the player's latest seek.
        let request = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.stop {
                    break None;
                }
                if let Some(r) = st.request.take() {
                    break Some(Some(r));
                }
                if next.is_some() || st.reader_done && running.is_some() {
                    break Some(None);
                }
                st = shared.wake.wait(st).unwrap();
            }
        };
        let Some(request) = request else { break Ok(()) };
        // The worker stopped (it only does when told to, or when something went wrong).
        if running.as_ref().is_some_and(|r| r.reader.is_finished()) {
            let Running { reader, .. } = running.take().unwrap();
            break match reader.join() {
                Ok(Err(e)) => Err(e),
                Ok(Ok(())) => Err(lost()),
                Err(_) => Err(anyhow::anyhow!("MatAnyone 2 reader panicked")),
            };
        }
        if let Some(from) = request {
            let start = shared.cache.first_missing(from);
            // Frames from the run's start up to `next` are matted or on their way back
            // from the worker, so a seek into them carries on with the run: a new one
            // would start from a rough mask again. (Not into a lead-in: those frames are
            // thrown away.)
            let carry_on =
                seeded && next.is_some_and(|n| (run_start.max(warm_until)..=n.max(warm_until)).contains(&start));
            if !carry_on {
                // Playback is elsewhere now, but the run's start is gone back over first
                // anyway: left rough, it would stay that way in the cache.
                if next.is_some()
                    && let Err(e) = flush(&mut running, &mut skipped, &mut rgb, &mut run_sent, to_refine)
                        .and_then(|_| finish(&mut running, &mut to_refine, run_start, &mut run_sent))
                {
                    break Err(e);
                }
                skipped = None;
                next = Some(start);
                seeded = false;
                warm_until = 0;
                redo = 0..0;
            }
        }
        // MatAnyone 2 lost part of the subject in this run: start a new one there, from
        // RVM's mask. The frames sent after are matted again (they come back from the
        // worker first, so the new run's replace them).
        let lost_at = shared.state.lock().unwrap().lost.take();
        if let Some((run, at)) = lost_at
            && seeded
            && run == run_start
            && let Some(sent) = next
            && sent >= warm_until
            && at < sent
        {
            log::info!(
                "MatAnyone 2 is missing part of the subject RVM sees at {}: starting again from there",
                format_time(at as f64 / fps)
            );
            if let Err(e) = flush(&mut running, &mut skipped, &mut rgb, &mut run_sent, to_refine)
                .and_then(|_| finish(&mut running, &mut to_refine, run_start, &mut run_sent))
            {
                break Err(e);
            }
            redo = at + 1..sent;
            next = Some(at + 1);
            seeded = false;
            continue;
        }
        let Some(index) = next else { continue };
        let lead_in = index < warm_until;
        let (end, span) = {
            let st = shared.state.lock().unwrap();
            (st.end, st.span)
        };
        let past_loop = span.is_some_and(|(_, b)| index >= b && !lead_in);
        if end.is_some_and(|e| index >= e) || past_loop {
            if let Err(e) = flush(&mut running, &mut skipped, &mut rgb, &mut run_sent, to_refine)
                .and_then(|_| finish(&mut running, &mut to_refine, run_start, &mut run_sent))
            {
                break Err(e);
            }
            // On a loop, what of it is still to matte (playing round to it asks anyway).
            next = span
                .map(|(a, b)| (shared.cache.first_missing(a), b))
                .filter(|(m, b)| m < b && end.is_none_or(|e| *m < e))
                .map(|(m, _)| m);
            seeded = false;
            continue;
        }
        let matted = |i: u64| shared.cache.contains(i) && !redo.contains(&i);
        if !lead_in && matted(index) {
            // Ran into frames matted earlier: carry on after them.
            if let Err(e) = flush(&mut running, &mut skipped, &mut rgb, &mut run_sent, to_refine)
                .and_then(|_| finish(&mut running, &mut to_refine, run_start, &mut run_sent))
            {
                break Err(e);
            }
            next = Some(shared.cache.first_missing(index));
            seeded = false;
            continue;
        }
        if !seeded && !lead_in && refine_len > 0 && index > 0 {
            let end = end.or(shared.total).map(|e| match span {
                Some((_, b)) if index < b => e.min(b),
                _ => e,
            });
            let gap =
                (index..index + refine_len).take_while(|i| end.is_none_or(|e| *i < e) && !matted(*i)).count() as u64;
            if gap < refine_len {
                log::debug!("a short gap at {}: leading in to it", format_time(index as f64 / info.fps));
                warm_until = index;
                next = Some(index.saturating_sub(refine_len));
                continue;
            }
        }
        if source.position() != index {
            source.seek(index)?;
        }
        let Some(frame) = source.next_frame()? else {
            // The end of the video (possibly earlier than its estimated length).
            if let Err(e) = flush(&mut running, &mut skipped, &mut rgb, &mut run_sent, to_refine)
                .and_then(|_| finish(&mut running, &mut to_refine, run_start, &mut run_sent))
            {
                break Err(e);
            }
            let mut st = shared.state.lock().unwrap();
            st.end = Some(st.end.map_or(index, |e| e.min(index)));
            // For telling how much of the video is matted without opening it (`matted`).
            let _ = std::fs::write(shared.rate_file.with_file_name(END_FILE), st.end.unwrap_or(index).to_string());
            next = None;
            continue;
        };
        if !seeded {
            let mask = seed_mask(seed.as_mut(), &frame)?;
            let coverage = mask.iter().filter(|m| **m > 0).count() as f64 / mask.len() as f64;
            log::info!(
                "matting from {} (subject covers {:.0}% of the first frame)",
                format_time(index as f64 / info.fps),
                coverage * 100.0
            );
            if coverage < 0.002 {
                log::warn!("RVM found no one in this frame to start from; the matte may be empty");
            }
            if running.is_none() {
                match start_worker() {
                    Ok(r) => running = Some(r),
                    Err(e) => break Err(e),
                }
            }
            let Some(Running { input, .. }) = running.as_mut() else { unreachable!() };
            input.start(w, h, &mask)?;
            let mut st = shared.state.lock().unwrap();
            st.rate.restart();
            st.playing_rate.restart();
            // Playback waits for the start to be gone back over (unless it's a lead-in).
            to_refine = refine_len > 0 && !lead_in;
            st.refining = to_refine.then(|| index..index + refine_len);
            drop(st);
            seeded = true;
            run_start = index;
            run_frames = 0;
            // It settles on the run as it goes (it isn't checked against at first).
            if let Some(tx) = &watch_tx {
                let _ = tx.send(WatchJob::Reset);
            }
            run_sent.clear();
            skipped = None;
        }
        // At half rate, every other frame of the run is skipped (by number, so the same
        // ones whichever run they're in), but not its first, nor lead-ins.
        let first = index == run_start || index == warm_until;
        if half && !lead_in && !first && index % 2 == 1 {
            skipped = Some((index, frame));
            next = Some(index + 1);
            continue;
        }
        let Some(Running { input, sent_tx, .. }) = running.as_mut() else { unreachable!("seeded without a worker") };
        if let Err(e) = send(input, &mut rgb, &frame) {
            break Err(e);
        }
        let fill = skipped.take().is_some_and(|(s, _)| s + 1 == index);
        let watch = watch_tx.as_ref().filter(|_| !lead_in && run_frames.is_multiple_of(WATCH_EVERY)).and_then(|tx| {
            let (view_tx, view) = std::sync::mpsc::channel();
            tx.send(WatchJob::Look(frame, view_tx)).ok().map(|_| Watch { run: run_start, view })
        });
        if !lead_in {
            run_frames += 1;
        }
        if sent_tx.send(if lead_in { Sent::LeadIn } else { Sent::Frame { index, fill, watch } }).is_err() {
            break Err(lost());
        }
        if to_refine && !lead_in {
            run_sent.push(index);
        }
        next = Some(index + 1);
        if to_refine
            && index - run_start >= refine_len
            && let Err(e) = finish(&mut running, &mut to_refine, run_start, &mut run_sent)
        {
            break Err(e);
        }
    };
    if let Some(Running { input, sent_tx, reader }) = running {
        drop(sent_tx);
        drop(input);
        match reader.join() {
            Ok(Err(e)) => return Err(e),
            Err(_) => anyhow::bail!("MatAnyone 2 reader panicked"),
            Ok(Ok(())) => {}
        }
    }
    result
}

/// The worker, and the thread reading its results.
struct Running {
    input: worker::WorkerInput,
    /// What's been sent to it, in order.
    sent_tx: std::sync::mpsc::Sender<Sent>,
    reader: JoinHandle<anyhow::Result<()>>,
}

/// A rough mask of the subject in `frame` (0 or 255 per pixel), from a few passes of a
/// live matter (so RVM's recurrent state settles on this frame).
/// A model made for one size gets the frame scaled to it, and the mask scaled back.
fn seed_mask(seed: &mut dyn Matter, frame: &Frame) -> anyhow::Result<Vec<u8>> {
    seed.reset();
    let mut input = rvm_input(seed, frame);
    let mut f = input.clone();
    for i in 0..6 {
        // Only known once it's loaded (for the first frame).
        if seed.fixed_size().is_some_and(|s| s != (input.width, input.height)) {
            input = rvm_input(seed, frame);
        }
        f = input.clone();
        if let Err(e) = seed.process(&mut f) {
            // A model of a fixed size, loaded by this first call, says so: try again scaled.
            if i == 0 && seed.fixed_size().is_some_and(|s| s != (input.width, input.height)) {
                continue;
            }
            return Err(e.into());
        }
    }
    let mask: Vec<u8> = f.rgba.as_chunks::<4>().0.iter().map(|p| if p[3] > 128 { 255 } else { 0 }).collect();
    if (f.width, f.height) == (frame.width, frame.height) {
        return Ok(mask);
    }
    Ok(scale_plane(&mask, f.width, f.height, frame.width, frame.height))
}

/// With `recover`, RVM looks at every this many frames of a run, to compare with
/// MatAnyone 2.
const WATCH_EVERY: u64 = 3;
/// The width of the grid the two are compared on (each cell a few pixels square).
const WATCH_WIDTH: u32 = 160;
/// How many checks in a row have to find part of the subject missing before a new run is
/// started: a hand moving fast can be missed by one model or the other for a frame or two.
const WATCH_STRIKES: u32 = 3;
/// A run isn't checked for this long after it starts, while MatAnyone 2 settles.
const WATCH_SETTLE_SECONDS: f64 = 3.0;

/// RVM's view of a frame of the run from `run`, on its way.
struct Watch {
    run: u64,
    view: std::sync::mpsc::Receiver<View>,
}

/// A frame on the comparison grid: where RVM has the subject, and each cell's colour.
struct View {
    mask: Vec<bool>,
    colour: Vec<[u8; 3]>,
}

enum WatchJob {
    /// A new run: forget the frames before.
    Reset,
    Look(Frame, std::sync::mpsc::Sender<View>),
}

/// Starts RVM watching on a thread of its own. If it fails, it stops watching, and says so.
fn spawn_watcher(mut watcher: Box<dyn Matter>) -> anyhow::Result<std::sync::mpsc::Sender<WatchJob>> {
    let (tx, rx) = std::sync::mpsc::channel::<WatchJob>();
    std::thread::Builder::new().name("rvm-watch".into()).spawn(move || {
        let mut failed = false;
        for job in rx {
            match job {
                WatchJob::Reset => watcher.reset(),
                WatchJob::Look(..) if failed => {}
                WatchJob::Look(frame, out) => match watch_mask(watcher.as_mut(), &frame) {
                    Ok(view) => {
                        let _ = out.send(view);
                    }
                    Err(e) => {
                        log::warn!("RVM can't watch MatAnyone 2, so lost subjects won't be recovered: {e:#}");
                        failed = true;
                    }
                },
            }
        }
    })?;
    Ok(tx)
}

/// The size of the comparison grid for frames of `w` x `h`.
fn watch_grid(w: u32, h: u32) -> (usize, usize) {
    let gw = WATCH_WIDTH.min(w).max(1);
    (gw as usize, (h * gw / w).max(1) as usize)
}

/// Where a plane of `w` x `h` is mostly over half (`value(i)` for pixel `i`), on a grid of
/// `gw` x `gh` cells.
fn on_grid(w: u32, h: u32, gw: usize, gh: usize, value: impl Fn(usize) -> u8) -> Vec<bool> {
    let (w, h) = (w as usize, h as usize);
    let mut sums = vec![(0u32, 0u32); gw * gh];
    for y in 0..h {
        let row = (y * gh / h) * gw;
        for x in 0..w {
            let cell = &mut sums[row + x * gw / w];
            cell.0 += value(y * w + x) as u32;
            cell.1 += 1;
        }
    }
    sums.iter().map(|(sum, n)| *n > 0 && *sum > *n * 128).collect()
}

/// The longer side of the frames RVM watches: enough for the comparison grid, and cheap.
const WATCH_SIDE: u32 = 512;

/// RVM's view of `frame`, carrying on from the frames before (its state isn't reset).
fn watch_mask(watcher: &mut dyn Matter, frame: &Frame) -> anyhow::Result<View> {
    let (w, h) = watcher.fixed_size().unwrap_or_else(|| {
        let scale = (WATCH_SIDE as f64 / frame.width.max(frame.height) as f64).min(1.0);
        let side = |s: u32| ((s as f64 * scale).round() as u32).max(16);
        (side(frame.width), side(frame.height))
    });
    let mut f = small_rgba(frame, w, h);
    let (gw, gh) = watch_grid(frame.width, frame.height);
    let colour = grid_colours(&f, gw, gh);
    watcher.process(&mut f)?;
    let rgba = &f.rgba;
    Ok(View { mask: on_grid(f.width, f.height, gw, gh, |i| rgba[i * 4 + 3]), colour })
}

/// The average colour of each cell of a `gw` x `gh` grid over `frame` (RGBA).
fn grid_colours(frame: &Frame, gw: usize, gh: usize) -> Vec<[u8; 3]> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut sums = vec![([0u32; 3], 0u32); gw * gh];
    for y in 0..h {
        let row = (y * gh / h) * gw;
        for x in 0..w {
            let (sum, n) = &mut sums[row + x * gw / w];
            let px = &frame.rgba[(y * w + x) * 4..][..3];
            for c in 0..3 {
                sum[c] += px[c] as u32;
            }
            *n += 1;
        }
    }
    sums.iter().map(|(sum, n)| sum.map(|s| (s / (*n).max(1)) as u8)).collect()
}

/// `frame` at `w` x `h` as RGBA on the CPU (nearest pixel, converting only the pixels
/// kept from YUV).
fn small_rgba(frame: &Frame, w: u32, h: u32) -> Frame {
    let Some(yuv) = frame.yuv.as_ref().filter(|y| !y.planes.is_empty()) else {
        let mut f = frame.clone();
        f.gpu = None;
        return if (w, h) == (f.width, f.height) { f } else { scaled(&f, w, h) };
    };
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    let (cw, ch) = cameo_core::Yuv::chroma_size(frame.width, frame.height);
    let (cw, ch) = (cw as usize, ch as usize);
    let (m, o) = yuv.colour.to_rgb();
    let mut out = Frame::new(w, h, frame.pts);
    for y in 0..h as usize {
        let sy = y * fh / h as usize;
        let cy = (sy / 2).min(ch - 1);
        for x in 0..w as usize {
            let sx = x * fw / w as usize;
            let cx = (sx / 2).min(cw - 1);
            let (u, v) = if yuv.nv12 {
                let i = fw * fh + 2 * (cy * cw + cx);
                (yuv.planes[i], yuv.planes[i + 1])
            } else {
                let i = fw * fh + cy * cw + cx;
                (yuv.planes[i], yuv.planes[i + cw * ch])
            };
            let yuv = [yuv.planes[sy * fw + sx], u, v].map(|c| c as f32 / 255.0);
            let px = &mut out.rgba[(y * w as usize + x) * 4..][..4];
            for i in 0..3 {
                let c = m[i][0] * yuv[0] + m[i][1] * yuv[1] + m[i][2] * yuv[2] + o[i];
                px[i] = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            px[3] = 255;
        }
    }
    out
}

/// `frame` as RVM takes it: RGBA on the CPU, scaled to its size if it has one.
fn rvm_input(seed: &dyn Matter, frame: &Frame) -> Frame {
    let mut input = frame.clone();
    input.gpu = None;
    if let Some(yuv) = input.yuv.take() {
        input.rgba = yuv.to_rgba(input.width, input.height);
    }
    match seed.fixed_size() {
        Some((w, h)) if (w, h) != (input.width, input.height) => scaled(&input, w, h),
        _ => input,
    }
}

/// Tells when MatAnyone 2 has lost part of the subject that RVM still sees (a face, after
/// something passed in front of it): a sizeable patch RVM has as the subject, touching
/// what MatAnyone 2 has, for a few checks in a row. Patches apart from what MatAnyone 2
/// has, like someone else in the background, don't count: it follows whoever it started
/// with. Nor do cells that look different from when MatAnyone 2 last had them: something
/// in front of the subject, which RVM often takes as part of it.
///
/// Where the two keep disagreeing however often it starts again (RVM taking in something
/// the subject holds, say), each new start in a row waits twice as long to be checked.
struct Detector {
    w: u32,
    h: u32,
    gw: usize,
    gh: usize,
    /// `WATCH_SETTLE_SECONDS` and `WATCH_CLEAR_SECONDS` in frames.
    settle: u64,
    clear: u64,
    run: Option<u64>,
    strikes: u32,
    /// New starts in a row, each from a run that hadn't stayed clear long.
    restarts: u32,
    /// Colours each cell had while both had it as the subject (see `remember`).
    remembered: Vec<[Option<Seen>; WATCH_COLOURS]>,
}

/// A colour a cell had as the subject, and how many checks it was seen in.
#[derive(Clone, Copy)]
struct Seen {
    colour: [u8; 3],
    times: u16,
}

/// Colours remembered for each cell: more than one, so something passing in front that
/// both take as the subject (arms over the face) doesn't make the subject's own colour,
/// seen for longer, unfamiliar once it's gone.
const WATCH_COLOURS: usize = 6;

/// How far apart two colours are, summed over red, green and blue.
fn colour_distance(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter().zip(b).map(|(a, b)| a.abs_diff(b) as u32).sum()
}

/// Counts `colour` as seen in a cell: once more for a colour like it, or in place of the
/// one seen least.
fn remember(cell: &mut [Option<Seen>; WATCH_COLOURS], colour: [u8; 3]) {
    if let Some(seen) = cell.iter_mut().flatten().find(|s| colour_distance(s.colour, colour) <= WATCH_SAME_COLOUR) {
        // Following slow changes, like the light.
        seen.colour = colour;
        seen.times = seen.times.saturating_add(1);
        return;
    }
    let slot = cell
        .iter()
        .position(Option::is_none)
        .unwrap_or_else(|| (0..WATCH_COLOURS).min_by_key(|&i| cell[i].map_or(0, |s| s.times)).unwrap_or(0));
    cell[slot] = Some(Seen { colour, times: 1 });
}

/// How far a cell's colour (summed over red, green and blue, 0 to 765) can be from the one
/// remembered and still look like the same part of the subject.
const WATCH_SAME_COLOUR: u32 = 30;

/// A run that goes this long after settling with nothing missing ends a series of new
/// starts (see `Detector`).
const WATCH_CLEAR_SECONDS: f64 = 20.0;

impl Detector {
    fn new(w: u32, h: u32, fps: f64) -> Self {
        let (gw, gh) = watch_grid(w, h);
        let frames = |s: f64| (s * fps).round() as u64;
        let (settle, clear) = (frames(WATCH_SETTLE_SECONDS), frames(WATCH_CLEAR_SECONDS));
        let remembered = vec![[None; WATCH_COLOURS]; gw * gh];
        Detector { w, h, gw, gh, settle, clear, run: None, strikes: 0, restarts: 0, remembered }
    }

    /// Whether to start a new run, given RVM's `view` and MatAnyone 2's `alpha` of frame
    /// `index`, of the run from `run`.
    fn lost(&mut self, index: u64, run: u64, view: &View, alpha: &[u8]) -> bool {
        if self.run != Some(run) {
            self.run = Some(run);
            self.strikes = 0;
        }
        let rvm = &view.mask;
        if rvm.len() != self.remembered.len() || view.colour.len() != rvm.len() {
            return false;
        }
        let ma2 = on_grid(self.w, self.h, self.gw, self.gh, |i| alpha[i]);
        let missing = missing_cells(rvm, &ma2, self.gw, self.gh);
        let patch = missing.iter().filter(|m| **m).count();
        // Like the cell, or one next to it (the subject moves a little), as remembered.
        let (gw, gh) = (self.gw, self.gh);
        let familiar = (0..rvm.len())
            .filter(|&i| {
                let (x, y) = (i % gw, i / gw);
                missing[i]
                    && (y.saturating_sub(1)..(y + 2).min(gh)).any(|y| {
                        (x.saturating_sub(1)..(x + 2).min(gw)).any(|x| {
                            self.remembered[y * gw + x]
                                .iter()
                                .flatten()
                                .any(|s| colour_distance(s.colour, view.colour[i]) <= WATCH_SAME_COLOUR)
                        })
                    })
            })
            .count();
        for i in 0..rvm.len() {
            if rvm[i] && ma2[i] {
                remember(&mut self.remembered[i], view.colour[i]);
            }
        }
        let settle = self.settle << self.restarts.min(4);
        if index < run + settle {
            return false;
        }
        let has = ma2.iter().filter(|m| **m).count();
        let sees = rvm.iter().filter(|m| **m).count();
        let cells = ma2.len();
        let lost = if has * 500 < cells {
            // MatAnyone 2 has (next to) nothing.
            sees * 100 >= cells
        } else {
            // Something in front looks different in nearly all of it; the subject, even
            // moving, the same in most of it. And RVM sees about as much as MatAnyone 2
            // has, at least: where it sees much less (cartoons, often), starting again
            // from its mask loses more than it finds.
            familiar >= 16 && familiar * 100 >= has * 4 && familiar * 2 >= patch && sees * 5 >= has * 4
        };
        if patch >= 16 {
            log::trace!("frame {index}: {patch} cells missing, {familiar} as before (of {has})");
        }
        if !lost {
            self.strikes = 0;
            if index >= run + settle + self.clear {
                self.restarts = 0;
            }
            return false;
        }
        self.strikes += 1;
        log::debug!("frame {index}: MatAnyone 2 is missing {familiar} cells of {sees} RVM sees (it has {has})");
        if self.strikes < WATCH_STRIKES {
            return false;
        }
        self.strikes = 0;
        self.restarts += 1;
        true
    }
}

/// The cells RVM has as the subject (`rvm`) and MatAnyone 2 doesn't (`ma2`), in patches
/// touching what MatAnyone 2 has. A cell or so of difference along the edges, where the
/// two often disagree, doesn't count.
fn missing_cells(rvm: &[bool], ma2: &[bool], gw: usize, gh: usize) -> Vec<bool> {
    let neighbours = |i: usize| {
        let (x, y) = (i % gw, i / gw);
        [(x > 0).then(|| i - 1), (x + 1 < gw).then(|| i + 1), (y > 0).then(|| i - gw), (y + 1 < gh).then(|| i + gw)]
            .into_iter()
            .flatten()
    };
    let near_ma2: Vec<bool> = (0..ma2.len()).map(|i| ma2[i] || neighbours(i).any(|n| ma2[n])).collect();
    let inside_rvm: Vec<bool> = (0..rvm.len()).map(|i| rvm[i] && neighbours(i).all(|n| rvm[n])).collect();
    let mut patch: Vec<bool> = (0..rvm.len()).map(|i| inside_rvm[i] && !near_ma2[i]).collect();
    let mut missing = vec![false; patch.len()];
    let (mut stack, mut cells) = (Vec::new(), Vec::new());
    for start in 0..patch.len() {
        if !patch[start] {
            continue;
        }
        patch[start] = false;
        stack.push(start);
        cells.clear();
        let mut touches = false;
        while let Some(i) = stack.pop() {
            cells.push(i);
            for n in neighbours(i) {
                if patch[n] {
                    patch[n] = false;
                    stack.push(n);
                } else if near_ma2[n] {
                    touches = true;
                }
            }
        }
        if touches {
            for &i in &cells {
                missing[i] = true;
            }
        }
    }
    missing
}

/// `frame` resized to `w` x `h` (nearest pixel: it's only for a rough mask).
fn scaled(frame: &Frame, w: u32, h: u32) -> Frame {
    let mut out = Frame::new(w, h, frame.pts);
    for y in 0..h as usize {
        let sy = y * frame.height as usize / h as usize;
        for x in 0..w as usize {
            let sx = x * frame.width as usize / w as usize;
            let from = (sy * frame.width as usize + sx) * 4;
            out.rgba[(y * w as usize + x) * 4..][..4].copy_from_slice(&frame.rgba[from..from + 4]);
        }
    }
    out
}

/// A one-byte-per-pixel plane resized from `w` x `h` to `to_w` x `to_h` (nearest pixel).
fn scale_plane(plane: &[u8], w: u32, h: u32, to_w: u32, to_h: u32) -> Vec<u8> {
    let mut out = vec![0; to_w as usize * to_h as usize];
    for y in 0..to_h as usize {
        let sy = y * h as usize / to_h as usize;
        for x in 0..to_w as usize {
            out[y * to_w as usize + x] = plane[sy * w as usize + x * w as usize / to_w as usize];
        }
    }
    out
}

/// Identifies a video and the settings its matte depends on, so the cache is reused only
/// when it would give the same result.
fn cache_key(
    video: &Path,
    info: &StreamInfo,
    retimed: bool,
    max_size: u32,
    half: bool,
    memory: Memory,
    recover: bool,
) -> anyhow::Result<String> {
    let path = std::path::absolute(video)?;
    let meta = std::fs::metadata(&path).with_context(|| format!("reading {}", path.display()))?;
    let modified = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    let text = format!(
        // v2: from v1, runs started by a seek could be a frame out (ffmpeg put an extra
        // frame in after some seeks), and the matte from them with it.
        "{}|{}|{:?}|{}x{}|matanyone2|{}|v2{}{}{}{}",
        path.display(),
        meta.len(),
        modified.map(|d| d.as_secs()),
        info.width,
        info.height,
        max_size,
        // Variable frame rate videos used to be decoded with repeated frames, so the
        // frame numbers of a cache from then don't match.
        if retimed { "|retimed" } else { "" },
        if half { "|half" } else { "" },
        memory.cache_tag(),
        // Versioned: a matte made when it noticed less is made again.
        if recover { "|recover2" } else { "" }
    );
    // FNV-1a: stable across Rust versions, unlike DefaultHasher.
    let hash = text.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    Ok(format!("{}-{hash:016x}", key_stem(&path)))
}

/// The readable start of a video's cache folder names: its file name, in short.
fn key_stem(video: &Path) -> String {
    video
        .file_stem()
        .map(|s| {
            s.to_string_lossy()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .take(40)
                .collect()
        })
        .unwrap_or_default()
}

/// The record of these settings kept in a matte's folder (see `housekeeping::MadeWith`).
fn made_with(info: &StreamInfo, max_size: u32, half: bool, memory: Memory, recover: bool) -> housekeeping::MadeWith {
    housekeeping::MadeWith {
        size: max_size,
        half,
        high_fps: info.fps > HALF_RATE_ABOVE,
        memory_frames: memory.frames,
        memory_every: memory.every,
        recover,
        superseded: false,
    }
}

/// Cache folders made before they said what they were made with (Cameo 1.1.0-rc.1 and
/// earlier) say it from now on, where they're `video`'s: worked out by trying the folder
/// names of the usual settings (each size, with or without half rate and Recover with
/// RVM, and the memory set now, the default or MatAnyone 2's own). So
/// `housekeeping::unused` can tell whether they're still used. If `video` has the folder
/// the settings now (`now`) use, its others not worked out are noted as not used with
/// them (superseded): made with other settings, or by an older Cameo that named folders
/// otherwise. (Another video of the same name not in the playlist would have its matte
/// taken for one of these.) Whether any were noted.
pub fn label_old(video: &Path, cache_root: &Path, now: &housekeeping::Wanted) -> bool {
    let Ok(dirs) = std::fs::read_dir(cache_root) else { return false };
    let Ok(path) = std::path::absolute(video) else { return false };
    let prefix = format!("{}-", key_stem(&path));
    let mut unlabeled: Vec<PathBuf> = dirs
        .flatten()
        .map(|d| d.path())
        .filter(|d| d.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&prefix)))
        .filter(|d| d.join("alpha.cache").exists() && !housekeeping::labeled(d, now))
        .collect();
    if unlabeled.is_empty() {
        return false;
    }
    let Ok(probe) = cameo_decode::probe_video(video, &DecodeOptions::default()) else { return false };
    let info = &probe.info;
    let mut found = false;
    let halves: &[bool] = if info.fps > HALF_RATE_ABOVE { &[false, true] } else { &[false] };
    for size in (360..=1080).step_by(60) {
        for memory in [now.memory, Memory::default(), Memory::ORIGINAL] {
            for &half in halves {
                for recover in [false, true] {
                    let Ok(key) = cache_key(video, info, probe.retimed, size, half, memory, recover) else {
                        return found;
                    };
                    let dir = cache_root.join(key);
                    if let Some(i) = unlabeled.iter().position(|d| *d == dir) {
                        housekeeping::note(&dir, made_with(info, size, half, memory, recover));
                        unlabeled.swap_remove(i);
                        found = true;
                    }
                }
            }
        }
    }
    let half = now.half_rate && info.fps > HALF_RATE_ABOVE;
    let Ok(current) = cache_key(video, info, probe.retimed, now.size, half, now.memory, now.recover) else {
        return found;
    };
    if cache_root.join(current).join("alpha.cache").exists() {
        let record =
            housekeeping::MadeWith { superseded: true, ..made_with(info, now.size, half, now.memory, now.recover) };
        for dir in unlabeled {
            housekeeping::note(&dir, record);
            found = true;
        }
    }
    found
}

/// Where a video's cache says it really ends (its frame count), once matting has got there.
const END_FILE: &str = "end";

/// The end an earlier run found for the video whose cache is `cache_file`.
/// A matte made to the end without Recover with RVM: played (and counted as matted) when
/// there's none with it yet, rather than matting the video all over again for it. An error
/// if it's in use (being played: see `cache::count`).
fn finished_without_recover(
    video: &Path,
    info: &StreamInfo,
    retimed: bool,
    max_size: u32,
    half: bool,
    memory: Memory,
    cache_root: &Path,
) -> anyhow::Result<Option<PathBuf>> {
    let key = cache_key(video, info, retimed, max_size, half, memory, false)?;
    let file = cache_root.join(key).join("alpha.cache");
    let Some(frames) = cache::count(&file, info.width, info.height)? else { return Ok(None) };
    Ok(read_end(&file).is_some_and(|end| frames >= end).then_some(file))
}

fn read_end(cache_file: &Path) -> Option<u64> {
    std::fs::read_to_string(cache_file.with_file_name(END_FILE)).ok().and_then(|t| t.trim().parse().ok())
}

/// How much of a video is matted already, for MatAnyone 2 at `max_size` (and `half_rate`,
/// see [`BufferOptions::half_rate`]) with its cache in `cache_root`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Matted {
    pub frames: u64,
    /// How many frames there are: where it ends if matting has been there, otherwise the
    /// container's count.
    pub total: Option<u64>,
}

impl Matted {
    pub fn complete(&self) -> bool {
        // The container's count is only an estimate, a few frames out.
        self.total.is_some_and(|t| self.frames + 2 >= t && self.frames > 0)
    }
}

/// How much of `video` (or of its loop, `span`, played on one) is matted, as it would be
/// played on its own (frames of its own size). `Ok(None)` for none; an error if the cache
/// is in use (by playback, or matting ahead) or the video can't be read.
pub fn matted(
    video: &Path,
    span: Option<crate::loops::Loop>,
    cache_root: &Path,
    max_size: u32,
    half_rate: bool,
    memory: Memory,
    recover: bool,
) -> anyhow::Result<Option<Matted>> {
    let probe = cameo_decode::probe_video(video, &DecodeOptions::default())?;
    let info = probe.info;
    let key =
        cache_key(video, &info, probe.retimed, max_size, half_rate && info.fps > HALF_RATE_ABOVE, memory, recover)?;
    let mut file = cache_root.join(key).join("alpha.cache");
    let range = span.map_or(0..u64::MAX, |l| {
        let (a, b) = l.frames(info.fps);
        a..b
    });
    let mut frames = cache::count_in(&file, info.width, info.height, range.clone())?;
    let half = half_rate && info.fps > HALF_RATE_ABOVE;
    if recover
        && frames.unwrap_or(0) == 0
        && let Some(plain) = finished_without_recover(video, &info, probe.retimed, max_size, half, memory, cache_root)?
    {
        frames = cache::count_in(&plain, info.width, info.height, range.clone())?;
        file = plain;
    }
    let Some(frames) = frames else { return Ok(None) };
    let total = read_end(&file).or(info.frames);
    // On a loop, how many frames it has (up to where the video ends).
    let total = match span {
        Some(_) => Some(total.map_or(range.end, |t| t.min(range.end)).saturating_sub(range.start)),
        None => total,
    };
    Ok(Some(Matted { frames, total }))
}

/// The per-user cache directory: `$CAMEO_CACHE`, or the platform's usual place.
pub fn default_cache_root() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = env("CAMEO_CACHE") {
        return dir;
    }
    let base = if cfg!(windows) {
        // A folder of its own: %LOCALAPPDATA%\cameo also has MatAnyone 2's environment.
        return env("LOCALAPPDATA").unwrap_or_else(std::env::temp_dir).join("cameo").join("cache");
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library/Caches"))
    } else {
        env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|h| h.join(".cache")))
    };
    base.unwrap_or_else(std::env::temp_dir).join("cameo")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of `w` x `h` with the cells inside `rects` (x0, y0, x1, y1, exclusive) set.
    fn grid(w: usize, h: usize, rects: &[(usize, usize, usize, usize)]) -> Vec<bool> {
        (0..w * h)
            .map(|i| rects.iter().any(|&(x0, y0, x1, y1)| (x0..x1).contains(&(i % w)) && (y0..y1).contains(&(i / w))))
            .collect()
    }

    #[test]
    fn small_rgba_converts_as_the_overlay_does() {
        let (w, h) = (8u32, 4u32);
        for nv12 in [false, true] {
            // Chroma varying only across (the overlay's is sited between rows, and blended
            // from the rows either side), so nearest and bilinear sampling agree.
            let (cw, ch) = cameo_core::Yuv::chroma_size(w, h);
            let mut planes: Vec<u8> = (0..w * h).map(|i| (16 + i * 7) as u8).collect();
            let u: Vec<u8> = (0..cw * ch).map(|i| (60 + i % cw * 30) as u8).collect();
            let v: Vec<u8> = (0..cw * ch).map(|i| (200 - i % cw * 20) as u8).collect();
            if nv12 {
                planes.extend(u.iter().zip(&v).flat_map(|(u, v)| [*u, *v]));
            } else {
                planes.extend(&u);
                planes.extend(&v);
            }
            let yuv = cameo_core::Yuv {
                planes,
                alpha: Vec::new(),
                colour: Default::default(),
                nv12,
                gpu: None,
                cuda: None,
                surface: None,
            };
            let full = yuv.to_rgba(w, h);
            let mut frame = Frame::new(w, h, Duration::ZERO);
            frame.rgba = Vec::new();
            frame.yuv = Some(Box::new(yuv));
            // Every other pixel each way: the top-left of each block.
            let small = small_rgba(&frame, w / 2, h / 2);
            for y in 0..h as usize / 2 {
                for x in 0..w as usize / 2 {
                    let a = &small.rgba[(y * w as usize / 2 + x) * 4..][..4];
                    let b = &full[(y * 2 * w as usize + x * 2) * 4..][..4];
                    assert!(a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 1), "{nv12} {x},{y}: {a:?} vs {b:?}");
                }
            }
        }
    }

    #[test]
    fn missing_cells_counts_patches_touching_the_subject() {
        let (w, h) = (40, 30);
        let count = |rvm: &[bool], ma2: &[bool]| missing_cells(rvm, ma2, w, h).iter().filter(|m| **m).count();
        // RVM: a head on a body. MatAnyone 2: the body only.
        let body = (10, 15, 30, 30);
        let rvm = grid(w, h, &[(14, 3, 26, 15), body]);
        let ma2 = grid(w, h, &[body]);
        // The head's inside, less a cell next to the body: (26 - 14 - 2) x (15 - 3 - 2).
        assert_eq!(count(&rvm, &ma2), 10 * 10);
        // Both the same, or RVM a cell wider all round: nothing missing.
        assert_eq!(count(&ma2, &ma2), 0);
        assert_eq!(count(&grid(w, h, &[(9, 14, 31, 30)]), &ma2), 0);
        // Someone else, apart from the subject: not counted.
        assert_eq!(count(&grid(w, h, &[(0, 0, 6, 12), body]), &ma2), 0);
    }

    #[test]
    fn detector_waits_for_the_run_to_settle_and_a_few_checks() {
        let (w, h) = (160, 90);
        let mut d = Detector::new(w, h, 10.0);
        let body = (60, 50, 100, 90);
        let person = grid(160, 90, &[(70, 20, 90, 50), body]);
        let alpha = |m: &[bool]| m.iter().map(|b| if *b { 255 } else { 0 }).collect::<Vec<u8>>();
        let (all, body_only) = (alpha(&person), alpha(&grid(160, 90, &[body])));
        let view = |colour: [u8; 3]| View { mask: person.clone(), colour: vec![colour; person.len()] };
        let (seen, grey) = (view([180, 130, 110]), view([58, 58, 58]));
        // Settling (3 s at 10 fps), with the whole person.
        assert!(!(100..130).any(|i| d.lost(i, 100, &seen, &all)));
        // The head lost: three checks in a row; agreeing in between starts the count again.
        assert!(!d.lost(130, 100, &seen, &body_only));
        assert!(!d.lost(133, 100, &seen, &all));
        assert!(!d.lost(136, 100, &seen, &body_only));
        assert!(!d.lost(139, 100, &seen, &body_only));
        assert!(d.lost(142, 100, &seen, &body_only));
        // Started again at 143, and lost again: it waits twice as long (6 s) this time.
        assert!(!(143..203).any(|i| d.lost(i, 143, &seen, &body_only)));
        assert!(!d.lost(203, 143, &seen, &body_only));
        assert!(!d.lost(206, 143, &seen, &body_only));
        assert!(d.lost(209, 143, &seen, &body_only));
        // A run that stays clear for 20 s after settling (12 s now, after two) ends the series.
        assert!(!(210..540).step_by(3).any(|i| d.lost(i, 210, &seen, &all)));
        // Something grey in front of the head, which RVM takes as the subject: not lost.
        assert!(!(570..640).step_by(3).any(|i| d.lost(i, 570, &grey, &body_only)));
        // Everything lost: back to 3 s.
        let none = vec![0; all.len()];
        assert!(!d.lost(700, 650, &seen, &none));
        assert!(!d.lost(703, 650, &seen, &none));
        assert!(d.lost(706, 650, &seen, &none));
    }

    /// Arms crossing in front of the face, which both take as the subject, and the face
    /// gone from MatAnyone 2 once they've passed: the face's colour is still remembered.
    #[test]
    fn detector_remembers_the_subject_under_what_passed_in_front() {
        let (w, h) = (160, 90);
        let mut d = Detector::new(w, h, 10.0);
        let body = (60, 50, 100, 90);
        let person = grid(160, 90, &[(70, 20, 90, 50), body]);
        let alpha = |m: &[bool]| m.iter().map(|b| if *b { 255 } else { 0 }).collect::<Vec<u8>>();
        let (all, body_only) = (alpha(&person), alpha(&grid(160, 90, &[body])));
        let view = |colour: [u8; 3]| View { mask: person.clone(), colour: vec![colour; person.len()] };
        let (face, arms, sleeves) = (view([180, 130, 110]), view([120, 80, 60]), view([40, 60, 140]));
        assert!(!(100..400).step_by(3).any(|i| d.lost(i, 100, &face, &all)));
        // Five seconds of arms and sleeves over the face, matted by both.
        assert!(!(400..450).step_by(3).any(|i| d.lost(i, 100, &arms, &all)));
        assert!(!d.lost(450, 100, &sleeves, &all));
        // The arms gone, and the face with them.
        assert!(!d.lost(460, 100, &face, &body_only));
        assert!(!d.lost(463, 100, &face, &body_only));
        assert!(d.lost(466, 100, &face, &body_only));
    }

    /// RVM seeing only some of what MatAnyone 2 has (a cartoon): its mask would make a
    /// worse start, so even with part of what it sees missing, it doesn't start again.
    #[test]
    fn detector_does_not_start_from_an_rvm_mask_smaller_than_the_matte() {
        let mut d = Detector::new(160, 90, 10.0);
        let head = (70, 20, 90, 50);
        let alpha = |m: &[bool]| m.iter().map(|b| if *b { 255 } else { 0 }).collect::<Vec<u8>>();
        let full = grid(160, 90, &[head, (40, 50, 120, 90)]);
        let colour = [180, 130, 110];
        let both = View { mask: full.clone(), colour: vec![colour; full.len()] };
        assert!(!(100..400).step_by(3).any(|i| d.lost(i, 100, &both, &alpha(&full))));
        // RVM sees the head and a strip of the body; MatAnyone 2 has the body without the head.
        let fragment = View { mask: grid(160, 90, &[head, (70, 50, 90, 60)]), colour: vec![colour; full.len()] };
        let body = alpha(&grid(160, 90, &[(40, 50, 120, 90)]));
        assert!(!(400..460).step_by(3).any(|i| d.lost(i, 100, &fragment, &body)));
    }

    #[test]
    fn remember_keeps_the_colours_seen_most() {
        let mut cell = [None; WATCH_COLOURS];
        for _ in 0..50 {
            remember(&mut cell, [200, 0, 0]);
        }
        // Many colours, each seen once, push each other out, not the one seen most.
        for v in 0..40u8 {
            remember(&mut cell, [0, v * 6, 0]);
        }
        assert!(cell.iter().flatten().any(|s| s.colour == [200, 0, 0] && s.times == 50));
        // Like a remembered colour: that one, followed.
        remember(&mut cell, [205, 5, 0]);
        assert!(cell.iter().flatten().any(|s| s.colour == [205, 5, 0] && s.times == 51));
    }

    /// Like RVM loaded lazily with a model for one size: that's known only after the
    /// first call, which fails on another size. Marks the left half as the subject.
    struct FixedSize {
        loaded: bool,
    }

    impl Matter for FixedSize {
        fn name(&self) -> &str {
            "fixed"
        }

        fn process(&mut self, frame: &mut Frame) -> cameo_core::Result<()> {
            let first = !std::mem::replace(&mut self.loaded, true);
            if (frame.width, frame.height) != (8, 4) {
                assert!(first, "given the wrong size once it was known");
                return Err(cameo_core::Error::Matte("only 8x4".into()));
            }
            for (i, px) in frame.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                px[3] = if i % 8 < 4 { 255 } else { 0 };
            }
            Ok(())
        }

        fn fixed_size(&self) -> Option<(u32, u32)> {
            self.loaded.then_some((8, 4))
        }
    }

    #[test]
    fn seeds_with_a_model_of_another_size() {
        let frame = Frame::new(32, 8, Duration::ZERO);
        let mask = seed_mask(&mut FixedSize { loaded: false }, &frame).unwrap();
        assert_eq!(mask.len(), 32 * 8);
        assert!(mask.chunks(32).all(|row| row[..16].iter().all(|&a| a == 255) && row[16..].iter().all(|&a| a == 0)));
    }
    use std::process::Command;

    fn python() -> Option<&'static str> {
        ["python3", "python"]
            .into_iter()
            .find(|p| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success()))
    }

    fn wait(b: &mut Buffered, index: u64, lead: bool) -> anyhow::Result<()> {
        let t0 = Instant::now();
        while b.readiness(index, lead)? != Readiness::Ready {
            anyhow::ensure!(t0.elapsed() < Duration::from_secs(30), "timed out waiting for frame {index}");
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }

    /// The fake worker's "alpha" is the red channel (the luma, of a YUV frame), so every
    /// frame can be checked.
    fn check(frame: &Frame, what: &str) {
        match &frame.yuv {
            Some(yuv) => {
                let luma = &yuv.planes[..yuv.alpha.len()];
                assert!(!yuv.alpha.is_empty() && yuv.alpha == luma, "{what}: alpha doesn't match the frame");
            }
            None => {
                for p in frame.rgba.as_chunks::<4>().0 {
                    assert_eq!(p[3], p[0], "{what}: alpha doesn't match the frame");
                }
            }
        }
    }

    /// With Recover with RVM on, a video matted to the end without it counts as matted (and
    /// plays from that matte), rather than being matted again; one matted part-way doesn't.
    #[test]
    fn a_finished_matte_without_recover_is_used_with_it() {
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("ffmpeg not found; skipping");
            return;
        }
        let root = std::env::temp_dir().join(format!("cameo-recover-fallback-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let clip = root.join("clip.mp4");
        assert!(
            Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=25:duration=1"])
                .args(["-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .unwrap()
                .success()
        );
        let cache_root = root.join("cache");
        let probe = cameo_decode::probe_video(&clip, &DecodeOptions::default()).unwrap();
        let (w, h) = (probe.info.width, probe.info.height);
        let key = cache_key(&clip, &probe.info, probe.retimed, 720, false, Memory::default(), false).unwrap();
        let file = cache_root.join(key).join("alpha.cache");
        let total = 25;
        let alpha = vec![0; w as usize * h as usize];
        let matted = |recover| matted(&clip, None, &cache_root, 720, false, Memory::default(), recover).unwrap();
        {
            let cache = AlphaCache::open(&file, w, h).unwrap();
            for i in 0..total - 1 {
                cache.insert(i, &alpha).unwrap();
            }
        }
        std::fs::write(file.with_file_name(END_FILE), total.to_string()).unwrap();
        assert_eq!(matted(true), None, "matted part-way without it");
        {
            let cache = AlphaCache::open(&file, w, h).unwrap();
            cache.insert(total - 1, &alpha).unwrap();
        }
        let done = Some(Matted { frames: total, total: Some(total) });
        assert_eq!(matted(false), done);
        assert_eq!(matted(true), done, "matted to the end without it");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn recognises_old_cache_folders() {
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("ffmpeg not found; skipping");
            return;
        }
        let root = std::env::temp_dir().join(format!("cameo-label-old-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let clip = root.join("clip.mp4");
        assert!(
            Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=25:duration=1"])
                .args(["-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .unwrap()
                .success()
        );
        let cache_root = root.join("cache");
        let probe = cameo_decode::probe_video(&clip, &DecodeOptions::default()).unwrap();
        let folder = |name: &str| {
            let dir = cache_root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("alpha.cache"), [0; 16]).unwrap();
            dir
        };
        // As Cameo 1.1.0-rc.1 left them: MatAnyone 2's own memory, and another size; one
        // named as an older Cameo did; and one of another video's.
        let old = |size, memory, recover| {
            folder(&cache_key(&clip, &probe.info, probe.retimed, size, false, memory, recover).unwrap())
        };
        let a = old(720, Memory::ORIGINAL, true);
        let b = old(540, Memory::ORIGINAL, false);
        let older = folder("clip-0123456789abcdef");
        let other = folder("another-0123456789abcdef");
        let w = housekeeping::Wanted { size: 720, half_rate: false, memory: Memory::ORIGINAL, recover: true };
        assert!(label_old(&clip, &cache_root, &w));
        assert_eq!(housekeeping::unused(&cache_root, &w).1, 2, "the 540 one, and the older one");
        assert!(housekeeping::labeled(&a, &w) && housekeeping::labeled(&b, &w) && housekeeping::labeled(&older, &w));
        assert!(!housekeeping::labeled(&other, &w));
        assert!(!label_old(&clip, &cache_root, &w), "nothing new");
        // With the new default, there's no folder it uses: the older one is no longer
        // known to be unused, and isn't taken for unused with these settings either.
        let new = housekeeping::Wanted { memory: Memory::default(), ..w };
        assert_eq!(housekeeping::unused(&cache_root, &new).1, 2, "a and b");
        assert!(!label_old(&clip, &cache_root, &new));
        assert!(!housekeeping::labeled(&older, &new));
        // Once it has one, it is.
        old(720, Memory::default(), true);
        assert!(label_old(&clip, &cache_root, &new));
        assert_eq!(housekeeping::unused(&cache_root, &new).1, 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The whole buffered path with a stand-in worker: matting ahead, seeking to unmatted
    /// parts, reusing the cache in a later session, and failing cleanly.
    #[test]
    fn mattes_ahead_seeks_and_reuses_the_cache() {
        let Some(python) = python() else {
            eprintln!("python not found; skipping");
            return;
        };
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("ffmpeg not found; skipping");
            return;
        }
        let root = std::env::temp_dir().join(format!("cameo-buffered-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let clip = root.join("clip.mp4");
        assert!(
            Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=128x72:rate=25:duration=4"])
                .args(["-g", "10", "-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .unwrap()
                .success()
        );
        let fake = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_ma2_worker.py");
        let opts = |python: &str, cache: &str| BufferOptions {
            worker: WorkerConfig {
                python: python.into(),
                source: None,
                hf_home: None,
                max_size: 720,
                memory: Memory::default(),
                recover: false,
                script_dir: root.join("worker"),
                script: Some(fake.clone()),
            },
            cache_root: root.join(cache),
            cache_limit: None,
            max_wait: None,
            half_rate: false,
            // Played as YUV, as the worker is sent it, for `check`.
            gpu_edges: true,
        };
        let open = |o: BufferOptions, start: u64| {
            let decode = DecodeOptions { start_frame: start, ..Default::default() };
            let mut b = Buffered::new(&clip, decode, Box::new(cameo_matte::Passthrough), None, o).unwrap();
            // `check` compares alpha with the original colours.
            b.foreground = None;
            b
        };

        // Start part-way in, play a little, then seek back to the (unmatted) start.
        let mut b = open(opts(python, "cache"), 40);
        wait(&mut b, 40, true).unwrap();
        for i in 40..50 {
            check(&b.next().unwrap().unwrap(), &format!("frame {i}"));
        }
        assert!(!b.shared.cache.contains(0), "nothing before the start should be matted yet");
        b.seek(0).unwrap();
        wait(&mut b, 0, true).unwrap();
        check(&b.next().unwrap().unwrap(), "frame 0 after seeking");
        // The producer fills the gap, then stops at the part already matted.
        wait(&mut b, 0, true).unwrap();
        let t0 = Instant::now();
        while b.shared.cache.len() < 100 {
            assert!(t0.elapsed() < Duration::from_secs(30), "only {} frames matted", b.shared.cache.len());
            b.seek(b.shared.cache.first_missing(0).min(99)).unwrap();
            std::thread::sleep(Duration::from_millis(20));
        }
        // Each run's start was gone back over (the fake worker's results for those are
        // the frames' own red channels too, so `check` shows they went to the right frames).
        assert!(b.shared.state.lock().unwrap().refined > 0, "no run's start was gone back over");
        drop(b);

        // A gap shorter than a run's start takes to settle: led into from before it, and
        // the lead-in thrown away.
        let mut b = open(opts(python, "gap"), 30);
        let t0 = Instant::now();
        while b.shared.cache.len() < 70 || b.shared.state.lock().unwrap().refining.is_some() {
            assert!(t0.elapsed() < Duration::from_secs(30), "only {} frames matted", b.shared.cache.len());
            std::thread::sleep(Duration::from_millis(20));
        }
        // (That run was a short one too, to the end: led into from the start.)
        let (refined, led_in) = {
            let st = b.shared.state.lock().unwrap();
            (st.refined, st.led_in)
        };
        assert_eq!(led_in, 30);
        b.seek(20).unwrap();
        for i in 20..30 {
            wait(&mut b, i, false).unwrap();
            check(&b.next().unwrap().unwrap(), &format!("frame {i} in the gap"));
        }
        assert_eq!(b.shared.state.lock().unwrap().led_in - led_in, 20, "not led into from the start");
        assert!((0..20).all(|i| !b.shared.cache.contains(i)), "the lead-in was kept");
        assert_eq!(b.shared.state.lock().unwrap().refined, refined, "the gap was gone back over");
        assert_eq!(b.shared.cache.len(), 80);
        drop(b);

        // Matting it all ahead, as `cameo prepare` does.
        let b = open(opts(python, "prepared"), 0);
        let t0 = Instant::now();
        let p = loop {
            let p = b.prepared().unwrap().unwrap();
            if p.done {
                break p;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "only got to {p:?}");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(p, Prepared { frames: 100, total: Some(100), done: true });
        assert!(b.shared.state.lock().unwrap().refined > 0);
        drop(b);
        // And done already, the next time, even without a working worker; knowing where
        // it ends from the start (not going by the container's estimate).
        let b = open(opts("/nonexistent/python", "prepared"), 0);
        assert_eq!(b.shared.state.lock().unwrap().end, Some(100));
        let t0 = Instant::now();
        while !b.prepared().is_ok_and(|p| p.unwrap().done) {
            assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", b.prepared());
            std::thread::sleep(Duration::from_millis(20));
        }
        drop(b);

        // A later session plays from the cache, even with no working worker.
        let mut b = open(opts("/nonexistent/python", "cache"), 0);
        wait(&mut b, 0, true).unwrap();
        b.seek(77).unwrap();
        for i in 77..100 {
            wait(&mut b, i, false).unwrap();
            check(&b.next().unwrap().unwrap(), &format!("cached frame {i}"));
        }
        drop(b);

        // Reaching the end is ready (the next frame is None), not an endless wait.
        let mut b = open(opts(python, "cache"), 95);
        for _ in 95..100 {
            assert!(b.next().unwrap().is_some());
        }
        wait(&mut b, 100, true).unwrap();
        assert!(b.next().unwrap().is_none());
        drop(b);

        // Nothing cached and no worker: an error, not an endless wait.
        let mut b = open(opts("/nonexistent/python", "empty"), 0);
        let t0 = Instant::now();
        let err = loop {
            match b.readiness(0, true) {
                Err(e) => break e,
                Ok(_) => assert!(t0.elapsed() < Duration::from_secs(10), "no error reported"),
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(format!("{err:#}").contains("MatAnyone 2"), "{err:#}");
        drop(b);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// At half rate, every other frame goes to the worker and the ones between get the
    /// average of the mattes either side; a run's first and last frames are matted.
    #[test]
    fn mattes_at_half_rate() {
        let Some(python) = python() else { return };
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            return;
        }
        let root = std::env::temp_dir().join(format!("cameo-half-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let clip = root.join("clip.mp4");
        assert!(
            Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=128x72:rate=50:duration=6"])
                .args(["-g", "10", "-pix_fmt", "yuv420p"])
                .arg(&clip)
                .status()
                .unwrap()
                .success()
        );
        let opts = BufferOptions {
            worker: WorkerConfig {
                python: python.into(),
                source: None,
                hf_home: None,
                max_size: 720,
                memory: Memory::default(),
                recover: false,
                script_dir: root.join("worker"),
                script: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_ma2_worker.py")),
            },
            cache_root: root.join("cache"),
            cache_limit: None,
            max_wait: None,
            half_rate: true,
            gpu_edges: true,
        };
        // From an odd frame, to the end.
        let start = 41;
        let decode = DecodeOptions { start_frame: start, ..Default::default() };
        let mut b = Buffered::new(&clip, decode, Box::new(cameo_matte::Passthrough), None, opts).unwrap();
        b.foreground = None;
        let t0 = Instant::now();
        let end = loop {
            let (end, refining) = {
                let st = b.shared.state.lock().unwrap();
                (st.end, st.refining.is_some())
            };
            if let Some(e) = end
                && !refining
                && b.shared.cache.first_missing(start) >= e
            {
                break e;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "only {} frames matted", b.shared.cache.len());
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(end >= 290, "{end}");
        assert!(b.shared.state.lock().unwrap().refined > 0, "the run's start wasn't gone back over");
        let (mut lumas, mut alphas) = (Vec::new(), Vec::new());
        for _ in start..end {
            let f = b.next().unwrap().unwrap();
            let yuv = f.yuv.unwrap();
            lumas.push(yuv.planes[..yuv.alpha.len()].to_vec());
            alphas.push(yuv.alpha);
        }
        let n = alphas.len();
        let mut blended = 0;
        for (i, (alpha, luma)) in alphas.iter().zip(&lumas).enumerate() {
            let index = start + i as u64;
            if index == start || index.is_multiple_of(2) || i == n - 1 {
                assert!(alpha == luma, "frame {index} should be matted itself");
            } else {
                let avg: Vec<u8> = alphas[i - 1]
                    .iter()
                    .zip(&alphas[i + 1])
                    .map(|(a, b)| (*a as u16 + *b as u16).div_ceil(2) as u8)
                    .collect();
                assert!(*alpha == avg, "frame {index} should be the average of the ones either side");
                blended += (alpha != luma) as usize;
            }
        }
        assert!(blended > 10, "only {blended} frames differ from their own matte");
        drop(b);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn lead_lets_playback_reach_the_end() {
        // 20 fps matting, 25 fps video, 1000 frames left: needs 1000 * 0.2 * 1.1 + 50.
        assert_eq!(needed_lead(Some(1000), Some(20.0), 25.0, None), Some(270));
        // Faster than real time: just the margin.
        assert_eq!(needed_lead(Some(1000), Some(30.0), 25.0, None), Some(50));
        // Playing on below the lead it started with, down to a second's worth.
        assert!(keeps_playing(true, 30, 30.0));
        assert!(!keeps_playing(true, 29, 30.0));
        assert!(!keeps_playing(false, 3000, 30.0));
        // Never more than what's left.
        assert_eq!(needed_lead(Some(30), Some(5.0), 25.0, None), Some(30));
        // Unknown speed: wait.
        assert_eq!(needed_lead(Some(1000), None, 25.0, None), None);
        // A cap on the wait: at most 10 s of matting at 20 fps.
        assert_eq!(needed_lead(Some(100_000), Some(20.0), 25.0, Some(Duration::from_secs(10))), Some(200));
    }

    /// Check the arithmetic by simulation: with the computed lead, playback never catches up.
    #[test]
    fn simulated_playback_never_stalls() {
        let (rate, fps, total) = (17.6, 25.0, 6000u64);
        let lead = needed_lead(Some(total), Some(rate), fps, None).unwrap() as f64;
        let wait = lead / rate;
        for frame in 0..total {
            let shown_at = wait + frame as f64 / fps;
            let matted = (shown_at * rate).floor() as u64;
            assert!(matted > frame, "frame {frame} shown at {shown_at:.1}s before it was matted");
        }
    }

    #[test]
    fn measures_matting_while_playing_apart() {
        let t0 = Instant::now();
        let mut st = State::default();
        // Waiting: 40 fps.
        for i in 0..40 {
            st.matted(t0 + Duration::from_millis(25 * i));
        }
        assert!((st.planning_rate().unwrap() - 40.0).abs() < 0.1);
        // Playing (a frame taken every 1/60 s): 30 fps.
        let t1 = t0 + Duration::from_secs(1);
        for i in 0..60 {
            let t = t1 + Duration::from_millis(1000 * i / 60);
            st.played = Some(t);
            if i % 2 == 0 {
                st.matted(t);
            }
        }
        assert!((st.planning_rate().unwrap() - 30.0).abs() < 0.6, "{:?}", st.planning_rate());
        assert!((st.rate.fps().unwrap() - 40.0).abs() < 0.1);
        // Waiting again: the waiting speed is measured afresh, the playing one kept.
        let t2 = t1 + Duration::from_secs(2);
        for i in 0..20 {
            st.matted(t2 + Duration::from_millis(20 * i));
        }
        assert!((st.rate.fps().unwrap() - 50.0).abs() < 0.1);
        assert!((st.planning_rate().unwrap() - 30.0).abs() < 0.6);
    }

    #[test]
    fn reads_saved_rates() {
        let dir = std::env::temp_dir().join(format!("cameo-rates-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rate");
        assert_eq!(read_rates(&path), (None, None));
        std::fs::write(&path, "44.80").unwrap();
        assert_eq!(read_rates(&path), (Some(44.8), None));
        std::fs::write(&path, "44.80 31.25").unwrap();
        assert_eq!(read_rates(&path), (Some(44.8), Some(31.25)));
        std::fs::write(&path, "junk 0").unwrap();
        assert_eq!(read_rates(&path), (None, None));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rate_needs_enough_samples() {
        let mut r = Rate::default();
        let t0 = Instant::now();
        for i in 0..5 {
            r.add(t0 + Duration::from_millis(50 * i));
        }
        assert_eq!(r.fps(), None);
        for i in 5..20 {
            r.add(t0 + Duration::from_millis(50 * i));
        }
        assert!((r.fps().unwrap() - 20.0).abs() < 0.01);
        // After a restart the old figure stands in until there's a new one.
        r.restart();
        assert!((r.fps().unwrap() - 20.0).abs() < 0.01);
        for i in 0..13 {
            r.add(t0 + Duration::from_secs(10) + Duration::from_millis(100 * i));
        }
        assert!((r.fps().unwrap() - 10.0).abs() < 0.01);
    }
}
