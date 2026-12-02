//! Playback: the clock, pause and seeking. Frames come from a [`Provider`], which either
//! mattes them as they're needed or reads a matte computed ahead of time.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use cameo_audio::Audio;
use cameo_core::{Frame, FrameSource, Matter, StreamInfo};
use cameo_decode::FfmpegSource;
use cameo_overlay::{Control, OverlayHandle, PlaybackStatus};

/// Whether the provider can deliver the next frame on time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Readiness {
    Ready,
    /// Not enough frames matted ahead yet; progress towards enough, 0..1.
    Buffering(f32),
}

/// How much of a video is matted ahead, for `cameo prepare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prepared {
    pub frames: u64,
    /// How many there are, once known.
    pub total: Option<u64>,
    /// All of them, gone back over where needed.
    pub done: bool,
}

pub trait Provider: Send {
    fn info(&self) -> StreamInfo;
    /// The next frame produced will be frame `index`.
    fn seek(&mut self, index: u64) -> anyhow::Result<()>;
    /// Index of the next frame produced.
    fn position(&self) -> u64;
    /// Whether playback from frame `index` can go ahead. With `lead` false, only frame
    /// `index` itself is needed (to show it while paused).
    fn readiness(&mut self, _index: u64, _lead: bool) -> anyhow::Result<Readiness> {
        Ok(Readiness::Ready)
    }
    /// The next frame, matted. `None` at the end of the video.
    fn next(&mut self) -> anyhow::Result<Option<Frame>>;
    /// Step over the next frame without showing it (to catch up). `false` at the end.
    fn skip(&mut self) -> anyhow::Result<bool>;
    /// While buffering, what it's waiting for, to show.
    fn status_text(&self) -> Option<String> {
        None
    }
    /// What's matting the video, for people: "RVM on TensorRT".
    fn describe(&self) -> String {
        String::new()
    }
    /// How much of each slice of the timeline is matted, 0..255 (empty if not tracked).
    fn ready_slices(&self, _slices: usize) -> Vec<u8> {
        Vec::new()
    }
    /// For `cameo prepare`, with a matte that's done ahead: how far it's got. `None` for
    /// others; an error if matting stopped.
    fn prepared(&self) -> anyhow::Result<Option<Prepared>> {
        Ok(None)
    }
    /// Time spent per step so far, for `cameo bench`.
    fn timing_report(&self) -> Option<String> {
        None
    }
    /// Hands back the matter, to reuse for the next video.
    fn take_matter(self: Box<Self>) -> Option<Box<dyn Matter>> {
        None
    }
}

/// Decodes and mattes each frame just in time.
pub struct Live {
    source: FfmpegSource,
    matter: Box<dyn Matter>,
    /// For a video with its own alpha, played as it is: the matter it came with, kept
    /// for the next video.
    spare: Option<Option<Box<dyn Matter>>>,
}

impl Live {
    pub fn new(source: FfmpegSource, mut matter: Box<dyn Matter>) -> Self {
        // Frames from here go to the overlay, which can take them on the GPU.
        matter.allow_gpu_output(true);
        Self { source, matter, spare: None }
    }

    /// Plays the video's own alpha, keeping `spare` (if any) for the next video.
    pub fn passthrough(source: FfmpegSource, spare: Option<Box<dyn Matter>>) -> Self {
        Self { source, matter: Box::new(cameo_matte::Passthrough), spare: Some(spare) }
    }
}

impl Provider for Live {
    fn info(&self) -> StreamInfo {
        self.source.info()
    }

    fn seek(&mut self, index: u64) -> anyhow::Result<()> {
        self.source.seek(index)?;
        self.matter.reset();
        Ok(())
    }

    fn position(&self) -> u64 {
        self.source.position()
    }

    fn next(&mut self) -> anyhow::Result<Option<Frame>> {
        let Some(mut frame) = self.source.next_frame()? else { return Ok(None) };
        self.matter.process(&mut frame)?;
        Ok(Some(frame))
    }

    fn skip(&mut self) -> anyhow::Result<bool> {
        Ok(self.source.next_frame()?.is_some())
    }

    fn describe(&self) -> String {
        if self.spare.is_some() { "Its own transparency (no matting)".into() } else { self.matter.describe() }
    }

    fn take_matter(mut self: Box<Self>) -> Option<Box<dyn Matter>> {
        if let Some(spare) = self.spare {
            return spare;
        }
        self.matter.allow_gpu_output(false);
        Some(self.matter)
    }
}

/// What playback carries from one video to the next, and saves for next time.
pub struct Session {
    /// 0..1.
    pub volume: f32,
    pub muted: bool,
    pub looping: bool,
    /// The overlay's size, once it's been changed (Up / Down, or Ctrl + wheel).
    pub scale: Option<f64>,
    /// Where the user moved the subject to (its feet, in screen pixels), once they have.
    pub placed: Option<(i32, i32)>,
    /// Position in the playlist, and its length.
    pub index: usize,
    pub items: usize,
    /// The video's name, for screengrabs.
    pub title: String,
    /// The video.
    pub video: PathBuf,
    /// Called when the volume, mute, looping or size changes, to save them.
    pub on_change: Box<dyn FnMut(&Session) + Send>,
}

impl Session {
    fn changed(&mut self) {
        let mut f = std::mem::replace(&mut self.on_change, Box::new(|_| {}));
        f(self);
        self.on_change = f;
    }
}

/// What playback reacts to.
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    /// From the overlay.
    Control(Control),
    /// More videos were added to the playlist (opened from Explorer while playing).
    Added,
}

/// Why playback of a video stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// It reached the end.
    Ended,
    Next,
    Previous,
    /// The window closed.
    Closed,
    /// Videos were added: play the first of them.
    Added,
}

/// Number of seek bar slices to report.
const SLICES: usize = 512;
const STATUS_EVERY: Duration = Duration::from_millis(200);
/// "Previous" more than this far into a video restarts it instead.
const RESTART_AFTER: f64 = 3.0;

/// Plays one video until it ends (it repeats if it's the only one and looping is on),
/// the user moves to another, the window closes, or there's an error.
pub fn run(
    provider: &mut Box<dyn Provider>,
    audio: Option<Audio>,
    controls: &Receiver<Input>,
    overlay: &OverlayHandle,
    session: &mut Session,
) -> anyhow::Result<Outcome> {
    let info = provider.info();
    let total = info.frames.filter(|n| *n > 0);
    let frame_time = info.frame_duration();
    let mut player = Player { info, total, pos: 0, paused: false, clock: None, dropped: 0, audio };
    // Providers can start part-way in (`--start`).
    player.pos = provider.position();
    let mut last_status: Option<(Instant, PlaybackStatus)> = None;
    let mut now_playing = crate::now_playing::Writer::default();
    let matting = provider.describe();
    // Show a frame while paused (after a seek), without advancing.
    let mut show_still = false;

    macro_rules! handle {
        ($c:expr) => {
            match player.take($c, provider.as_mut(), session)? {
                Applied::Nothing => {}
                Applied::Moved => show_still = player.paused,
                Applied::Leave(outcome) => return Ok(outcome),
            }
        };
    }

    loop {
        // Handle input; wait for it while paused.
        let wait = if player.paused && !show_still { STATUS_EVERY } else { Duration::ZERO };
        match controls.recv_timeout(wait) {
            Ok(c) => {
                handle!(c);
                continue; // drain all pending input first
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(Outcome::Closed),
        }

        let readiness = provider.readiness(player.pos, !show_still)?;
        let playing = !player.paused && readiness == Readiness::Ready;
        if let Some(a) = &player.audio {
            a.set_playing(playing && !show_still);
        }
        let status = PlaybackStatus {
            progress: total.map_or(0.0, |t| (player.pos as f64 / t as f64).min(1.0) as f32),
            paused: player.paused,
            buffering: match readiness {
                Readiness::Buffering(p) if !player.paused => Some(p),
                _ => None,
            },
            ready: provider.ready_slices(SLICES),
            volume: player.audio.as_ref().map(|_| session.volume),
            muted: session.muted,
            looping: session.looping,
            title: session.title.clone(),
            seconds: player.pos as f64 / info.fps,
            message: match readiness {
                Readiness::Buffering(_) if !player.paused => provider.status_text(),
                _ => None,
            },
        };
        let stale = last_status.as_ref().is_none_or(|(t, s)| {
            t.elapsed() >= STATUS_EVERY
                || s.paused != status.paused
                || s.buffering.is_some() != status.buffering.is_some()
                || s.volume != status.volume
                || s.muted != status.muted
                || s.looping != status.looping
                || s.message != status.message
        });
        if stale {
            now_playing.update(crate::now_playing::NowPlaying {
                title: session.title.clone(),
                matting: matting.clone(),
                paused: status.paused,
                // In steps of 5%, so it isn't written each time it moves.
                buffering: status.buffering.map(|b| (b * 20.0).floor() / 20.0),
                waiting_for: status.message.clone(),
                index: session.index + 1,
                count: session.items,
                video: Some(session.video.clone()),
                written: 0,
            });
            overlay.status(status.clone());
            last_status = Some((Instant::now(), status));
        }

        if player.paused && !show_still {
            continue;
        }
        if let Readiness::Buffering(_) = readiness {
            player.clock = None; // restart the clock once there's enough
            if let Ok(c) = controls.recv_timeout(Duration::from_millis(50)) {
                handle!(c);
            }
            continue;
        }

        let now = Instant::now();
        let fresh = player.clock.is_none();
        let due = player.due(now);
        if !show_still && now > due + frame_time * 2 && provider.skip()? {
            player.dropped += 1;
            if player.dropped.is_power_of_two() {
                log::warn!("can't keep up: dropped {} frames so far", player.dropped);
            }
            player.pos += 1;
            continue;
        }

        let Some(frame) = provider.next()? else {
            if session.looping && session.items == 1 && player.pos > 0 {
                player.seek_to(0, provider.as_mut())?;
                continue;
            }
            return Ok(Outcome::Ended);
        };
        // After a start or a seek, the first frame can take a while (ffmpeg starting): time
        // from when it came, or the next few would all be late and dropped.
        let due = if fresh {
            player.clock = None;
            player.due(Instant::now())
        } else {
            due
        };
        player.pos += 1;
        if show_still {
            show_still = false;
        } else {
            // Sleep until it's due, but stay responsive to input.
            let mut moved = false;
            while let Some(left) = due.checked_duration_since(Instant::now()) {
                match controls.recv_timeout(left) {
                    Ok(c) => match player.take(c, provider.as_mut(), session)? {
                        Applied::Nothing => {}
                        Applied::Moved => {
                            moved = true;
                            show_still = player.paused;
                            break;
                        }
                        Applied::Leave(outcome) => return Ok(outcome),
                    },
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => return Ok(Outcome::Closed),
                }
            }
            if moved {
                continue; // this frame is from before the seek
            }
        }
        if !overlay.send(frame) {
            return Ok(Outcome::Closed);
        }
    }
}

enum Applied {
    Nothing,
    /// The position changed.
    Moved,
    Leave(Outcome),
}

struct Player {
    info: StreamInfo,
    total: Option<u64>,
    /// Index of the next frame to show.
    pos: u64,
    paused: bool,
    /// When frame `.1` was (or will be) shown; `None` to restart the clock at the next frame.
    clock: Option<(Instant, u64)>,
    dropped: u64,
    /// The sound, whose position is the clock while it plays.
    audio: Option<Audio>,
}

impl Player {
    /// When frame `pos` should be on screen: in step with the sound, or by the wall clock
    /// (for videos without sound, and after the sound ends).
    fn due(&mut self, now: Instant) -> Instant {
        if let Some(heard) = self.audio.as_ref().and_then(|a| a.position()) {
            self.clock = None;
            let ahead = self.info.pts(self.pos).as_secs_f64() - heard;
            return if ahead >= 0.0 {
                now + Duration::from_secs_f64(ahead)
            } else {
                now.checked_sub(Duration::from_secs_f64(-ahead)).unwrap_or(now)
            };
        }
        let (start, base) = *self.clock.get_or_insert((now, self.pos));
        start + self.info.frame_duration().mul_f64(self.pos.saturating_sub(base) as f64)
    }

    fn take(&mut self, input: Input, provider: &mut dyn Provider, session: &mut Session) -> anyhow::Result<Applied> {
        match input {
            Input::Control(c) => self.apply(c, provider, session),
            Input::Added => Ok(Applied::Leave(Outcome::Added)),
        }
    }

    fn apply(&mut self, c: Control, provider: &mut dyn Provider, session: &mut Session) -> anyhow::Result<Applied> {
        let fps = self.info.fps;
        // The frame on screen is pos - 1.
        let current = self.pos.saturating_sub(1) as f64;
        let target = match c {
            Control::TogglePause => {
                self.paused = !self.paused;
                self.clock = None;
                log::info!("{}", if self.paused { "paused" } else { "playing" });
                return Ok(Applied::Nothing);
            }
            Control::SetVolume(v) | Control::VolumeBy(v) => {
                let v = if matches!(c, Control::VolumeBy(_)) { session.volume + v } else { v };
                session.volume = v.clamp(0.0, 1.0);
                if v > 0.0 {
                    session.muted = false;
                }
                self.sound_changed(session);
                return Ok(Applied::Nothing);
            }
            Control::ToggleMute => {
                session.muted = !session.muted;
                log::info!("{}", if session.muted { "muted" } else { "unmuted" });
                self.sound_changed(session);
                return Ok(Applied::Nothing);
            }
            Control::ToggleLoop => {
                session.looping = !session.looping;
                log::info!("repeat {}", if session.looping { "on" } else { "off" });
                session.changed();
                return Ok(Applied::Nothing);
            }
            Control::Resized(scale) => {
                session.scale = Some(scale);
                session.changed();
                return Ok(Applied::Nothing);
            }
            Control::OpenLauncher => {
                crate::launcher::bring_up();
                return Ok(Applied::Nothing);
            }
            Control::Moved(x, y) => {
                session.placed = Some((x, y));
                session.changed();
                return Ok(Applied::Nothing);
            }
            Control::Next if session.index + 1 < session.items || (session.looping && session.items > 1) => {
                return Ok(Applied::Leave(Outcome::Next));
            }
            Control::Previous if current / fps < RESTART_AFTER && (session.index > 0 || session.looping) => {
                return Ok(Applied::Leave(Outcome::Previous));
            }
            Control::Next => return Ok(Applied::Nothing),
            Control::Previous => 0.0,
            Control::SeekBy(secs) => current + secs * fps,
            Control::SeekTo(fraction) => match self.total {
                Some(t) => fraction.clamp(0.0, 1.0) * t as f64,
                None => return Ok(Applied::Nothing),
            },
        };
        let last = self.total.map_or(f64::MAX, |t| t.saturating_sub(1) as f64);
        let index = target.round().clamp(0.0, last) as u64;
        self.seek_to(index, provider)?;
        Ok(Applied::Moved)
    }

    fn sound_changed(&self, session: &mut Session) {
        if let Some(a) = &self.audio {
            a.set_volume(session.volume);
            a.set_muted(session.muted);
        }
        session.changed();
    }

    fn seek_to(&mut self, index: u64, provider: &mut dyn Provider) -> anyhow::Result<()> {
        log::info!("seek to {}", format_time(index as f64 / self.info.fps));
        provider.seek(index)?;
        if let Some(a) = &self.audio {
            a.seek(self.info.pts(index).as_secs_f64());
        }
        self.pos = index;
        self.clock = None;
        Ok(())
    }
}

pub fn format_time(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    match s {
        3600.. => format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
        _ => format!("{}:{:02}", s / 60, s % 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames numbered by their alpha byte, no decoding.
    struct Counter {
        next: u64,
        len: u64,
        seeks: Vec<u64>,
    }

    impl Provider for Counter {
        fn info(&self) -> StreamInfo {
            StreamInfo { width: 1, height: 1, fps: 1000.0, frames: Some(self.len) }
        }
        fn seek(&mut self, index: u64) -> anyhow::Result<()> {
            self.seeks.push(index);
            self.next = index;
            Ok(())
        }
        fn position(&self) -> u64 {
            self.next
        }
        fn next(&mut self) -> anyhow::Result<Option<Frame>> {
            if self.next >= self.len {
                return Ok(None);
            }
            let mut f = Frame::new(1, 1, Duration::ZERO);
            f.rgba[3] = self.next as u8;
            self.next += 1;
            Ok(Some(f))
        }
        fn skip(&mut self) -> anyhow::Result<bool> {
            Ok(self.next().unwrap().is_some())
        }
    }

    fn session(index: usize, items: usize) -> Session {
        Session {
            volume: 0.5,
            muted: false,
            looping: false,
            scale: None,
            placed: None,
            index,
            items,
            title: String::new(),
            video: PathBuf::new(),
            on_change: Box::new(|_| {}),
        }
    }

    fn player(pos: u64) -> Player {
        let info = StreamInfo { width: 1, height: 1, fps: 10.0, frames: Some(100) };
        Player { info, total: Some(100), pos, paused: false, clock: None, dropped: 0, audio: None }
    }

    fn moved(a: Applied) -> bool {
        matches!(a, Applied::Moved)
    }

    #[test]
    fn seeks_clamp_to_the_video() {
        let mut p = player(51);
        let mut s = session(0, 1);
        let mut c = Counter { next: 51, len: 100, seeks: vec![] };
        assert!(moved(p.apply(Control::SeekBy(2.0), &mut c, &mut s).unwrap()));
        assert_eq!(p.pos, 70);
        assert!(moved(p.apply(Control::SeekBy(-60.0), &mut c, &mut s).unwrap()));
        assert_eq!(p.pos, 0);
        assert!(moved(p.apply(Control::SeekTo(2.0), &mut c, &mut s).unwrap()));
        assert_eq!(p.pos, 99);
        assert!(moved(p.apply(Control::SeekTo(0.25), &mut c, &mut s).unwrap()));
        assert_eq!(c.seeks, vec![70, 0, 99, 25]);
        assert!(!moved(p.apply(Control::TogglePause, &mut c, &mut s).unwrap()));
        assert!(p.paused);
    }

    #[test]
    fn volume_and_loop_changes_are_saved() {
        let saved = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut s = session(0, 1);
        let log = saved.clone();
        s.on_change = Box::new(move |s| log.lock().unwrap().push((s.volume, s.muted, s.looping)));
        let mut p = player(0);
        let mut c = Counter { next: 0, len: 100, seeks: vec![] };
        p.apply(Control::VolumeBy(0.8), &mut c, &mut s).unwrap();
        p.apply(Control::ToggleMute, &mut c, &mut s).unwrap();
        p.apply(Control::SetVolume(0.2), &mut c, &mut s).unwrap(); // unmutes
        p.apply(Control::ToggleLoop, &mut c, &mut s).unwrap();
        assert_eq!(
            *saved.lock().unwrap(),
            [(1.0, false, false), (1.0, true, false), (0.2, false, false), (0.2, false, true)]
        );
    }

    #[test]
    fn moves_through_the_playlist() {
        let mut c = Counter { next: 0, len: 100, seeks: vec![] };
        let leave = |a: Applied| match a {
            Applied::Leave(o) => Some(o),
            _ => None,
        };
        // In the middle of a playlist.
        let mut s = session(1, 3);
        assert_eq!(leave(player(5).apply(Control::Next, &mut c, &mut s).unwrap()), Some(Outcome::Next));
        assert_eq!(leave(player(5).apply(Control::Previous, &mut c, &mut s).unwrap()), Some(Outcome::Previous));
        // Well into a video, "previous" restarts it.
        let mut p = player(80);
        assert!(moved(p.apply(Control::Previous, &mut c, &mut s).unwrap()));
        assert_eq!(p.pos, 0);
        // At the ends, without looping, there's nowhere to go.
        let mut s = session(2, 3);
        assert_eq!(leave(player(5).apply(Control::Next, &mut c, &mut s).unwrap()), None);
        s.looping = true;
        assert_eq!(leave(player(5).apply(Control::Next, &mut c, &mut s).unwrap()), Some(Outcome::Next));
        let mut s = session(0, 3);
        assert!(moved(player(5).apply(Control::Previous, &mut c, &mut s).unwrap()));
    }

    #[test]
    fn formats_times() {
        assert_eq!(format_time(65.4), "1:05");
        assert_eq!(format_time(3725.0), "1:02:05");
    }
}
