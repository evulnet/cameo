//! Playback: the clock, pause and seeking. Frames come from a [`Provider`], which either
//! mattes them as they're needed or reads a matte computed ahead of time.

use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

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

pub trait Provider: Send {
    fn info(&self) -> StreamInfo;
    /// The next frame produced will be frame `index`.
    fn seek(&mut self, index: u64) -> anyhow::Result<()>;
    /// Whether playback from frame `index` can go ahead. With `lead` false, only frame
    /// `index` itself is needed (to show it while paused).
    fn readiness(&mut self, _index: u64, _lead: bool) -> anyhow::Result<Readiness> {
        Ok(Readiness::Ready)
    }
    /// The next frame, matted. `None` at the end of the video.
    fn next(&mut self) -> anyhow::Result<Option<Frame>>;
    /// Step over the next frame without showing it (to catch up). `false` at the end.
    fn skip(&mut self) -> anyhow::Result<bool>;
    /// How much of each slice of the timeline is matted, 0..255 (empty if not tracked).
    fn ready_slices(&self, _slices: usize) -> Vec<u8> {
        Vec::new()
    }
}

/// Decodes and mattes each frame just in time.
pub struct Live {
    source: FfmpegSource,
    matter: Box<dyn Matter>,
}

impl Live {
    pub fn new(source: FfmpegSource, matter: Box<dyn Matter>) -> Self {
        Self { source, matter }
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

    fn next(&mut self) -> anyhow::Result<Option<Frame>> {
        let Some(mut frame) = self.source.next_frame()? else { return Ok(None) };
        self.matter.process(&mut frame)?;
        Ok(Some(frame))
    }

    fn skip(&mut self) -> anyhow::Result<bool> {
        Ok(self.source.next_frame()?.is_some())
    }
}

pub struct Options {
    pub looping: bool,
}

/// Number of seek bar slices to report.
const SLICES: usize = 512;
const STATUS_EVERY: Duration = Duration::from_millis(200);

/// Plays until the window closes, the video ends (unless looping), or an error.
pub fn run(
    mut provider: Box<dyn Provider>,
    controls: Receiver<Control>,
    overlay: OverlayHandle,
    opts: Options,
) -> anyhow::Result<()> {
    let info = provider.info();
    let total = info.frames.filter(|n| *n > 0);
    let frame_time = info.frame_duration();
    let mut player = Player { info, total, pos: 0, paused: false, clock: None, dropped: 0 };
    let mut last_status: Option<(Instant, PlaybackStatus)> = None;
    // Show a frame while paused (after a seek), without advancing.
    let mut show_still = false;

    loop {
        // Handle input; wait for it while paused.
        let wait = if player.paused && !show_still { STATUS_EVERY } else { Duration::ZERO };
        match controls.recv_timeout(wait) {
            Ok(c) => {
                if player.apply(c, provider.as_mut())? {
                    show_still = player.paused;
                }
                continue; // drain all pending input first
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(()), // window closed
        }

        let readiness = provider.readiness(player.pos, !show_still)?;
        let status = PlaybackStatus {
            progress: total.map_or(0.0, |t| (player.pos as f64 / t as f64).min(1.0) as f32),
            paused: player.paused,
            buffering: match readiness {
                Readiness::Buffering(p) if !player.paused => Some(p),
                _ => None,
            },
            ready: provider.ready_slices(SLICES),
        };
        let stale = last_status.as_ref().is_none_or(|(t, s)| {
            t.elapsed() >= STATUS_EVERY
                || s.paused != status.paused
                || s.buffering.is_some() != status.buffering.is_some()
        });
        if stale {
            overlay.status(status.clone());
            last_status = Some((Instant::now(), status));
        }

        if player.paused && !show_still {
            continue;
        }
        if let Readiness::Buffering(_) = readiness {
            player.clock = None; // restart the clock once there's enough
            if let Ok(c) = controls.recv_timeout(Duration::from_millis(50))
                && player.apply(c, provider.as_mut())?
            {
                show_still = player.paused;
            }
            continue;
        }

        // Frame `pos` is due at `clock.0 + (pos - clock.1) * frame_time`.
        let now = Instant::now();
        let (start, base) = *player.clock.get_or_insert((now, player.pos));
        let due = start + frame_time.mul_f64((player.pos - base) as f64);
        if !show_still && now > due + frame_time * 2 && provider.skip()? {
            player.dropped += 1;
            if player.dropped.is_power_of_two() {
                log::warn!("can't keep up: dropped {} frames so far", player.dropped);
            }
            player.pos += 1;
            continue;
        }

        let Some(frame) = provider.next()? else {
            if opts.looping && player.pos > 0 {
                player.seek_to(0, provider.as_mut())?;
                continue;
            }
            return Ok(());
        };
        player.pos += 1;
        if show_still {
            show_still = false;
        } else {
            // Sleep until it's due, but stay responsive to input.
            let mut seeked = false;
            while let Some(left) = due.checked_duration_since(Instant::now()) {
                match controls.recv_timeout(left) {
                    Ok(c) => {
                        if player.apply(c, provider.as_mut())? {
                            seeked = true;
                            show_still = player.paused;
                            break;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            }
            if seeked {
                continue; // this frame is from before the seek
            }
        }
        if !overlay.send(frame) {
            return Ok(());
        }
    }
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
}

impl Player {
    /// Returns whether the position changed.
    fn apply(&mut self, c: Control, provider: &mut dyn Provider) -> anyhow::Result<bool> {
        let fps = self.info.fps;
        // The frame on screen is pos - 1.
        let current = self.pos.saturating_sub(1) as f64;
        let target = match c {
            Control::TogglePause => {
                self.paused = !self.paused;
                self.clock = None;
                log::info!("{}", if self.paused { "paused" } else { "playing" });
                return Ok(false);
            }
            Control::SeekBy(secs) => current + secs * fps,
            Control::SeekTo(fraction) => match self.total {
                Some(t) => fraction.clamp(0.0, 1.0) * t as f64,
                None => return Ok(false),
            },
        };
        let last = self.total.map_or(f64::MAX, |t| t.saturating_sub(1) as f64);
        let index = target.round().clamp(0.0, last) as u64;
        self.seek_to(index, provider)?;
        Ok(true)
    }

    fn seek_to(&mut self, index: u64, provider: &mut dyn Provider) -> anyhow::Result<()> {
        log::info!("seek to {}", format_time(index as f64 / self.info.fps));
        provider.seek(index)?;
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

    #[test]
    fn seeks_clamp_to_the_video() {
        let info = StreamInfo { width: 1, height: 1, fps: 10.0, frames: Some(100) };
        let mut p = Player { info, total: Some(100), pos: 51, paused: false, clock: None, dropped: 0 };
        let mut c = Counter { next: 51, len: 100, seeks: vec![] };
        assert!(p.apply(Control::SeekBy(2.0), &mut c).unwrap());
        assert_eq!(p.pos, 70);
        assert!(p.apply(Control::SeekBy(-60.0), &mut c).unwrap());
        assert_eq!(p.pos, 0);
        assert!(p.apply(Control::SeekTo(2.0), &mut c).unwrap());
        assert_eq!(p.pos, 99);
        assert!(p.apply(Control::SeekTo(0.25), &mut c).unwrap());
        assert_eq!(c.seeks, vec![70, 0, 99, 25]);
        assert!(!p.apply(Control::TogglePause, &mut c).unwrap());
        assert!(p.paused);
    }

    #[test]
    fn formats_times() {
        assert_eq!(format_time(65.4), "1:05");
        assert_eq!(format_time(3725.0), "1:02:05");
    }
}
