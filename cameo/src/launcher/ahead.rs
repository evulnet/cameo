//! Matting ahead without being asked each time: with "Always matte ahead", the playlist's
//! videos are matted with MatAnyone 2 while nothing plays, or while one already matted
//! plays (it needs the graphics card for nothing else); without it, adding videos offers to.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui;

use super::{EntryStatus, Launcher, SetupKind, StatusJob};
use crate::{MatteKind, ma2};

#[derive(Default)]
pub(super) struct Ahead {
    /// Entries started on by themselves this time, not to start again: one the cache's
    /// limit pushed out would otherwise be matted again and again.
    tried: HashSet<PathBuf>,
    /// Videos just added, offered to matte ahead.
    offer: Vec<PathBuf>,
    looked: Option<Instant>,
    /// The settings the matte depends on, as last seen, and when they last changed.
    seen: Option<StatusJob>,
    changed: Option<Instant>,
    /// Matted ahead when asked, and stopped as the settings changed: to start again.
    restart: Option<Vec<PathBuf>>,
}

/// How long the settings the matte depends on stay put before matting ahead starts again
/// with them (not at each step of a slider).
const SETTLE: Duration = Duration::from_secs(2);

impl Launcher {
    fn ma2_ready(&self) -> bool {
        let s = &self.settings;
        ma2::locate(s.ma2_python.as_deref(), s.ma2_source.as_deref()).is_some()
    }

    /// Whether anything's playing: from here, or from elsewhere (a right-click, or another
    /// launcher), which would be matting the same videos.
    pub(super) fn playing_anywhere(&self) -> bool {
        self.child.is_some() || self.now_playing.is_some()
    }

    /// The video playing, if it's matted to the end: matting others ahead meanwhile
    /// doesn't take the graphics card from it.
    fn playing_matted(&self) -> Option<PathBuf> {
        let video = self.now_playing.as_ref()?.video.clone()?;
        (self.status.complete(&video) == Some(true)).then_some(video)
    }

    /// The settings the matte depends on changed: matting ahead with the old ones stops
    /// (it would go on making the old matte), to start again with the new ones once they
    /// settle.
    pub(super) fn ahead_settings(&mut self) {
        let now = self.matte_of();
        if self.ahead.seen.as_ref() != Some(&now) {
            self.ahead.seen = Some(now.clone());
            self.ahead.changed = Some(Instant::now());
        }
        if let Some(render) = &self.render
            && !render.cancelled
            && render.matte.as_ref().is_some_and(|m| *m != now)
        {
            let entries = render.entries.clone();
            self.stop_ahead();
            // Always matte ahead starts again by itself.
            if !self.settings.ma2_ahead {
                self.ahead.restart = Some(entries);
            }
        }
        if !self.settled() || self.render.is_some() || self.playing_anywhere() {
            return;
        }
        if let Some(entries) = self.ahead.restart.take() {
            let entries: Vec<PathBuf> = entries.into_iter().filter(|e| self.settings.playlist.contains(e)).collect();
            if !entries.is_empty() && self.settings.matte == MatteKind::Matanyone2 {
                self.start_prepare(entries);
            }
        }
    }

    fn settled(&self) -> bool {
        self.ahead.changed.is_none_or(|t| t.elapsed() >= SETTLE)
    }

    /// Stops matting ahead (not saving), to carry on with later. What's matted so far is kept.
    pub(super) fn stop_ahead(&mut self) {
        let Some(render) = &mut self.render else { return };
        if render.output.is_some() || render.cancelled {
            return;
        }
        render.cancelled = true;
        super::kill_tree(&mut render.child);
        let _ = render.child.wait();
        let entries = render.entries.clone();
        self.ahead_interrupted(&entries);
    }

    /// With Always matte ahead, starts on what isn't matted yet once nothing else needs
    /// the graphics card: nothing plays, or what plays is matted already. Stops when
    /// playing gets to a video that isn't (before it opens: it would wait for the matte).
    pub(super) fn ahead_tick(&mut self) {
        if self.ahead.looked.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
            return;
        }
        self.ahead.looked = Some(Instant::now());
        if self.settings.matte != MatteKind::Matanyone2 || !self.settings.ma2_ahead {
            return;
        }
        let beside = self.playing_matted();
        if self.playing_anywhere() && beside.is_none() {
            self.stop_ahead();
            return;
        }
        if self.render.is_some()
            || !self.settled()
            || self.getting(&[SetupKind::Matanyone2, SetupKind::Ma2Tensorrt])
            || !self.ma2_ready()
        {
            return;
        }
        let todo = ahead_order(&self.settings.playlist, beside.as_deref(), |e| {
            !self.ahead.tried.contains(e)
                && matches!(self.status.entry(e, None), EntryStatus::Matted { complete, videos, .. } if complete < videos)
        });
        if todo.is_empty() {
            return;
        }
        self.ahead.tried.extend(todo.iter().cloned());
        self.start_prepare(todo);
    }

    /// Videos were added: offers to matte them ahead (Always matte ahead does by itself).
    pub(super) fn added_for_ahead(&mut self, added: Vec<PathBuf>) {
        if self.settings.matte == MatteKind::Matanyone2 && !self.settings.ma2_ahead && self.ma2_ready() {
            self.ahead.offer.extend(added);
        }
    }

    /// Playing stopped matting `entries` ahead: to carry on with afterwards.
    pub(super) fn ahead_interrupted(&mut self, entries: &[PathBuf]) {
        for e in entries {
            self.ahead.tried.remove(e);
        }
        self.ahead.offer.clear();
    }

    /// Entries left the list (removed, cleared, or another playlist opened): stops matting
    /// them ahead. What else was in that run starts again: by itself with Always matte
    /// ahead, or here otherwise.
    pub(super) fn ahead_gone(&mut self) {
        let playlist = &self.settings.playlist;
        let Some(render) = &self.render else { return };
        if render.output.is_some() || render.cancelled || render.entries.iter().all(|e| playlist.contains(e)) {
            return;
        }
        let left: Vec<PathBuf> = render.entries.iter().filter(|e| playlist.contains(e)).cloned().collect();
        self.stop_ahead();
        self.poll_render();
        if !self.settings.ma2_ahead && !left.is_empty() {
            self.start_prepare(left);
        }
    }

    /// The offer, above the playlist, after videos are added.
    pub(super) fn ahead_offer_ui(&mut self, ui: &mut egui::Ui) {
        let (playlist, status) = (&self.settings.playlist, &self.status);
        // Not those gone from the list, or matted ahead already.
        self.ahead.offer.retain(|e| {
            playlist.contains(e)
                && !matches!(status.entry(e, None), EntryStatus::Matted { complete, videos, .. } if complete == videos)
        });
        if self.settings.matte != MatteKind::Matanyone2 || self.settings.ma2_ahead {
            self.ahead.offer.clear();
        }
        if self.ahead.offer.is_empty() {
            return;
        }
        let n = self.ahead.offer.len();
        let text = if n == 1 {
            "MatAnyone 2 mattes this video as it plays, so it may wait to buffer first. Matted ahead, it plays at once."
                .to_string()
        } else {
            format!(
                "MatAnyone 2 mattes these {n} videos as they play, so each may wait to buffer first. Matted ahead, they play at once."
            )
        };
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(egui::Label::new(egui::RichText::new(text).small()).wrap());
            ui.horizontal(|ui| {
                let idle = self.render.is_none() && !self.playing_anywhere();
                if ui
                    .add_enabled(idle, egui::Button::new("Matte ahead now"))
                    .on_disabled_hover_text("Not while playing, saving or matting ahead")
                    .clicked()
                {
                    let entries = std::mem::take(&mut self.ahead.offer);
                    self.start_prepare(entries);
                }
                if ui
                    .button("Always matte ahead")
                    .on_hover_text(
                        "From now on, Cameo mattes the playlist's videos ahead whenever nothing's playing (or what plays \
                         is matted already), using the \
                         graphics card meanwhile. Change it in Options, Matting.",
                    )
                    .clicked()
                {
                    self.settings.ma2_ahead = true;
                    self.ahead.offer.clear();
                }
                if ui.button("Not now").clicked() {
                    self.ahead.offer.clear();
                }
            });
        });
        ui.add_space(6.0);
    }
}

/// The entries of `playlist` to matte ahead (those `wanted`), in the order they'd play:
/// with `playing` (a video of it), from the one after it, round to the start. Not the one
/// playing, or a folder with it in: its matte is in use.
fn ahead_order(playlist: &[PathBuf], playing: Option<&Path>, wanted: impl Fn(&PathBuf) -> bool) -> Vec<PathBuf> {
    let at = playing.and_then(|v| playlist.iter().position(|e| v.starts_with(e)));
    let (before, after) = playlist.split_at(at.map_or(0, |i| i + 1));
    after
        .iter()
        .chain(before)
        .filter(|e| !playing.is_some_and(|v| v.starts_with(e)))
        .filter(|e| wanted(e))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mattes_ahead_from_the_next_to_play_and_not_the_one_playing() {
        let list: Vec<PathBuf> = ["a.mp4", "b.mp4", "c.mp4", "d.mp4"].iter().map(PathBuf::from).collect();
        let names = |v: Vec<PathBuf>| v.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(" ");
        assert_eq!(names(ahead_order(&list, None, |_| true)), "a.mp4 b.mp4 c.mp4 d.mp4");
        let playing = Path::new("c.mp4");
        assert_eq!(names(ahead_order(&list, Some(playing), |_| true)), "d.mp4 a.mp4 b.mp4");
        assert_eq!(names(ahead_order(&list, Some(playing), |e| e != Path::new("d.mp4"))), "a.mp4 b.mp4");
        // Playing from a folder of the list: not that folder.
        let list: Vec<PathBuf> = ["a.mp4", "f", "b.mp4"].iter().map(PathBuf::from).collect();
        assert_eq!(names(ahead_order(&list, Some(Path::new("f/x.mp4")), |_| true)), "b.mp4 a.mp4");
        // Playing something not in the list: from the start.
        assert_eq!(names(ahead_order(&list, Some(Path::new("z.mp4")), |_| true)), "a.mp4 f b.mp4");
    }
}
