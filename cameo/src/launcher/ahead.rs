//! Matting ahead without being asked each time: with "Always matte ahead", the playlist's
//! videos are matted with MatAnyone 2 while nothing plays; without it, adding videos offers to.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui;

use super::{EntryStatus, Launcher, SetupKind};
use crate::{MatteKind, ma2};

#[derive(Default)]
pub(super) struct Ahead {
    /// Entries started on by themselves this time, not to start again: one the cache's
    /// limit pushed out would otherwise be matted again and again.
    tried: HashSet<PathBuf>,
    /// Videos just added, offered to matte ahead.
    offer: Vec<PathBuf>,
    looked: Option<Instant>,
}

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

    /// With Always matte ahead, starts on what isn't matted yet once nothing else is going on.
    pub(super) fn ahead_tick(&mut self) {
        if self.ahead.looked.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
            return;
        }
        self.ahead.looked = Some(Instant::now());
        if self.settings.matte != MatteKind::Matanyone2
            || !self.settings.ma2_ahead
            || self.render.is_some()
            || self.playing_anywhere()
            || self.getting(&[SetupKind::Matanyone2, SetupKind::Ma2Tensorrt])
            || !self.ma2_ready()
        {
            return;
        }
        let todo: Vec<PathBuf> = self
            .settings
            .playlist
            .iter()
            .filter(|e| !self.ahead.tried.contains(*e))
            .filter(|e| {
                matches!(self.status.entry(e, None), EntryStatus::Matted { complete, videos, .. } if complete < videos)
            })
            .cloned()
            .collect();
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
        let Some(render) = &mut self.render else { return };
        if render.output.is_some() || render.cancelled || render.entries.iter().all(|e| playlist.contains(e)) {
            return;
        }
        render.cancelled = true;
        super::kill_tree(&mut render.child);
        let _ = render.child.wait();
        let entries = render.entries.clone();
        let left: Vec<PathBuf> = entries.iter().filter(|e| playlist.contains(e)).cloned().collect();
        self.poll_render();
        self.ahead_interrupted(&entries);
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
                        "From now on, Cameo mattes the playlist's videos ahead whenever nothing's playing, using the \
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
