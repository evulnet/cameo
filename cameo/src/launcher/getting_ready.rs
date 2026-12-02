//! What the launcher is getting ready (MatAnyone 2, the NVIDIA libraries, TensorRT's
//! engines), in one place whatever matting is chosen: what's done, how the one running is
//! getting on, what's next, and what Play does meanwhile.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use eframe::egui;

use super::{Launcher, SetupKind, kill_tree};
use crate::{MatteKind, ma2};

const GB: f64 = 1024.0 * 1024.0 * 1024.0;

/// How much a setup has got through so far, worked out in the background.
pub(super) struct Measure {
    /// Bytes.
    pub(super) bytes: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
}

impl Drop for Measure {
    fn drop(&mut self) {
        self.running.store(false, Relaxed);
    }
}

/// Where a setup's downloads land, to measure.
enum Watch {
    /// How much the folder has grown (leaving out `skip` in it, which only links to what's
    /// counted already).
    Grows { dir: PathBuf, skip: &'static str },
    /// The files that come and go in a folder (each downloaded, then unpacked and removed):
    /// all they came to.
    Passes(PathBuf),
}

impl SetupKind {
    /// What the list calls it.
    pub(super) fn title(self) -> &'static str {
        match self {
            Self::Matanyone2 => "MatAnyone 2",
            Self::Ma2Tensorrt => "MatAnyone 2 with TensorRT",
            Self::GpuRuntime => "NVIDIA libraries",
            Self::WarmUp => "TensorRT for this graphics card",
        }
    }

    /// Roughly how much it is, for what's still to come.
    fn expect(self) -> &'static str {
        match self {
            Self::Matanyone2 => "about 6 GB",
            Self::Ma2Tensorrt => "about 3 GB more than MatAnyone 2",
            Self::GpuRuntime => "about 2.8 GB",
            Self::WarmUp => "a minute or two, nothing to download",
        }
    }

    /// The size it comes to, when that's known well enough to show a total.
    fn total(self) -> Option<f64> {
        (self == Self::GpuRuntime).then_some(2.8 * GB)
    }

    fn watch(self) -> Option<Watch> {
        match self {
            // uv unpacks into its cache, and the venv links to it.
            Self::Matanyone2 | Self::Ma2Tensorrt => Some(Watch::Grows { dir: ma2::default_dir(), skip: "venv" }),
            // scripts/fetch-gpu-runtime.ps1 downloads each wheel there.
            Self::GpuRuntime => Some(Watch::Passes(std::env::temp_dir().join("cameo-gpu-runtime"))),
            Self::WarmUp => None,
        }
    }
}

/// Starts measuring how much `kind` has downloaded, until the `Measure` is dropped.
pub(super) fn measure(kind: SetupKind) -> Measure {
    let bytes = Arc::new(AtomicU64::new(0));
    let running = Arc::new(AtomicBool::new(true));
    if let Some(watch) = kind.watch() {
        let (bytes, running) = (bytes.clone(), running.clone());
        std::thread::spawn(move || {
            let mut seen = std::collections::HashMap::<PathBuf, u64>::new();
            let start = match &watch {
                Watch::Grows { dir, skip } => size_of(dir, Some(skip)),
                Watch::Passes(_) => 0,
            };
            while running.load(Relaxed) {
                let now = match &watch {
                    Watch::Grows { dir, skip } => size_of(dir, Some(skip)).saturating_sub(start),
                    Watch::Passes(dir) => {
                        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                            if let Ok(m) = entry.metadata() {
                                let size = seen.entry(entry.path()).or_default();
                                *size = (*size).max(m.len());
                            }
                        }
                        seen.values().sum()
                    }
                };
                // Not going back when the setup tidies up at the end.
                bytes.fetch_max(now, Relaxed);
                for _ in 0..15 {
                    if !running.load(Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        });
    }
    Measure { bytes, running }
}

/// The size of what's in `dir`, not following links.
fn size_of(dir: &Path, skip: Option<&str>) -> u64 {
    let mut total = 0;
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if skip.is_some_and(|s| entry.file_name() == s) {
            continue;
        }
        let Ok(m) = entry.path().symlink_metadata() else { continue };
        total += if m.is_dir() { size_of(&entry.path(), None) } else { m.len() };
    }
    total
}

/// The last "==> [3/8] Installing PyTorch" a setup printed: (3, 8, "Installing PyTorch").
pub(super) fn last_step(lines: &[String]) -> Option<(u32, u32, &str)> {
    lines.iter().rev().find_map(|line| {
        let rest = line.strip_prefix("==> [")?;
        let (counts, text) = rest.split_once("] ")?;
        let (n, of) = counts.split_once('/')?;
        Some((n.parse().ok()?, of.parse().ok()?, text))
    })
}

fn gb(bytes: f64) -> String {
    if bytes < 0.1 * GB { format!("{:.0} MB", bytes / 1024.0 / 1024.0) } else { format!("{:.1} GB", bytes / GB) }
}

impl Launcher {
    /// Whether anything is being got ready, or waits to be.
    pub(super) fn getting_ready(&self) -> bool {
        self.setup.is_some() || !self.setup_queue.is_empty()
    }

    /// Whether `kind`, or one that does the same job, is running or waiting to.
    pub(super) fn getting(&self, kinds: &[SetupKind]) -> bool {
        self.setup.as_ref().is_some_and(|s| kinds.contains(&s.kind))
            || self.setup_queue.iter().any(|k| kinds.contains(k))
    }

    /// The list, above the playlist, while there's anything on it.
    pub(super) fn getting_ready_ui(&mut self, ui: &mut egui::Ui) {
        if !self.getting_ready() {
            return;
        }
        let meanwhile = self.meanwhile();
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.strong("Getting ready");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(setup) = &mut self.setup
                        && ui
                            .small_button("Cancel")
                            .on_hover_text("Stops this and what's still to come. Starting it again carries on from where it got to.")
                            .clicked()
                    {
                        setup.cancelled = true;
                        kill_tree(&mut setup.child);
                    }
                });
            });
            for kind in &self.setup_done {
                ui.label(egui::RichText::new(format!("✔  {}: done", kind.title())).weak());
            }
            if let Some(setup) = &self.setup {
                ui.horizontal(|ui| {
                    ui.spinner();
                    let secs = setup.started.elapsed().as_secs();
                    ui.label(format!("{}   {}:{:02}", setup.kind.title(), secs / 60, secs % 60));
                });
                let lines = setup.lines.lock().unwrap();
                let mut detail = Vec::new();
                match last_step(&lines) {
                    Some((n, of, text)) => detail.push(format!("step {n} of {of}: {text}")),
                    None => detail.extend(lines.last().cloned()),
                }
                let bytes = setup.measure.bytes.load(Relaxed) as f64;
                if bytes > 0.0 {
                    detail.push(match setup.kind.total() {
                        Some(total) => format!("{} of about {}", gb(bytes.min(total)), gb(total)),
                        None => format!("{} so far", gb(bytes)),
                    });
                }
                ui.add(egui::Label::new(egui::RichText::new(detail.join("  ·  ")).weak().small()).truncate());
            }
            for (i, kind) in self.setup_queue.iter().enumerate() {
                let when = if i == 0 { "next" } else { "then" };
                ui.label(egui::RichText::new(format!("○  {}: {when}, {}", kind.title(), kind.expect())).weak());
            }
            if let Some(text) = meanwhile {
                ui.add_space(2.0);
                ui.add(egui::Label::new(egui::RichText::new(text).small()).wrap());
            }
        });
        ui.add_space(6.0);
    }

    /// What playing does until it's all ready.
    fn meanwhile(&self) -> Option<String> {
        let mut until = Vec::new();
        let s = &self.settings;
        let ma2_ready = ma2::locate(s.ma2_python.as_deref(), s.ma2_source.as_deref()).is_some();
        if s.matte == MatteKind::Matanyone2 {
            if !ma2_ready && self.getting(&[SetupKind::Matanyone2, SetupKind::Ma2Tensorrt]) {
                until.push("videos play with RVM until MatAnyone 2 is set up");
            } else if self.getting(&[SetupKind::Ma2Tensorrt]) {
                until.push("MatAnyone 2 plays without TensorRT until it's added");
            }
        }
        if self.getting(&[SetupKind::GpuRuntime]) {
            until.push("RVM runs more slowly (on DirectML) until the NVIDIA libraries are in");
        } else if self.getting(&[SetupKind::WarmUp]) {
            until.push("the first 1080p or 720p video takes a minute or two longer to start until TensorRT is ready");
        }
        (!until.is_empty()).then(|| format!("You can play videos now: {}.", until.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_step_from_what_a_setup_printed() {
        let lines: Vec<String> =
            ["==> [1/3] Installing Python 3.12", "some output", "==> [2/3] Installing PyTorch (cu128)", "more"]
                .map(String::from)
                .into();
        assert_eq!(last_step(&lines), Some((2, 3, "Installing PyTorch (cu128)")));
        assert_eq!(last_step(&["==> no count".to_string()]), None);
        assert_eq!(last_step(&[]), None);
    }
}
