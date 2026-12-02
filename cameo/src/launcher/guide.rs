//! The setup guide: shown on first start (and from About), it says what the matting
//! choices mean on this PC and gets what's needed for the one chosen.

use eframe::egui;

use super::{Launcher, SetupKind};
use crate::{Accel, MatteKind, ma2};

const GB: f64 = 1024.0 * 1024.0 * 1024.0;

/// A graphics card, as far as can be told.
pub(super) struct Gpu {
    name: String,
    nvidia: bool,
    /// Its own memory, in bytes (on a Mac, the memory it shares with the CPU).
    memory: Option<u64>,
}

/// What this PC has, for the advice.
pub(super) struct Hardware {
    gpus: Vec<Gpu>,
    memory: Option<u64>,
}

impl Hardware {
    /// `adapters` are what wgpu found (used where the system can't say more).
    pub(super) fn detect(adapters: &[eframe::wgpu::AdapterInfo]) -> Self {
        let memory = system_memory();
        let mut gpus = system_gpus();
        if gpus.is_empty() {
            for a in adapters.iter().filter(|a| a.device_type != eframe::wgpu::DeviceType::Cpu) {
                let name = a.name.split('/').next().unwrap_or(&a.name).trim().to_string();
                if gpus.iter().any(|g: &Gpu| g.name == name) {
                    continue;
                }
                let nvidia = a.vendor == 0x10de;
                let memory = if cfg!(target_os = "macos") {
                    memory
                } else if nvidia {
                    nvidia_smi_memory()
                } else {
                    None
                };
                gpus.push(Gpu { name, nvidia, memory });
            }
        }
        Self { gpus, memory }
    }

    /// The NVIDIA card with the most memory.
    fn nvidia(&self) -> Option<&Gpu> {
        self.gpus.iter().filter(|g| g.nvidia).max_by_key(|g| g.memory.unwrap_or(0))
    }
}

#[cfg(windows)]
fn system_gpus() -> Vec<Gpu> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    let mut gpus = Vec::new();
    // SAFETY: plain COM calls; each result is checked.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return gpus };
        let mut i = 0;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(desc) = adapter.GetDesc1() else { continue };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]).trim().to_string();
            if gpus.iter().any(|g: &Gpu| g.name == name) {
                continue;
            }
            gpus.push(Gpu { name, nvidia: desc.VendorId == 0x10de, memory: Some(desc.DedicatedVideoMemory as u64) });
        }
    }
    gpus
}

#[cfg(not(windows))]
fn system_gpus() -> Vec<Gpu> {
    Vec::new()
}

#[cfg(windows)]
fn system_memory() -> Option<u64> {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `status` is a MEMORYSTATUSEX with its length set, as the call needs.
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
    Some(status.ullTotalPhys)
}

#[cfg(target_os = "macos")]
fn system_memory() -> Option<u64> {
    let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

#[cfg(all(not(windows), not(target_os = "macos")))]
fn system_memory() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 =
        info.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kb * 1024)
}

/// The first NVIDIA card's memory, from nvidia-smi (Linux).
fn nvidia_smi_memory() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let mib: u64 = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()?;
    Some(mib * 1024 * 1024)
}

fn gigabytes(bytes: u64) -> String {
    // Up: a 32 GB PC has a little under 32 GiB to use.
    format!("{:.0} GB", (bytes as f64 / GB).ceil())
}

/// How well MatAnyone 2 would run here.
#[derive(Clone, Copy, PartialEq)]
enum Fit {
    Good,
    /// It runs, but slowly enough to wait long for each video.
    Slow,
    No,
}

fn ma2_fit(hw: &Hardware) -> (Fit, String) {
    if cfg!(target_os = "macos") {
        return (
            Fit::Slow,
            "On a Mac it runs through Metal, about 4 fps at 720 on an M4 Pro: a video takes several times as long as \
             it plays to matte. Fine for matting videos ahead to watch later."
                .into(),
        );
    }
    let Some(gpu) = hw.nvidia() else {
        return (Fit::No, "It needs an NVIDIA graphics card with 6 GB or more; this PC doesn't have one.".into());
    };
    let little_ram = hw.memory.is_some_and(|m| (m as f64) < 15.0 * GB);
    match gpu.memory {
        Some(m) if (m as f64) < 5.5 * GB => {
            (Fit::No, format!("It needs 6 GB of graphics memory or more; the {} has {}.", gpu.name, gigabytes(m)))
        }
        Some(m) if (m as f64) < 7.5 * GB || little_ram => (
            Fit::Slow,
            format!(
                "The {} ({}) can run it, but expect waits before videos play{}.",
                gpu.name,
                gigabytes(m),
                if little_ram { ", and with under 16 GB of memory the PC may slow down while it mattes" } else { "" }
            ),
        ),
        _ => (Fit::Good, format!("The {} can run it well.", gpu.name)),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Welcome,
    Matting,
    Speed,
    Done,
}

pub(super) struct Guide {
    page: Page,
    hw: Option<Hardware>,
    matte: MatteKind,
    setup_ma2: bool,
    ma2_tensorrt: bool,
    /// Always matte ahead.
    ma2_ahead: bool,
    /// Recover with RVM.
    ma2_recover: bool,
    /// The matte cache's size limit (0: none).
    cache_limit_gb: f64,
    gpu_runtime: bool,
    auto_accel: bool,
    /// Sharpen after scaling (CAS, at full strength if it was off). Off at first, as it's a
    /// matter of taste, and costs some GPU time.
    sharpen: bool,
    /// Add the sample video to the playlist (None: there isn't one, or the playlist has videos).
    sample: Option<bool>,
}

impl Guide {
    pub(super) fn new(matte: MatteKind, playlist_empty: bool, sharpen: bool) -> Self {
        Self {
            page: Page::Welcome,
            hw: None,
            matte: if matte == MatteKind::Matanyone2 { matte } else { MatteKind::Rvm },
            setup_ma2: true,
            ma2_tensorrt: false,
            ma2_ahead: false,
            ma2_recover: true,
            cache_limit_gb: crate::settings::DEFAULT_CACHE_LIMIT_GB,
            gpu_runtime: true,
            auto_accel: true,
            sharpen,
            sample: (playlist_empty && super::sample::path().is_some()).then_some(true),
        }
    }

    pub(super) fn needs_hardware(&self) -> bool {
        self.hw.is_none()
    }

    pub(super) fn set_hardware(&mut self, hw: Hardware) {
        self.hw = Some(hw);
    }
}

/// What this PC could get faster with, for the Speed page.
struct Offers {
    gpu_runtime: bool,
    ma2_tensorrt: bool,
    accel: Option<Accel>,
}

impl Launcher {
    fn guide_offers(&mut self, guide: &Guide) -> Offers {
        let missing = *self.gpu_runtime_missing.get_or_insert_with(crate::gpu_runtime_missing);
        let ma2_env = ma2::locate(self.settings.ma2_python.as_deref(), self.settings.ma2_source.as_deref());
        let nvidia = guide.hw.as_ref().is_some_and(|h| h.nvidia().is_some());
        let ma2_tensorrt = guide.matte == MatteKind::Matanyone2
            && nvidia
            && !cfg!(target_os = "macos")
            && match &ma2_env {
                // Its own environment, set up without TensorRT; one of the user's they look after.
                Some(env) => self.settings.ma2_python.is_none() && !self.speedups_of(&env.python).tensorrt,
                None => guide.setup_ma2,
            };
        Offers {
            gpu_runtime: missing,
            ma2_tensorrt,
            accel: (self.settings.accel != Accel::Auto).then_some(self.settings.accel),
        }
    }

    /// The guide, while it's open.
    pub(super) fn guide_ui(&mut self, ctx: &egui::Context) {
        let Some(mut guide) = self.guide.take() else { return };
        let offers = self.guide_offers(&guide);
        let has_speed = offers.gpu_runtime || offers.ma2_tensorrt || offers.accel.is_some();
        let ma2_ready = ma2::locate(self.settings.ma2_python.as_deref(), self.settings.ma2_source.as_deref()).is_some();
        let mut close = false;
        let mut finish = false;
        egui::Modal::new(egui::Id::unique("guide")).show(ctx, |ui| {
            ui.set_width(520.0);
            let (fit, fit_text) = guide.hw.as_ref().map_or((Fit::Good, String::new()), ma2_fit);
            // The buttons stay in view in a small window.
            let room = ctx.content_rect().height() - 120.0;
            egui::ScrollArea::vertical().max_height(room.max(200.0)).show(ui, |ui| match guide.page {
                Page::Welcome => welcome(ui, &guide),
                Page::Matting => {
                    if fit == Fit::No && guide.matte == MatteKind::Matanyone2 {
                        guide.matte = MatteKind::Rvm;
                    }
                    matting(ui, &mut guide, fit, &fit_text, ma2_ready);
                }
                Page::Speed => speed(ui, &mut guide, &offers),
                Page::Done => done(ui, &mut guide, &offers, ma2_ready),
            });
            ui.add_space(12.0);
            ui.separator();
            ui.horizontal(|ui| {
                if guide.page == Page::Welcome {
                    if ui
                        .button("Skip")
                        .on_hover_text("Keep the settings as they are. Run this again from About.")
                        .clicked()
                    {
                        close = true;
                    }
                } else if ui.button("Back").clicked() {
                    guide.page = match guide.page {
                        Page::Done if has_speed => Page::Speed,
                        Page::Speed | Page::Done => Page::Matting,
                        _ => Page::Welcome,
                    };
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if guide.page == Page::Done {
                        if ui.button("Finish").clicked() {
                            finish = true;
                        }
                    } else if ui.button("Next").clicked() {
                        guide.page = match guide.page {
                            Page::Welcome => Page::Matting,
                            Page::Matting if has_speed => Page::Speed,
                            _ => Page::Done,
                        };
                    }
                });
            });
        });
        if finish {
            self.finish_guide(&guide, &offers, ma2_ready);
        } else if !close {
            self.guide = Some(guide);
        }
        // Not again next time, even with nothing changed from the defaults.
        if (finish || close) && !crate::settings::path().exists() {
            crate::settings::Settings::update(|_| {});
        }
    }

    fn finish_guide(&mut self, guide: &Guide, offers: &Offers, ma2_ready: bool) {
        self.settings.matte = guide.matte;
        if guide.matte == MatteKind::Matanyone2 {
            self.settings.ma2_ahead = guide.ma2_ahead;
            self.settings.ma2_recover = guide.ma2_recover;
            self.settings.cache_limit_gb = guide.cache_limit_gb;
        }
        if offers.accel.is_some() && guide.auto_accel {
            self.settings.accel = Accel::Auto;
        }
        // Ticked, a strength picked in Options stays.
        if !guide.sharpen {
            self.settings.sharpen = 0.0;
        } else if self.settings.sharpen == 0.0 {
            self.settings.sharpen = 1.0;
        }
        let mut queue = Vec::new();
        if offers.gpu_runtime && guide.gpu_runtime {
            queue.push(SetupKind::GpuRuntime);
        }
        if guide.matte == MatteKind::Matanyone2 {
            let tensorrt = offers.ma2_tensorrt && guide.ma2_tensorrt;
            if !ma2_ready && guide.setup_ma2 {
                queue.push(if tensorrt { SetupKind::Ma2Tensorrt } else { SetupKind::Matanyone2 });
            } else if ma2_ready && tensorrt {
                queue.push(SetupKind::Ma2Tensorrt);
            }
        }
        if guide.sample == Some(true) {
            self.add_sample(false);
            self.message = Some(("All set. Press Play to see the sample video, or add your own.".into(), false));
        } else {
            self.message = Some(("All set. Add a video and press Play.".into(), false));
        }
        self.setup_queue.extend(queue);
        self.start_queued_setup();
    }
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.heading(text);
    ui.add_space(6.0);
}

fn para(ui: &mut egui::Ui, text: &str) {
    ui.add(egui::Label::new(text).wrap());
}

fn note(ui: &mut egui::Ui, text: &str) {
    ui.add(egui::Label::new(egui::RichText::new(text).weak()).wrap());
}

fn bullets(ui: &mut egui::Ui, items: &[&str]) {
    ui.indent("bullets", |ui| {
        for item in items {
            ui.horizontal_top(|ui| {
                ui.label("•");
                ui.add(egui::Label::new(*item).wrap());
            });
        }
    });
}

fn welcome(ui: &mut egui::Ui, guide: &Guide) {
    heading(ui, "Welcome to Cameo");
    para(
        ui,
        "Cameo plays videos of people over your desktop, with the background taken out, on your own \
         graphics card: nothing is uploaded. A few questions set it up for this PC. You can change any of it \
         later in Options, or run this again from About.",
    );
    ui.add_space(8.0);
    ui.label(egui::RichText::new("This PC").strong());
    let Some(hw) = &guide.hw else {
        ui.spinner();
        return;
    };
    egui::Grid::new("guide-hw").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
        if hw.gpus.is_empty() {
            ui.label("Graphics");
            ui.label("none found: matting runs on the processor, slowly");
            ui.end_row();
        }
        for (i, gpu) in hw.gpus.iter().enumerate() {
            ui.label(if i == 0 { "Graphics" } else { "" });
            let memory = match gpu.memory {
                Some(m) if cfg!(target_os = "macos") => format!(" (shares the {} of memory)", gigabytes(m)),
                Some(m) => format!(" ({})", gigabytes(m)),
                None => String::new(),
            };
            ui.label(format!("{}{memory}", gpu.name));
            ui.end_row();
        }
        if let Some(m) = hw.memory {
            ui.label("Memory");
            ui.label(gigabytes(m));
            ui.end_row();
        }
    });
}

fn matting(ui: &mut egui::Ui, guide: &mut Guide, fit: Fit, fit_text: &str, ma2_ready: bool) {
    heading(ui, "How should Cameo take out the background?");
    ui.radio_value(&mut guide.matte, MatteKind::Rvm, egui::RichText::new("RVM: plays straight away").strong());
    bullets(
        ui,
        &[
            "Mattes as the video plays, faster than real time on almost any graphics card.",
            "Softer edges: a faint halo of background around hair, and fast movement can blur.",
            "Included: nothing more to download.",
        ],
    );
    ui.add_space(8.0);
    ui.add_enabled_ui(fit != Fit::No, |ui| {
        ui.radio_value(
            &mut guide.matte,
            MatteKind::Matanyone2,
            egui::RichText::new("MatAnyone 2: the cleanest edges").strong(),
        );
    });
    bullets(
        ui,
        &[
            "Sharp hair and edges, and it keeps hold of the person when something passes in front of them.",
            "Slower, so it mattes ahead: the first time a video plays, it waits until it can play through without \
             stopping (from none to minutes; longer for long or 50/60 fps videos). The matte is kept on disk \
             (about 40 KB a frame at 1080p), so next time it plays at once.",
            "An RTX 5070 Ti mattes about 65 frames a second at the default size, faster than most videos play.",
            "A separate download of about 6 GB (Python, PyTorch and the model). For non-commercial use only \
             (NTU S-Lab License 1.0).",
        ],
    );
    let mark = match fit {
        Fit::Good => "✔",
        Fit::Slow => "⚠",
        Fit::No => "✖",
    };
    ui.indent("fit", |ui| note(ui, &format!("{mark} {fit_text}")));
    if guide.matte == MatteKind::Matanyone2 {
        ui.indent("ma2-setup", |ui| {
            if ma2_ready {
                note(ui, "✔ It's set up already.");
            } else {
                ui.checkbox(&mut guide.setup_ma2, "Set it up when I finish (about 6 GB; RVM plays meanwhile)");
            }
            ui.checkbox(&mut guide.ma2_ahead, "Always matte ahead").on_hover_text(
                "Changed any time in Options, Matting. It uses the graphics card in the background, and disk space \
                 for the mattes (as much as below).",
            );
            note(
                ui,
                "Videos you add are matted in the background while nothing's playing, so they play without waiting.",
            );
            ui.checkbox(&mut guide.ma2_recover, "Recover with RVM").on_hover_text(
                "Changed any time in Options, Matting, Advanced. It keeps a copy of RVM in graphics memory too.",
            );
            note(
                ui,
                "When something passes in front of the person, MatAnyone 2 can lose part of them (a face, an arm) \
                 until the next cut. With this, RVM keeps watch and MatAnyone 2 picks the lost part up again. \
                 Matting is about 9% slower.",
            );
            ui.horizontal(|ui| {
                ui.label("Keep mattes up to");
                super::cache_limit(ui, &mut guide.cache_limit_gb);
            });
            note(
                ui,
                "An hour of 1080p at 30 frames a second takes about 4 GB (twice that at 60). Past the limit, the \
                 videos played longest ago lose theirs, and are matted again next time. Changed any time in \
                 Options, Advanced.",
            );
        });
    }
}

fn speed(ui: &mut egui::Ui, guide: &mut Guide, offers: &Offers) {
    heading(ui, "Faster matting");
    if offers.gpu_runtime {
        ui.checkbox(
            &mut guide.gpu_runtime,
            egui::RichText::new("Get the NVIDIA libraries for RVM (about 2.8 GB)").strong(),
        );
        ui.indent("gpu-runtime", |ui| {
            para(
                ui,
                "RVM runs on any graphics card through DirectML. On NVIDIA cards, NVIDIA's CUDA and TensorRT \
                 libraries run it faster and with less of the card: at 1080p on an RTX 5070 Ti, about 160 frames a \
                 second with DirectML and 270 with TensorRT. Both are faster than real time there, so this matters \
                 most on slower cards, for 4K videos, or with a game running. NVIDIA's licenses apply to them.",
            );
        });
        ui.add_space(8.0);
    }
    if offers.ma2_tensorrt {
        ui.checkbox(
            &mut guide.ma2_tensorrt,
            egui::RichText::new("Add TensorRT to MatAnyone 2 (about 3 GB more)").strong(),
        );
        ui.indent("ma2-tensorrt", |ui| {
            para(
                ui,
                "A little faster than without it, and it starts matting sooner. For each new video size it first \
                 spends a few minutes in the background getting ready.",
            );
            note(
                ui,
                if offers.gpu_runtime {
                    "Separate from the NVIDIA libraries above, which are for RVM: MatAnyone 2 gets its own copy."
                } else {
                    "MatAnyone 2 gets its own copy; it doesn't need anything else."
                },
            );
        });
        ui.add_space(8.0);
    }
    if let Some(accel) = offers.accel {
        ui.checkbox(
            &mut guide.auto_accel,
            egui::RichText::new(format!("Let Cameo choose the accelerator (it's set to {})", super::accel_name(accel)))
                .strong(),
        );
        ui.indent("accel", |ui| {
            para(
                ui,
                "Automatic tries the fastest this PC has first (TensorRT, CUDA, DirectML or Core ML) for each video, \
                 and the next if that doesn't work.",
            );
        });
    }
}

fn done(ui: &mut egui::Ui, guide: &mut Guide, offers: &Offers, ma2_ready: bool) {
    heading(ui, "Ready");
    let mut lines = vec![match guide.matte {
        MatteKind::Matanyone2 => "Matting: MatAnyone 2.".to_string(),
        _ => "Matting: RVM.".to_string(),
    }];
    if offers.accel.is_some() && guide.auto_accel {
        lines.push("Accelerator: Automatic.".into());
    }
    let mut downloads = Vec::new();
    if offers.gpu_runtime && guide.gpu_runtime {
        downloads.push("the NVIDIA libraries for RVM (2.8 GB)");
    }
    if guide.matte == MatteKind::Matanyone2 && !ma2_ready && guide.setup_ma2 {
        downloads.push(if offers.ma2_tensorrt && guide.ma2_tensorrt {
            "MatAnyone 2 with TensorRT (about 9 GB)"
        } else {
            "MatAnyone 2 (about 6 GB)"
        });
    } else if guide.matte == MatteKind::Matanyone2 && offers.ma2_tensorrt && guide.ma2_tensorrt {
        downloads.push("TensorRT for MatAnyone 2 (about 3 GB)");
    }
    if !downloads.is_empty() {
        lines.push(format!(
            "When you finish, Cameo downloads {}, one after the other. You can play videos meanwhile.",
            downloads.join(" and ")
        ));
    }
    if guide.matte == MatteKind::Matanyone2 {
        lines.push(if guide.ma2_ahead {
            "Each video shows in the playlist how much of it is matted. Cameo mattes them ahead while nothing's \
             playing, so press Play once they're ticked to watch without waiting."
                .into()
        } else {
            "Each video shows in the playlist how much of it is matted. To watch one without waiting, choose \
             Matte ahead from its menu in the playlist beforehand."
                .into()
        });
    }
    lines.push(
        "Add videos with Add videos… or by dropping them on the window, then press Play. Drag the person to \
         move them, Up / Down to resize them, and the mouse wheel for the volume; ? on the overlay shows all its controls."
            .into(),
    );
    for line in lines {
        para(ui, &line);
        ui.add_space(4.0);
    }
    ui.checkbox(&mut guide.sharpen, "Sharpen videos as they're scaled to the screen").on_hover_text(
        "A touch of contrast adaptive sharpening (after AMD's CAS) on the scaled picture, which brings back \
         detail scaling softens, at the cost of a little graphics card time. Off, unless you like it: its \
         strength is Sharpen in Options, Advanced.",
    );
    if let Some(sample) = &mut guide.sample {
        ui.checkbox(sample, "Add a sample video to the playlist, to try Cameo straight away")
            .on_hover_text(super::sample::CREDIT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_without_failing() {
        let hw = Hardware::detect(&[]);
        for g in &hw.gpus {
            println!("{} nvidia={} memory={:?}", g.name, g.nvidia, g.memory.map(gigabytes));
        }
        println!("memory {:?}; MatAnyone 2: {}", hw.memory.map(gigabytes), ma2_fit(&hw).1);
        assert!(hw.memory.is_some_and(|m| m > 0));
    }
}
