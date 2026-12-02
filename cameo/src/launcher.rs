//! The launcher: a small window to make a playlist, change the settings and press play.
//! Playback runs as a separate `cameo play` process, which reads the same settings.

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

use crate::buffered::Matted;
use crate::playlist::{self, VIDEO_EXTENSIONS, is_video};
use crate::settings::{self, Settings, find_resource};
use crate::{Accel, MatteKind, buffered, install, ma2, update, ytdlp};

mod ahead;
mod getting_ready;
mod guide;
mod sample;
mod single;

pub(crate) use single::bring_up;

pub fn run() -> anyhow::Result<()> {
    // One at a time: another one comes to the front instead.
    let _claim = match single::claim() {
        single::Claim::Taken => {
            log::info!("the launcher is open already: bringing it to the front");
            single::ask_to_come_forward();
            return Ok(());
        }
        claim => claim,
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Cameo")
            .with_inner_size([610.0, 600.0])
            .with_min_inner_size([420.0, 400.0])
            .with_drag_and_drop(true)
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(include_bytes!("../../assets/icon.png")).unwrap_or_default(),
            )),
        ..Default::default()
    };
    eframe::run_native(
        "Cameo",
        options,
        Box::new(|cc| {
            single::watch(cc.egui_ctx.clone(), single::window_handle(cc));
            Ok(Box::new(Launcher::new(cc.egui_ctx.clone())))
        }),
    )
    .map_err(|e| anyhow::anyhow!("couldn't open the launcher: {e}"))
}

/// How often to list the screens again.
const SCREENS_EVERY: Duration = Duration::from_secs(2);

struct Launcher {
    settings: Settings,
    /// The screens, numbered from 1 (where they can be listed: Windows).
    screens: Vec<cameo_overlay::Screen>,
    /// When `screens` was listed: it's listed again now and then, for screens plugged in
    /// or out while the launcher is open.
    screens_at: Instant,
    /// What's on disk, as of the last load or save: to tell what changed.
    saved: Settings,
    /// The playback process, while it runs.
    child: Option<Child>,
    /// The last thing worth telling the user.
    message: Option<(String, bool)>,
    installed: bool,
    /// Index in the playlist of the selected row.
    selected: Option<usize>,
    /// The row being dragged to another place in the list.
    dragging: Option<usize>,
    /// MatAnyone 2's setup, while it runs.
    setup: Option<Setup>,
    /// The matte cache's size and how many videos it's for, as of the last look.
    cache_usage: (u64, usize),
    /// Of that, the mattes the settings now won't use (made with others), and what they
    /// were counted for: the cache folder, the settings, and `StatusShared::labeled`.
    cache_unused: (u64, usize),
    unused_of: Option<(PathBuf, buffered::housekeeping::Wanted, u64)>,
    /// Saving a transparent video, while it runs.
    render: Option<Render>,
    /// The last video saved, to show in its folder.
    saved_video: Option<PathBuf>,
    /// How much of each video in the playlist is matted ahead (with MatAnyone 2).
    status: MatteStatus,
    /// What the MatAnyone 2 environment has to run faster with, for its Python.
    speedups: Option<(PathBuf, ma2::Speedups)>,
    /// Whether to offer the NVIDIA libraries (looked at once, and after getting them).
    gpu_runtime_missing: Option<bool>,
    /// Setups to run after the one running (from the guide).
    setup_queue: std::collections::VecDeque<SetupKind>,
    /// The setups done of those queued together, until they're all done.
    setup_done: Vec<SetupKind>,
    /// The setup that failed last, until it's tried again or dismissed.
    setup_failure: Option<getting_ready::Failed>,
    /// Asking whether to close while something runs.
    confirm_close: bool,
    /// Closing anyway.
    close_confirmed: bool,
    /// Matting ahead by itself ("Always matte ahead").
    ahead: ahead::Ahead,
    /// The setup guide, while it's open.
    guide: Option<guide::Guide>,
    /// What's playing (from whichever player), as of when it was last looked at.
    now_playing: Option<crate::now_playing::NowPlaying>,
    now_playing_at: Instant,
    /// Videos' loops (see `loops`), and when loops.toml was changed, to see it change.
    loops: std::collections::BTreeMap<PathBuf, crate::loops::Loop>,
    loops_changed: Option<std::time::SystemTime>,
    /// How tall what's under the playlist was, last frame.
    below_list: f32,
    about: About,
    /// Looking for a newer release, while that runs.
    update_check: Option<std::sync::mpsc::Receiver<Option<String>>>,
    /// The newest release's version, once known.
    latest: Option<String>,
    /// "Add link": the address being typed, while that's open.
    web: Option<String>,
    /// To put the cursor in the address box, when it's opened.
    web_focus: bool,
    /// Getting yt-dlp (and Deno), while that runs: what it's doing, and the thread.
    fetching: Option<Fetching>,
    /// Downloading a video from a website, while that runs.
    download: Option<ytdlp::Download>,
}

/// Getting yt-dlp: what it's doing, and the thread doing it.
type Fetching = (Arc<Mutex<String>>, std::thread::JoinHandle<anyhow::Result<()>>);

/// The About window: versions and licenses, diagnostics, and freeing up space.
#[derive(Default)]
struct About {
    open: bool,
    /// The graphics adapters there are, for diagnostics.
    gpus: Vec<String>,
    /// How big MatAnyone 2's environment is, worked out on a thread (it's many files).
    ma2_size: Arc<Mutex<Option<u64>>>,
    sizing: bool,
    /// Removing MatAnyone 2's environment.
    removing: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}

/// Finds out, on a thread of its own, how much of the playlist's videos is matted: each
/// needs ffprobe, and a look through its cache.
struct MatteStatus {
    shared: Arc<Mutex<StatusShared>>,
    jobs: std::sync::mpsc::Sender<StatusJob>,
    /// What was last asked for, to tell when to ask again.
    asked: Option<StatusJob>,
    asked_at: Instant,
}

#[derive(Default)]
struct StatusShared {
    /// For which cache and size `matted` is.
    of: Option<(PathBuf, u32, bool, buffered::Memory, bool)>,
    /// Each playlist entry's videos (a folder's, a playlist's).
    videos: HashMap<PathBuf, Vec<PathBuf>>,
    /// `None`: nothing matted. Videos whose cache was in use, or that couldn't be read,
    /// keep what they had.
    matted: HashMap<PathBuf, Option<Matted>>,
    /// How many times old cache folders were found to be the playlist's (see
    /// `buffered::label_old`), so what the settings won't use is counted again.
    labeled: u64,
}

#[derive(Clone, PartialEq)]
struct StatusJob {
    entries: Vec<PathBuf>,
    cache_root: PathBuf,
    max_size: u32,
    half_rate: bool,
    memory: buffered::Memory,
    recover: bool,
}

/// How much of a playlist entry is matted.
#[derive(Debug, Clone, Copy, PartialEq)]
enum EntryStatus {
    Unknown,
    /// Videos matted in full, of how many, and the fraction of all their frames.
    Matted {
        complete: usize,
        videos: usize,
        fraction: f32,
    },
}

impl MatteStatus {
    fn new(ctx: egui::Context) -> Self {
        let shared = Arc::new(Mutex::new(StatusShared::default()));
        let (jobs, rx) = std::sync::mpsc::channel::<StatusJob>();
        let s = shared.clone();
        std::thread::Builder::new()
            .name("matte-status".into())
            .spawn(move || {
                // Videos whose old cache folders have been looked at (see `label_old`), once
                // a run of the launcher for each cache and settings.
                let mut looked = std::collections::HashSet::new();
                let mut labeled_for: Option<(PathBuf, buffered::housekeeping::Wanted)> = None;
                while let Ok(mut job) = rx.recv() {
                    // Only the latest matters.
                    while let Ok(newer) = rx.try_recv() {
                        job = newer;
                    }
                    let of = Some((job.cache_root.clone(), job.max_size, job.half_rate, job.memory, job.recover));
                    {
                        let mut st = s.lock().unwrap();
                        if st.of != of {
                            st.matted.clear();
                            st.of = of;
                        }
                    }
                    let loops = crate::loops::all();
                    let wanted = buffered::housekeeping::Wanted {
                        size: job.max_size,
                        half_rate: job.half_rate,
                        memory: job.memory,
                        recover: job.recover,
                    };
                    if labeled_for.as_ref() != Some(&(job.cache_root.clone(), wanted)) {
                        labeled_for = Some((job.cache_root.clone(), wanted));
                        looked.clear();
                    }
                    for entry in &job.entries {
                        let videos = playlist::expand(std::slice::from_ref(entry)).unwrap_or_default();
                        s.lock().unwrap().videos.insert(entry.clone(), videos.clone());
                        for v in videos {
                            let (size, half, memory, recover) = (job.max_size, job.half_rate, job.memory, job.recover);
                            if looked.insert(v.clone()) && buffered::label_old(&v, &job.cache_root, &wanted) {
                                s.lock().unwrap().labeled += 1;
                            }
                            let span = loops.get(&v).copied();
                            if let Ok(m) = buffered::matted(&v, span, &job.cache_root, size, half, memory, recover) {
                                s.lock().unwrap().matted.insert(v, m);
                            }
                        }
                        ctx.request_repaint();
                    }
                }
            })
            .expect("starting a thread");
        Self { shared, jobs, asked: None, asked_at: Instant::now() }
    }

    /// Looks again if what's asked for changed, or with `again`.
    fn ask(&mut self, job: StatusJob, again: bool) {
        if !again && self.asked.as_ref() == Some(&job) {
            return;
        }
        self.asked_at = Instant::now();
        self.asked = Some(job.clone());
        let _ = self.jobs.send(job);
    }

    /// Looks again at what was last asked for.
    fn refresh(&mut self) {
        if let Some(job) = self.asked.clone() {
            self.ask(job, true);
        }
    }

    /// `entry`'s status, with `live` (a video and how far matting ahead has got with it)
    /// in place of what's on disk for that video.
    fn entry(&self, entry: &Path, live: Option<(&Path, Matted)>) -> EntryStatus {
        let st = self.shared.lock().unwrap();
        let Some(videos) = st.videos.get(entry) else { return EntryStatus::Unknown };
        let (mut complete, mut frames, mut total, mut known) = (0, 0u64, 0u64, 0);
        for v in videos {
            let m = match live {
                Some((at, m)) if at == v => Some(Some(m)),
                _ => st.matted.get(v).copied(),
            };
            let Some(m) = m else { continue };
            known += 1;
            if let Some(m) = m {
                complete += m.complete() as usize;
                frames += m.frames;
                total += m.total.unwrap_or(m.frames);
            }
        }
        if known == 0 {
            return EntryStatus::Unknown;
        }
        let fraction = if total > 0 { (frames as f32 / total as f32).min(1.0) } else { 0.0 };
        EntryStatus::Matted { complete, videos: videos.len(), fraction }
    }

    /// Whether `video` is matted to the end, as last looked; `None` if not looked at.
    fn complete(&self, video: &Path) -> Option<bool> {
        self.shared.lock().unwrap().matted.get(video).map(|m| m.is_some_and(|m| m.complete()))
    }

    /// The `n`th video (from 0) of the playlist, as entries expand.
    fn nth_video(&self, entries: &[PathBuf], n: usize) -> Option<PathBuf> {
        let st = self.shared.lock().unwrap();
        entries.iter().flat_map(|e| st.videos.get(e).into_iter().flatten()).nth(n).cloned()
    }
}

/// A running `cameo render`.
/// A running `cameo render` (Save transparent), or `cameo prepare` (matting ahead).
struct Render {
    child: Child,
    /// Where it's saving to; `None` when matting ahead.
    output: Option<PathBuf>,
    /// What it's matting or saving (playlist entries).
    entries: Vec<PathBuf>,
    /// Frames done and how many there are (0 if not known), and which video of how many.
    progress: Arc<Mutex<[u64; 4]>>,
    /// What it logged, for when it fails.
    lines: Arc<Mutex<Vec<String>>>,
    cancelled: bool,
    /// When matting ahead: the settings it mattes with (with no entries).
    matte: Option<StatusJob>,
}

fn render_log() -> PathBuf {
    settings::config_dir().join("save-transparent.log")
}

/// A running setup script, and what it has printed.
struct Setup {
    kind: SetupKind,
    child: Child,
    lines: Arc<Mutex<Vec<String>>>,
    started: Instant,
    /// How much it has downloaded.
    measure: getting_ready::Measure,
    /// Stopped with Cancel.
    cancelled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SetupKind {
    Matanyone2,
    /// Only TensorRT, for a MatAnyone 2 environment that's set up already.
    Ma2Tensorrt,
    /// The NVIDIA libraries for RVM's CUDA and TensorRT (scripts/fetch-gpu-runtime.ps1).
    GpuRuntime,
    /// Building RVM's TensorRT engines ahead (`cameo warm-up`).
    WarmUp,
}

impl SetupKind {
    fn log(self) -> PathBuf {
        let name = match self {
            Self::GpuRuntime => "fetch-gpu-runtime.log",
            Self::WarmUp => "warm-up.log",
            _ => "setup-matanyone2.log",
        };
        settings::config_dir().join(name)
    }
}

const STANDS: &[(&str, &str)] = &[
    ("start", "Over the Start button"),
    ("left", "Against the left edge"),
    ("center", "In the middle"),
    ("right", "Against the right edge"),
];

impl Launcher {
    fn new(ctx: egui::Context) -> Self {
        // The first start: the guide helps choose.
        let first = !settings::path().exists();
        let mut settings = Settings::load();
        sample::follow(&mut settings.playlist);
        let playlist_empty = settings.playlist.is_empty();
        let settings_check_updates = settings.check_updates;
        let cache_usage = buffered::housekeeping::usage(&cache_root(&settings));
        // What it was closed during, and TensorRT's engines (built once for this version, not
        // when a video first plays).
        let setup_queue = getting_ready::resumed(&settings.pending_setups);
        let mut launcher = Self {
            saved: settings.clone(),
            settings,
            screens: cameo_overlay::screens(),
            screens_at: Instant::now(),
            child: None,
            message: None,
            installed: install::is_installed(),
            selected: None,
            dragging: None,
            setup: None,
            cache_usage,
            cache_unused: (0, 0),
            unused_of: None,
            render: None,
            saved_video: None,
            status: MatteStatus::new(ctx),
            speedups: None,
            gpu_runtime_missing: None,
            // Built ahead once (for this version), not when a video first plays.
            setup_queue,
            setup_done: Vec::new(),
            setup_failure: None,
            confirm_close: false,
            close_confirmed: false,
            ahead: ahead::Ahead::default(),
            // Known from the start: matting ahead mustn't start on what's playing elsewhere.
            now_playing: crate::now_playing::read(),
            now_playing_at: Instant::now(),
            loops: crate::loops::all(),
            loops_changed: loops_changed(),
            guide: first.then(|| guide::Guide::new(MatteKind::Rvm, playlist_empty, false)),
            below_list: 60.0,
            about: About::default(),
            // The Store keeps its version up to date.
            update_check: (settings_check_updates && !cfg!(feature = "store")).then(update::check),
            latest: None,
            web: None,
            web_focus: false,
            fetching: None,
            download: None,
        };
        // Taken up again now (and saved again if it's closed during them).
        launcher.settings.pending_setups.clear();
        launcher
    }

    /// Saves what changed here, keeping anything else that changed on disk meanwhile (the
    /// volume, from playback).
    fn save(&mut self) {
        if self.settings == self.saved {
            return;
        }
        let (Ok(mine), Ok(before)) = (toml::Table::try_from(&self.settings), toml::Table::try_from(&self.saved)) else {
            return;
        };
        let mut merged = Settings::load();
        if let Ok(mut table) = toml::Table::try_from(&merged) {
            for (key, value) in &mine {
                if before.get(key) != Some(value) {
                    table.insert(key.clone(), value.clone());
                }
            }
            // Keys with no value (None) aren't in the table at all.
            for key in before.keys().filter(|k| !mine.contains_key(*k)) {
                table.remove(key);
            }
            if let Ok(m) = table.try_into() {
                merged = m;
            }
        }
        if let Err(e) = merged.save() {
            self.message = Some((format!("Couldn't save the settings: {e:#}"), true));
        }
        self.saved = merged.clone();
        self.settings = merged;
    }

    /// Picks up changes made elsewhere (the volume, by playback).
    fn reload(&mut self) {
        self.save();
        self.settings = Settings::load();
        self.saved = self.settings.clone();
    }

    fn add(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        let mut added = Vec::new();
        for p in paths {
            // A playlist: what's in it.
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("m3u") || e.eq_ignore_ascii_case("m3u8")) {
                match playlist::read_m3u(&p) {
                    Ok(entries) => {
                        self.settings.playlist.extend(entries.iter().cloned());
                        added.extend(entries);
                    }
                    Err(e) => self.message = Some((format!("{e:#}"), true)),
                }
            } else if p.is_dir() || is_video(&p) {
                self.settings.playlist.push(p.clone());
                added.push(p);
            } else {
                self.message = Some((format!("{} doesn't look like a video", p.display()), true));
            }
        }
        self.added_for_ahead(added);
    }

    fn play(&mut self) {
        let all = self.settings.playlist.clone();
        self.play_these(&all);
    }

    /// Plays the playlist's videos (those in its folders too) in a random order. The list
    /// stays as it is.
    fn shuffle_play(&mut self) {
        match playlist::expand(&self.settings.playlist) {
            Ok(mut videos) if !videos.is_empty() => {
                playlist::shuffle(&mut videos);
                self.play_these(&videos);
            }
            Ok(_) => self.message = Some(("No videos there to play.".into(), true)),
            Err(e) => self.message = Some((format!("{e:#}"), true)),
        }
    }

    /// Plays `entries` (all of the playlist, or one video or folder of it).
    fn play_these(&mut self, entries: &[PathBuf]) {
        self.stop();
        self.save();
        // Both would be matting the same videos. What's matted ahead so far is kept.
        self.stop_ahead();
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => {
                self.message = Some((format!("Couldn't find cameo: {e}"), true));
                return;
            }
        };
        let mut command = Command::new(exe);
        command.arg("play").args(entries);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW, if this is cameo.exe
        }
        match command.spawn() {
            Ok(child) => {
                self.child = Some(child);
                self.message = Some(("Playing. Click the subject or press the hotkey for controls.".into(), false));
            }
            Err(e) => self.message = Some((format!("Couldn't start playback: {e}"), true)),
        }
    }

    fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
            // It had no chance to.
            crate::now_playing::clear();
            self.now_playing = None;
        }
    }

    /// The mattes the settings now won't use (see `cache_unused`), counted again when
    /// they change.
    fn unused_cache(&mut self) -> (u64, usize) {
        let labeled = self.status.shared.lock().unwrap().labeled;
        let of = (cache_root(&self.settings), self.settings.ma2_wanted(), labeled);
        if self.unused_of.as_ref() != Some(&of) {
            self.cache_unused = buffered::housekeeping::unused(&of.0, &of.1);
            self.unused_of = Some(of);
        }
        self.cache_unused
    }

    /// Notices when playback ends.
    fn poll_child(&mut self) {
        let Some(child) = &mut self.child else { return };
        match child.try_wait() {
            Ok(None) => {}
            Ok(Some(status)) => {
                self.child = None;
                self.message = if status.success() {
                    None
                } else {
                    let log = settings::config_dir().join("cameo.log");
                    Some((format!("Playback stopped with an error; see {}", settings::outside(&log).display()), true))
                };
                self.reload();
                self.cache_usage = buffered::housekeeping::usage(&cache_root(&self.settings));
                self.unused_of = None;
                self.status.refresh();
            }
            Err(_) => self.child = None,
        }
    }

    /// The settings a MatAnyone 2 matte depends on (with no entries): another of any, and
    /// it's another matte.
    fn matte_of(&self) -> StatusJob {
        StatusJob {
            entries: Vec::new(),
            cache_root: cache_root(&self.settings),
            max_size: self.settings.ma2_size,
            half_rate: self.settings.ma2_half_rate,
            memory: self.settings.ma2_memory(),
            recover: self.settings.ma2_recover,
        }
    }

    /// Asks for the playlist's matte status, when it's for MatAnyone 2.
    fn ask_status(&mut self) {
        if self.settings.matte != MatteKind::Matanyone2 || self.settings.playlist.is_empty() {
            return;
        }
        let job = StatusJob { entries: self.settings.playlist.clone(), ..self.matte_of() };
        // While matting ahead, the video it's on is followed live; the rest now and then.
        let again = self.render.as_ref().is_some_and(|r| r.output.is_none())
            && self.status.asked_at.elapsed() > Duration::from_secs(5);
        self.status.ask(job, again);
    }

    /// Where matting ahead has got: the video it's on, and how much of that is done.
    /// Reads the videos' loops again, and how much of each is matted (only the loop is).
    fn reload_loops(&mut self) {
        self.loops_changed = loops_changed();
        self.loops = crate::loops::all();
        self.status.refresh();
    }

    fn live_progress(&self) -> Option<(PathBuf, Matted)> {
        let render = self.render.as_ref().filter(|r| r.output.is_none())?;
        let [n, total, item, _] = *render.progress.lock().unwrap();
        let video = self.status.nth_video(&render.entries, (item as usize).checked_sub(1)?)?;
        Some((video, Matted { frames: n, total: (total > 0).then_some(total) }))
    }

    fn open_playlist(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Playlist", &["m3u8", "m3u"]).pick_file() else { return };
        match playlist::read_m3u(&path) {
            Ok(entries) => {
                self.settings.playlist = entries;
                self.selected = None;
                self.ahead_gone();
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                self.message = Some((format!("Opened {name}."), false));
            }
            Err(e) => self.message = Some((format!("{e:#}"), true)),
        }
    }

    fn save_playlist(&mut self) {
        let Some(mut path) = rfd::FileDialog::new()
            .set_title("Save the playlist")
            .set_file_name("playlist.m3u8")
            .add_filter("Playlist", &["m3u8", "m3u"])
            .save_file()
        else {
            return;
        };
        if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("m3u8") || e.eq_ignore_ascii_case("m3u")) {
            path.set_extension("m3u8");
        }
        self.message = Some(match playlist::write_m3u(&path, &self.settings.playlist) {
            Ok(()) => (format!("Saved {}.", path.file_name().unwrap_or_default().to_string_lossy()), false),
            Err(e) => (format!("{e:#}"), true),
        });
    }

    /// The playlist, reaching down to `fill_to` (a y) if given.
    fn playlist_ui(&mut self, ui: &mut egui::Ui, fill_to: Option<f32>) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Add videos…").clicked() {
                let exts: Vec<&str> = VIDEO_EXTENSIONS.iter().copied().chain(["m3u", "m3u8"]).collect();
                if let Some(files) = rfd::FileDialog::new().add_filter("Videos", &exts).pick_files() {
                    self.add(files);
                }
            }
            if ui.button("Add folder…").clicked()
                && let Some(dir) = rfd::FileDialog::new().pick_folder()
            {
                self.add([dir]);
            }
            // Not in the Microsoft Store build (see the `store` feature).
            if !cfg!(feature = "store")
                && ui
                    .add_enabled(self.download.is_none(), egui::Button::new("Add link…"))
                    .on_hover_text("Download a video from YouTube or another website, to play")
                    .clicked()
            {
                self.web = if self.web.is_some() { None } else { Some(String::new()) };
                self.web_focus = true;
            }
            let any = !self.settings.playlist.is_empty();
            if ui.add_enabled(any, egui::Button::new("Clear")).clicked() {
                self.settings.playlist.clear();
                self.selected = None;
                self.ahead_gone();
            }
            ui.separator();
            if ui
                .button("Open playlist…")
                .on_hover_text("Replace the list with a saved playlist (.m3u8 or .m3u)")
                .clicked()
            {
                self.open_playlist();
            }
            if ui
                .add_enabled(any, egui::Button::new("Save playlist…"))
                .on_hover_text("Save the list as a playlist (.m3u8), to open again here or in other players")
                .clicked()
            {
                self.save_playlist();
            }
        });
        self.web_ui(ui);
        let ma2 = self.settings.matte == MatteKind::Matanyone2;
        let live = if ma2 { self.live_progress() } else { None };
        let ma2_ready = ma2 && {
            let s = &self.settings;
            ma2::locate(s.ma2_python.as_deref(), s.ma2_source.as_deref()).is_some()
        };
        let busy = self.render.is_some();
        let playing = self.playing_anywhere();
        let list = self.settings.playlist.clone();
        let mut action = None;
        let mut try_sample = false;
        egui::Frame::group(ui.style()).show(ui, |ui| {
            // Down to what's under it when there's room (with the options folded away).
            let height = fill_to.map_or(220.0, |bottom| (bottom - ui.cursor().top()).max(140.0));
            let min_height = if fill_to.is_some() { height } else { 140.0 };
            ui.set_min_height(min_height);
            ui.set_width(ui.available_width());
            if list.is_empty() {
                // Only that high: centred and justified, it would take all the room there is,
                // pushing the options out of sight.
                let size = egui::vec2(ui.available_width(), min_height);
                ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Center), |ui| {
                    let sample = sample::path().is_some();
                    // In the middle: about how high the text (and button) are.
                    let content = if sample { 50.0 } else { 16.0 };
                    ui.add_space(((min_height - content) / 2.0).max(0.0));
                    ui.weak("Drop videos or folders here");
                    if sample {
                        ui.add_space(6.0);
                        try_sample = ui
                            .button("Try the sample video")
                            .on_hover_text(format!("Add it to the list and play it: {}", sample::CREDIT))
                            .clicked();
                    }
                });
                return;
            }
            egui::ScrollArea::vertical().max_height(height).auto_shrink([false, true]).show(ui, |ui| {
                let mut rows = Vec::with_capacity(list.len());
                for (i, path) in list.iter().enumerate() {
                    let row = ui.horizontal(|ui| {
                        let name =
                            path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into());
                        let name = if path.is_dir() { format!("📁 {name}") } else { name };
                        let video = path.is_file() && is_video(path);
                        let looped = self.loops.get(path).copied().filter(|_| video);
                        let playing_this =
                            self.now_playing.as_ref().is_some_and(|np| np.video.as_deref() == Some(path.as_path()));
                        let row =
                            RowInfo { i, video, ma2, ma2_ready, busy, playing, looped: looped.is_some(), playing_this };
                        // The buttons and status on the right; the name has the rest.
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("🗙").on_hover_text("Remove from the list").clicked() {
                                action = Some((i, RowAction::Remove));
                            }
                            ui.menu_button("☰", |ui| row_menu(ui, &row, &mut action))
                                .response
                                .on_hover_text("More: matte ahead, save transparent, show in folder");
                            let what = if video { "this video" } else { "just these" };
                            if ui.small_button("▶").on_hover_text(format!("Play {what}, not the whole list")).clicked()
                            {
                                action = Some((i, RowAction::Play));
                            }
                            if ma2 {
                                let live = live.as_ref().map(|(v, m)| (v.as_path(), *m));
                                status_ui(ui, self.status.entry(path, live));
                            }
                            if let Some(l) = looped {
                                let (a, b) = (crate::player::format_time(l.start), crate::player::format_time(l.end));
                                ui.weak(format!("🔁 {a}–{b}")).on_hover_text(format!(
                                    "Plays {a} to {b} on a loop. B in the player stops it (or sets another); the ☰ \
                                     menu clears it"
                                ));
                            }
                            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                let response = ui
                                    .add(
                                        egui::Button::selectable(self.selected == Some(i), name)
                                            .truncate()
                                            .sense(egui::Sense::click_and_drag()),
                                    )
                                    .on_hover_text(format!(
                                        "{}\nDrag to move it in the list; double-click to play just this; right-click \
                                         for more",
                                        path.display()
                                    ));
                                if response.clicked() {
                                    self.selected = Some(i);
                                }
                                if response.drag_started() {
                                    self.dragging = Some(i);
                                    self.selected = Some(i);
                                }
                                if response.double_clicked() {
                                    action = Some((i, RowAction::Play));
                                }
                                response.context_menu(|ui| row_menu(ui, &row, &mut action));
                            });
                        });
                    });
                    rows.push(row.response.rect);
                }
                if let Some(from) = self.dragging
                    && let Some(to) = drag_to(ui, &rows)
                {
                    action = Some((from, RowAction::MoveTo(to)));
                }
                if self.dragging.is_some() && !ui.input(|i| i.pointer.any_down()) {
                    self.dragging = None;
                }
            });
        });
        if try_sample {
            self.add_sample(true);
        }
        let Some((i, action)) = action else { return };
        let Some(entry) = self.settings.playlist.get(i).cloned() else { return };
        match action {
            RowAction::Remove => {
                self.settings.playlist.remove(i);
                self.selected = None;
                self.ahead_gone();
            }
            RowAction::MoveTo(to) => {
                let entry = self.settings.playlist.remove(i);
                // Where it goes, once it's out of the list.
                let to = if to > i { to - 1 } else { to };
                self.settings.playlist.insert(to, entry);
                self.selected = Some(to);
            }
            RowAction::Play => {
                self.selected = Some(i);
                self.play_these(&[entry]);
            }
            RowAction::MatteAhead => {
                self.selected = Some(i);
                self.start_prepare(vec![entry]);
            }
            RowAction::Save => {
                self.selected = Some(i);
                self.start_render(&entry);
            }
            RowAction::ShowInFolder => show_in_folder(&entry),
            RowAction::ClearLoop => {
                crate::loops::set(&entry, None);
                self.reload_loops();
            }
        }
    }

    fn playback_ui(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.settings;
        egui::Grid::new("playback").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Volume");
            ui.horizontal(|ui| {
                let mut percent = (s.volume * 100.0).round();
                if ui.add(egui::Slider::new(&mut percent, 0.0..=100.0).suffix("%")).changed() {
                    s.volume = percent / 100.0;
                }
                ui.checkbox(&mut s.muted, "Mute");
            });
            ui.end_row();

            ui.label("Repeat");
            ui.checkbox(&mut s.looping, "Start again at the end");
            ui.end_row();

            ui.label("Loops");
            ui.horizontal(|ui| {
                ui.checkbox(&mut s.loop_quiet, "Without sound")
                    .on_hover_text("A loop (B in the player, at its start and again at its end) plays muted until you unmute it (M)");
                ui.checkbox(&mut s.loop_fade, "Fade round").on_hover_text(
                    "Fade the end of a loop into its start, rather than cut (it ends where it looks most like its start anyway)",
                );
            });
            ui.end_row();

            ui.label("Stands");
            ui.horizontal(|ui| {
                // Where the user last dragged it, until they pick a place here.
                let left_there = s.placed.is_some();
                let custom = !left_there && !STANDS.iter().any(|(v, _)| *v == s.stand);
                let text = match STANDS.iter().find(|(v, _)| *v == s.stand) {
                    _ if left_there => "Where you last put it",
                    Some((_, t)) => t,
                    None => "Part way across",
                };
                egui::ComboBox::from_id_salt("stand").selected_text(text).show_ui(ui, |ui| {
                    if left_there {
                        let _ = ui.selectable_label(true, "Where you last put it");
                    }
                    for (value, label) in STANDS {
                        if ui.selectable_label(!left_there && s.stand == *value, *label).clicked() {
                            s.stand = value.to_string();
                            s.placed = None;
                        }
                    }
                    if ui.selectable_label(custom, "Part way across").clicked() && !custom {
                        s.stand = "25%".into();
                        s.placed = None;
                    }
                });
                if custom {
                    let mut pct: f64 = s.stand.trim_end_matches('%').trim().parse().unwrap_or(25.0);
                    if ui.add(egui::Slider::new(&mut pct, 0.0..=100.0).suffix("%").fixed_decimals(0)).changed() {
                        s.stand = format!("{pct:.0}%");
                    }
                }
            })
            .response
            .on_hover_text("Where along the taskbar the subject stands. Against an edge, a subject that walks around stays on screen. Drag the subject somewhere else while it plays and it stands there next time, until you pick a place here.");
            ui.end_row();

            if self.screens.len() > 1 || s.screen != "main" {
                ui.label("Screen");
                let label = |value: &str| match value {
                    "main" => "The main one".to_string(),
                    "mouse" => "The one with the mouse pointer".to_string(),
                    n => match n.parse::<usize>().ok().and_then(|i| self.screens.get(i.wrapping_sub(1))) {
                        Some(sc) => format!("Screen {n}: {} x {}{}", sc.width, sc.height, if sc.primary { " (main)" } else { "" }),
                        None => format!("Screen {n}"),
                    },
                };
                let mut values = vec!["main".to_string(), "mouse".to_string()];
                values.extend((1..=self.screens.len()).map(|n| n.to_string()));
                egui::ComboBox::from_id_salt("screen").selected_text(label(&s.screen)).show_ui(ui, |ui| {
                    for v in values {
                        let text = label(&v);
                        ui.selectable_value(&mut s.screen, v, text);
                    }
                })
                .response
                .on_hover_text("Which screen the subject stands on. Screens are numbered left to right.");
                ui.end_row();
            }

            ui.label("Size");
            ui.add(egui::Slider::new(&mut s.scale, 0.25..=3.0).suffix("×").logarithmic(true));
            ui.end_row();

            ui.label("Shadow");
            let shadow_label = |v: &str| match v {
                "ground" => "Under the feet",
                "drop" => "Drop shadow",
                _ => "None",
            };
            egui::ComboBox::from_id_salt("shadow")
                .selected_text(shadow_label(&s.shadow))
                .show_ui(ui, |ui| {
                    for v in ["off", "ground", "drop"] {
                        ui.selectable_value(&mut s.shadow, v.to_string(), shadow_label(v));
                    }
                })
                .response
                .on_hover_text("A soft shadow under the subject, so they look like they're standing on something. Only on screen: screengrabs and saved videos don't have it.");
            ui.end_row();
            if s.shadow == "ground" || s.shadow == "drop" {
                ui.label("   Strength");
                percent_slider(ui, &mut s.shadow_strength, 0.0..=1.0).on_hover_text("How dark the shadow is");
                ui.end_row();
                ui.label("   Softness");
                percent_slider(ui, &mut s.shadow_softness, 0.0..=1.0).on_hover_text("How blurred its edge is");
                ui.end_row();
            }
            if s.shadow == "drop" {
                ui.label("   Light from");
                ui.add(egui::Slider::new(&mut s.shadow_angle, -180.0..=180.0).suffix("°").fixed_decimals(0))
                    .on_hover_text("Where the light comes from: 0° is straight above, -45° the top left, 90° the right. The shadow falls the other way.");
                ui.end_row();
                ui.label("   Distance");
                percent_slider(ui, &mut s.shadow_distance, 0.0..=0.2)
                    .on_hover_text("How far the shadow falls from the subject, as a share of the video's height");
                ui.end_row();
            }

            ui.label("Nobody there");
            ui.checkbox(&mut s.nobody_sign, "Show a ⚠ sign")
                .on_hover_text("While nobody's in the picture (before they come on, say), show a warning sign where they'd be, so you can tell the video is playing.");
            ui.end_row();

            ui.label("Decoding");
            let mut on = s.hwdec != "off";
            if ui
                .checkbox(&mut on, "On the GPU")
                .on_hover_text("Decode videos on the graphics card's video decoder, which leaves the processor free. Turn it off if videos look wrong or won't play.")
                .changed()
            {
                s.hwdec = if on { "auto" } else { "off" }.into();
            }
            ui.end_row();

            ui.label("Log");
            ui.checkbox(&mut s.debug_log, "In detail, for bug reports")
                .on_hover_text("Logs much more to cameo.log (next to the settings), including ffmpeg's own messages. The same as --debug.");
            ui.end_row();

            ui.label("Screengrabs").on_hover_text("Press S on the overlay to save the subject as a PNG with transparency");
            let default = settings::default_snapshot_dir().display().to_string();
            path_field(ui, &mut s.snapshot_dir, &default, true);
            ui.end_row();

            if !cfg!(feature = "store") {
                ui.label("Downloads").on_hover_text("Where videos from websites go (Add link)");
                let default = ytdlp::default_dir().display().to_string();
                path_field(ui, &mut s.download_dir, &default, true);
                ui.end_row();
            }

        });
    }

    /// Sets up MatAnyone 2 (carrying on from where it got to), adding TensorRT with `tensorrt`.
    fn start_setup(&mut self, kind: SetupKind) {
        if self.setup.is_some() {
            return;
        }
        self.setup_failure = None;
        let command = match kind {
            SetupKind::GpuRuntime => crate::fetch_gpu_runtime_command(),
            SetupKind::WarmUp => std::env::current_exe()
                .map(|exe| {
                    let mut c = Command::new(exe);
                    c.arg("warm-up");
                    c
                })
                .map_err(anyhow::Error::from),
            _ => ma2::setup_command(None),
        };
        let mut command = match command {
            Ok(c) => c,
            Err(e) => {
                self.message = Some((format!("{e:#}"), true));
                return;
            }
        };
        cameo_core::no_console(&mut command);
        if kind == SetupKind::Ma2Tensorrt {
            command.env("CAMEO_SETUP_TENSORRT", "1");
        }
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.message = Some((format!("Couldn't start the setup: {e}"), true));
                return;
            }
        };
        let lines = Arc::new(Mutex::new(Vec::new()));
        let out: [Box<dyn std::io::Read + Send>; 2] =
            [Box::new(child.stdout.take().unwrap()), Box::new(child.stderr.take().unwrap())];
        for pipe in out {
            let lines = lines.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    lines.lock().unwrap().push(line);
                }
            });
        }
        self.message = None;
        self.setup = Some(Setup {
            kind,
            child,
            lines,
            started: Instant::now(),
            measure: getting_ready::measure(kind),
            cancelled: false,
        });
    }

    /// Asks where to save `video` with its background removed, and starts on it.
    fn start_render(&mut self, video: &Path) {
        let stem = video.file_stem().unwrap_or_default().to_string_lossy();
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save with a transparent background")
            .set_file_name(format!("{stem} (transparent).webm"))
            .add_filter("WebM: small, plays in browsers and OBS", &["webm"])
            .add_filter("MOV (ProRes 4444): large, for video editors", &["mov"]);
        if let Some(dir) = video.parent() {
            dialog = dialog.set_directory(dir);
        }
        let Some(mut output) = dialog.save_file() else { return };
        if !output.extension().is_some_and(|e| e.eq_ignore_ascii_case("webm") || e.eq_ignore_ascii_case("mov")) {
            output.set_extension("webm");
        }
        // It matters with the settings shown here.
        self.save();
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => {
                self.message = Some((format!("Couldn't find cameo: {e}"), true));
                return;
            }
        };
        let mut command = Command::new(exe);
        command.arg("render").arg(video).arg("-o").arg(&output).arg("--progress");
        self.start_job(command, vec![video.to_path_buf()], Some(output));
    }

    /// Mattes `entries` (a video or folder of the playlist) with MatAnyone 2 ahead of time.
    fn start_prepare(&mut self, entries: Vec<PathBuf>) {
        self.save();
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => {
                self.message = Some((format!("Couldn't find cameo: {e}"), true));
                return;
            }
        };
        let mut command = Command::new(exe);
        command.arg("prepare").args(&entries).arg("--progress");
        self.start_job(command, entries, None);
        let matte = self.matte_of();
        if let Some(render) = &mut self.render {
            render.matte = Some(matte);
        }
    }

    /// Runs `command` (render or prepare), following its progress.
    fn start_job(&mut self, mut command: Command, entries: Vec<PathBuf>, output: Option<PathBuf>) {
        // Log to the pipe, to show what went wrong, rather than to cameo.log and a dialog.
        command.env_remove("CAMEO_GUI").env("RUST_LOG", "info,ort=warn");
        cameo_core::no_console(&mut command);
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.message = Some((format!("Couldn't start cameo: {e}"), true));
                return;
            }
        };
        let progress = Arc::new(Mutex::new([0; 4]));
        let lines = Arc::new(Mutex::new(Vec::new()));
        let (stdout, stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
        let p = progress.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let (at, rest) = match line.split_once(' ') {
                    Some(("progress", rest)) => (0, rest),
                    Some(("video", rest)) => (2, rest),
                    _ => continue,
                };
                let mut words = rest.split(' ').map(str::parse::<u64>);
                if let (Some(Ok(a)), Some(Ok(b))) = (words.next(), words.next()) {
                    let mut p = p.lock().unwrap();
                    p[at] = a;
                    p[at + 1] = b;
                    if at == 2 {
                        // A new video: its frames from 0.
                        p[0] = 0;
                        p[1] = 0;
                    }
                }
            }
        });
        let l = lines.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                l.lock().unwrap().push(line);
            }
        });
        self.message = None;
        self.saved_video = None;
        self.render = Some(Render { child, output, entries, progress, lines, cancelled: false, matte: None });
    }

    /// Notices when saving ends.
    fn poll_render(&mut self) {
        let Some(render) = &mut self.render else { return };
        let status = match render.child.try_wait() {
            Ok(None) => return,
            Ok(Some(status)) => Some(status),
            Err(_) => None,
        };
        std::thread::sleep(Duration::from_millis(100));
        let lines = render.lines.lock().unwrap().join("\n");
        let _ = std::fs::write(render_log(), &lines);
        let ok = status.is_some_and(|s| s.success());
        if let Some(output) = &render.output
            && (render.cancelled || !ok)
        {
            remove_output(output);
        }
        // Its last error line says what went wrong.
        let why = lines.lines().rev().find(|l| l.contains("ERROR") || l.starts_with("Error")).unwrap_or("");
        let why = why.split_once("] ").map_or(why, |(_, w)| w);
        self.message = match &render.output {
            _ if render.cancelled => None,
            Some(output) if ok => {
                self.saved_video = Some(output.clone());
                let name = output.file_name().unwrap_or_default().to_string_lossy();
                Some((format!("Saved {name}."), false))
            }
            Some(_) => {
                Some((format!("Saving failed: {why} (see {})", settings::outside(&render_log()).display()), true))
            }
            None if ok => Some(("Matted ahead: it plays without buffering now.".into(), false)),
            None => Some((
                format!("Matting ahead failed: {why} (see {})", settings::outside(&render_log()).display()),
                true,
            )),
        };
        self.cache_usage = buffered::housekeeping::usage(&cache_root(&self.settings));
        self.unused_of = None;
        self.render = None;
        self.status.refresh();
    }

    /// Saving's progress, with Cancel; or the button to show what was saved.
    fn render_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(render) = &mut self.render {
            ui.horizontal(|ui| {
                let [n, total, item, items] = *render.progress.lock().unwrap();
                let what = match &render.output {
                    Some(output) => format!("Saving {}…", output.file_name().unwrap_or_default().to_string_lossy()),
                    None if items > 1 => format!("Matting ahead, video {item} of {items}…"),
                    None => match render.entries.first().and_then(|e| e.file_name()) {
                        Some(name) => format!("Matting {} ahead…", name.to_string_lossy()),
                        None => "Matting ahead…".to_string(),
                    },
                };
                let bar = if total > 0 {
                    let f = (n as f32 / total as f32).min(1.0);
                    egui::ProgressBar::new(f).text(format!("{what} {:.0}%", f * 100.0))
                } else if n > 0 {
                    egui::ProgressBar::new(0.0).text(format!("{what} {n} frames")).animate(true)
                } else {
                    egui::ProgressBar::new(0.0).text(format!("{what} starting MatAnyone 2")).animate(true)
                };
                ui.add(bar.desired_width(ui.available_width() - 70.0));
                if ui.button("Cancel").clicked() {
                    render.cancelled = true;
                    kill_tree(&mut render.child);
                }
            });
        } else if let Some(path) = self.saved_video.clone()
            && ui.button("Show in folder").clicked()
        {
            show_in_folder(&path);
        }
    }

    /// Typing in an address to download from, getting yt-dlp first, or the download's
    /// progress.
    fn web_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(download) = &self.download {
            ui.horizontal(|ui| {
                let (fraction, part) = download.progress();
                let what = match part {
                    0 | 1 => "Downloading the video…",
                    2 => "Downloading its sound…",
                    _ => "Downloading…",
                };
                let bar = match fraction {
                    Some(f) => egui::ProgressBar::new(f).text(format!("{what} {:.0}%", f * 100.0)),
                    None => egui::ProgressBar::new(0.0).text(what).animate(true),
                };
                ui.add(bar.desired_width(ui.available_width() - 70.0));
                if ui.button("Cancel").clicked() {
                    download.cancel();
                }
            });
            return;
        }
        if self.web.is_none() {
            return;
        }
        if let Some((status, _)) = &self.fetching {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(status.lock().unwrap().as_str());
            });
            return;
        }
        let missing = ytdlp::missing();
        let mut close = false;
        if !missing.is_empty() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                let what = missing.join(" and ");
                let mb = missing.iter().map(|m| if *m == "Deno" { 40 } else { 35 }).sum::<u32>();
                ui.add(
                    egui::Label::new(format!(
                        "Downloading from websites uses yt-dlp, with Deno for YouTube: free programs that \
                         aren't part of Cameo. This computer doesn't have {what}. Cameo can get {} from \
                         {} GitHub releases (about {mb} MB) and keep them up to date.",
                        if missing.len() > 1 { "them" } else { "it" },
                        if missing.len() > 1 { "their" } else { "its" },
                    ))
                    .wrap(),
                );
                ui.horizontal(|ui| {
                    if ytdlp::can_fetch() {
                        if ui.button(format!("Get {what}")).clicked() {
                            let status = Arc::new(Mutex::new(String::from("Starting…")));
                            let s = status.clone();
                            let ctx = ui.ctx().clone();
                            let thread = std::thread::spawn(move || {
                                let result = ytdlp::fetch(&|what| {
                                    *s.lock().unwrap() = what.to_string();
                                    ctx.request_repaint();
                                });
                                ctx.request_repaint();
                                result
                            });
                            self.fetching = Some((status, thread));
                        }
                    } else {
                        ui.label(format!("Install {what} (there's no build of it for this computer to get)."));
                    }
                    close = ui.button("Not now").clicked();
                });
            });
        } else {
            let url = self.web.as_mut().unwrap();
            let ok = ytdlp::is_url(url);
            let mut start = false;
            let focus = std::mem::take(&mut self.web_focus);
            // Right to left, so the address gets what room the buttons leave.
            let row = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
            ui.allocate_ui_with_layout(row, egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui.small_button("🗙").on_hover_text("Close").clicked();
                start = ui.add_enabled(ok, egui::Button::new("Download")).clicked();
                let edit = ui.add(
                    egui::TextEdit::singleline(url)
                        .hint_text("Paste a link: YouTube, Vimeo, and many more")
                        .desired_width(ui.available_width()),
                );
                if focus {
                    edit.request_focus();
                }
                start |= ok && edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            });
            let dir = self.settings.download_dir.clone().unwrap_or_else(ytdlp::default_dir);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!(
                        "Saved (at most 1080p) in {}. Only download videos you have the right to.",
                        dir.display()
                    ))
                    .weak()
                    .small(),
                )
                .wrap(),
            );
            if start {
                match ytdlp::locate() {
                    Some(tools) => {
                        let url = url.clone();
                        self.download = Some(ytdlp::Download::start(tools, &url, dir, true));
                        self.message = None;
                        close = true;
                    }
                    None => self.message = Some(("yt-dlp has gone missing; open this again to get it.".into(), true)),
                }
            }
        }
        if close {
            self.web = None;
        }
    }

    /// Adds what's been downloaded, and notices when downloading (or getting yt-dlp) ends.
    fn poll_download(&mut self, ctx: &egui::Context) {
        if let Some((_, thread)) = &self.fetching
            && thread.is_finished()
        {
            let (_, thread) = self.fetching.take().unwrap();
            match thread.join().unwrap_or_else(|_| Err(anyhow::anyhow!("it stopped unexpectedly"))) {
                Ok(()) => self.web_focus = true,
                Err(e) => {
                    self.message = Some((format!("Couldn't get yt-dlp: {e:#}"), true));
                    self.web = None;
                }
            }
        }
        let Some(download) = &mut self.download else { return };
        ctx.request_repaint_after(Duration::from_millis(250));
        let files = download.take_files();
        let finished = download.finished();
        let result = finished.then(|| (download.cancelled(), download.result()));
        if !files.is_empty() {
            self.add(files);
            self.selected = self.settings.playlist.len().checked_sub(1);
        }
        let Some((cancelled, result)) = result else { return };
        self.download = None;
        self.message = match result {
            _ if cancelled => None,
            Ok(()) => Some(("Downloaded: it's at the end of the list.".into(), false)),
            Err(e) => Some((format!("Couldn't download it: {e:#}"), true)),
        };
    }

    /// Notices when the setup ends.
    fn poll_setup(&mut self) {
        let Some(setup) = &mut self.setup else { return };
        let status = match setup.child.try_wait() {
            Ok(None) => return,
            Ok(Some(status)) => Some(status),
            Err(_) => None,
        };
        // Give the readers a moment to get the last lines.
        std::thread::sleep(Duration::from_millis(100));
        let lines = setup.lines.lock().unwrap().join("\n");
        let kind = setup.kind;
        let _ = std::fs::write(kind.log(), &lines);
        let ok = status.is_some_and(|s| s.success());
        let cancelled = setup.cancelled;
        let done = |kind: SetupKind| match kind {
            SetupKind::Ma2Tensorrt => {
                "TensorRT is added: for each new video size, it builds what it needs in the background for a few minutes, then plays fastest."
            }
            SetupKind::Matanyone2 => "MatAnyone 2 is set up.",
            SetupKind::GpuRuntime => "The NVIDIA libraries are in place: Automatic now uses TensorRT (or CUDA).",
            SetupKind::WarmUp => "TensorRT is ready: 1080p and 720p videos start straight away.",
        };
        let not_started = || {
            let rest: Vec<_> = self.setup_queue.iter().map(|k| k.title()).collect();
            if rest.is_empty() { String::new() } else { format!(" Not started: {}.", rest.join(", ")) }
        };
        if cancelled {
            self.message =
                Some((format!("Stopped. Starting it again carries on from where it got to.{}", not_started()), false));
        }
        self.setup = None;
        // Look again at what it has.
        self.speedups = None;
        self.gpu_runtime_missing = None;
        if ok && !cancelled {
            self.setup_done.push(kind);
            if kind == SetupKind::GpuRuntime && crate::warm_up_wanted() {
                self.setup_queue.push_front(SetupKind::WarmUp);
            }
            self.start_queued_setup();
            if !self.getting_ready() {
                let titles: Vec<_> = self.setup_done.iter().map(|k| k.title()).collect();
                let text = match titles.as_slice() {
                    [_] => done(kind).to_string(),
                    [rest @ .., last] => format!("Everything is ready: {} and {last}.", rest.join(", ")),
                    [] => String::new(),
                };
                self.message = Some((text, false));
                self.setup_done.clear();
            }
        } else {
            if !cancelled {
                self.setup_failed(kind, &lines);
            }
            self.setup_queue.clear();
            self.setup_done.clear();
        }
    }

    /// Setting up MatAnyone 2, or that it's ready.
    fn ma2_setup_ui(&mut self, ui: &mut egui::Ui) {
        if self.getting(&[SetupKind::Matanyone2, SetupKind::Ma2Tensorrt]) {
            ui.label(
                egui::RichText::new("Setting up MatAnyone 2: see Getting ready, above the videos.").weak().small(),
            );
            return;
        }
        // Not while another setup runs.
        let idle = !self.getting_ready();
        let s = &self.settings;
        if let Some(env) = ma2::locate(s.ma2_python.as_deref(), s.ma2_source.as_deref()) {
            let ours = s.ma2_python.is_none();
            let speedups = self.speedups_of(&env.python);
            let (text, where_) = match ma2::find_dir() {
                Some(dir) if ours => ("✔ MatAnyone 2 is set up".to_string(), dir.display().to_string()),
                _ => (format!("✔ Using {}", env.python.display()), env.python.display().to_string()),
            };
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(egui::RichText::new(format!("{text} · {}", speedups.describe())).weak().small()).truncate())
                    .on_hover_text(format!(
                        "In {where_}.\nfastest (TensorRT) and fast (compiled) get ready for each new video size the first time, which takes a minute or two."
                    ));
            });
            if ours && speedups.cuda && !speedups.tensorrt && !cfg!(target_os = "macos") {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(idle, egui::Button::new("Add TensorRT"))
                        .on_hover_text(
                            "Downloads NVIDIA TensorRT (about 3 GB) so MatAnyone 2 runs fastest: about a third faster than compiled. \
                             The first video of each size takes a minute or two to get ready; after that it starts in seconds.",
                        )
                        .clicked()
                    {
                        self.start_setup(SetupKind::Ma2Tensorrt);
                    }
                    ui.label(egui::RichText::new("about 3 GB, for the most speed").weak().small());
                });
            }
            return;
        }
        ui.horizontal(|ui| {
            let button = ui.add_enabled(idle, egui::Button::new("Set up MatAnyone 2")).on_hover_text(format!(
                "Downloads Python, PyTorch, MatAnyone 2 and its weights (about 6 GB) into {}. \
                 MatAnyone 2 is for non-commercial use only (NTU S-Lab License 1.0).",
                ma2::default_dir().display()
            ));
            ui.label(egui::RichText::new("Not set up yet (about 6 GB); until then RVM plays instead.").weak().small());
            if button.clicked() {
                self.start_setup(SetupKind::Matanyone2);
            }
        });
    }

    /// The next of the setups waiting, unless one's running.
    fn start_queued_setup(&mut self) {
        if self.setup.is_none()
            && let Some(kind) = self.setup_queue.pop_front()
        {
            self.start_setup(kind);
        }
    }

    /// Getting the NVIDIA libraries RVM's CUDA and TensorRT need, if they're missing.
    fn gpu_runtime_ui(&mut self, ui: &mut egui::Ui) {
        if self.getting(&[SetupKind::GpuRuntime, SetupKind::WarmUp]) {
            ui.label(
                egui::RichText::new("Getting RVM ready for NVIDIA: see Getting ready, above the videos.")
                    .weak()
                    .small(),
            );
            return;
        }
        if !*self.gpu_runtime_missing.get_or_insert_with(crate::gpu_runtime_missing)
            || !matches!(self.settings.accel, Accel::Auto | Accel::Cuda | Accel::Tensorrt)
        {
            return;
        }
        ui.horizontal(|ui| {
            let button = ui
                .add_enabled(!self.getting_ready(), egui::Button::new("Get NVIDIA libraries"))
                .on_hover_text(format!(
                    "Downloads NVIDIA's CUDA, cuDNN and TensorRT libraries (about 2.8 GB) from pypi.org and \
                     pypi.nvidia.com into {}, so RVM runs on CUDA or TensorRT: several times faster than DirectML \
                     with the models made for 1080p and 720p. NVIDIA's licenses apply to them.",
                    crate::gpu_runtime_default_dir().display()
                ));
            ui.label(egui::RichText::new("about 2.8 GB; until then DirectML plays").weak().small());
            if button.clicked() {
                self.start_setup(SetupKind::GpuRuntime);
            }
        });
    }

    /// What `python`'s environment has to run MatAnyone 2 faster with (looked at once).
    fn speedups_of(&mut self, python: &Path) -> ma2::Speedups {
        match &self.speedups {
            Some((p, s)) if p == python => *s,
            _ => {
                let s = ma2::Speedups::of(python);
                self.speedups = Some((python.to_path_buf(), s));
                s
            }
        }
    }

    /// The options in a line, for when they're folded away.
    fn summary(&mut self) -> String {
        let s = &self.settings;
        let mut parts = vec![match s.matte {
            MatteKind::Rvm => "RVM".to_string(),
            MatteKind::Matanyone2 => format!("MatAnyone 2 at {} px", s.ma2_size),
            MatteKind::Chroma => "Green screen".into(),
            MatteKind::None => "No matting".into(),
        }];
        if s.matte == MatteKind::Matanyone2 {
            let (python, source) = (s.ma2_python.clone(), s.ma2_source.clone());
            match ma2::locate(python.as_deref(), source.as_deref()) {
                Some(env) => parts.push(self.speedups_of(&env.python).describe().to_string()),
                None => parts.push("not set up".into()),
            }
        }
        let s = &self.settings;
        parts.push(format!("size {:.2}×", s.scale));
        parts.push(if s.muted { "muted".into() } else { format!("volume {:.0}%", s.volume * 100.0) });
        if s.looping {
            parts.push("looping".into());
        }
        parts.join(" · ")
    }

    fn matting_ui(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.settings;
        egui::Grid::new("matting").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Method");
            let label = |k: MatteKind| match k {
                MatteKind::Rvm => "RVM (fast)",
                MatteKind::Matanyone2 => "MatAnyone 2 (best edges)",
                MatteKind::Chroma => "Green screen",
                MatteKind::None => "None (the video's alpha)",
            };
            egui::ComboBox::from_id_salt("matte").selected_text(label(s.matte)).width(200.0).show_ui(ui, |ui| {
                for k in [MatteKind::Rvm, MatteKind::Matanyone2, MatteKind::Chroma, MatteKind::None] {
                    ui.selectable_value(&mut s.matte, k, label(k));
                }
            })
            .response
            .on_hover_text("Videos that already have transparency (ones saved with Save transparent…) play as they are, without matting.");
            ui.end_row();
            if s.matte == MatteKind::Matanyone2 {
                ui.label("Detail");
                ui.add(egui::Slider::new(&mut s.ma2_size, 360..=1080).step_by(60.0).suffix(" px")).on_hover_text(
                    "Shorter side of the frames MatAnyone 2 sees. 720 is nearly as sharp as 1080 at more than twice the speed. See the README's \"Speed and quality\" for everything that trades one for the other.",
                );
                ui.end_row();
            }
            if s.matte != MatteKind::None {
                ui.label("Edges");
                percent_slider(ui, &mut s.edge_softness, -1.0..=1.0).on_hover_text(
                    "Below 0 makes the subject's outline crisper, above 0 softer. On screen (and in screengrabs); saved videos keep the matte as it is.",
                );
                ui.end_row();
            }
            if s.matte == MatteKind::Matanyone2 {
                ui.label("Ahead");
                ui.checkbox(&mut s.ma2_ahead, "Always matte ahead").on_hover_text(
                    "Mattes the playlist's videos with MatAnyone 2 whenever nothing's playing (or what plays is \
                     matted already), so they play without \
                     waiting to buffer. It uses the graphics card meanwhile, and the matte cache's space (Advanced).",
                );
                ui.end_row();
                ui.label("Edge clean-up");
                percent_slider(ui, &mut s.edge_cleanup, 0.0..=1.0).on_hover_text(
                    "How much of the background's colour to take out of hair and other soft edges. Lower it if edges look too dark or smudged.",
                );
                ui.end_row();
            }
        });
        if self.settings.matte == MatteKind::Matanyone2 {
            ui.add_space(4.0);
            self.ma2_setup_ui(ui);
        }
        if self.settings.matte == MatteKind::Rvm {
            ui.add_space(4.0);
            self.gpu_runtime_ui(ui);
        }
    }

    /// What most people never need to change.
    fn advanced_ui(&mut self, ui: &mut egui::Ui) {
        let unused = self.unused_cache();
        let s = &mut self.settings;
        egui::Grid::new("advanced").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Opacity");
            ui.add(egui::Slider::new(&mut s.opacity, 0.1..=1.0));
            ui.end_row();

            ui.label("Sharpen");
            ui.add(
                egui::Slider::new(&mut s.sharpen, 0.0..=1.0)
                    .custom_formatter(|v, _| if v <= 0.0 { "off".into() } else { format!("{:.0}%", v * 100.0) })
                    .custom_parser(|t| {
                        let t = t.trim().trim_end_matches('%').trim();
                        if t.eq_ignore_ascii_case("off") { Some(0.0) } else { t.parse::<f64>().ok().map(|v| v / 100.0) }
                    }),
            )
            .on_hover_text(
                "Sharpens the picture as it's drawn, after it's scaled to the overlay's size (contrast adaptive \
                 sharpening, as in AMD's CAS), crisping up a video played larger or smaller than it is. It holds back \
                 where there's contrast already, so even 100% (as ticking it in the setup guide sets) stays subtle. Only the colour, not the subject's outline. From the next video that starts.",
            );
            ui.end_row();

            ui.label("Clicks");
            ui.checkbox(&mut s.click_through, "Pass through around the subject");
            ui.end_row();

            ui.label("Hotkey");
            ui.add(egui::TextEdit::singleline(&mut s.hotkey).desired_width(140.0).hint_text("none"))
                .on_hover_text("Focuses the overlay for its keyboard controls, e.g. ctrl+alt+C or ctrl+shift+F9");
            ui.end_row();

            ui.label("RVM model");
            ui.horizontal(|ui| {
                let current = s.model.file_name().map_or_else(String::new, |n| n.to_string_lossy().into());
                egui::ComboBox::from_id_salt("model").selected_text(current).width(200.0).show_ui(ui, |ui| {
                    for m in models() {
                        let name = m.file_name().unwrap_or_default().to_string_lossy().to_string();
                        ui.selectable_value(&mut s.model, m, name);
                    }
                });
                if ui.button("…").on_hover_text("Choose an RVM .onnx file").clicked()
                    && let Some(f) = rfd::FileDialog::new().add_filter("ONNX model", &["onnx"]).pick_file()
                {
                    s.model = f;
                }
            });
            ui.end_row();

            ui.label("Accelerator");
            let text = accel_name(s.accel);
            egui::ComboBox::from_id_salt("accel")
                .selected_text(text)
                .show_ui(ui, |ui| {
                    for a in ACCELS {
                        ui.selectable_value(&mut s.accel, a, accel_name(a));
                    }
                })
                .response
                .on_hover_text("For RVM (with MatAnyone 2, RVM finds the subject; MatAnyone 2 itself runs in PyTorch)");
            ui.end_row();
            if s.accel == Accel::Tensorrt && !made_for_one_size(&s.model) {
                ui.label("");
                ui.label(
                    egui::RichText::new("TensorRT needs a model made for one resolution: cameo has ones for 1080p and 720p videos (scripts/prepare_model.py makes others).")
                        .weak()
                        .small(),
                );
                ui.end_row();
            }

            ui.label("MA2 Python");
            path_field(ui, &mut s.ma2_python, "the one set up (automatic)", false);
            ui.end_row();
            ui.label("MA2 source");
            path_field(ui, &mut s.ma2_source, "the one set up (automatic)", true);
            ui.end_row();
            ui.label("50/60 fps videos");
            ui.checkbox(&mut s.ma2_half_rate, "Matte at half the frame rate").on_hover_text(
                "MatAnyone 2 mattes every other frame, and the frames between get the average of the mattes either side. \
                 About 1.6 times as fast, so long 60 fps videos start much sooner; edges can look a little doubled in fast \
                 movement. Videos of 30 fps or less aren't affected. Matted again if they were matted the other way.",
            );
            ui.end_row();
            ui.label("MA2 memory");
            ui.horizontal(|ui| {
                let tip = "How MatAnyone 2 remembers the subject: from the frame where it started matting, and the \
                           latest few others. By default 15 frames, one every 10, which reaches back about 5 seconds at \
                           25-30 fps: if a face is covered for longer than that, it can drop out until matting starts \
                           again. More frames, or further apart, reach further back; fewer is faster (5, one every 5, \
                           MatAnyone 2's own, by about a fifth). Videos are matted again with new \
                           settings. See the README's \"Speed and quality\".";
                ui.add(egui::DragValue::new(&mut s.ma2_memory_frames).range(2..=50).suffix(" frames"))
                    .on_hover_text(tip);
                ui.label("one every");
                ui.add(egui::DragValue::new(&mut s.ma2_memory_every).range(1..=50)).on_hover_text(tip);
                let defaults = Settings::default();
                let default = (defaults.ma2_memory_frames, defaults.ma2_memory_every);
                if (s.ma2_memory_frames, s.ma2_memory_every) != default && ui.small_button("Default").clicked() {
                    (s.ma2_memory_frames, s.ma2_memory_every) = default;
                }
            });
            ui.end_row();
            ui.label("");
            ui.checkbox(&mut s.ma2_recover, "Recover with RVM").on_hover_text(
                "RVM watches every third frame too, and when MatAnyone 2 loses part of the subject RVM still sees (a \
                 face, after something passed in front of it), MatAnyone 2 starts again from there with RVM's mask, as \
                 after a seek. A little slower; someone else coming into view next to the subject can start it too. \
                 Videos are matted again with it on.",
            );
            ui.end_row();
            ui.label("Matting ahead");
            ui.horizontal(|ui| {
                let mut capped = s.buffer_max.is_some();
                let tip = "By default, when matting is slower than the video, Cameo mattes far enough ahead to play to \
                           the end without stopping, which for a long video can take minutes. With a limit, it starts \
                           after at most that long, and stops to matte ahead again when it runs out.";
                if ui.checkbox(&mut capped, "Wait at most").on_hover_text(tip).changed() {
                    s.buffer_max = capped.then_some(30.0);
                }
                if let Some(b) = &mut s.buffer_max {
                    ui.add(egui::Slider::new(b, 5.0..=300.0).logarithmic(true).suffix(" s").fixed_decimals(0))
                        .on_hover_text(tip);
                }
            });
            ui.end_row();

            ui.label("Matte cache");
            ui.horizontal(|ui| {
                let (bytes, videos) = self.cache_usage;
                ui.label(format!("{} for {videos} video{}", gigabytes(bytes), if videos == 1 { "" } else { "s" }))
                    .on_hover_text(format!(
                        "MatAnyone 2's mattes, kept so videos play again without waiting. In {}",
                        cache_root(s).display()
                    ));
                if ui.add_enabled(videos > 0, egui::Button::new("Clear").small()).clicked() {
                    let busy = buffered::housekeeping::clear(&cache_root(s));
                    if busy > 0 {
                        self.message = Some(("The video that's playing keeps its cache.".into(), false));
                    }
                    self.cache_usage = buffered::housekeeping::usage(&cache_root(s));
                    self.unused_of = None;
                }
            });
            ui.end_row();
            let (unused, folders) = unused;
            if folders > 0 {
                ui.label("");
                ui.horizontal(|ui| {
                    let tip = "Mattes made with other MatAnyone 2 settings (its quality, half rate, memory or \
                               Recover with RVM). Playing with the settings now doesn't use them; they're used again \
                               only if you change back.";
                    ui.label(format!("{} of it made with other settings", gigabytes(unused))).on_hover_text(tip);
                    if ui.small_button("Delete").on_hover_text(tip).clicked() {
                        let busy = buffered::housekeeping::delete_unused(&cache_root(s), &s.ma2_wanted());
                        if busy > 0 {
                            self.message = Some(("The video that's playing keeps its cache.".into(), false));
                        }
                        self.cache_usage = buffered::housekeeping::usage(&cache_root(s));
                        self.unused_of = None;
                    }
                });
                ui.end_row();
            }
            ui.label("Keep up to");
            cache_limit(ui, &mut s.cache_limit_gb);
            ui.end_row();
            ui.label("Cache folder");
            path_field(ui, &mut s.cache_dir, "automatic", true);
            ui.end_row();
        });
    }

    /// Play, stop, the menus button, and the last message.
    /// The About window, while it's open.
    fn poll_update(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.update_check else { return };
        match rx.try_recv() {
            Ok(latest) => {
                self.latest = latest;
                self.update_check = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(500)),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.update_check = None,
        }
    }

    /// A newer release, if there is one (and the user hasn't skipped it).
    fn newer_release(&self) -> Option<&str> {
        self.latest
            .as_deref()
            .filter(|v| update::is_newer(v, env!("CARGO_PKG_VERSION")))
            .filter(|v| self.settings.skipped_update.as_deref() != Some(*v))
    }

    fn update_ui(&mut self, ui: &mut egui::Ui) {
        let Some(version) = self.newer_release().map(str::to_string) else { return };
        egui::Frame::group(ui.style()).fill(ui.visuals().faint_bg_color).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Cameo {version} is out (you have {}).", env!("CARGO_PKG_VERSION")));
                ui.hyperlink_to("See what's new and download", format!("{}/tag/v{version}", update::RELEASES));
                if ui.small_button("Skip this version").clicked() {
                    self.settings.skipped_update = Some(version.clone());
                }
            });
        });
        ui.add_space(4.0);
    }

    fn about_ui(&mut self, ctx: &egui::Context) {
        // Removing MatAnyone 2 ended?
        if self.about.removing.as_ref().is_some_and(|r| r.is_finished()) {
            let result = self.about.removing.take().unwrap().join();
            self.message = Some(match result {
                Ok(Ok(())) => ("MatAnyone 2 is removed. Set it up again any time from Matting.".into(), false),
                Ok(Err(e)) => {
                    (format!("Couldn't remove all of MatAnyone 2: {e}. Close anything using it and try again."), true)
                }
                Err(_) => ("Removing MatAnyone 2 failed.".into(), true),
            });
            self.speedups = None;
            *self.about.ma2_size.lock().unwrap() = None;
            self.about.sizing = false;
        }
        let mut open = self.about.open;
        if !open {
            return;
        }
        let mut start_guide = false;
        let ours = ma2::own_dir().filter(|_| self.settings.ma2_python.is_none());
        if let Some(dir) = ours.clone()
            && !self.about.sizing
        {
            self.about.sizing = true;
            let size = self.about.ma2_size.clone();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                *size.lock().unwrap() = Some(dir_size(&dir));
                ctx.request_repaint();
            });
        }
        egui::Window::new("About Cameo")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.heading(format!("Cameo {}", env!("CARGO_PKG_VERSION")));
                ui.label("Plays videos as an overlay on your desktop, with the background taken out.");
                ui.hyperlink_to("github.com/evulnet/cameo", "https://github.com/evulnet/cameo");
                ui.label(egui::RichText::new("Free software, under the GNU GPL 3.0 or later.").small());
                if ui.button("Setup guide…").on_hover_text("Choose the matting and get what it needs, again").clicked() {
                    start_guide = true;
                }
                // The Store keeps its version up to date.
                if !cfg!(feature = "store") {
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut self.settings.check_updates, "Tell me about new versions")
                        .on_hover_text("When the launcher opens, ask GitHub which release is the newest")
                        .changed()
                        && self.settings.check_updates
                    {
                        self.update_check = Some(update::check());
                    }
                    match (&self.update_check, &self.latest) {
                        (Some(_), _) => {
                            ui.weak("Checking...");
                        }
                        (None, Some(v)) if !update::is_newer(v, env!("CARGO_PKG_VERSION")) => {
                            ui.weak("This is the newest.");
                        }
                        (None, Some(v)) => {
                            ui.hyperlink_to(format!("Cameo {v} is out"), format!("{}/tag/v{v}", update::RELEASES));
                        }
                        (None, None) if self.settings.check_updates => {
                            ui.weak("Couldn't find out.");
                        }
                        _ => {}
                    }
                });
                }
                ui.add_space(6.0);
                ui.strong("Made with");
                egui::Grid::new("licenses").num_columns(2).spacing([12.0, 2.0]).show(ui, |ui| {
                    for (what, license) in [
                        ("MatAnyone 2", "NTU S-Lab License 1.0: non-commercial use only"),
                        ("Robust Video Matting", "GPL-3.0"),
                        ("FFmpeg", "LGPL or GPL, as it was built"),
                        ("PyTorch", "BSD-3-Clause"),
                        ("ONNX Runtime", "MIT"),
                        ("egui, wgpu, winit", "MIT or Apache 2.0"),
                        ("Sample video, by Uprising Man", "CC0 (public domain)"),
                    ] {
                        ui.label(egui::RichText::new(what).small());
                        ui.label(egui::RichText::new(license).small().weak());
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
                ui.strong("Bug reports");
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button("Copy diagnostics")
                        .on_hover_text("Versions, the GPU, how matting runs, the settings that matter and the end of the log, for a bug report")
                        .clicked()
                    {
                        let report = crate::diagnostics::report(&self.settings, &self.about.gpus, &self.settings.playlist);
                        ui.ctx().copy_text(report);
                        self.message = Some(("Diagnostics copied.".into(), false));
                    }
                    if ui.button("Settings and logs folder").clicked() {
                        show_in_folder(&settings::path());
                    }
                });
                ui.add_space(6.0);
                ui.strong("Free up space");
                egui::Grid::new("space").num_columns(3).spacing([12.0, 6.0]).show(ui, |ui| {
                    let (bytes, videos) = self.cache_usage;
                    ui.label("Matte cache");
                    ui.label(format!("{} for {videos} video{}", gigabytes(bytes), if videos == 1 { "" } else { "s" }));
                    if ui
                        .add_enabled(videos > 0, egui::Button::new("Clear"))
                        .on_hover_text("Videos matted ahead (or played) with MatAnyone 2 have to be matted again")
                        .clicked()
                    {
                        let busy = buffered::housekeeping::clear(&cache_root(&self.settings));
                        if busy > 0 {
                            self.message = Some(("The video that's playing keeps its cache.".into(), false));
                        }
                        self.cache_usage = buffered::housekeeping::usage(&cache_root(&self.settings));
                self.unused_of = None;
                        self.status.refresh();
                    }
                    ui.end_row();
                    ui.label("MatAnyone 2");
                    match (&ours, *self.about.ma2_size.lock().unwrap()) {
                        _ if self.about.removing.is_some() => {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label("Removing…");
                            });
                        }
                        (None, _) => {
                            let text = if self.settings.ma2_python.is_some() { "Your own Python environment" } else { "Not set up" };
                            ui.label(egui::RichText::new(text).weak());
                        }
                        (Some(_), size) => {
                            ui.label(size.map_or("…".to_string(), gigabytes));
                        }
                    }
                    if let Some(dir) = ours.clone().filter(|_| self.about.removing.is_none()) {
                        let busy = self.child.is_some() || self.setup.is_some() || self.render.is_some();
                        let remove = ui
                            .add_enabled(!busy, egui::Button::new("Remove"))
                            .on_hover_text(format!("Deletes {} (Python, PyTorch, MatAnyone 2 and its weights). RVM plays instead until it's set up again.", dir.display()))
                            .on_disabled_hover_text("Not while playing, setting up, saving or matting ahead");
                        if remove.clicked()
                            && rfd::MessageDialog::new()
                                .set_title("Remove MatAnyone 2?")
                                .set_description("This deletes MatAnyone 2's environment. Set it up again from Matting any time (another download of about 6 GB).")
                                .set_buttons(rfd::MessageButtons::YesNo)
                                .show()
                                == rfd::MessageDialogResult::Yes
                        {
                            self.about.removing = Some(std::thread::spawn(move || ma2::remove(&dir)));
                        }
                    }
                    ui.end_row();
                });
                ui.label(
                    egui::RichText::new(
                        "To remove Cameo itself: remove it from the menus (Windows), then delete its folder and the settings folder.",
                    )
                    .small()
                    .weak(),
                );
            });
        self.about.open = open && !start_guide;
        if start_guide {
            self.guide = Some(guide::Guide::new(
                self.settings.matte,
                self.settings.playlist.is_empty(),
                self.settings.sharpen > 0.0,
            ));
        }
        if !open {
            // Worked out again next time.
            self.about.sizing = false;
        }
        if self.about.removing.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }

    fn actions_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let playing = self.child.is_some();
            let can_play = playing || !self.settings.playlist.is_empty();
            let label = if playing { "■  Stop" } else { "▶  Play" };
            let button = egui::Button::new(egui::RichText::new(label).size(18.0)).min_size([110.0, 34.0].into());
            if ui.add_enabled(can_play, button).clicked() {
                if playing {
                    self.stop();
                    self.reload();
                    self.message = None;
                } else {
                    self.play();
                }
            }
            if !playing {
                let button = egui::Button::new(egui::RichText::new("🔀  Shuffle").size(18.0)).min_size([110.0, 34.0].into());
                if ui
                    .add_enabled(can_play, button)
                    .on_hover_text("Play the list's videos in a random order (the list stays as it is)")
                    .clicked()
                {
                    self.shuffle_play();
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("About").on_hover_text("Version, licenses, bug reports, and freeing up space").clicked() {
                    self.about.open = !self.about.open;
                }
                // A package (the Store's) adds these itself.
                if !cfg!(windows) || install::packaged() {
                    return;
                }
                    let (label, tip) = if self.installed {
                        ("Remove from menus", "Remove \"Play with Cameo\" from the right-click menu, and the Start menu shortcut")
                    } else {
                        ("Add to Start and right-click menus", "Add \"Play with Cameo\" to the right-click menu of videos and folders (under \"Show more options\" on Windows 11), and Cameo to the Start menu")
                    };
                    if ui.button(label).on_hover_text(tip).clicked() {
                        let result = if self.installed { install::uninstall() } else { install::install() };
                        self.message = Some(match result {
                            Ok(()) if self.installed => ("Removed.".into(), false),
                            Ok(()) => ("Added. On Windows 11, look under \"Show more options\".".into(), false),
                            Err(e) => (format!("{e:#}"), true),
                        });
                        self.installed = install::is_installed();
                    }
            });
        });
        if let Some(np) = &self.now_playing {
            now_playing_ui(ui, np);
        }
        self.render_ui(ui);
        if let Some((text, error)) = &self.message {
            let color = if *error { ui.visuals().error_fg_color } else { ui.visuals().weak_text_color() };
            ui.add(egui::Label::new(egui::RichText::new(text).color(color)).wrap());
        }
    }
}

/// What's playing, how, and (with MatAnyone 2) what it's waiting for.
fn now_playing_ui(ui: &mut egui::Ui, np: &crate::now_playing::NowPlaying) {
    let of = if np.count > 1 { format!("  ({} of {})", np.index, np.count) } else { String::new() };
    let icon = if np.paused {
        "⏸"
    } else if np.buffering.is_some() {
        "⏳"
    } else {
        "▶"
    };
    ui.add_space(4.0);
    ui.add(egui::Label::new(egui::RichText::new(format!("{icon}  {}{of}", np.title)).strong()).truncate());
    let small = |ui: &mut egui::Ui, text: &str| {
        ui.add(egui::Label::new(egui::RichText::new(text).weak().small()).wrap());
    };
    match np.buffering {
        Some(fraction) => {
            ui.add(egui::ProgressBar::new(fraction).desired_height(6.0));
            small(ui, np.waiting_for.as_deref().unwrap_or("Matting ahead…"));
            small(
                ui,
                "MatAnyone 2 is slower than the video, so it plays once it can play to the end without stopping. \
                 To skip the wait, matte videos ahead: from a video's menu, or Always matte ahead in Options.",
            );
        }
        None => {
            let state = if np.paused { "Paused" } else { "Playing" };
            small(ui, &format!("{state} · {}", np.matting));
        }
    }
}

/// Window width from which Playback and Matting sit side by side.
const WIDE: f32 = 760.0;

/// While a playlist row is dragged: shows where it would go, scrolls near the list's top or
/// bottom, and once it's let go, says where to (before which of `rows`, or `rows.len()` for
/// the end).
fn drag_to(ui: &mut egui::Ui, rows: &[egui::Rect]) -> Option<usize> {
    let (first, last) = (rows.first()?, rows.last()?);
    let pointer = ui.input(|i| i.pointer.latest_pos())?;
    let to = rows.iter().filter(|r| r.center().y < pointer.y).count();
    let y = if to == 0 { first.top() } else { rows[to - 1].bottom() + ui.spacing().item_spacing.y / 2.0 };
    let stroke = egui::Stroke::new(2.0, ui.visuals().selection.stroke.color);
    ui.painter().hline(first.left()..=last.right(), y, stroke);
    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    let clip = ui.clip_rect();
    let edge = 24.0;
    if pointer.y < clip.top() + edge {
        ui.scroll_with_delta(egui::vec2(0.0, 8.0));
    } else if pointer.y > clip.bottom() - edge {
        ui.scroll_with_delta(egui::vec2(0.0, -8.0));
    }
    ui.ctx().request_repaint();
    ui.input(|i| i.pointer.any_released()).then_some(to)
}

/// What a playlist row's menu can do.
enum RowAction {
    Remove,
    /// To before the row that was there (or to the end), by dragging.
    MoveTo(usize),
    Play,
    MatteAhead,
    Save,
    ShowInFolder,
    ClearLoop,
}

/// What a row's menu needs to know.
struct RowInfo {
    i: usize,
    /// A video file (not a folder or playlist).
    video: bool,
    ma2: bool,
    ma2_ready: bool,
    /// Saving or matting ahead already.
    busy: bool,
    playing: bool,
    /// It plays part of itself on a loop; it's what's playing.
    looped: bool,
    playing_this: bool,
}

/// When loops.toml last changed.
fn loops_changed() -> Option<std::time::SystemTime> {
    std::fs::metadata(crate::loops::path()).and_then(|m| m.modified()).ok()
}

/// A playlist row's menu (its ⋯ button, and right-click).
fn row_menu(ui: &mut egui::Ui, row: &RowInfo, action: &mut Option<(usize, RowAction)>) {
    let mut pick = |a| *action = Some((row.i, a));
    if ui.button("▶  Play just this").clicked() {
        pick(RowAction::Play);
    }
    if row.ma2 {
        let can = row.ma2_ready && !row.busy && !row.playing;
        let what = if row.video { "this video" } else { "these videos" };
        if ui
            .add_enabled(can, egui::Button::new("Matte ahead"))
            .on_hover_text(format!(
                "Matte {what} with MatAnyone 2 now, so it plays without buffering later. Stopped part way, it carries on from there next time. Kept up to the cache's size limit (Advanced)."
            ))
            .on_disabled_hover_text(if row.busy {
                "Busy saving or matting"
            } else if row.playing {
                "Not while playing (it mattes as it plays)"
            } else {
                "Set up MatAnyone 2 first"
            })
            .clicked()
        {
            pick(RowAction::MatteAhead);
        }
    }
    if ui
        .add_enabled(row.video && !row.busy, egui::Button::new("Save transparent…"))
        .on_hover_text(
            "Save this video with its background removed, as a video with transparency (WebM or MOV), with its sound",
        )
        .on_disabled_hover_text(if row.busy { "Busy saving or matting" } else { "One video at a time (not a folder)" })
        .clicked()
    {
        pick(RowAction::Save);
    }
    if row.looped
        && ui
            .add_enabled(!row.playing_this, egui::Button::new("🔁  Clear loop"))
            .on_hover_text("Play the whole video again, not just its loop")
            .on_disabled_hover_text("It's playing: press B in the player to stop looping")
            .clicked()
    {
        pick(RowAction::ClearLoop);
    }
    ui.separator();
    if ui.button("Show in folder").clicked() {
        pick(RowAction::ShowInFolder);
    }
    if ui.button("🗙  Remove from the list").clicked() {
        pick(RowAction::Remove);
    }
}

/// How much of a playlist entry is matted ahead: a tick when it's all done, a small bar
/// when it's part done, nothing when none of it is.
fn status_ui(ui: &mut egui::Ui, status: EntryStatus) {
    let EntryStatus::Matted { complete, videos, fraction } = status else { return };
    let green = egui::Color32::from_rgb(110, 190, 120);
    if videos > 0 && complete == videos {
        let text = if videos == 1 { "✔ matted".to_string() } else { format!("✔ all {videos} matted") };
        ui.label(egui::RichText::new(text).color(green).small()).on_hover_text("Matted ahead: plays without waiting");
    } else if fraction > 0.0 || complete > 0 {
        let text = if videos > 1 { format!("{complete}/{videos}") } else { format!("{:.0}%", fraction * 100.0) };
        ui.add(
            egui::ProgressBar::new(fraction)
                .desired_width(64.0)
                .desired_height(14.0)
                .text(egui::RichText::new(text).small()),
        )
        .on_hover_text(if videos > 1 {
            format!(
                "{complete} of {videos} videos matted ahead ({:.0}% of all their frames). Matte ahead finishes them.",
                fraction * 100.0
            )
        } else {
            format!("{:.0}% matted ahead. Matte ahead finishes it; playing it mattes as it goes.", fraction * 100.0)
        });
    }
}

/// A slider for a fraction, shown as a percentage.
fn percent_slider(ui: &mut egui::Ui, value: &mut f32, range: std::ops::RangeInclusive<f32>) -> egui::Response {
    let mut percent = (*value * 100.0).round();
    let response = ui.add(
        egui::Slider::new(&mut percent, range.start() * 100.0..=range.end() * 100.0).suffix("%").fixed_decimals(0),
    );
    if response.changed() {
        *value = percent / 100.0;
    }
    response
}

fn section(ui: &mut egui::Ui, title: &str, open: bool, add: impl FnOnce(&mut egui::Ui)) {
    egui::CollapsingHeader::new(egui::RichText::new(title).heading()).default_open(open).show(ui, add);
}

/// Bytes in the files under `dir`.
fn dir_size(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_size(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}

fn cache_root(s: &Settings) -> PathBuf {
    s.cache_dir.clone().unwrap_or_else(buffered::default_cache_root)
}

/// The matte cache's size limit (0: none), in Options and the first-start guide.
pub(super) fn cache_limit(ui: &mut egui::Ui, gb: &mut f64) {
    ui.horizontal(|ui| {
        let mut none = *gb <= 0.0;
        if !none {
            ui.add(egui::Slider::new(gb, 1.0..=1000.0).logarithmic(true).suffix(" GB").fixed_decimals(0))
                .on_hover_text(
                    "Past this, the videos played longest ago lose their mattes, and are matted again next time",
                );
        }
        if ui
            .checkbox(&mut none, "No limit")
            .on_hover_text("Keep every matte, however much disk space they take")
            .changed()
        {
            *gb = if none { 0.0 } else { settings::DEFAULT_CACHE_LIMIT_GB };
        }
    });
}

fn gigabytes(bytes: u64) -> String {
    match bytes {
        b if b >= 1_000_000_000 => format!("{:.1} GB", b as f64 / 1e9),
        b => format!("{:.0} MB", b as f64 / 1e6),
    }
}

/// Deletes a half-written output: a file, or a folder of PNG frames.
fn remove_output(path: &Path) {
    let _ = if path.is_dir() { std::fs::remove_dir_all(path) } else { std::fs::remove_file(path) };
}

/// Opens the folder `path` is in, with it selected where that's possible.
fn show_in_folder(path: &Path) {
    let path = &settings::outside(path);
    let mut command = if cfg!(windows) {
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut c = Command::new("explorer");
        #[cfg(windows)]
        {
            // Explorer wants the quotes around the path only, not the whole argument.
            use std::os::windows::process::CommandExt;
            c.raw_arg(format!("/select,\"{}\"", path.display()));
        }
        c
    } else if cfg!(target_os = "macos") {
        let mut c = Command::new("open");
        c.arg("-R").arg(path);
        c
    } else {
        let mut c = Command::new("xdg-open");
        c.arg(path.parent().unwrap_or(Path::new(".")));
        c
    };
    let _ = command.spawn();
}

/// Stops `child` and what it started (the setup script's downloads).
fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let mut taskkill = Command::new("taskkill");
        cameo_core::no_console(&mut taskkill);
        let _ = taskkill.args(["/T", "/F", "/PID", &child.id().to_string()]).stdout(Stdio::null()).status();
    }
    let _ = child.kill();
}

/// A path, or a hint for the default when there's none, with buttons to choose or clear it.
fn path_field(ui: &mut egui::Ui, path: &mut Option<PathBuf>, default: &str, folder: bool) {
    ui.horizontal(|ui| {
        let text = path.as_ref().map_or_else(|| default.to_string(), |p| p.display().to_string());
        let label = if path.is_some() { egui::RichText::new(text) } else { egui::RichText::new(text).weak() };
        ui.add(egui::Label::new(label).truncate()).on_hover_text("The default is used when this is unset");
        if ui.small_button("…").clicked() {
            let dialog = rfd::FileDialog::new();
            if let Some(p) = if folder { dialog.pick_folder() } else { dialog.pick_file() } {
                *path = Some(p);
            }
        }
        if path.is_some() && ui.small_button("🗙").on_hover_text("Use the default").clicked() {
            *path = None;
        }
    });
}

/// The .onnx files in models/, as paths relative to where cameo finds models.
fn models() -> Vec<PathBuf> {
    let dir = find_resource(Path::new("models"));
    let mut found: Vec<PathBuf> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")))
        .filter_map(|p| p.file_name().map(|n| Path::new("models").join(n)))
        .collect();
    found.sort();
    found
}

impl eframe::App for Launcher {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if self.about.gpus.is_empty()
            && let Some(render) = frame.wgpu_render_state()
        {
            // Each GPU once, with the ways there are to it (Vulkan, DX12, GL).
            let mut found: Vec<(String, Vec<String>, String)> = Vec::new();
            for i in render.available_adapters.iter().map(|a| a.get_info()) {
                if i.device_type == eframe::wgpu::DeviceType::Cpu {
                    continue;
                }
                // GL adds "/PCIe/SSE2" to the name, and its driver_info is GL's version.
                let name = i.name.split('/').next().unwrap_or(&i.name).trim().to_string();
                let backend = format!("{:?}", i.backend);
                match found.iter_mut().find(|(n, ..)| *n == name) {
                    Some((_, backends, _)) => backends.push(backend),
                    None => found.push((name, vec![backend], i.driver.clone())),
                }
            }
            let mut gpus: Vec<String> = found
                .into_iter()
                .map(|(name, backends, driver)| {
                    let driver = if driver.is_empty() { String::new() } else { format!(", driver {driver}") };
                    format!("{name} ({}{driver})", backends.join(", "))
                })
                .collect();
            if gpus.is_empty() {
                let i = render.adapter.get_info();
                gpus.push(format!("{} ({:?})", i.name, i.backend));
            }
            self.about.gpus = gpus;
        }
        if self.guide.as_ref().is_some_and(|g| g.needs_hardware()) {
            let adapters: Vec<_> = frame
                .wgpu_render_state()
                .map(|r| r.available_adapters.iter().map(|a| a.get_info()).collect())
                .unwrap_or_default();
            if let Some(g) = &mut self.guide {
                g.set_hardware(guide::Hardware::detect(&adapters));
            }
        }
        self.poll_child();
        if self.now_playing_at.elapsed() >= Duration::from_millis(500) {
            self.now_playing = crate::now_playing::read();
            self.now_playing_at = Instant::now();
            // A loop set or cleared while playing.
            if loops_changed() != self.loops_changed {
                self.reload_loops();
            }
        }
        self.poll_setup();
        self.start_queued_setup();
        // Not without asking, while something runs.
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.viewport().close_requested()) && !self.close_confirmed && !self.busy_closing().is_empty() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.confirm_close = true;
        }
        if self.confirm_close {
            self.confirm_close_ui(&ctx);
        }
        self.ahead_settings();
        self.ahead_tick();
        self.poll_render();
        self.poll_download(ui.ctx());
        if self.screens_at.elapsed() > SCREENS_EVERY {
            self.screens = cameo_overlay::screens();
            self.screens_at = Instant::now();
        }
        let dropped: Vec<PathBuf> = ui.ctx().input(|i| {
            i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect()
        });
        if !dropped.is_empty() {
            self.add(dropped);
        }
        self.ask_status();
        self.poll_update(ui.ctx());

        egui::Panel::bottom("actions").show(ui, |ui| {
            ui.add_space(6.0);
            self.actions_ui(ui);
            ui.add_space(4.0);
        });
        egui::CentralPanel::default().show(ui, |ui| {
            let bottom = ui.max_rect().bottom();
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.update_ui(ui);
                self.getting_ready_ui(ui);
                self.ahead_offer_ui(ui);
                ui.heading("Videos");
                // With the options folded away, the list takes the room they leave (what's
                // under it measured last frame; the frame's margins too).
                let fill_to = (!self.settings.options_open).then_some(bottom - self.below_list - 12.0);
                self.playlist_ui(ui, fill_to);
                let after_list = ui.cursor().top();
                ui.add_space(6.0);
                // Folded away until wanted: the defaults suit most, and what's changed is
                // remembered.
                let open = self.settings.options_open;
                let header = egui::CollapsingHeader::new(egui::RichText::new("Options").heading())
                    .open(Some(open))
                    .show(ui, |ui| {
                        // Side by side when there's room.
                        if ui.available_width() >= WIDE {
                            ui.columns(2, |cols| {
                                section(&mut cols[0], "Playback", true, |ui| self.playback_ui(ui));
                                section(&mut cols[1], "Matting", true, |ui| self.matting_ui(ui));
                            });
                        } else {
                            section(ui, "Playback", true, |ui| self.playback_ui(ui));
                            section(ui, "Matting", true, |ui| self.matting_ui(ui));
                        }
                        section(ui, "Advanced", false, |ui| self.advanced_ui(ui));
                    });
                if header.header_response.clicked() {
                    self.settings.options_open = !open;
                }
                if !open {
                    let summary = self.summary();
                    ui.add(egui::Label::new(egui::RichText::new(summary).weak().small()).wrap());
                    // Setting up can't wait to be found among the options.
                    if self.settings.matte == MatteKind::Matanyone2 {
                        let s = &self.settings;
                        let missing = ma2::locate(s.ma2_python.as_deref(), s.ma2_source.as_deref()).is_none();
                        if missing || self.getting_ready() {
                            ui.add_space(4.0);
                            self.ma2_setup_ui(ui);
                        }
                    }
                    if self.settings.matte == MatteKind::Rvm {
                        ui.add_space(4.0);
                        self.gpu_runtime_ui(ui);
                    }
                }
                let below = ui.cursor().top() - after_list;
                if (below - self.below_list).abs() > 0.5 {
                    self.below_list = below;
                    ui.ctx().request_repaint();
                }
            });
        });

        self.about_ui(ui.ctx());
        self.guide_ui(ui.ctx());
        self.save();
        if self.child.is_some() || self.setup.is_some() || self.render.is_some() || self.now_playing.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(500));
        } else {
            // To notice playback started elsewhere (a right-click).
            ui.ctx().request_repaint_after(Duration::from_secs(2));
        }
    }

    fn on_exit(&mut self) {
        self.settings.pending_setups = self.pending_setups();
        self.save();
        if let Some(download) = &self.download {
            download.cancel();
            // A moment to tidy up after itself.
            let until = Instant::now() + Duration::from_secs(3);
            while !download.finished() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        // Stopped part way, it carries on from there next time.
        if let Some(mut setup) = self.setup.take() {
            kill_tree(&mut setup.child);
        }
        if let Some(mut render) = self.render.take() {
            kill_tree(&mut render.child);
            let _ = render.child.wait();
            if let Some(output) = &render.output {
                remove_output(output);
            }
        }
    }
}

const ACCELS: [Accel; 6] = [Accel::Auto, Accel::Cuda, Accel::Tensorrt, Accel::Directml, Accel::Coreml, Accel::Cpu];

/// What the launcher calls an accelerator.
fn accel_name(accel: Accel) -> &'static str {
    match accel {
        Accel::Auto => "Automatic",
        Accel::Cuda => "CUDA",
        Accel::Tensorrt => "TensorRT",
        Accel::Directml => "DirectML",
        Accel::Coreml => "Core ML",
        Accel::Cpu => "CPU",
    }
}

/// Whether a model's name says it's specialized to one resolution, like
/// `rvm_mobilenetv3_1920x1080_r0.267_fp16_rgba.onnx`.
fn made_for_one_size(model: &std::path::Path) -> bool {
    let name = model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    name.split(['_', '.', '-']).any(|part| {
        part.split_once('x').is_some_and(|(w, h)| {
            !w.is_empty() && !h.is_empty() && w.bytes().chain(h.bytes()).all(|b| b.is_ascii_digit())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::made_for_one_size;
    use std::path::Path;

    #[test]
    fn tells_specialized_models_by_name() {
        assert!(made_for_one_size(Path::new("models/rvm_mobilenetv3_1920x1080_r0.267_fp16_rgba.onnx")));
        assert!(!made_for_one_size(Path::new("models/rvm_mobilenetv3_fp32.onnx")));
        assert!(!made_for_one_size(Path::new("x.onnx")));
    }
}
