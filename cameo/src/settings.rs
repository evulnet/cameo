//! Settings shared by the launcher and `cameo play`: the launcher edits them, playback
//! uses them for anything not given on the command line, and remembers the volume.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{Accel, MatteKind};

/// The matte cache's size limit to begin with (`Settings::cache_limit_gb`).
pub const DEFAULT_CACHE_LIMIT_GB: f64 = 50.0;

/// What [`Settings::version`] new settings have.
const VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Which of [`Settings::upgrade`]'s changes these have had: 0 in files from before it.
    #[serde(default)]
    pub version: u32,
    /// 0..1.
    pub volume: f32,
    pub muted: bool,
    /// Repeat the video, or the whole playlist.
    pub looping: bool,
    /// Play a loop (part of a video on repeat, see `loops`) without its sound, until unmuted.
    pub loop_quiet: bool,
    /// Fade a loop's end into its start, rather than cut.
    pub loop_fade: bool,
    pub matte: MatteKind,
    pub accel: Accel,
    /// ONNX model for RVM. Relative paths are looked up in the current directory, then
    /// next to cameo and the directories above it.
    pub model: PathBuf,
    pub ma2_python: Option<PathBuf>,
    pub ma2_source: Option<PathBuf>,
    pub ma2_size: u32,
    /// Matte 50 and 60 fps videos at half their frame rate (see `cameo play --help`).
    pub ma2_half_rate: bool,
    /// How MatAnyone 2 remembers the subject (see `cameo play --help`, `--ma2-memory`).
    pub ma2_memory_frames: u32,
    pub ma2_memory_every: u32,
    /// Start again from RVM's mask when MatAnyone 2 loses part of the subject (see
    /// `cameo play --help`, `--ma2-recover`).
    pub ma2_recover: bool,
    /// Start playing after matting ahead this many seconds at most (see `--buffer-max`).
    pub buffer_max: Option<f64>,
    pub cache_dir: Option<PathBuf>,
    /// Keep MatAnyone 2's matte cache under this size, deleting what was played longest ago;
    /// 0 for no limit.
    pub cache_limit_gb: f64,
    /// Where along the taskbar the subject stands (see `cameo play --help`).
    pub stand: String,
    /// Where the user last moved the subject to: its feet (bottom middle), in screen pixels.
    /// It stands there instead of by `stand` until another place is chosen in the launcher.
    pub placed: Option<[i32; 2]>,
    /// Which screen: "main", "mouse" or a number (see `cameo play --help`).
    pub screen: String,
    pub scale: f64,
    pub opacity: f32,
    /// How much to sharpen the video after scaling it, 0 (not at all) to 1.
    pub sharpen: f32,
    /// Global hotkey; empty or "none" for none.
    pub hotkey: String,
    /// Let clicks through the transparent parts of the overlay.
    pub click_through: bool,
    /// While nobody's in the picture, show a warning sign so it's clear the video is playing.
    pub nobody_sign: bool,
    /// Decode on the GPU's video decoder: "auto", "off", or an ffmpeg -hwaccel method.
    pub hwdec: String,
    /// Log in detail (as `--debug` does), for bug reports.
    pub debug_log: bool,
    /// Where S saves screengrabs of the subject; the Pictures folder's Cameo folder if unset.
    pub snapshot_dir: Option<PathBuf>,
    /// How much of the background's colour is taken out of soft edges, 0..1 (MatAnyone 2).
    pub edge_cleanup: f32,
    /// -1..1: negative makes the matte's edges crisper, positive softer.
    pub edge_softness: f32,
    /// A soft shadow under the subject: "off", "ground" (under their feet) or "drop" (their
    /// silhouette, away from the light).
    pub shadow: String,
    /// 0..1.
    pub shadow_strength: f32,
    /// 0..1.
    pub shadow_softness: f32,
    /// Drop shadow: where the light comes from, degrees clockwise from straight above.
    pub shadow_angle: f32,
    /// Drop shadow: how far it falls, as a share of the video's height.
    pub shadow_distance: f32,
    /// The launcher's playlist.
    pub playlist: Vec<PathBuf>,
    /// Whether the launcher shows its options (they're folded away at first).
    pub options_open: bool,
    /// Whether the launcher looks for a newer release when it opens.
    pub check_updates: bool,
    /// A newer release the user chose not to hear about again.
    pub skipped_update: Option<String>,
    /// Where videos downloaded from websites go; the Videos folder's Cameo folder if unset.
    pub download_dir: Option<PathBuf>,
    /// With MatAnyone 2, the launcher mattes the playlist's videos ahead while nothing plays.
    pub ma2_ahead: bool,
    /// Downloads the launcher was closed during, to carry on with next time it opens
    /// ("matanyone2", "ma2-tensorrt", "gpu-runtime", "warm-up").
    pub pending_setups: Vec<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            version: VERSION,
            volume: 0.8,
            muted: false,
            looping: false,
            loop_quiet: true,
            loop_fade: true,
            matte: MatteKind::Rvm,
            accel: Accel::Auto,
            model: PathBuf::from("models/rvm_mobilenetv3_fp32.onnx"),
            ma2_python: None,
            ma2_source: None,
            ma2_size: 720,
            ma2_half_rate: false,
            ma2_memory_frames: 15,
            ma2_memory_every: 10,
            ma2_recover: true,
            buffer_max: None,
            cache_dir: None,
            cache_limit_gb: DEFAULT_CACHE_LIMIT_GB,
            stand: "start".into(),
            placed: None,
            screen: "main".into(),
            scale: 1.0,
            opacity: 1.0,
            sharpen: 0.0,
            hotkey: "ctrl+alt+C".into(),
            click_through: true,
            nobody_sign: true,
            hwdec: "auto".into(),
            debug_log: false,
            snapshot_dir: None,
            edge_cleanup: 1.0,
            edge_softness: 0.0,
            shadow: "drop".into(),
            shadow_strength: 0.5,
            shadow_softness: 0.5,
            shadow_angle: -45.0,
            shadow_distance: 0.03,
            playlist: Vec::new(),
            options_open: false,
            check_updates: true,
            skipped_update: None,
            download_dir: None,
            ma2_ahead: false,
            pending_setups: Vec::new(),
        }
    }
}

impl Settings {
    /// MatAnyone 2's memory, from `ma2_memory_*`.
    pub fn ma2_memory(&self) -> crate::buffered::Memory {
        crate::buffered::Memory::new(self.ma2_memory_frames, self.ma2_memory_every)
    }

    /// The settings a MatAnyone 2 matte depends on.
    pub fn ma2_wanted(&self) -> crate::buffered::housekeeping::Wanted {
        crate::buffered::housekeeping::Wanted {
            size: self.ma2_size,
            half_rate: self.ma2_half_rate,
            memory: self.ma2_memory(),
            recover: self.ma2_recover,
        }
    }

    /// The settings file, or the defaults if there isn't one (or it can't be read).
    pub fn load() -> Self {
        Self::load_from(&path())
    }

    pub fn load_from(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str::<Self>(&text).map(Self::upgrade).unwrap_or_else(|e| {
                log::warn!("ignoring {}: {e}", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    /// Brings settings saved by an older Cameo up to date. Every setting is saved, so a
    /// new default doesn't reach anyone who had the old one without this.
    fn upgrade(mut self) -> Self {
        if self.version < 1 {
            // 1.1 remembers the subject further back: with MatAnyone 2's own 5 frames, one
            // every 5, a face covered for over a second could drop out for the rest of a run.
            let old = crate::buffered::Memory::ORIGINAL;
            if (self.ma2_memory_frames, self.ma2_memory_every) == (old.frames, old.every) {
                let new = crate::buffered::Memory::default();
                (self.ma2_memory_frames, self.ma2_memory_every) = (new.frames, new.every);
            }
        }
        self.version = VERSION;
        self
    }

    pub fn save(&self) -> anyhow::Result<()> {
        self.save_to(&path())
    }

    pub fn save_to(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // Write a temporary file and rename it over, so a crash can't leave half a file.
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, toml::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Changes the saved settings: reads them afresh (the launcher may have changed them
    /// meanwhile), applies `f`, and writes them back.
    pub fn update(f: impl FnOnce(&mut Settings)) {
        let mut s = Self::load();
        f(&mut s);
        if let Err(e) = s.save() {
            log::warn!("couldn't save settings to {}: {e:#}", path().display());
        }
    }
}

/// `$CAMEO_CONFIG`, or settings.toml in the user's config directory.
pub fn path() -> PathBuf {
    if let Some(p) = std::env::var_os("CAMEO_CONFIG") {
        return PathBuf::from(p);
    }
    config_dir().join("settings.toml")
}

pub fn config_dir() -> PathBuf {
    let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(home).join("cameo")
    } else if cfg!(target_os = "macos") {
        home().join("Library/Application Support/cameo")
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".config")).join("cameo")
    }
}

/// Where screengrabs go by default: Pictures/Cameo.
pub fn default_snapshot_dir() -> PathBuf {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let pictures = std::env::var_os("XDG_PICTURES_DIR")
        .filter(|_| cfg!(target_os = "linux"))
        .map(PathBuf::from)
        .or_else(|| home.map(|h| h.join("Pictures")))
        .unwrap_or_else(|| PathBuf::from("."));
    pictures.join("Cameo")
}

/// Where cameo keeps large things it downloads (MatAnyone 2's environment, yt-dlp).
pub fn data_dir() -> PathBuf {
    let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(home).join("cameo")
    } else if cfg!(target_os = "macos") {
        home().join("Library/Application Support/cameo")
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join(".local/share"))
            .join("cameo")
    }
}

/// Where `path` really is, for showing to the user and opening in Explorer. Installed from
/// the Microsoft Store, Windows keeps what cameo creates in AppData (in folders that weren't
/// there before) in the app's own folder, `Packages\<app>\LocalCache`: cameo sees it at the
/// usual path, but Explorer and other programs don't. Unchanged otherwise.
pub fn outside(path: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(family) = package_family() {
        let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        let roaming = std::env::var_os("APPDATA").map(PathBuf::from);
        for (base, kind) in [(local.clone(), "Local"), (roaming, "Roaming")] {
            let (Some(base), Some(local)) = (base, &local) else { continue };
            if let Ok(rest) = path.strip_prefix(&base) {
                let there = local.join("Packages").join(&family).join("LocalCache").join(kind).join(rest);
                if there.exists() {
                    return there;
                }
            }
        }
    }
    path.to_path_buf()
}

/// The Store package cameo runs from, if it does.
#[cfg(windows)]
fn package_family() -> Option<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentPackageFamilyName(length: *mut u32, name: *mut u16) -> i32;
    }
    let mut buf = [0u16; 256];
    let mut len = buf.len() as u32;
    // SAFETY: `len` is the buffer's length in characters, as the call wants.
    let status = unsafe { GetCurrentPackageFamilyName(&mut len, buf.as_mut_ptr()) };
    // 0: success; anything else (APPMODEL_ERROR_NO_PACKAGE, say): not packaged.
    (status == 0).then(|| String::from_utf16_lossy(&buf[..(len as usize).saturating_sub(1)]))
}

/// Finds a file or directory cameo ships with (models, gpu-runtime, matanyone2-env)
/// given as a relative path: in the current directory, else next to the executable or in
/// one of the three directories above it (so a build in target/release finds the
/// repository's). Absolute paths, and ones not found anywhere, come back unchanged.
pub fn find_resource(path: &Path) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return path.to_path_buf();
    }
    let exe = std::env::current_exe().ok();
    exe.iter()
        .flat_map(|e| e.ancestors().skip(1).take(4))
        .map(|dir| dir.join(path))
        .find(|p| p.exists())
        .unwrap_or_else(|| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_tolerates_missing_or_partial_files() {
        let dir = std::env::temp_dir().join(format!("cameo-settings-test-{}", std::process::id()));
        let path = dir.join("settings.toml");
        assert_eq!(Settings::load_from(&path), Settings::default());
        let s = Settings {
            volume: 0.3,
            muted: true,
            matte: MatteKind::Matanyone2,
            playlist: vec!["a.mp4".into()],
            ..Default::default()
        };
        s.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path), s);
        // Older files without newer keys still load, with defaults for the rest.
        std::fs::write(&path, "volume = 0.5\n").unwrap();
        let loaded = Settings::load_from(&path);
        assert_eq!(loaded.volume, 0.5);
        assert_eq!(loaded.hotkey, Settings::default().hotkey);
        // Garbage falls back to the defaults.
        std::fs::write(&path, "volume = [").unwrap();
        assert_eq!(Settings::load_from(&path), Settings::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn moves_the_old_default_memory_to_the_new_once() {
        let dir = std::env::temp_dir().join(format!("cameo-settings-upgrade-{}", std::process::id()));
        let path = dir.join("settings.toml");
        std::fs::create_dir_all(&dir).unwrap();
        let memory = |s: &Settings| (s.ma2_memory_frames, s.ma2_memory_every);
        // Saved before 1.1 with the old default, and with a choice of its own.
        std::fs::write(&path, "ma2_memory_frames = 5\nma2_memory_every = 5\n").unwrap();
        assert_eq!(memory(&Settings::load_from(&path)), (15, 10));
        std::fs::write(&path, "ma2_memory_frames = 8\nma2_memory_every = 5\n").unwrap();
        assert_eq!(memory(&Settings::load_from(&path)), (8, 5));
        // Chosen again after upgrading, it stays.
        let s = Settings { ma2_memory_frames: 5, ma2_memory_every: 5, ..Settings::load_from(&path) };
        s.save_to(&path).unwrap();
        assert_eq!(memory(&Settings::load_from(&path)), (5, 5));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
