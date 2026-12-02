//! What's playing, for the launcher: `cameo play` writes it to a small file now and then,
//! and the launcher shows it (also when playback was started from a right-click).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::settings;

/// Older than this, it's from a player that has gone.
const STALE: Duration = Duration::from_secs(6);
/// Written at least this often, so it stays fresh.
const HEARTBEAT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NowPlaying {
    /// The video's name.
    pub title: String,
    /// What's matting it: "RVM on TensorRT, with the model made for 1920x1080".
    pub matting: String,
    pub paused: bool,
    /// While it waits for enough to be matted: how far towards that, 0..1.
    pub buffering: Option<f32>,
    /// And what it's waiting for.
    pub waiting_for: Option<String>,
    /// Position in the playlist (from 1), and its length.
    pub index: usize,
    pub count: usize,
    /// The video itself: the launcher mattes others ahead while one already matted plays.
    #[serde(default)]
    pub video: Option<PathBuf>,
    /// When it was written, in seconds since 1970.
    #[serde(default)]
    pub written: u64,
}

fn path() -> PathBuf {
    settings::config_dir().join("now-playing.toml")
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// What's playing now, if anything.
pub fn read() -> Option<NowPlaying> {
    let text = std::fs::read_to_string(path()).ok()?;
    let np: NowPlaying = toml::from_str(&text).ok()?;
    (now().saturating_sub(np.written) <= STALE.as_secs()).then_some(np)
}

/// About to open `video` (`index` from 1, of `count`): written before it's opened, so the
/// launcher stops matting it ahead in time, rather than once it plays.
pub fn opening(video: &Path, index: usize, count: usize) {
    Writer::default().update(NowPlaying {
        title: video.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        matting: "getting ready".into(),
        index,
        count,
        video: Some(video.to_path_buf()),
        ..Default::default()
    });
}

/// Playback has ended.
pub fn clear() {
    let _ = std::fs::remove_file(path());
}

/// Clears it when dropped: when the player stops, however it does.
pub struct ClearOnDrop;

impl Drop for ClearOnDrop {
    fn drop(&mut self) {
        clear();
    }
}

/// Writes it when it changes, and now and then anyway.
#[derive(Default)]
pub struct Writer {
    last: Option<(Instant, NowPlaying)>,
}

impl Writer {
    pub fn update(&mut self, np: NowPlaying) {
        if self.last.as_ref().is_some_and(|(t, last)| *last == np && t.elapsed() < HEARTBEAT) {
            return;
        }
        let file = NowPlaying { written: now(), ..np.clone() };
        if let Ok(text) = toml::to_string(&file) {
            let path = path();
            let tmp = path.with_extension("toml.tmp");
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
        self.last = Some((Instant::now(), np));
    }
}
