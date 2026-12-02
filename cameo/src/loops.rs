//! The part of each video played on a loop (A-B repeat), remembered in loops.toml beside
//! the settings, by the video's path.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// A loop's start and end, in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Loop {
    pub start: f64,
    pub end: f64,
}

impl Loop {
    /// Its frames, `start..end`, at `fps`.
    pub fn frames(&self, fps: f64) -> (u64, u64) {
        let a = (self.start * fps).round().max(0.0) as u64;
        (a, ((self.end * fps).round() as u64).max(a + 1))
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct File {
    #[serde(default)]
    loops: BTreeMap<String, Loop>,
}

/// loops.toml, beside settings.toml (`$CAMEO_CONFIG`'s, when that's set).
pub fn path() -> PathBuf {
    crate::settings::path().with_file_name("loops.toml")
}

fn key(video: &Path) -> String {
    video.to_string_lossy().into_owned()
}

fn load_from(path: &Path) -> File {
    std::fs::read_to_string(path).ok().and_then(|t| toml::from_str(&t).ok()).unwrap_or_default()
}

/// Every video's loop.
pub fn all() -> BTreeMap<PathBuf, Loop> {
    load_from(&path()).loops.into_iter().map(|(k, v)| (PathBuf::from(k), v)).collect()
}

/// `video`'s loop, if it has one.
pub fn get(video: &Path) -> Option<Loop> {
    get_from(&path(), video)
}

fn get_from(path: &Path, video: &Path) -> Option<Loop> {
    load_from(path).loops.get(&key(video)).copied().filter(|l| l.end > l.start)
}

/// Sets (or with `None`, clears) `video`'s loop.
pub fn set(video: &Path, l: Option<Loop>) {
    let path = path();
    if let Err(e) = set_in(&path, video, l) {
        log::warn!("couldn't save the loop in {}: {e:#}", path.display());
    }
}

fn set_in(path: &Path, video: &Path, l: Option<Loop>) -> anyhow::Result<()> {
    let mut file = load_from(path);
    match l {
        Some(l) => file.loops.insert(key(video), l),
        None => file.loops.remove(&key(video)),
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Written aside and renamed over, so a crash can't leave half a file.
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, toml::to_string_pretty(&file)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_loops_by_video() {
        let dir = std::env::temp_dir().join(format!("cameo-loops-test-{}", std::process::id()));
        let file = dir.join("loops.toml");
        let (a, b) = (Path::new("/videos/a.mp4"), Path::new("/videos/b.mp4"));
        assert_eq!(get_from(&file, a), None);
        set_in(&file, a, Some(Loop { start: 1.5, end: 4.0 })).unwrap();
        set_in(&file, b, Some(Loop { start: 0.0, end: 2.0 })).unwrap();
        assert_eq!(get_from(&file, a), Some(Loop { start: 1.5, end: 4.0 }));
        set_in(&file, a, None).unwrap();
        assert_eq!(get_from(&file, a), None);
        assert_eq!(get_from(&file, b), Some(Loop { start: 0.0, end: 2.0 }));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frames_are_never_empty() {
        assert_eq!(Loop { start: 1.0, end: 2.0 }.frames(30.0), (30, 60));
        assert_eq!(Loop { start: 1.0, end: 1.0 }.frames(30.0), (30, 31));
    }
}
