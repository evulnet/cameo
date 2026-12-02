//! Keeping the matte cache in bounds: how big it is, clearing it, and trimming it to a
//! size by deleting the videos played least recently.
//!
//! Only folders with an `alpha.cache` in them count; anything else under the cache root
//! (the worker script) is left alone.
//!
//! A video gets a folder of its own for each combination of the settings its matte depends
//! on, so changing one leaves the others' behind. Each says what it was made with
//! ([`MadeWith`]), so those the settings now won't use can be found and deleted.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use super::Memory;

const FILE: &str = "alpha.cache";
const MADE_WITH: &str = "made-with.toml";

/// The settings a video's matte was made with, kept in its folder. Or, with `superseded`,
/// settings it's known not to be used with: a folder from before folders said what they
/// were made with, of a video that has the one those settings use already (see
/// `label_old`). Matting into it again says what it's made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MadeWith {
    pub size: u32,
    /// Matted at half the frame rate.
    pub half: bool,
    /// The video's frame rate is high enough for matting at half of it to apply.
    pub high_fps: bool,
    pub memory_frames: u32,
    pub memory_every: u32,
    pub recover: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub superseded: bool,
}

/// The settings a MatAnyone 2 matte depends on, as they're set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wanted {
    pub size: u32,
    pub half_rate: bool,
    pub memory: Memory,
    pub recover: bool,
}

impl MadeWith {
    /// Whether playing with `w` uses this matte. One made without Recover with RVM is
    /// still played with it once it's matted to the end (`finished`), as there's no need
    /// to matte the video again.
    fn used_with(&self, w: &Wanted, finished: bool) -> bool {
        self.size == w.size
            && (self.memory_frames, self.memory_every) == (w.memory.frames, w.memory.every)
            && self.half == (w.half_rate && self.high_fps)
            && (self.recover == w.recover || (w.recover && finished))
    }

    /// Whether playing with `w` is known not to use this matte. A superseded one is
    /// known only for the settings it was found with; for others it's unknown (kept).
    fn unused_with(&self, w: &Wanted, finished: bool) -> bool {
        match self.superseded {
            true => self.used_with(w, false),
            false => !self.used_with(w, finished),
        }
    }
}

/// Notes in `dir` (a video's cache folder) what its matte is made with, unless it says so.
pub fn note(dir: &Path, made: MadeWith) {
    let file = dir.join(MADE_WITH);
    if made_with(dir) == Some(made) {
        return;
    }
    if let Ok(text) = toml::to_string(&made)
        && let Err(e) = std::fs::write(&file, text)
    {
        log::debug!("couldn't write {}: {e}", file.display());
    }
}

/// Whether `dir` says what it's made with, or that playing with `w` doesn't use it.
pub(super) fn labeled(dir: &Path, w: &Wanted) -> bool {
    made_with(dir).is_some_and(|m| !m.superseded || m.used_with(w, false))
}

fn made_with(dir: &Path) -> Option<MadeWith> {
    toml::from_str(&std::fs::read_to_string(dir.join(MADE_WITH)).ok()?).ok()
}

/// A video's cache: its folder, size and when it was last used.
struct Entry {
    dir: PathBuf,
    bytes: u64,
    used: SystemTime,
}

impl Entry {
    /// Whether playing with `w` doesn't use it. Unknown for folders made before they said
    /// what they were made with (and not recognised since, see `label_old`), which are kept.
    fn unused_with(&self, w: &Wanted) -> bool {
        made_with(&self.dir).is_some_and(|m| m.unused_with(w, self.dir.join(super::END_FILE).exists()))
    }
}

/// Whether another Cameo has the cache in `dir` open (playing it, or matting ahead).
/// On macOS and Linux, deleting it wouldn't fail as on Windows, and its matting would
/// carry on into a file that's gone.
fn in_use(dir: &Path) -> bool {
    let Ok(f) = std::fs::File::options().read(true).write(true).open(dir.join(FILE)) else { return false };
    matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))
}

/// Deletes `dir` unless it's in use. Whether it's gone.
fn remove(dir: &Path) -> bool {
    !in_use(dir) && std::fs::remove_dir_all(dir).is_ok()
}

fn entries(root: &Path) -> Vec<Entry> {
    let Ok(dirs) = std::fs::read_dir(root) else { return Vec::new() };
    dirs.flatten()
        .filter_map(|d| {
            let dir = d.path();
            let meta = std::fs::metadata(dir.join(FILE)).ok()?;
            let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            // The cache file is nearly all of it; count the rest too.
            let bytes =
                std::fs::read_dir(&dir).ok()?.flatten().filter_map(|f| f.metadata().ok()).map(|m| m.len()).sum();
            Some(Entry { dir, bytes, used })
        })
        .collect()
}

/// Bytes used, and by how many videos.
pub fn usage(root: &Path) -> (u64, usize) {
    let e = entries(root);
    (e.iter().map(|e| e.bytes).sum(), e.len())
}

/// Deletes every video's cache. Returns how many it couldn't (in use by playback).
pub fn clear(root: &Path) -> usize {
    entries(root).into_iter().filter(|e| !remove(&e.dir)).count()
}

/// Bytes used by mattes that playing with `w` won't use (made with other settings), and
/// how many there are.
pub fn unused(root: &Path, w: &Wanted) -> (u64, usize) {
    let e: Vec<_> = entries(root).into_iter().filter(|e| e.unused_with(w)).collect();
    (e.iter().map(|e| e.bytes).sum(), e.len())
}

/// Deletes the mattes that playing with `w` won't use. Returns how many it couldn't (in use).
pub fn delete_unused(root: &Path, w: &Wanted) -> usize {
    let mut busy = 0;
    for e in entries(root).into_iter().filter(|e| e.unused_with(w)) {
        if remove(&e.dir) {
            log::info!("deleted the matte cache {}, made with other settings", e.dir.display());
        } else {
            busy += 1;
        }
    }
    busy
}

/// Marks `file` as just used, so trimming keeps it.
pub fn touch(file: &Path) {
    if let Ok(f) = std::fs::File::options().append(true).open(file) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// Deletes the least recently used videos' caches until the rest fit in `limit` bytes,
/// never the one in `keep`.
pub fn trim(root: &Path, limit: u64, keep: &Path) {
    let mut e = entries(root);
    let mut total: u64 = e.iter().map(|e| e.bytes).sum();
    e.sort_by_key(|e| e.used);
    for old in e {
        if total <= limit {
            break;
        }
        if keep.starts_with(&old.dir) {
            continue;
        }
        if remove(&old.dir) {
            log::info!("deleted the matte cache of {} to stay under the cache limit", old.dir.display());
            total -= old.bytes;
        } else {
            log::debug!("couldn't delete {} (in use?)", old.dir.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn trims_least_recently_used_first() {
        let root = std::env::temp_dir().join(format!("cameo-housekeeping-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let now = SystemTime::now();
        for (i, name) in ["old", "mid", "new"].iter().enumerate() {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let f = std::fs::File::create(dir.join(FILE)).unwrap();
            f.set_len(1000).unwrap();
            f.set_modified(now - Duration::from_secs(100 * (3 - i as u64))).unwrap();
        }
        std::fs::create_dir_all(root.join("worker")).unwrap();
        assert_eq!(usage(&root), (3000, 3));
        // "old" is in use: it stays, and "mid" goes instead.
        trim(&root, 2000, &root.join("old").join(FILE));
        assert!(root.join("old").exists() && !root.join("mid").exists() && root.join("new").exists());
        assert_eq!(clear(&root), 0);
        assert_eq!(usage(&root), (0, 0));
        assert!(root.join("worker").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn finds_and_deletes_mattes_made_with_other_settings() {
        let root = std::env::temp_dir().join(format!("cameo-unused-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let w = Wanted { size: 720, half_rate: false, memory: Memory::default(), recover: true };
        let now = MadeWith {
            size: 720,
            half: false,
            high_fps: true,
            memory_frames: w.memory.frames,
            memory_every: w.memory.every,
            recover: true,
            superseded: false,
        };
        let folders = [
            ("now", Some(now)),
            ("old-memory", Some(MadeWith { memory_frames: 5, memory_every: 5, ..now })),
            ("bigger", Some(MadeWith { size: 1080, ..now })),
            ("half", Some(MadeWith { half: true, ..now })),
            // Matted to the end without recovering: still played with it on.
            ("plain-finished", Some(MadeWith { recover: false, ..now })),
            ("plain", Some(MadeWith { recover: false, ..now })),
            // From before folders said: kept.
            ("unknown", None),
            // From before, and known not to be used with these settings; with others, kept.
            ("superseded", Some(MadeWith { superseded: true, ..now })),
        ];
        for (name, made) in folders {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(FILE), [0; 100]).unwrap();
            if let Some(m) = made {
                note(&dir, m);
            }
        }
        std::fs::write(root.join("plain-finished").join(super::super::END_FILE), "10").unwrap();
        assert_eq!(unused(&root, &w).1, 5);
        // Half rate on: of these (all of a video over 40 fps), only the folder made with
        // it is used, and the superseded one isn't known to be unused.
        assert_eq!(unused(&root, &Wanted { half_rate: true, ..w }).1, 5);
        assert!(
            !Entry { dir: root.join("half"), bytes: 0, used: SystemTime::now() }
                .unused_with(&Wanted { half_rate: true, ..w })
        );
        // One in use stays.
        let held = std::fs::File::options().read(true).write(true).open(root.join("bigger").join(FILE)).unwrap();
        held.lock().unwrap();
        assert_eq!(delete_unused(&root, &w), 1);
        drop(held);
        let left: Vec<_> = ["now", "bigger", "plain-finished", "unknown"].iter().map(|n| root.join(n)).collect();
        assert!(left.iter().all(|d| d.exists()));
        assert!(!root.join("old-memory").exists() && !root.join("half").exists() && !root.join("plain").exists());
        assert!(!root.join("superseded").exists());
        // Only the one in use is left, with its note.
        assert_eq!(unused(&root, &w).1, 1);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
