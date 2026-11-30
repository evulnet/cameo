//! Keeping the matte cache in bounds: how big it is, clearing it, and trimming it to a
//! size by deleting the videos played least recently.
//!
//! Only folders with an `alpha.cache` in them count; anything else under the cache root
//! (the worker script) is left alone.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

const FILE: &str = "alpha.cache";

/// A video's cache: its folder, size and when it was last used.
struct Entry {
    dir: PathBuf,
    bytes: u64,
    used: SystemTime,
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
    entries(root).into_iter().filter(|e| std::fs::remove_dir_all(&e.dir).is_err()).count()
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
        match std::fs::remove_dir_all(&old.dir) {
            Ok(()) => {
                log::info!("deleted the matte cache of {} to stay under the cache limit", old.dir.display());
                total -= old.bytes;
            }
            Err(e) => log::debug!("couldn't delete {}: {e}", old.dir.display()),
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
}
