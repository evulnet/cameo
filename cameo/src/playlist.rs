//! Turning what's given on the command line into a list of videos: files as they are,
//! folders as the videos in them (sorted by name), and .m3u playlists as their entries.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};

/// File extensions treated as video when listing a folder.
pub const VIDEO_EXTENSIONS: &[&str] =
    &["mp4", "m4v", "mov", "mkv", "webm", "avi", "wmv", "flv", "mpg", "mpeg", "ts", "m2ts", "gif", "ogv"];

pub fn is_video(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTENSIONS.iter().any(|v| v.eq_ignore_ascii_case(e)))
}

fn is_m3u(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("m3u") || e.eq_ignore_ascii_case("m3u8"))
}

pub fn expand(inputs: &[PathBuf]) -> anyhow::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    expand_into(inputs, &mut out, 0)?;
    if out.is_empty() {
        bail!("nothing to play");
    }
    Ok(out)
}

/// Playlists can list folders and other playlists (the launcher saves its list as one).
fn expand_into(inputs: &[PathBuf], out: &mut Vec<PathBuf>, depth: usize) -> anyhow::Result<()> {
    for input in inputs {
        if input.is_dir() {
            let mut videos: Vec<PathBuf> = std::fs::read_dir(input)
                .with_context(|| format!("reading {}", input.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && is_video(p))
                .collect();
            sort_by_name(&mut videos);
            if videos.is_empty() {
                log::warn!("no videos in {}", input.display());
            }
            out.extend(videos);
        } else if is_m3u(input) && depth < 4 {
            expand_into(&read_m3u(input)?, out, depth + 1)?;
        } else {
            out.push(input.clone());
        }
    }
    Ok(())
}

/// The entries of an .m3u playlist, relative ones from where it is.
pub fn read_m3u(path: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    Ok(text
        .lines()
        .map(|l| l.trim().trim_start_matches('\u{feff}'))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| base.join(l))
        .collect())
}

/// Saves `entries` (videos, folders or playlists) as an .m3u playlist, as full paths, in
/// UTF-8 (which players take from .m3u8; for .m3u, most do too).
pub fn write_m3u(path: &Path, entries: &[PathBuf]) -> anyhow::Result<()> {
    let mut text = String::from("#EXTM3U\n");
    for e in entries {
        let full = std::path::absolute(e).unwrap_or_else(|_| e.clone());
        text.push_str(&full.to_string_lossy());
        text.push('\n');
    }
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

/// Sorts by file name, with "clip 2" before "clip 10".
pub fn sort_by_name(paths: &mut [PathBuf]) {
    paths.sort_by_cached_key(|p| natural_key(&p.file_name().unwrap_or_default().to_string_lossy()));
}

/// Sorts "clip 2" before "clip 10".
fn natural_key(name: &str) -> Vec<(String, u64)> {
    let mut key = Vec::new();
    let mut text = String::new();
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() {
            let mut n = c.to_digit(10).unwrap() as u64;
            while let Some(d) = chars.peek().and_then(|c| c.to_digit(10)) {
                n = n.saturating_mul(10).saturating_add(d as u64);
                chars.next();
            }
            key.push((std::mem::take(&mut text), n));
        } else {
            text.extend(c.to_lowercase());
        }
    }
    key.push((text, 0));
    key
}

/// Puts `items` in a random order (each order as likely).
pub fn shuffle<T>(items: &mut [T]) {
    use std::hash::{BuildHasher, RandomState};
    // Random enough to pick an order to play in: seeded afresh each time.
    let mut state = RandomState::new().hash_one(std::time::SystemTime::now()) | 1;
    for i in (1..items.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        items.swap(i, (state % (i as u64 + 1)) as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_folders_and_playlists() {
        let dir = std::env::temp_dir().join(format!("cameo-playlist-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for f in ["clip 10.mp4", "clip 2.MKV", "notes.txt", "Clip 1.webm"] {
            std::fs::write(dir.join(f), b"").unwrap();
        }
        std::fs::write(dir.join("list.m3u"), "#EXTM3U\n#EXTINF:1,x\nclip 2.MKV\n\nsub/other.mp4\n").unwrap();
        let names = |v: Vec<PathBuf>| -> Vec<String> {
            v.iter().map(|p| p.strip_prefix(&dir).unwrap().to_string_lossy().replace('\\', "/")).collect()
        };
        assert_eq!(names(expand(std::slice::from_ref(&dir)).unwrap()), ["Clip 1.webm", "clip 2.MKV", "clip 10.mp4"]);
        assert_eq!(names(expand(&[dir.join("list.m3u")]).unwrap()), ["clip 2.MKV", "sub/other.mp4"]);
        assert!(expand(&[dir.join("sub")]).is_err());
        // Saved playlists, with folders in them, play the same.
        write_m3u(&dir.join("saved.m3u8"), &[dir.clone(), dir.join("list.m3u")]).unwrap();
        assert_eq!(read_m3u(&dir.join("saved.m3u8")).unwrap(), [dir.clone(), dir.join("list.m3u")]);
        assert_eq!(
            names(expand(&[dir.join("saved.m3u8")]).unwrap()),
            ["Clip 1.webm", "clip 2.MKV", "clip 10.mp4", "clip 2.MKV", "sub/other.mp4"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shuffles_keeping_every_item() {
        let mut items: Vec<u32> = (0..50).collect();
        shuffle(&mut items);
        assert_ne!(items, (0..50).collect::<Vec<_>>(), "50 in their own order is a 1 in 50! chance");
        items.sort();
        assert_eq!(items, (0..50).collect::<Vec<_>>());
        shuffle(&mut [0u8; 0]);
    }
}
