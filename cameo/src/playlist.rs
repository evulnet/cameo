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
        } else if is_m3u(input) {
            let text = std::fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
            let base = input.parent().unwrap_or(Path::new("."));
            out.extend(
                text.lines()
                    .map(|l| l.trim().trim_start_matches('\u{feff}'))
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .map(|l| base.join(l)),
            );
        } else {
            out.push(input.clone());
        }
    }
    if out.is_empty() {
        bail!("nothing to play");
    }
    Ok(out)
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
        let _ = std::fs::remove_dir_all(&dir);
    }
}
