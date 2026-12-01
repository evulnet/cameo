//! What to paste into a bug report: versions, the GPU, how matting runs, the settings
//! that matter, and the end of the log, with the user's videos and folders masked.

use std::path::{Path, PathBuf};

use crate::settings::{self, Settings};
use crate::{ma2, playlist};

/// Lines of the log to include, from the end.
const LOG_LINES: usize = 80;

/// The report. `gpus` are the graphics adapters the launcher found; `videos` the
/// playlist's entries, to mask wherever they appear.
pub fn report(s: &Settings, gpus: &[String], videos: &[PathBuf]) -> String {
    let mut out = String::new();
    let mut line = |k: &str, v: String| out.push_str(&format!("{k}: {v}\n"));
    line("Cameo", env!("CARGO_PKG_VERSION").to_string());
    line("OS", format!("{} {}", std::env::consts::OS, std::env::consts::ARCH));
    let features: Vec<&str> = [
        ("cuda", cfg!(feature = "cuda")),
        ("tensorrt", cfg!(feature = "tensorrt")),
        ("directml", cfg!(feature = "directml")),
        ("coreml", cfg!(feature = "coreml")),
    ]
    .into_iter()
    .filter_map(|(n, on)| on.then_some(n))
    .collect();
    line("Built with", if features.is_empty() { "CPU only".into() } else { features.join(", ") });
    for gpu in gpus {
        line("GPU", gpu.clone());
    }
    line("Matting", format!("{:?}, accel {:?}, hwdec {}", s.matte, s.accel, s.hwdec));
    line("RVM model", s.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    match ma2::locate(s.ma2_python.as_deref(), s.ma2_source.as_deref()) {
        Some(env) => line(
            "MatAnyone 2",
            format!(
                "set up ({}), {} px, {}",
                if s.ma2_python.is_some() { "own Python" } else { "Cameo's" },
                s.ma2_size,
                ma2::Speedups::of(&env.python).describe()
            ),
        ),
        None => line("MatAnyone 2", "not set up".into()),
    }
    line(
        "Overlay",
        format!(
            "size {:.2}, stand {}{}, screen {}, click-through {}, shadow {}",
            s.scale,
            s.stand,
            if s.placed.is_some() { " (moved by the user)" } else { "" },
            s.screen,
            s.click_through,
            s.shadow
        ),
    );
    line("Detailed log", s.debug_log.to_string());
    let log = settings::config_dir().join("cameo.log");
    out.push_str(&format!("\nLast lines of cameo.log:\n{}", tail(&log, LOG_LINES)));
    for (name, file) in [("setup", "setup-matanyone2.log"), ("matting ahead / saving", "save-transparent.log")] {
        let path = settings::config_dir().join(file);
        if path.is_file() {
            out.push_str(&format!("\nLast lines of the {name} log:\n{}", tail(&path, 20)));
        }
    }
    let mut known = videos.to_vec();
    known.extend(playlist::expand(videos).unwrap_or_default());
    mask(&out, &known, home().as_deref())
}

fn home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

/// The last `n` lines of a file (it can be big).
fn tail(path: &Path, n: usize) -> String {
    let Ok(text) = std::fs::read(path) else { return "(none)\n".into() };
    let text = String::from_utf8_lossy(&text);
    let lines: Vec<&str> = text.lines().collect();
    let mut s = lines[lines.len().saturating_sub(n)..].join("\n");
    s.push('\n');
    s
}

/// Extensions of files whose names are the user's business (and the matte cache's, named
/// after the video).
const PRIVATE_EXTENSIONS: &[&str] = &["m3u", "m3u8", "png", "cache", "log"];

/// `text` without the user's videos and folders: the `known` ones (and their names, which
/// the matte cache's folders are named by) as `<video N>`, the home folder as `~`, and
/// any other path to a video, playlist or image as `<file>.ext`.
pub fn mask(text: &str, known: &[PathBuf], home: Option<&Path>) -> String {
    let mut text = text.to_string();
    // Whole paths first, longest first so a folder doesn't cut into its videos' paths.
    let mut paths: Vec<(String, String)> = Vec::new();
    for (i, p) in known.iter().enumerate() {
        let what = if p.is_dir() { "folder" } else { "video" };
        let label = format!("<{what} {}>", i + 1);
        let display = p.display().to_string();
        paths.push((display.replace('\\', "/"), label.clone()));
        paths.push((display.replace('/', "\\"), label.clone()));
        if let Some(stem) = p.file_stem().map(|s| s.to_string_lossy().into_owned())
            && stem.chars().count() >= 3
        {
            paths.push((stem, label));
        }
    }
    paths.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
    paths.dedup_by(|a, b| a.0 == b.0);
    for (p, label) in &paths {
        text = text.replace(p.as_str(), label);
    }
    if let Some(home) = home {
        let h = home.display().to_string();
        if h.len() > 1 {
            text = text.replace(&h, "~").replace(&h.replace('\\', "/"), "~");
        }
    }
    text.lines().map(|l| mask_line(&mask_links(l))).collect::<Vec<_>>().join("\n")
        + if text.ends_with('\n') { "\n" } else { "" }
}

/// Web addresses (of videos downloaded, say) as `<link>`, but for Cameo's own.
fn mask_links(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(at) = [rest.find("http://"), rest.find("https://")].into_iter().flatten().min() {
        out.push_str(&rest[..at]);
        let end = rest[at..].find(|c: char| c.is_whitespace() || "\"'<>)]".contains(c)).map_or(rest.len(), |e| at + e);
        let link = &rest[at..end];
        out.push_str(if link.contains("github.com/evulnet/cameo") { link } else { "<link>" });
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// Masks paths in a line that end in a private extension: from where the path starts
/// (after a quote, `: `, `] `, `(`, or the line's start) to the extension.
fn mask_line(line: &str) -> String {
    let lower = line.to_ascii_lowercase();
    let mut out = String::new();
    let mut from = 0;
    let bytes = line.as_bytes();
    let mut i = 0;
    while let Some(dot) = lower[i..].find('.').map(|d| d + i) {
        i = dot + 1;
        let ext_end = lower[dot + 1..].find(|c: char| !c.is_ascii_alphanumeric()).map_or(lower.len(), |e| e + dot + 1);
        let ext = &lower[dot + 1..ext_end];
        let private = playlist::VIDEO_EXTENSIONS.contains(&ext) || PRIVATE_EXTENSIONS.contains(&ext);
        // A folder (~/.cache/...), not a file.
        let folder = matches!(bytes.get(ext_end), Some(b'/' | b'\\'));
        if !private || folder || dot < from {
            continue;
        }
        // Back to the start of the path; only paths (with a separator) are masked.
        let mut start = dot;
        let mut separator = false;
        // Where a path starts after a space: /, ~, or a drive (C:\).
        let root = |k: usize| {
            matches!(bytes[k], b'/' | b'~' | b'\\')
                || (bytes[k].is_ascii_alphabetic()
                    && bytes.get(k + 1) == Some(&b':')
                    && matches!(bytes.get(k + 2), Some(b'/' | b'\\')))
        };
        while start > from {
            if bytes[start - 1] == b' ' && root(start) {
                break;
            }
            let c = bytes[start - 1];
            let pair = |a: u8| start >= 2 && bytes[start - 2] == a && c == b' ';
            if c == b'"' || c == b'\'' || c == b'(' || c == b'`' || pair(b':') || pair(b']') || pair(b'=') {
                break;
            }
            separator |= c == b'/' || c == b'\\';
            start -= 1;
        }
        if !separator {
            continue;
        }
        out.push_str(&line[from..start]);
        out.push_str("<file>.");
        out.push_str(&line[dot + 1..ext_end]);
        from = ext_end;
        i = ext_end;
    }
    out.push_str(&line[from..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_has_the_basics() {
        let videos = [PathBuf::from("/nowhere/private name.mp4")];
        let r = report(&Settings::default(), &["Some GPU (Vulkan)".into()], &videos);
        println!("{r}");
        assert!(r.starts_with(&format!("Cameo: {}", env!("CARGO_PKG_VERSION"))));
        assert!(r.contains("GPU: Some GPU (Vulkan)") && r.contains("MatAnyone 2: "));
        assert!(!r.contains("private name"));
    }

    #[test]
    fn masks_videos_folders_and_home() {
        let known = [PathBuf::from("/home/someone/Videos/Client Pitch/take 3.mp4")];
        let text = "\
[INFO cameo] playing /home/someone/Videos/Client Pitch/take 3.mp4 (1 of 2)
[INFO cameo] playing /home/someone/Other Stuff/secret plan.MOV (2 of 2)
cache at /home/someone/.cache/cameo/ma2/take 3-1a2b3c/alpha.cache
python: /home/someone/.local/share/cameo/matanyone2-env/venv/bin/python
C:\\Users\\someone\\Videos\\holiday.mkv: no such file
opening \"D:\\Media\\x y\\z.webm\": failed
1.5 fps and 0.25 s, version 0.1.3
yt-dlp: [youtube] Extracting URL: https://www.youtube.com/watch?v=SECRETID (see https://github.com/evulnet/cameo/issues)
";
        let out = mask(text, &known, Some(Path::new("/home/someone")));
        for leak in ["Client", "take 3", "secret", "Other Stuff", "holiday", "x y", "someone", "Media"] {
            assert!(!out.contains(leak), "{leak} leaked:\n{out}");
        }
        assert!(out.contains("<video 1>"), "{out}");
        assert!(out.contains("~/.local/share/cameo/matanyone2-env/venv/bin/python"), "{out}");
        assert!(out.contains("<file>.MOV (2 of 2)"), "{out}");
        assert!(out.contains("<file>.mkv: no such file"), "{out}");
        assert!(out.contains("1.5 fps and 0.25 s, version 0.1.3"), "{out}");
        assert!(
            !out.contains("SECRETID") && out.contains("URL: <link> (see https://github.com/evulnet/cameo/issues)"),
            "{out}"
        );
    }
}
