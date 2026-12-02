//! The sample video cameo comes with, so there's something to play straight away.

use std::path::{Path, PathBuf};

use super::Launcher;
use crate::settings::find_resource;

const DIR: &str = "samples";
const NAME: &str = "sign-language-alphabet.mp4";
pub(super) const CREDIT: &str = "\"Alphabets - Ghanaian Sign Language\" by Uprising Man (Wikimedia Commons), CC0";

/// Where it is, if this copy of cameo has it.
pub(super) fn path() -> Option<PathBuf> {
    let p = find_resource(&Path::new(DIR).join(NAME));
    if !p.is_file() {
        return None;
    }
    Some(std::path::absolute(&p).unwrap_or(p))
}

fn is_sample(p: &Path) -> bool {
    p.file_name().is_some_and(|n| n == NAME) && p.parent().and_then(Path::file_name).is_some_and(|d| d == DIR)
}

/// Points the playlist's entry for the sample at where it is now: the Microsoft Store
/// installs each version in a folder of its own, so the old one is gone after an update.
pub(super) fn follow(playlist: &mut [PathBuf]) {
    follow_to(playlist, path);
}

fn follow_to(playlist: &mut [PathBuf], now: impl FnOnce() -> Option<PathBuf>) {
    let now = std::cell::LazyCell::new(now);
    for entry in playlist.iter_mut().filter(|e| is_sample(e) && !e.exists()) {
        if let Some(p) = &*now {
            *entry = p.clone();
        }
    }
}

impl Launcher {
    /// Adds the sample to the playlist (once), and plays it if `play`.
    pub(super) fn add_sample(&mut self, play: bool) {
        let Some(p) = path() else {
            self.message = Some(("The sample video isn't here.".into(), true));
            return;
        };
        if !self.settings.playlist.contains(&p) {
            self.add([p.clone()]);
        }
        if play {
            self.play_these(&[p]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_sample_and_follows_it_when_it_moves() {
        // (find_resource doesn't look as far up as where cargo puts tests.)
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(DIR).join(NAME);
        assert!(p.is_file() && is_sample(&p));
        let old = PathBuf::from("/gone/1.0.0.0/samples").join(NAME);
        let other = PathBuf::from("/gone/other.mp4");
        let mut list = vec![old, other.clone()];
        follow_to(&mut list, || Some(p.clone()));
        assert_eq!(list, vec![p, other]);
    }
}
