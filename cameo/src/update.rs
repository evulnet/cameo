//! Whether there's a newer release: one request for the releases page's "latest" link,
//! which redirects to the newest release's tag, with the system's curl (Windows 10 and
//! later, macOS and most Linux have it), in the background. Nothing is sent but the
//! request itself.

use std::process::Command;
use std::sync::mpsc::{self, Receiver};

pub const RELEASES: &str = "https://github.com/evulnet/cameo/releases";

/// Starts the check; the answer is the newest release's version (without a "v"), or
/// `None` if it couldn't be found out.
pub fn check() -> Receiver<Option<String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let latest = latest();
        log::debug!("newest release: {latest:?}");
        let _ = tx.send(latest);
    });
    rx
}

fn latest() -> Option<String> {
    let mut command = Command::new("curl");
    command.args(["-fsSI", "--max-time", "15", &format!("{RELEASES}/latest")]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = command.output().ok()?;
    if !out.status.success() {
        return None;
    }
    tag_of(&String::from_utf8_lossy(&out.stdout))
}

/// The version in a redirect to ".../releases/tag/v1.2.3".
fn tag_of(headers: &str) -> Option<String> {
    let location = headers.lines().find_map(|l| {
        let (name, value) = l.split_once(':')?;
        name.trim().eq_ignore_ascii_case("location").then(|| value.trim())
    })?;
    let tag = location.rsplit_once("/tag/")?.1.trim_end_matches('/');
    let version = tag.strip_prefix('v').unwrap_or(tag);
    parse(version).is_some().then(|| version.to_string())
}

/// "1.2.3" (or "1.2.3-beta.1": a pre-release, which comes before 1.2.3).
fn parse(version: &str) -> Option<(Vec<u64>, bool)> {
    let (numbers, pre) = match version.split_once('-') {
        Some((n, _)) => (n, true),
        None => (version, false),
    };
    let numbers: Vec<u64> = numbers.split('.').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    Some((numbers, pre))
}

/// Whether `latest` is newer than `current`.
pub fn is_newer(latest: &str, current: &str) -> bool {
    let (Some((mut a, a_pre)), Some((mut b, b_pre))) = (parse(latest), parse(current)) else { return false };
    let n = a.len().max(b.len());
    a.resize(n, 0);
    b.resize(n, 0);
    a > b || (a == b && b_pre && !a_pre)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_redirect() {
        let headers = "HTTP/2 302\r\ndate: x\r\nLocation: https://github.com/evulnet/cameo/releases/tag/v0.2.0\r\n\r\n";
        assert_eq!(tag_of(headers).as_deref(), Some("0.2.0"));
        assert_eq!(tag_of("HTTP/2 302\r\nlocation: https://github.com/evulnet/cameo/releases\r\n"), None);
        assert_eq!(tag_of("HTTP/2 404\r\n"), None);
    }

    #[test]
    fn compares_versions() {
        assert!(is_newer("0.2.0", "0.1.3"));
        assert!(is_newer("0.10.0", "0.9.9"));
        assert!(is_newer("1.0", "0.9.0"));
        assert!(is_newer("1.0.0", "1.0.0-beta.1"));
        assert!(!is_newer("0.1.3", "0.1.3"));
        assert!(!is_newer("0.1.2", "0.1.3"));
        assert!(!is_newer("1.0.0-beta.1", "1.0.0"));
        assert!(!is_newer("nonsense", "0.1.3"));
    }
}
