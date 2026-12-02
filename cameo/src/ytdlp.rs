//! Videos from websites (YouTube and the many others yt-dlp knows), downloaded to play like
//! any other. The downloading is yt-dlp's (https://github.com/yt-dlp/yt-dlp, Unlicense),
//! with the Deno JavaScript runtime (https://deno.com, MIT), which yt-dlp needs for
//! YouTube. Neither ships with Cameo: when asked, it gets them from their GitHub releases
//! (checking them against the releases' SHA-256 sums) into a folder of its own, and keeps
//! its yt-dlp up to date (sites change, and yt-dlp with them). It doesn't use a yt-dlp that's
//! installed otherwise, which may be too old (or, from pip, without what YouTube needs),
//! unless there's no build of yt-dlp for it to get; a Deno on the PATH will do.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anyhow::{Context, bail};

use crate::settings;

const YTDLP_RELEASE: &str = "https://github.com/yt-dlp/yt-dlp/releases/latest/download";
const DENO_RELEASE: &str = "https://github.com/denoland/deno/releases/latest/download";

/// How often Cameo's own yt-dlp updates itself, at most.
const UPDATE_EVERY: Duration = Duration::from_secs(24 * 3600);

/// The largest video size downloaded: the shorter side.
const MAX_HEIGHT: u32 = 1080;

/// Where Cameo keeps the yt-dlp and Deno it gets.
pub fn dir() -> PathBuf {
    settings::data_dir().join("yt-dlp")
}

fn exe(name: &str) -> String {
    if cfg!(windows) { format!("{name}.exe") } else { name.to_string() }
}

/// What downloading uses.
#[derive(Debug, Clone)]
pub struct Tools {
    pub ytdlp: PathBuf,
    /// Whether that's Cameo's own (which it keeps up to date).
    pub ours: bool,
    /// For yt-dlp's --js-runtimes: "deno:PATH", if there's one.
    pub js: Option<String>,
}

/// Cameo's own yt-dlp (or, where it can't get one, one on the PATH), and Deno.
pub fn locate() -> Option<Tools> {
    let ours = dir().join(exe("yt-dlp"));
    let (ytdlp, is_ours) = if ours.is_file() {
        (ours, true)
    } else if ytdlp_asset().is_none() {
        (on_path("yt-dlp")?, false)
    } else {
        return None;
    };
    Some(Tools { ytdlp, ours: is_ours, js: js_runtime() })
}

/// Cameo's Deno, or one on the PATH.
fn js_runtime() -> Option<String> {
    let ours = dir().join(exe("deno"));
    let deno = if ours.is_file() { ours } else { on_path("deno")? };
    Some(format!("deno:{}", deno.display()))
}

/// What Cameo would have to get to download videos ("yt-dlp", "Deno"), for this machine.
pub fn missing() -> Vec<&'static str> {
    let mut m = Vec::new();
    if locate().is_none() {
        m.push("yt-dlp");
    }
    if js_runtime().is_none() {
        m.push("Deno");
    }
    m
}

/// Whether Cameo can get what's missing here (there are builds of it for this OS and
/// processor).
pub fn can_fetch() -> bool {
    missing().iter().all(|m| if *m == "Deno" { deno_asset().is_some() } else { ytdlp_asset().is_some() })
}

fn on_path(name: &str) -> Option<PathBuf> {
    let name = exe(name);
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(&name)).find(|p| p.is_file())
}

fn ytdlp_asset() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "yt-dlp.exe",
        ("windows", "aarch64") => "yt-dlp_arm64.exe",
        ("macos", _) => "yt-dlp_macos",
        ("linux", "x86_64") => "yt-dlp_linux",
        ("linux", "aarch64") => "yt-dlp_linux_aarch64",
        _ => return None,
    })
}

fn deno_asset() -> Option<String> {
    let arch = match std::env::consts::ARCH {
        a @ ("x86_64" | "aarch64") => a,
        _ => return None,
    };
    let target = match std::env::consts::OS {
        "windows" => "pc-windows-msvc",
        "macos" => "apple-darwin",
        "linux" => "unknown-linux-gnu",
        _ => return None,
    };
    Some(format!("deno-{arch}-{target}.zip"))
}

/// Gets what's missing (see [`missing`]) into [`dir`]; `status` hears what it's doing.
pub fn fetch(status: &dyn Fn(&str)) -> anyhow::Result<()> {
    let dir = dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("making {}", dir.display()))?;
    let missing = missing();
    if missing.contains(&"yt-dlp") {
        let asset = ytdlp_asset().context("there's no yt-dlp for this system to get; install it yourself")?;
        status("Getting yt-dlp…");
        let sums = download_text(&format!("{YTDLP_RELEASE}/SHA2-256SUMS"))?;
        let want = sums
            .lines()
            .find_map(|l| {
                let (sum, name) = l.split_once(char::is_whitespace)?;
                (name.trim() == asset).then(|| sum.to_ascii_lowercase())
            })
            .context("yt-dlp's release has no checksum for it")?;
        let data = download_bytes(&format!("{YTDLP_RELEASE}/{asset}"), &dir)?;
        check_sum(&data, &want, "yt-dlp")?;
        install(&data, &dir.join(exe("yt-dlp")))?;
        // It's up to date.
        touch(&update_stamp());
    }
    if missing.contains(&"Deno") {
        let asset = deno_asset().context("there's no Deno for this system to get; install it yourself")?;
        status("Getting Deno, which yt-dlp needs for YouTube…");
        let sum_file = download_text(&format!("{DENO_RELEASE}/{asset}.sha256sum"))?;
        let want = first_sha256(&sum_file).context("Deno's release has no checksum for it")?;
        let zip = download_bytes(&format!("{DENO_RELEASE}/{asset}"), &dir)?;
        check_sum(&zip, &want, "Deno")?;
        let deno = unzip_one(&zip, &exe("deno")).context("reading Deno's zip file")?;
        install(&deno, &dir.join(exe("deno")))?;
    }
    Ok(())
}

fn curl() -> Command {
    let mut c = Command::new("curl");
    cameo_core::no_console(&mut c);
    c.args(["-fsSL", "--retry", "2", "--connect-timeout", "20"]);
    c
}

/// curl with `args`, tried three times: GitHub's downloads now and then fail with odd
/// errors that curl's own --retry doesn't count as passing.
fn run_curl(args: &[&std::ffi::OsStr]) -> anyhow::Result<std::process::Output> {
    let mut tries = 0;
    loop {
        let out = curl().args(args).stdin(Stdio::null()).output().context("running curl")?;
        tries += 1;
        if out.status.success() || tries == 3 {
            return Ok(out);
        }
        log::debug!("curl failed ({}), trying again", String::from_utf8_lossy(&out.stderr).trim());
        std::thread::sleep(Duration::from_secs(2 * tries));
    }
}

fn download_text(url: &str) -> anyhow::Result<String> {
    let out = run_curl(&[url.as_ref()])?;
    if !out.status.success() {
        bail!("couldn't download {url}: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Through a file in `dir` (it's tens of MB).
fn download_bytes(url: &str, dir: &Path) -> anyhow::Result<Vec<u8>> {
    let tmp = dir.join("download.part");
    let out = run_curl(&["-o".as_ref(), tmp.as_os_str(), url.as_ref()])?;
    let data = if out.status.success() { std::fs::read(&tmp).ok() } else { None };
    let _ = std::fs::remove_file(&tmp);
    match data {
        Some(d) => Ok(d),
        None => bail!("couldn't download {url}: {}", String::from_utf8_lossy(&out.stderr).trim()),
    }
}

fn check_sum(data: &[u8], want: &str, what: &str) -> anyhow::Result<()> {
    let got: String = hmac_sha256::Hash::hash(data).iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        bail!("{what} didn't download correctly (its checksum is wrong); try again");
    }
    Ok(())
}

/// The first SHA-256 (64 hex digits) in a checksum file, lowercase. Deno's are in two
/// formats: "SUM  file", and PowerShell's Get-FileHash listing for Windows.
fn first_sha256(text: &str) -> Option<String> {
    text.split(|c: char| !c.is_ascii_hexdigit()).find(|w| w.len() == 64).map(|w| w.to_ascii_lowercase())
}

/// Writes an executable, through a temporary file so a half-written one is never found.
fn install(data: &[u8], path: &Path) -> anyhow::Result<()> {
    let tmp = path.with_extension("new");
    std::fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// The file called `name` in a zip archive (stored or deflated).
fn unzip_one(zip: &[u8], name: &str) -> anyhow::Result<Vec<u8>> {
    let u16_at = |i: usize| -> anyhow::Result<usize> {
        Ok(u16::from_le_bytes(zip.get(i..i + 2).context("cut short")?.try_into()?) as usize)
    };
    let u32_at = |i: usize| -> anyhow::Result<usize> {
        Ok(u32::from_le_bytes(zip.get(i..i + 4).context("cut short")?.try_into()?) as usize)
    };
    // The end of central directory record, at most 64 KB (its comment) from the end.
    let from = zip.len().saturating_sub(22 + 65535);
    let end = (from..zip.len().saturating_sub(21))
        .rev()
        .find(|&i| zip[i..].starts_with(b"PK\x05\x06"))
        .context("not a zip file")?;
    let entries = u16_at(end + 10)?;
    let mut at = u32_at(end + 16)?;
    for _ in 0..entries {
        if !zip.get(at..).is_some_and(|z| z.starts_with(b"PK\x01\x02")) {
            bail!("damaged zip file");
        }
        let method = u16_at(at + 10)?;
        let size = u32_at(at + 20)?;
        let (name_len, extra, comment) = (u16_at(at + 28)?, u16_at(at + 30)?, u16_at(at + 32)?);
        let local = u32_at(at + 42)?;
        let entry = zip.get(at + 46..at + 46 + name_len).context("cut short")?;
        at += 46 + name_len + extra + comment;
        if entry.rsplit(|&c| c == b'/').next() != Some(name.as_bytes()) {
            continue;
        }
        if !zip.get(local..).is_some_and(|z| z.starts_with(b"PK\x03\x04")) {
            bail!("damaged zip file");
        }
        let start = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
        let data = zip.get(start..start + size).context("cut short")?;
        return match method {
            0 => Ok(data.to_vec()),
            8 => {
                let mut out = Vec::new();
                flate2::read::DeflateDecoder::new(data).read_to_end(&mut out)?;
                Ok(out)
            }
            m => bail!("compressed in a way that isn't supported ({m})"),
        };
    }
    bail!("{name} isn't in it")
}

fn update_stamp() -> PathBuf {
    dir().join("updated")
}

fn touch(path: &Path) {
    let _ = std::fs::write(path, b"");
}

/// Whether `url` looks like something to download.
pub fn is_url(url: &str) -> bool {
    let u = url.trim();
    (u.starts_with("https://") || u.starts_with("http://")) && u.len() > 10 && !u.contains(char::is_whitespace)
}

/// Where downloads go by default: the Videos folder's Cameo folder (Movies on macOS).
pub fn default_dir() -> PathBuf {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let videos = std::env::var_os("XDG_VIDEOS_DIR")
        .filter(|_| cfg!(target_os = "linux"))
        .map(PathBuf::from)
        .or_else(|| home.map(|h| h.join(if cfg!(target_os = "macos") { "Movies" } else { "Videos" })))
        .unwrap_or_else(|| PathBuf::from("."));
    videos.join("Cameo")
}

#[derive(Default)]
struct State {
    /// Bytes done and in all of the file being downloaded (0: not known), and which file
    /// (the video and its sound come separately), from 1.
    progress: (u64, u64, u32),
    /// Videos finished and not yet taken.
    files: Vec<PathBuf>,
    /// yt-dlp's process, while it runs.
    pid: Option<u32>,
    /// What it said last that was an error.
    error: Option<String>,
    finished: bool,
}

/// A download, running on a thread of its own.
pub struct Download {
    state: Arc<Mutex<State>>,
    cancelled: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<anyhow::Result<()>>>,
}

impl Download {
    /// Starts downloading `url` into `dir`. `own_group`: run yt-dlp in a process group of
    /// its own (Unix), so cancel() stops what it starts too; not from a terminal, where
    /// Ctrl+C should reach it.
    pub fn start(tools: Tools, url: &str, dir: PathBuf, own_group: bool) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (s, c, url) = (state.clone(), cancelled.clone(), url.trim().to_string());
        let thread = std::thread::Builder::new()
            .name("download".into())
            .spawn(move || {
                let result = run(&tools, &url, &dir, &s, &c, own_group);
                s.lock().unwrap().finished = true;
                result
            })
            .expect("starting a thread");
        Self { state, cancelled, thread: Some(thread) }
    }

    /// How far it's got: the fraction of the file being downloaded (if known), and which.
    pub fn progress(&self) -> (Option<f32>, u32) {
        let (done, total, part) = self.state.lock().unwrap().progress;
        ((total > 0).then(|| (done as f32 / total as f32).min(1.0)), part)
    }

    /// Videos finished since the last call.
    pub fn take_files(&self) -> Vec<PathBuf> {
        std::mem::take(&mut self.state.lock().unwrap().files)
    }

    pub fn finished(&self) -> bool {
        self.state.lock().unwrap().finished
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(pid) = self.state.lock().unwrap().pid {
            kill_tree(pid);
        }
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Once finished: whether it worked (cancelling counts as working).
    pub fn result(&mut self) -> anyhow::Result<()> {
        match self.thread.take() {
            Some(t) => t.join().unwrap_or_else(|_| bail!("the download stopped unexpectedly")),
            None => Ok(()),
        }
    }
}

fn hidden(program: &Path) -> Command {
    let mut c = Command::new(program);
    cameo_core::no_console(&mut c);
    c
}

fn run(
    tools: &Tools,
    url: &str,
    dir: &Path,
    state: &Mutex<State>,
    cancelled: &AtomicBool,
    own_group: bool,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    // Ours update themselves, once a day at most: sites change, and old versions of yt-dlp
    // stop working (and new ones may want a newer Deno).
    let stamp = update_stamp();
    let stale = std::fs::metadata(&stamp)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .is_none_or(|age| age > UPDATE_EVERY);
    if tools.ours && stale {
        log::info!("updating yt-dlp");
        let out = hidden(&tools.ytdlp).arg("-U").stdin(Stdio::null()).output();
        match out {
            Ok(o) if o.status.success() => touch(&stamp),
            Ok(o) => log::warn!("couldn't update yt-dlp: {}", String::from_utf8_lossy(&o.stdout).trim()),
            Err(e) => log::warn!("couldn't update yt-dlp: {e}"),
        }
        let deno = self::dir().join(exe("deno"));
        if tools.js.as_deref() == Some(&format!("deno:{}", deno.display())) {
            log::info!("updating Deno");
            let out = hidden(&deno).args(["upgrade", "--quiet"]).stdin(Stdio::null()).output();
            match out {
                Ok(o) if o.status.success() => {}
                Ok(o) => log::warn!("couldn't update Deno: {}", String::from_utf8_lossy(&o.stderr).trim()),
                Err(e) => log::warn!("couldn't update Deno: {e}"),
            }
        }
    }
    if cancelled.load(Ordering::SeqCst) {
        return Ok(());
    }
    let started = SystemTime::now();
    let mut cmd = hidden(&tools.ytdlp);
    cmd.args(["--no-playlist", "--newline", "--progress", "--no-mtime", "--encoding", "utf-8"])
        // Prefer H.264 (which every GPU decodes) and AAC, at most 1080p.
        .args(["-S", &format!("res:{MAX_HEIGHT},vcodec:h264,acodec:aac"), "--merge-output-format", "mp4"])
        .args(["--match-filter", "!is_live"])
        .arg("-P")
        .arg(dir)
        .args(["-o", "%(title).150B [%(id)s].%(ext)s"])
        .args([
            "--progress-template",
            "download:cameo-progress %(progress.downloaded_bytes)s %(progress.total_bytes)s %(progress.total_bytes_estimate)s",
        ])
        .args(["--print", "after_move:cameo-file %(filepath)s"]);
    if let Some(js) = &tools.js {
        cmd.args(["--js-runtimes", js]);
    }
    cmd.arg("--").arg(url).env("PYTHONUTF8", "1");
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    if own_group {
        // A group of its own, to stop it with what it starts (ffmpeg; and yt-dlp's
        // standalone builds are a launcher and the program).
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(not(unix))]
    let _ = own_group;
    let mut child = cmd.spawn().with_context(|| format!("running {}", tools.ytdlp.display()))?;
    state.lock().unwrap().pid = Some(child.id());
    if cancelled.load(Ordering::SeqCst) {
        kill_tree(child.id());
    }
    let (stdout, stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    // What it prints and its progress may come on either.
    let read = |stream: &mut dyn Read| {
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            read_line(&line, state);
        }
    };
    std::thread::scope(|s| {
        s.spawn(|| read(&mut { stderr }));
        read(&mut { stdout });
    });
    let status = child.wait()?;
    state.lock().unwrap().pid = None;
    if cancelled.load(Ordering::SeqCst) {
        remove_partial(dir, started);
        return Ok(());
    }
    if !status.success() {
        remove_partial(dir, started);
        let error = state.lock().unwrap().error.take();
        let got = !state.lock().unwrap().files.is_empty();
        match error {
            Some(e) => bail!("{}", explain(&e)),
            None if got => {}
            None => bail!("yt-dlp stopped ({status})"),
        }
    }
    Ok(())
}

fn read_line(line: &str, state: &Mutex<State>) {
    if let Some(rest) = line.strip_prefix("cameo-progress ") {
        let n: Vec<u64> = rest.split(' ').map(|w| w.parse::<f64>().map_or(0, |v| v as u64)).collect();
        let (done, total) =
            (n.first().copied().unwrap_or(0), n.get(1).copied().filter(|&t| t > 0).or(n.get(2).copied()));
        let mut st = state.lock().unwrap();
        let (last, _, part) = st.progress;
        // A new file starts from 0.
        let part = if part == 0 || done < last / 2 { part + 1 } else { part };
        st.progress = (done, total.unwrap_or(0), part);
    } else if let Some(path) = line.strip_prefix("cameo-file ") {
        log::info!("downloaded a video");
        state.lock().unwrap().files.push(PathBuf::from(path.trim()));
    } else if let Some(e) = line.strip_prefix("ERROR: ") {
        state.lock().unwrap().error = Some(e.to_string());
    } else if !line.trim().is_empty() {
        log::debug!("yt-dlp: {line}");
    }
}

/// yt-dlp's error, said plainly where it's a common one.
fn explain(error: &str) -> String {
    let e = error.to_ascii_lowercase();
    // "[youtube] abc: Video unavailable" -> "Video unavailable"
    let plain = error.splitn(3, ": ").last().filter(|_| error.starts_with('[')).unwrap_or(error);
    if e.contains("is not a valid url") || e.contains("unsupported url") {
        "that link isn't one yt-dlp can download from".into()
    } else if e.contains("does not pass filter") && e.contains("is_live") {
        "that's a live stream; Cameo can only play videos that have ended".into()
    } else if e.contains("sign in") || e.contains("private video") || e.contains("members-only") {
        format!("the site wants you signed in for that video ({plain})")
    } else if e.contains("unable to download") || e.contains("getaddrinfo") || e.contains("timed out") {
        format!("couldn't reach the site ({plain})")
    } else {
        plain.to_string()
    }
}

/// What a stopped download leaves behind, from since it started: yt-dlp's part files, the
/// picture and sound downloaded apart, and their being put together.
fn remove_partial(dir: &Path, since: SystemTime) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let partial = name.ends_with(".part")
            || name.ends_with(".ytdl")
            || name.contains(".part-Frag")
            || name.contains("].temp.")
            || is_piece(&name);
        let new = e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t >= since);
        if partial && new {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// A video's picture or sound alone, downloaded to be put together: "title [id].f299.mp4".
fn is_piece(name: &str) -> bool {
    name.rsplit_once('.')
        .and_then(|(stem, _)| stem.rsplit_once(".f"))
        .is_some_and(|(_, id)| !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        && name.contains(" [")
}

fn kill_tree(pid: u32) {
    let pid = pid.to_string();
    let mut kill = if cfg!(windows) {
        let mut c = Command::new("taskkill");
        c.args(["/T", "/F", "/PID", &pid]);
        c
    } else {
        let mut c = Command::new("kill");
        c.args(["-KILL", "--", &format!("-{pid}")]);
        c
    };
    cameo_core::no_console(&mut kill);
    let _ = kill.stdout(Stdio::null()).stderr(Stdio::null()).status();
}

/// `cameo download`: downloads `urls` (getting yt-dlp first if need be) and says where
/// they went. Not in the Microsoft Store build.
#[cfg(not(feature = "store"))]
pub fn download_command(urls: &[String], dir: Option<PathBuf>) -> anyhow::Result<()> {
    if !missing().is_empty() {
        if !can_fetch() {
            bail!("downloading needs yt-dlp, and Deno for YouTube; install them");
        }
        fetch(&|s| eprintln!("{s}"))?;
    }
    let tools = locate().context("yt-dlp isn't there after getting it")?;
    let dir = dir.unwrap_or_else(|| settings::Settings::load().download_dir.unwrap_or_else(default_dir));
    for url in urls {
        if !is_url(url) {
            bail!("{url} isn't a web address (https://...)");
        }
        let mut d = Download::start(tools.clone(), url, dir.clone(), false);
        let mut shown = (u32::MAX, u32::MAX);
        while !d.finished() {
            std::thread::sleep(Duration::from_millis(250));
            if let (Some(f), part) = d.progress() {
                let pct = (f * 100.0) as u32 / 10 * 10;
                if (part, pct) != shown {
                    eprintln!("file {part}: {pct}%");
                    shown = (part, pct);
                }
            }
            for f in d.take_files() {
                println!("{}", f.display());
            }
        }
        for f in d.take_files() {
            println!("{}", f.display());
        }
        d.result()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_checksum_files() {
        let windows = "\r\nAlgorithm : SHA256\r\nHash      : CBA84B26E0DF5AE7F74FC66B86A95B866872A86292EBD84FA1E959927EDD93BF\r\nPath      : C:\\a\\deno.zip\r\n";
        assert_eq!(first_sha256(windows).unwrap(), "cba84b26e0df5ae7f74fc66b86a95b866872a86292ebd84fa1e959927edd93bf");
        let unix =
            "e8665ed64d6b9172773e812f891fb707a0cb1ee8d9ef4fc1acb00cabee4c5256  deno-x86_64-unknown-linux-gnu.zip\n";
        assert_eq!(first_sha256(unix).unwrap(), "e8665ed64d6b9172773e812f891fb707a0cb1ee8d9ef4fc1acb00cabee4c5256");
        assert_eq!(first_sha256("nothing here"), None);
        assert!(check_sum(b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "x").is_ok());
        assert!(check_sum(b"abd", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "x").is_err());
    }

    #[test]
    fn unzips_a_file() {
        // A README (deflated), then deno-dir/deno ("hello deno" 50 times, deflated), made
        // with Python's zipfile.
        let hex = [
            "504b03041400000008000000215c8316dc8c030000000100000006000000524541444d45ab0000504b03041400000008",
            "000000215cb6ddbc7713000000260200000d00000064656e6f2d6469722f64656e6fcb48cdc9c9574849cdcbe7ca1865",
            "8e32b13301504b010214031400000008000000215c8316dc8c0300000001000000060000000000000000000000800100",
            "000000524541444d45504b010214031400000008000000215cb6ddbc7713000000260200000d00000000000000000000",
            "0080012700000064656e6f2d6469722f64656e6f504b050600000000020002006f000000650000000000",
        ]
        .concat();
        let zip: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        assert_eq!(unzip_one(&zip, "deno").unwrap(), "hello deno\n".repeat(50).as_bytes());
        assert_eq!(unzip_one(&zip, "README").unwrap(), b"x");
        assert!(unzip_one(&zip, "other").is_err());
        assert!(unzip_one(b"not a zip", "deno").is_err());
        assert!(unzip_one(&zip[..zip.len() - 30], "deno").is_err());
    }

    #[test]
    fn follows_progress_and_files() {
        let st = Mutex::new(State::default());
        read_line("cameo-progress 100 1000 NA", &st);
        assert_eq!(st.lock().unwrap().progress, (100, 1000, 1));
        read_line("cameo-progress 900 NA 1000.5", &st);
        assert_eq!(st.lock().unwrap().progress, (900, 1000, 1));
        read_line("cameo-progress 10 200 NA", &st);
        assert_eq!(st.lock().unwrap().progress, (10, 200, 2));
        read_line("cameo-file /x/A video [abc].mp4", &st);
        read_line("ERROR: [youtube] abc: Video unavailable", &st);
        let s = st.lock().unwrap();
        assert_eq!(s.files, [PathBuf::from("/x/A video [abc].mp4")]);
        assert_eq!(explain(s.error.as_deref().unwrap()), "Video unavailable");
    }

    #[test]
    fn tells_pieces() {
        assert!(is_piece("A video [abc].f299.mp4"));
        assert!(is_piece("A video [abc].f251-drc.webm"));
        assert!(!is_piece("A video [abc].mp4"));
        assert!(!is_piece("holiday.f.mp4"));
    }

    #[test]
    fn tells_urls() {
        assert!(is_url("https://www.youtube.com/watch?v=abc"));
        assert!(is_url("  http://example.com/v.mp4 "));
        assert!(!is_url("youtube.com/watch?v=abc"));
        assert!(!is_url("https://a b"));
        assert!(!is_url("C:\\video.mp4"));
    }
}
