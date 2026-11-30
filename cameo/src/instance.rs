//! One overlay for videos opened one at a time: `cameo play --enqueue` (what the right-click
//! menu runs) hands its videos to an overlay that's already playing, if there is one.
//! Explorer runs the menu command once per selected file, so this also gathers a
//! multi-file selection into one playlist.
//!
//! The first instance listens on a localhost port that's derived from the user name; the
//! port being taken is what says an instance is running. It writes a random token to a file
//! only the user can read, and only accepts connections that send it, so other users can't
//! make it play things.

use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use crate::settings;

/// What `claim` found.
pub enum Claim {
    /// Another instance took the videos; this one has nothing to do.
    Handed,
    /// This is the first instance: it gets videos other instances are given.
    First(Videos),
    /// Couldn't tell (the port is used by something else): play without sharing.
    Alone,
}

/// Videos handed over by later instances, as they arrive.
pub struct Videos(Receiver<Vec<PathBuf>>);

impl Videos {
    /// Waits `wait` for other instances started at the same time (a multi-file selection),
    /// and returns what they gave.
    pub fn gather(&self, wait: Duration) -> Vec<PathBuf> {
        let end = Instant::now() + wait;
        let mut out = Vec::new();
        while let Some(left) = end.checked_duration_since(Instant::now()) {
            match self.0.recv_timeout(left) {
                Ok(v) => out.extend(v),
                Err(_) => break,
            }
        }
        out
    }

    /// Calls `f` with each batch that arrives from now on, on a thread of its own.
    pub fn forward(self, mut f: impl FnMut(Vec<PathBuf>) + Send + 'static) {
        std::thread::spawn(move || {
            for v in self.0 {
                f(v);
            }
        });
    }
}

fn port() -> u16 {
    let user = std::env::var("USERNAME").or_else(|_| std::env::var("USER")).unwrap_or_default();
    // FNV-1a: stable across runs and builds, unlike std's hasher.
    let hash = user.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    49152 + (hash % 16000) as u16
}

fn token_file() -> PathBuf {
    settings::config_dir().join("instance")
}

/// Absolute, so the instance that plays them finds them whatever its working directory.
fn absolute(videos: &[PathBuf]) -> Vec<PathBuf> {
    videos.iter().map(|v| std::path::absolute(v).unwrap_or_else(|_| v.clone())).collect()
}

pub fn claim(videos: &[PathBuf]) -> Claim {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port()));
    let videos = absolute(videos);
    // Several instances start at once for a multi-file selection: one gets the port, the
    // others hand their videos to it. The first may not have written its token yet, so
    // retry for a moment.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match TcpListener::bind(addr) {
            Ok(listener) => return listen(listener),
            Err(_) => match hand_over(addr, &videos) {
                Ok(()) => return Claim::Handed,
                Err(e) if Instant::now() < deadline => {
                    log::debug!("couldn't hand over to the running instance yet: {e:#}");
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => {
                    log::warn!("port {} is taken, but not by cameo ({e:#}); playing separately", addr.port());
                    return Claim::Alone;
                }
            },
        }
    }
}

fn hand_over(addr: SocketAddr, videos: &[PathBuf]) -> anyhow::Result<()> {
    let token = std::fs::read_to_string(token_file())?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut message = format!("{}\n", token.trim());
    for v in videos {
        message.push_str(&v.to_string_lossy());
        message.push('\n');
    }
    message.push('\n');
    stream.write_all(message.as_bytes())?;
    let mut reply = String::new();
    BufReader::new(stream).read_line(&mut reply)?;
    anyhow::ensure!(reply.trim() == "ok", "unexpected reply {reply:?}");
    log::info!("handed {} video(s) to the overlay that's already playing", videos.len());
    Ok(())
}

fn listen(listener: TcpListener) -> Claim {
    let token = new_token();
    if let Err(e) = write_private(&token_file(), &token) {
        log::warn!("couldn't write {}: {e}; videos opened later play separately", token_file().display());
        return Claim::Alone;
    }
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if let Err(e) = receive(stream, &token, &tx) {
                log::debug!("ignoring a connection: {e:#}");
            }
        }
    });
    Claim::First(Videos(rx))
}

fn receive(stream: TcpStream, token: &str, tx: &Sender<Vec<PathBuf>>) -> anyhow::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut reader = BufReader::new(&stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    anyhow::ensure!(line.trim() == token, "wrong token");
    let mut videos = Vec::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        videos.push(PathBuf::from(line.trim_end_matches(['\r', '\n'])));
    }
    (&stream).write_all(b"ok\n")?;
    if !videos.is_empty() {
        let _ = tx.send(videos);
    }
    Ok(())
}

/// Random enough to not be guessed by another local user: the OS's hash seeds, the time
/// and the process ID, mixed.
fn new_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::new();
    for i in 0..2u64 {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(i);
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        h.write_u32(std::process::id());
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

/// Writes a file only this user can read. (On Windows, files in %APPDATA% already are.)
fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)?.write_all(text.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hands_videos_to_the_first_instance() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let _ = receive(stream, "secret", &tx);
            }
        });
        // Wrong token: refused.
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(b"guess\n/a.mp4\n\n").unwrap();
        let mut reply = String::new();
        let _ = BufReader::new(s).read_line(&mut reply);
        assert_eq!(reply, "");
        // Right token.
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(b"secret\n/a.mp4\n/b c.mkv\n\n").unwrap();
        let mut reply = String::new();
        BufReader::new(s).read_line(&mut reply).unwrap();
        assert_eq!(reply, "ok\n");
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            [PathBuf::from("/a.mp4"), PathBuf::from("/b c.mkv")]
        );
        assert_ne!(new_token(), new_token());
    }
}
