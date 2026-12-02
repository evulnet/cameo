//! Matted alpha planes on disk, one compressed record per frame, so a slow model only
//! ever processes each frame once: replays and seeks into matted parts are instant.
//!
//! The file is append-only: a header, then records of (frame index u64, length u32,
//! LZ4 data). The index lives in memory and is rebuilt by scanning the file on open;
//! a torn record at the end (from a crash) is cut off.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use anyhow::{Context, bail};

const MAGIC: &[u8; 8] = b"CAMEOAC1";
const HEADER: u64 = 16;
const RECORD_HEADER: usize = 12;
/// How long to wait for another user of the cache to let go of it.
const LOCK_WAIT: Duration = Duration::from_millis(if cfg!(test) { 500 } else { 10_000 });

pub struct AlphaCache {
    width: u32,
    height: u32,
    inner: Mutex<Inner>,
    added: Condvar,
}

struct Inner {
    file: File,
    end: u64,
    /// (offset of the data, compressed length) per frame.
    index: Vec<Option<(u64, u32)>>,
    count: u64,
}

impl AlphaCache {
    /// Opens the cache at `path`, or creates it. A file for a different frame size is replaced.
    pub fn open(path: &Path, width: u32, height: u32) -> anyhow::Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        // Another cameo writing to it too would write over its records. The last one to
        // have this video open may still be letting go of it (its matting stops at its
        // next step), so wait a little.
        let since = std::time::Instant::now();
        loop {
            match file.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) if since.elapsed() < LOCK_WAIT => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(std::fs::TryLockError::WouldBlock) => {
                    bail!("another Cameo is matting this video right now (matting ahead, or playing it)")
                }
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(e).with_context(|| format!("locking {}", path.display()));
                }
            }
        }
        let mut inner = Inner { file, end: HEADER, index: Vec::new(), count: 0 };
        let file = &mut inner.file;
        match read_header(file)? {
            Some((w, h)) if (w, h) == (width, height) => inner.scan(width as usize * height as usize)?,
            found => {
                if found.is_some() {
                    log::warn!("matte cache {} is for another frame size; starting over", path.display());
                }
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
                file.write_all(MAGIC)?;
                file.write_all(&width.to_le_bytes())?;
                file.write_all(&height.to_le_bytes())?;
            }
        }
        Ok(Self { width, height, inner: Mutex::new(inner), added: Condvar::new() })
    }

    fn plane(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub fn insert(&self, frame: u64, alpha: &[u8]) -> anyhow::Result<()> {
        if alpha.len() != self.plane() {
            bail!("alpha plane is {} bytes, expected {}", alpha.len(), self.plane());
        }
        let data = lz4_flex::block::compress(alpha);
        let mut record = Vec::with_capacity(RECORD_HEADER + data.len());
        record.extend_from_slice(&frame.to_le_bytes());
        record.extend_from_slice(&(data.len() as u32).to_le_bytes());
        record.extend_from_slice(&data);
        let mut inner = self.inner.lock().unwrap();
        let at = inner.end;
        inner.file.seek(SeekFrom::Start(at))?;
        inner.file.write_all(&record).context("writing the matte cache")?;
        inner.end += record.len() as u64;
        inner.set(frame, at + RECORD_HEADER as u64, data.len() as u32);
        drop(inner);
        self.added.notify_all();
        Ok(())
    }

    pub fn contains(&self, frame: u64) -> bool {
        self.inner.lock().unwrap().has(frame)
    }

    /// Reads frame `frame`'s alpha into `out`; `false` if it isn't cached. A damaged
    /// record is forgotten (so the frame is matted again), and `false` too.
    pub fn get(&self, frame: u64, out: &mut [u8]) -> anyhow::Result<bool> {
        let mut inner = self.inner.lock().unwrap();
        let Some((offset, len)) = inner.index.get(frame as usize).copied().flatten() else { return Ok(false) };
        let mut data = vec![0; len as usize];
        inner.file.seek(SeekFrom::Start(offset))?;
        inner.file.read_exact(&mut data)?;
        match lz4_flex::block::decompress_into(&data, out) {
            Ok(n) if n == self.plane() => Ok(true),
            outcome => {
                log::warn!("matte cache: frame {frame} is damaged ({outcome:?}); matting it again");
                inner.forget(frame);
                Ok(false)
            }
        }
    }

    /// Waits up to `timeout` for frame `frame` to be added.
    pub fn wait_for(&self, frame: u64, timeout: Duration) -> bool {
        let inner = self.inner.lock().unwrap();
        let (inner, _) = self.added.wait_timeout_while(inner, timeout, |i| !i.has(frame)).unwrap();
        inner.has(frame)
    }

    /// The first frame at or after `from` that isn't cached (`from` itself if it isn't).
    pub fn first_missing(&self, from: u64) -> u64 {
        let inner = self.inner.lock().unwrap();
        (from..).find(|f| !inner.has(*f)).unwrap()
    }

    /// Fraction of each of `slices` equal parts of frames `0..total` that is cached, 0..255.
    pub fn coverage(&self, total: u64, slices: usize) -> Vec<u8> {
        let inner = self.inner.lock().unwrap();
        (0..slices as u64)
            .map(|s| {
                let (a, b) =
                    (s * total / slices as u64, ((s + 1) * total / slices as u64).max(s * total / slices as u64 + 1));
                let have = (a..b).filter(|f| inner.has(*f)).count() as u64;
                (have * 255 / (b - a)) as u8
            })
            .collect()
    }

    pub fn len(&self) -> u64 {
        self.inner.lock().unwrap().count
    }
}

impl Inner {
    fn has(&self, frame: u64) -> bool {
        matches!(self.index.get(frame as usize), Some(Some(_)))
    }

    fn forget(&mut self, frame: u64) {
        if let Some(slot) = self.index.get_mut(frame as usize)
            && slot.take().is_some()
        {
            self.count -= 1;
        }
    }

    fn set(&mut self, frame: u64, offset: u64, len: u32) {
        let i = frame as usize;
        if i >= self.index.len() {
            self.index.resize(i + 1, None);
        }
        if self.index[i].replace((offset, len)).is_none() {
            self.count += 1;
        }
    }

    /// Rebuilds the index from the records after the header.
    fn scan(&mut self, plane: usize) -> anyhow::Result<()> {
        let size = self.file.metadata()?.len();
        let mut pos = HEADER;
        let mut head = [0u8; RECORD_HEADER];
        while pos + RECORD_HEADER as u64 <= size {
            self.file.seek(SeekFrom::Start(pos))?;
            self.file.read_exact(&mut head)?;
            let frame = u64::from_le_bytes(head[..8].try_into().unwrap());
            let len = u32::from_le_bytes(head[8..].try_into().unwrap());
            let data = pos + RECORD_HEADER as u64;
            // LZ4 never grows data by more than a small fraction; anything bigger is garbage.
            if data + len as u64 > size || len as usize > plane + plane / 64 + 64 || frame > 1 << 40 {
                break;
            }
            self.set(frame, data, len);
            pos = data + len as u64;
        }
        if pos < size {
            log::warn!("matte cache: discarding {} bytes of incomplete data at the end", size - pos);
            self.file.set_len(pos)?;
        }
        self.end = pos;
        Ok(())
    }
}

/// How many frames the cache at `path` has, without opening it for writing; `None` if
/// there's none for frames of this size. An error if it's in use (on Windows, where the
/// lock keeps others from reading).
pub fn count(path: &Path, width: u32, height: u32) -> anyhow::Result<Option<u64>> {
    count_in(path, width, height, 0..u64::MAX)
}

/// How many of frames `range` are in the cache at `path` (see [`count`]).
pub fn count_in(path: &Path, width: u32, height: u32, range: std::ops::Range<u64>) -> anyhow::Result<Option<u64>> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("opening {}", path.display())),
    };
    if read_header(&mut file)? != Some((width, height)) {
        return Ok(None);
    }
    let plane = width as usize * height as usize;
    let size = file.metadata()?.len();
    let mut reader = std::io::BufReader::with_capacity(1 << 16, file);
    reader.seek(SeekFrom::Start(HEADER))?;
    let (mut pos, mut head) = (HEADER, [0u8; RECORD_HEADER]);
    let mut seen = Vec::<bool>::new();
    let mut n = 0;
    while pos + RECORD_HEADER as u64 <= size {
        reader.read_exact(&mut head)?;
        let frame = u64::from_le_bytes(head[..8].try_into().unwrap());
        let len = u32::from_le_bytes(head[8..].try_into().unwrap());
        let data = pos + RECORD_HEADER as u64;
        if data + len as u64 > size || len as usize > plane + plane / 64 + 64 || frame > 1 << 40 {
            break;
        }
        let i = frame as usize;
        if i >= seen.len() {
            seen.resize(i + 1, false);
        }
        if !std::mem::replace(&mut seen[i], true) && range.contains(&frame) {
            n += 1;
        }
        reader.seek_relative(len as i64)?;
        pos = data + len as u64;
    }
    Ok(Some(n))
}

fn read_header(file: &mut File) -> anyhow::Result<Option<(u32, u32)>> {
    let mut h = [0u8; HEADER as usize];
    file.seek(SeekFrom::Start(0))?;
    match file.read_exact(&mut h) {
        // Too short (new): no cache yet.
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        // Such as another cameo's lock on it (Windows), which is not "nothing matted".
        Err(e) => return Err(e.into()),
        Ok(()) if &h[..8] != MAGIC => return Ok(None),
        Ok(()) => {}
    }
    Ok(Some((u32::from_le_bytes(h[8..12].try_into().unwrap()), u32::from_le_bytes(h[12..].try_into().unwrap()))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("cameo-cache-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("alpha.cache")
    }

    fn plane(seed: u8) -> Vec<u8> {
        (0..64 * 32).map(|i| if (i % 64) < 20 + seed as usize { 255 } else { (i % 7) as u8 * seed }).collect()
    }

    /// On Windows, where the lock keeps others from reading, the cache of a video being
    /// played (or matted) is "in use", not "nothing matted"; elsewhere it can be read.
    #[test]
    fn a_cache_in_use_is_not_taken_for_none() {
        let path = temp("in-use");
        let cache = AlphaCache::open(&path, 64, 32).unwrap();
        cache.insert(0, &plane(1)).unwrap();
        let counted = count(&path, 64, 32);
        if cfg!(windows) {
            assert!(counted.is_err(), "{counted:?}");
        } else {
            assert_eq!(counted.unwrap(), Some(1));
        }
        drop(cache);
        assert_eq!(count(&path, 64, 32).unwrap(), Some(1));
        // A file too short for its header is no cache yet.
        std::fs::write(&path, b"cameo").unwrap();
        assert_eq!(count(&path, 64, 32).unwrap(), None);
    }

    #[test]
    fn stores_reloads_and_survives_a_torn_write() {
        let path = temp("reload");
        let cache = AlphaCache::open(&path, 64, 32).unwrap();
        for f in [0u64, 1, 2, 10] {
            cache.insert(f, &plane(f as u8)).unwrap();
        }
        assert_eq!(cache.first_missing(0), 3);
        assert_eq!(cache.first_missing(10), 11);
        assert_eq!(cache.len(), 4);
        drop(cache);
        assert_eq!(count(&path, 64, 32).unwrap(), Some(4));
        assert_eq!(count(&path, 32, 32).unwrap(), None);
        assert_eq!(count(&path.with_file_name("none"), 64, 32).unwrap(), None);

        // Simulate a crash halfway through writing a record.
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&[11, 0, 0, 0, 0, 0, 0, 0, 200, 0, 0, 0, 1, 2, 3]).unwrap();
        drop(f);

        let cache = AlphaCache::open(&path, 64, 32).unwrap();
        assert_eq!(cache.len(), 4);
        let mut out = vec![0; 64 * 32];
        for f in [0u64, 1, 2, 10] {
            assert!(cache.get(f, &mut out).unwrap());
            assert_eq!(out, plane(f as u8), "frame {f}");
        }
        assert!(!cache.get(3, &mut out).unwrap());
        cache.insert(3, &plane(3)).unwrap();
        assert_eq!(cache.first_missing(0), 4);
        drop(cache);
        assert!(AlphaCache::open(&path, 64, 32).unwrap().contains(3));

        // Another size starts over.
        let cache = AlphaCache::open(&path, 32, 32).unwrap();
        assert_eq!(cache.len(), 0);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn forgets_a_damaged_frame() {
        let path = temp("damaged");
        let cache = AlphaCache::open(&path, 64, 32).unwrap();
        for f in 0..3u64 {
            cache.insert(f, &plane(f as u8)).unwrap();
        }
        drop(cache);
        // Scribble over the middle record's data.
        let mut bytes = std::fs::read(&path).unwrap();
        let second = HEADER as usize + RECORD_HEADER + lz4_flex::block::compress(&plane(0)).len();
        for b in &mut bytes[second + RECORD_HEADER..second + RECORD_HEADER + 8] {
            *b = 0xff;
        }
        std::fs::write(&path, bytes).unwrap();

        let cache = AlphaCache::open(&path, 64, 32).unwrap();
        let mut out = vec![0; 64 * 32];
        assert!(cache.get(0, &mut out).unwrap() && cache.get(2, &mut out).unwrap());
        assert!(!cache.get(1, &mut out).unwrap(), "damaged frame read");
        assert!(!cache.contains(1));
        assert_eq!((cache.len(), cache.first_missing(0)), (2, 1));
        cache.insert(1, &plane(1)).unwrap();
        assert!(cache.get(1, &mut out).unwrap());
        assert_eq!(out, plane(1));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn one_user_at_a_time() {
        let path = temp("lock");
        let cache = AlphaCache::open(&path, 8, 8).unwrap();
        let err = AlphaCache::open(&path, 8, 8).err().expect("opened twice");
        assert!(format!("{err}").contains("another Cameo"), "{err}");
        // Let go of while waiting for it: then it opens.
        let p = path.clone();
        let waiting = std::thread::spawn(move || AlphaCache::open(&p, 8, 8).map(|_| ()));
        std::thread::sleep(Duration::from_millis(100));
        drop(cache);
        waiting.join().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn reports_coverage_per_slice() {
        let path = temp("coverage");
        let cache = AlphaCache::open(&path, 8, 8).unwrap();
        for f in 0..5 {
            cache.insert(f, &[0; 64]).unwrap();
        }
        // 10 frames in 2 slices: the first is fully cached, the second empty.
        assert_eq!(cache.coverage(10, 2), vec![255, 0]);
        assert_eq!(cache.coverage(10, 4), vec![255, 255, 0, 0]);
        // More slices than frames still works.
        assert_eq!(cache.coverage(2, 4).len(), 4);
        assert!(cache.wait_for(4, Duration::ZERO));
        assert!(!cache.wait_for(5, Duration::from_millis(1)));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    #[test]
    #[ignore]
    fn time_get() {
        let (w, h) = (1920u32, 1080u32);
        let path = std::env::temp_dir().join("cameo-time-get/alpha.cache");
        let _ = std::fs::remove_file(&path);
        let cache = AlphaCache::open(&path, w, h).unwrap();
        let plane: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as i32 - 960, (i / w) as i32 - 540);
                let d = ((x * x + y * y) as f32).sqrt() - 300.0;
                (255.0 - d.clamp(0.0, 3.0) * 85.0) as u8
            })
            .collect();
        for f in 0..60 {
            cache.insert(f, &plane).unwrap();
        }
        let mut out = vec![0; plane.len()];
        let mut rgba = vec![0u8; plane.len() * 4];
        let t = std::time::Instant::now();
        for f in 0..60 {
            cache.get(f, &mut out).unwrap();
        }
        let get = t.elapsed() / 60;
        let t = std::time::Instant::now();
        for _ in 0..60 {
            for (px, a) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(&out) {
                px[3] = *a;
            }
        }
        eprintln!("get {get:?}, set_alpha {:?}", t.elapsed() / 60);
    }
}
