//! Just enough of an MPEG transport stream reader to take one video stream's access units
//! (with their presentation times) out of what `ffmpeg -c:v copy -f mpegts` writes, for a
//! decoder that wants the bare stream. ffmpeg writes a PES packet per access unit.

const PACKET: usize = 188;
const SYNC: u8 = 0x47;

/// An access unit and its presentation time (90 kHz), if it has one.
pub struct Unit<'a> {
    pub data: &'a [u8],
    pub pts: Option<i64>,
}

#[derive(Default)]
pub struct Demuxer {
    /// The video's PID, once seen: the first PES stream with a video stream ID.
    pid: Option<u16>,
    /// The PES packet being put together: its payload, and its PTS.
    payload: Vec<u8>,
    pts: Option<i64>,
    started: bool,
    /// Bytes of a transport packet split across `push` calls.
    carry: Vec<u8>,
}

impl Demuxer {
    /// Takes in more of the stream, giving each access unit completed to `out`.
    pub fn push(&mut self, mut data: &[u8], out: &mut dyn FnMut(Unit)) -> Result<(), String> {
        if !self.carry.is_empty() {
            let need = PACKET - self.carry.len();
            let take = need.min(data.len());
            self.carry.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.carry.len() < PACKET {
                return Ok(());
            }
            let packet = std::mem::take(&mut self.carry);
            self.packet(&packet, out)?;
        }
        let (packets, rest) = data.as_chunks::<PACKET>();
        for packet in packets {
            self.packet(packet, out)?;
        }
        self.carry.extend_from_slice(rest);
        Ok(())
    }

    /// At the end of the stream: gives the last access unit.
    pub fn finish(&mut self, out: &mut dyn FnMut(Unit)) {
        self.flush(out);
    }

    fn flush(&mut self, out: &mut dyn FnMut(Unit)) {
        if self.started && !self.payload.is_empty() {
            out(Unit { data: &self.payload, pts: self.pts });
        }
        self.payload.clear();
        self.started = false;
    }

    fn packet(&mut self, p: &[u8], out: &mut dyn FnMut(Unit)) -> Result<(), String> {
        if p[0] != SYNC {
            return Err("lost sync in the transport stream".into());
        }
        let start = p[1] & 0x40 != 0;
        let pid = u16::from(p[1] & 0x1f) << 8 | u16::from(p[2]);
        let control = (p[3] >> 4) & 3;
        if control & 1 == 0 {
            return Ok(()); // no payload
        }
        let mut at = 4;
        if control & 2 != 0 {
            at += 1 + p[4] as usize;
        }
        if at >= PACKET {
            return Ok(());
        }
        let payload = &p[at..];
        if start && self.pid.is_none() && is_video_pes(payload) {
            self.pid = Some(pid);
        }
        if self.pid != Some(pid) {
            return Ok(());
        }
        if start {
            self.flush(out);
            let (pts, header) = parse_pes_header(payload).ok_or("a malformed PES header")?;
            self.pts = pts;
            self.started = true;
            self.payload.extend_from_slice(&payload[header..]);
        } else if self.started {
            self.payload.extend_from_slice(payload);
        }
        Ok(())
    }
}

fn is_video_pes(p: &[u8]) -> bool {
    p.len() > 3 && p[..3] == [0, 0, 1] && (0xe0..=0xef).contains(&p[3])
}

/// A PES header's PTS, and its length.
fn parse_pes_header(p: &[u8]) -> Option<(Option<i64>, usize)> {
    if p.len() < 9 || p[..3] != [0, 0, 1] {
        return None;
    }
    let header = 9 + p[8] as usize;
    if header > p.len() {
        return None;
    }
    let pts = (p[7] & 0x80 != 0 && p.len() >= 14).then(|| {
        (i64::from(p[9] >> 1) & 7) << 30
            | i64::from(p[10]) << 22
            | i64::from(p[11] >> 1) << 15
            | i64::from(p[12]) << 7
            | i64::from(p[13] >> 1)
    });
    Some((pts, header))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Transport packets carrying `data` as one PES packet of stream `id` on `pid`, with
    /// `pts`.
    fn packets(pid: u16, id: u8, pts: i64, data: &[u8]) -> Vec<u8> {
        let mut pes = vec![0, 0, 1, id, 0, 0, 0x80, 0x80, 5];
        pes.extend([
            0x21 | ((pts >> 29) as u8 & 0x0e),
            (pts >> 22) as u8,
            ((pts >> 14) as u8 & 0xfe) | 1,
            (pts >> 7) as u8,
            ((pts << 1) as u8) | 1,
        ]);
        pes.extend_from_slice(data);
        let mut out = Vec::new();
        for (i, chunk) in pes.chunks(PACKET - 4).enumerate() {
            let mut p = vec![SYNC, (pid >> 8) as u8 | if i == 0 { 0x40 } else { 0 }, pid as u8];
            if chunk.len() == PACKET - 4 {
                p.push(0x10);
            } else {
                // Stuff the adaptation field to fill the packet.
                let fill = PACKET - 4 - chunk.len();
                p.push(0x30);
                p.push((fill - 1) as u8);
                p.extend(std::iter::repeat_n(0xff, fill - 1));
                if fill >= 2 {
                    p[5] = 0;
                }
            }
            p.extend_from_slice(chunk);
            assert_eq!(p.len(), PACKET);
            out.extend(p);
        }
        out
    }

    #[test]
    fn takes_out_access_units_with_their_times() {
        let big: Vec<u8> = (0..1000).map(|i| i as u8).collect();
        let mut stream = Vec::new();
        // Something on another PID (a table, say) first.
        stream.extend(packets(0x1000, 0xbd, 0, b"not video"));
        stream.extend(packets(0x100, 0xe0, 900_000, &big));
        stream.extend(packets(0x100, 0xe0, 901_500, b"second"));
        stream.extend(packets(0x1000, 0xbd, 0, b"not video either"));
        stream.extend(packets(0x100, 0xe0, (1 << 33) - 1, b"third"));
        // Fed in awkward pieces.
        let mut units = Vec::new();
        let mut demux = Demuxer::default();
        for piece in stream.chunks(100) {
            demux.push(piece, &mut |u| units.push((u.data.to_vec(), u.pts))).unwrap();
        }
        demux.finish(&mut |u| units.push((u.data.to_vec(), u.pts)));
        assert_eq!(units.len(), 3);
        assert_eq!(units[0], (big, Some(900_000)));
        assert_eq!(units[1], (b"second".to_vec(), Some(901_500)));
        assert_eq!(units[2], (b"third".to_vec(), Some((1 << 33) - 1)));
    }

    #[test]
    fn reads_what_ffmpeg_writes() {
        let dir = std::env::temp_dir().join(format!("cameo-ts-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clip = dir.join("clip.mp4");
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2"])
            .args(["-c:v", "libx264", "-g", "15", "-bf", "2", "-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status()
            .is_ok_and(|s| s.success());
        if !made {
            eprintln!("ffmpeg (with libx264) not found; skipping");
            return;
        }
        let out = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-copyts", "-i"])
            .arg(&clip)
            .args(["-map", "0:v:0", "-c:v", "copy", "-f", "mpegts", "-output_ts_offset", "10"])
            .args(["-muxdelay", "0", "-muxpreload", "0", "-"])
            .output()
            .unwrap();
        let mut pts = Vec::new();
        let mut demux = Demuxer::default();
        let mut keep = |u: Unit| {
            // H.264 in Annex B: a start code first.
            assert!(u.data.starts_with(&[0, 0, 0, 1]) || u.data.starts_with(&[0, 0, 1]));
            pts.push(u.pts.unwrap());
        };
        demux.push(&out.stdout, &mut keep).unwrap();
        demux.finish(&mut keep);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(pts.len(), 60);
        // In display order, a frame every 3000 ticks from the offset.
        pts.sort();
        assert!(pts.iter().enumerate().all(|(i, p)| *p == 900_000 + 3000 * i as i64), "{pts:?}");
    }
}
