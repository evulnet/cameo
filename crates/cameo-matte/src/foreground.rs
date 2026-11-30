//! Foreground colour estimation, for mattes that come without it (MatAnyone 2).
//!
//! A soft edge pixel is a mix of the subject and the background behind it. Showing it with
//! the matte's alpha but its original colour brings the old background along, a faint halo
//! on the desktop. This estimates the subject's own colour there with "blur fusion" (Forte
//! and Pitié, "Approximate Fast Foreground Colour Estimation", ICIP 2021): local averages of
//! the subject and of the background, then the pixel's colour minus the background's share.
//! Only pixels with partial alpha change; the rest are already right.

use cameo_core::Frame;

/// Box blur radii of the two passes (a coarse one, then a fine one), in pixels. The paper's
/// windows are 90 and 6 wide.
const RADII: [usize; 2] = [45, 3];

/// Reusable working memory, so playback doesn't allocate every frame.
#[derive(Default)]
pub struct ForegroundEstimator {
    /// The image (planar, 0..1) and its alpha, over the area worked on.
    img: [Vec<f32>; 3],
    alpha: Vec<f32>,
    /// Blur inputs and outputs: alpha, foreground * alpha (3), background * (1 - alpha) (3).
    blur_in: [Vec<f32>; 7],
    blur_out: [Vec<f32>; 7],
    tmp: [Vec<f32>; 7],
}

impl ForegroundEstimator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the colour of `frame`'s partly transparent pixels with an estimate of the
    /// subject's own colour there.
    pub fn apply(&mut self, frame: &mut Frame) {
        let (w, h) = (frame.width as usize, frame.height as usize);
        if frame.rgba.len() != w * h * 4 {
            return;
        }
        // Only the area around soft edges matters: each pass looks `RADII` pixels away.
        let Some([x0, y0, x1, y1]) = soft_bounds(&frame.rgba, w, h) else { return };
        let margin = RADII[0] + RADII[1];
        let (x0, y0) = (x0.saturating_sub(margin), y0.saturating_sub(margin));
        let (x1, y1) = ((x1 + margin + 1).min(w), (y1 + margin + 1).min(h));
        let (cw, ch) = (x1 - x0, y1 - y0);
        for v in self.all() {
            v.resize(cw * ch, 0.0);
        }
        let band = cw * ch.div_ceil(threads()).max(1);

        // The first pass starts from foreground = background = the image.
        let rows = &frame.rgba;
        let (img, alpha, blur_in) = (&mut self.img, &mut self.alpha, &mut self.blur_in);
        std::thread::scope(|s| {
            let bands = alpha.chunks_mut(band).zip(split(img, band)).zip(split(blur_in, band));
            for (b, ((alpha, img), blur_in)) in bands.enumerate() {
                s.spawn(move || {
                    for (j, a_out) in alpha.iter_mut().enumerate() {
                        let i = b * band + j;
                        let px = &rows[((y0 + i / cw) * w + x0 + i % cw) * 4..][..4];
                        let a = px[3] as f32 / 255.0;
                        *a_out = a;
                        blur_in[0][j] = a;
                        for c in 0..3 {
                            let v = px[c] as f32 / 255.0;
                            img[c][j] = v;
                            blur_in[1 + c][j] = v * a;
                            blur_in[4 + c][j] = v * (1.0 - a);
                        }
                    }
                });
            }
        });

        self.blur(cw, ch, RADII[0]);
        // Second pass: from the first pass's estimates.
        let (img, alpha, blur_out) = (&self.img, &self.alpha, &self.blur_out);
        std::thread::scope(|s| {
            for (b, outs) in split(&mut self.blur_in, band).enumerate() {
                s.spawn(move || {
                    let [_, outs @ ..] = outs;
                    for j in 0..outs[0].len() {
                        let i = b * band + j;
                        let a = alpha[i];
                        for c in 0..3 {
                            let (f, bg) = estimate(img[c][i], a, blur_out, c, i);
                            outs[c][j] = f * a;
                            outs[3 + c][j] = bg * (1.0 - a);
                        }
                    }
                });
            }
        });

        self.blur(cw, ch, RADII[1]);
        let (img, alpha, blur_out) = (&self.img, &self.alpha, &self.blur_out);
        for y in 0..ch {
            let row = &mut frame.rgba[((y0 + y) * w + x0) * 4..((y0 + y) * w + x1) * 4];
            for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if px[3] == 0 || px[3] == 255 {
                    continue;
                }
                let i = y * cw + x;
                for c in 0..3 {
                    let (f, _) = estimate(img[c][i], alpha[i], blur_out, c, i);
                    px[c] = (f * 255.0 + 0.5) as u8;
                }
            }
        }
    }

    fn all(&mut self) -> impl Iterator<Item = &mut Vec<f32>> {
        let planes = self.img.iter_mut().chain([&mut self.alpha]);
        planes.chain(&mut self.blur_in).chain(&mut self.blur_out).chain(&mut self.tmp)
    }

    fn blur(&mut self, w: usize, h: usize, r: usize) {
        std::thread::scope(|s| {
            for ((src, dst), tmp) in self.blur_in.iter().zip(&mut self.blur_out).zip(&mut self.tmp) {
                s.spawn(move || box_blur(src, dst, tmp, w, h, r));
            }
        });
    }
}

/// One blur-fusion step for channel `c` of pixel `i`: the foreground colour (clamped to
/// 0..1) and the local background colour.
#[inline]
fn estimate(img: f32, a: f32, blurred: &[Vec<f32>; 7], c: usize, i: usize) -> (f32, f32) {
    let ba = blurred[0][i];
    let f = blurred[1 + c][i] / (ba + 1e-5);
    let b = blurred[4 + c][i] / ((1.0 - ba) + 1e-5);
    ((f + a * (img - a * f - (1.0 - a) * b)).clamp(0.0, 1.0), b)
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// Splits each of `N` planes into bands of `band` values, grouped by band.
fn split<const N: usize>(planes: &mut [Vec<f32>; N], band: usize) -> impl Iterator<Item = [&mut [f32]; N]> {
    let mut iters = planes.each_mut().map(|p| p.chunks_mut(band));
    std::iter::from_fn(move || {
        let parts = iters.each_mut().map(|it| it.next());
        parts.iter().all(Option::is_some).then(|| parts.map(Option::unwrap))
    })
}

/// Bounding box (inclusive) of the pixels with partial alpha.
fn soft_bounds(rgba: &[u8], w: usize, h: usize) -> Option<[usize; 4]> {
    let mut b: Option<[usize; 4]> = None;
    for y in 0..h {
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        let soft = |px: &[u8; 4]| px[3] != 0 && px[3] != 255;
        let Some(first) = row.as_chunks::<4>().0.iter().position(soft) else { continue };
        let last = row.as_chunks::<4>().0.iter().rposition(soft).unwrap_or(first);
        b = Some(match b {
            None => [first, y, last, y],
            Some([x0, y0, x1, _]) => [x0.min(first), y0, x1.max(last), y],
        });
    }
    b
}

/// Mean over a (2r+1)-pixel square, of the part that's inside the image.
fn box_blur(src: &[f32], dst: &mut [f32], tmp: &mut [f32], w: usize, h: usize, r: usize) {
    // Rows: running sums.
    for y in 0..h {
        let (s, t) = (&src[y * w..(y + 1) * w], &mut tmp[y * w..(y + 1) * w]);
        let mut sum: f32 = s[..(r + 1).min(w)].iter().sum();
        for x in 0..w {
            let (lo, hi) = (x.saturating_sub(r), (x + r).min(w - 1));
            t[x] = sum / (hi - lo + 1) as f32;
            if x + r + 1 < w {
                sum += s[x + r + 1];
            }
            if x >= r {
                sum -= s[x - r];
            }
        }
    }
    // Columns: a running sum of whole rows, which keeps memory access sequential.
    let mut sum = vec![0.0f32; w];
    for row in tmp.chunks_exact(w).take(r + 1) {
        for (s, v) in sum.iter_mut().zip(row) {
            *s += v;
        }
    }
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), (y + r).min(h - 1));
        let scale = 1.0 / (hi - lo + 1) as f32;
        for (d, s) in dst[y * w..(y + 1) * w].iter_mut().zip(&sum) {
            *d = s * scale;
        }
        if y + r + 1 < h {
            for (s, v) in sum.iter_mut().zip(&tmp[(y + r + 1) * w..(y + r + 2) * w]) {
                *s += v;
            }
        }
        if y >= r {
            for (s, v) in sum.iter_mut().zip(&tmp[(y - r) * w..(y - r + 1) * w]) {
                *s -= v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn box_blur_averages_what_is_inside() {
        let src = [0.0, 0.0, 3.0, 0.0, 0.0, 0.0];
        let (mut dst, mut tmp) = ([0.0; 6], [0.0; 6]);
        box_blur(&src, &mut dst, &mut tmp, 3, 2, 1);
        // (1,0) sees all 6 pixels; (2,0) and (2,1) see the 4 in columns 1-2; (0,0) can't reach x=2.
        assert!((dst[1] - 0.5).abs() < 1e-6);
        assert!((dst[2] - 0.75).abs() < 1e-6);
        assert!((dst[5] - 0.75).abs() < 1e-6);
        assert_eq!(dst[0], 0.0);
    }

    /// A red subject over a blue background, with a soft edge between: the edge's colour
    /// should come out red, not purple.
    #[test]
    fn removes_the_background_from_soft_edges() {
        let (w, h) = (200u32, 60u32);
        let mut frame = Frame::new(w, h, Duration::ZERO);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let a = ((x as f32 - 90.0) / 20.0).clamp(0.0, 1.0);
                let px = &mut frame.rgba[(y * w as usize + x) * 4..][..4];
                px[0] = (255.0 * a).round() as u8;
                px[2] = (255.0 * (1.0 - a)).round() as u8;
                px[3] = (255.0 * a).round() as u8;
            }
        }
        ForegroundEstimator::new().apply(&mut frame);
        for x in 92..109 {
            let px = &frame.rgba[(30 * w as usize + x) * 4..][..4];
            assert!(px[0] > 200 && px[2] < 50, "x={x}: {px:?}");
        }
        // Solid pixels are untouched.
        assert_eq!(&frame.rgba[(30 * w as usize + 150) * 4..][..4], &[255, 0, 0, 255]);
        assert_eq!(&frame.rgba[(30 * w as usize + 10) * 4..][..4], &[0, 0, 255, 0]);
    }
}
