//! A line of text, rasterized on the CPU in a font the system has, for the shader to draw
//! (what buffering is waiting for). Without a font, there's no text.

use std::sync::OnceLock;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};

/// Fonts to try, in order: the system's UI font where it's a plain file, then common ones.
const FONTS: &[(&str, u32)] = &[
    ("C:\\Windows\\Fonts\\segoeui.ttf", 0),
    ("C:\\Windows\\Fonts\\arial.ttf", 0),
    ("/System/Library/Fonts/Helvetica.ttc", 0),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
    ("/Library/Fonts/Arial.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
    ("/usr/share/fonts/noto/NotoSans-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
];

fn font() -> Option<&'static FontVec> {
    static FONT: OnceLock<Option<FontVec>> = OnceLock::new();
    FONT.get_or_init(|| {
        let windir = std::env::var("WINDIR").ok();
        let found = windir
            .iter()
            .map(|w| (format!("{w}\\Fonts\\segoeui.ttf"), 0))
            .chain(FONTS.iter().map(|(p, i)| (p.to_string(), *i)))
            .find_map(|(path, index)| {
                let data = std::fs::read(&path).ok()?;
                let font = FontVec::try_from_vec_and_index(data, index).ok()?;
                log::debug!("overlay text in {path}");
                Some(font)
            });
        if found.is_none() {
            log::debug!("no font found for the overlay's text");
        }
        found
    })
    .as_ref()
}

/// Coverage, one byte per pixel, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Bitmap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Width of `s` in pixels.
fn advance(font: &impl ScaleFont<&'static FontVec>, s: &str) -> f32 {
    let mut x = 0.0;
    let mut last = None;
    for c in s.chars() {
        let g = font.glyph_id(c);
        if let Some(l) = last {
            x += font.kern(l, g);
        }
        x += font.h_advance(g);
        last = Some(g);
    }
    x
}

/// Draws `line` into `bitmap` with its left end at `x` and its baseline at `baseline`.
fn draw(font: &impl ScaleFont<&'static FontVec>, line: &str, x: f32, baseline: f32, bitmap: &mut Bitmap) {
    let (width, height) = (bitmap.width, bitmap.height);
    let mut x = x;
    let mut last = None;
    for c in line.chars() {
        let id = font.glyph_id(c);
        if let Some(l) = last {
            x += font.kern(l, id);
        }
        let glyph = id.with_scale_and_position(font.scale(), ab_glyph::point(x, baseline));
        x += font.h_advance(id);
        last = Some(id);
        let Some(outlined) = font.outline_glyph(glyph) else { continue };
        let b = outlined.px_bounds();
        outlined.draw(|gx, gy, v| {
            let (px, py) = (b.min.x as i32 + gx as i32, b.min.y as i32 + gy as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = &mut bitmap.pixels[py as usize * width as usize + px as usize];
                *p = (*p).max((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        });
    }
}

/// `text` at `px` pixels high (the font's height), at most `max_width` wide (cut off
/// with an ellipsis past that) and `max_height` high. `None` without a font.
pub fn rasterize(text: &str, px: f32, max_width: u32, max_height: u32) -> Option<Bitmap> {
    let font = font()?.as_scaled(PxScale::from(px));
    let ascent = font.ascent();
    let height = ((ascent - font.descent()).ceil() as u32 + 2).min(max_height);
    let mut line = text.to_string();
    if advance(&font, &line).ceil() as u32 + 2 > max_width {
        while !line.is_empty() && advance(&font, &format!("{line}…")).ceil() as u32 + 2 > max_width {
            line.pop();
        }
        line = format!("{}…", line.trim_end());
    }
    let width = (advance(&font, &line).ceil() as u32 + 2).min(max_width).max(1);
    let mut bitmap = Bitmap { width, height, pixels: vec![0u8; width as usize * height as usize] };
    draw(&font, &line, 1.0, 1.0 + ascent, &mut bitmap);
    Some(bitmap)
}

/// The size a table of `rows` (see [`rasterize_table`]) takes at `px` pixels high.
pub fn table_size(rows: &[(&str, &str)], px: f32) -> Option<(u32, u32)> {
    let font = font()?.as_scaled(PxScale::from(px));
    let line = (font.ascent() - font.descent() + font.line_gap()).ceil() * 1.15;
    let keys = rows.iter().map(|(k, _)| advance(&font, k)).fold(0.0, f32::max);
    let actions = rows.iter().map(|(_, a)| advance(&font, a)).fold(0.0, f32::max);
    let gap = px * 1.2;
    Some(((keys + gap + actions).ceil() as u32 + 4, (line * rows.len() as f32).ceil() as u32 + 2))
}

/// Two columns of text, a line per row: the first (keys) dimmer, the second (what they
/// do) after it. `None` without a font, or if it doesn't fit in `max_width` x `max_height`.
pub fn rasterize_table(rows: &[(&str, &str)], px: f32, max_width: u32, max_height: u32) -> Option<Bitmap> {
    let (width, height) = table_size(rows, px)?;
    if width > max_width || height > max_height {
        return None;
    }
    let font = font()?.as_scaled(PxScale::from(px));
    let line = (font.ascent() - font.descent() + font.line_gap()).ceil() * 1.15;
    let keys = rows.iter().map(|(k, _)| advance(&font, k)).fold(0.0, f32::max);
    let gap = px * 1.2;
    let mut bitmap = Bitmap { width, height, pixels: vec![0u8; width as usize * height as usize] };
    let mut actions = bitmap.clone();
    for (i, (key, action)) in rows.iter().enumerate() {
        let baseline = 1.0 + font.ascent() + i as f32 * line;
        draw(&font, key, 1.0, baseline, &mut bitmap);
        draw(&font, action, 1.0 + keys + gap, baseline, &mut actions);
    }
    // Keys at 70%, so the eye finds the actions first.
    for (k, a) in bitmap.pixels.iter_mut().zip(&actions.pixels) {
        *k = ((*k as u32 * 7 / 10) as u8).max(*a);
    }
    Some(bitmap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_a_line_within_bounds() {
        // Only where the machine has one of the fonts.
        let Some(b) = rasterize("Starting MatAnyone 2…", 16.0, 1024, 64) else { return };
        assert!(b.width > 50 && b.height >= 16 && b.height <= 64);
        assert!(b.pixels.iter().any(|&p| p > 200), "no ink");
        let cut = rasterize(&"long text ".repeat(100), 16.0, 300, 64).unwrap();
        assert!(cut.width <= 300);
    }

    #[test]
    fn draws_a_table() {
        let rows = [("Space or K", "Pause / play"), ("Q", "Quit")];
        let Some((w, h)) = table_size(&rows, 16.0) else { return };
        let t = rasterize_table(&rows, 16.0, 1024, 512).unwrap();
        assert_eq!((t.width, t.height), (w, h));
        assert!((32..64).contains(&h), "{h}");
        // Ink in both rows, and nothing if it doesn't fit.
        let row_ink = |r: std::ops::Range<u32>| {
            r.flat_map(|y| (0..w).map(move |x| (x, y))).any(|(x, y)| t.pixels[(y * w + x) as usize] > 128)
        };
        assert!(row_ink(0..h / 2) && row_ink(h / 2..h));
        assert!(rasterize_table(&rows, 16.0, w - 1, 512).is_none());
    }
}
