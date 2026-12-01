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

/// `text` at `px` pixels high (the font's height), at most `max_width` wide (cut off
/// with an ellipsis past that) and `max_height` high. `None` without a font.
pub fn rasterize(text: &str, px: f32, max_width: u32, max_height: u32) -> Option<Bitmap> {
    let font = font()?.as_scaled(PxScale::from(px));
    let ascent = font.ascent();
    let height = ((ascent - font.descent()).ceil() as u32 + 2).min(max_height);
    let advance = |s: &str| {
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
    };
    let mut line = text.to_string();
    if advance(&line).ceil() as u32 + 2 > max_width {
        while !line.is_empty() && advance(&format!("{line}…")).ceil() as u32 + 2 > max_width {
            line.pop();
        }
        line = format!("{}…", line.trim_end());
    }
    let width = (advance(&line).ceil() as u32 + 2).min(max_width).max(1);
    let mut pixels = vec![0u8; width as usize * height as usize];
    let mut x = 1.0;
    let mut last = None;
    for c in line.chars() {
        let id = font.glyph_id(c);
        if let Some(l) = last {
            x += font.kern(l, id);
        }
        let glyph = id.with_scale_and_position(font.scale(), ab_glyph::point(x, 1.0 + ascent));
        x += font.h_advance(id);
        last = Some(id);
        let Some(outlined) = font.outline_glyph(glyph) else { continue };
        let b = outlined.px_bounds();
        outlined.draw(|gx, gy, v| {
            let (px, py) = (b.min.x as i32 + gx as i32, b.min.y as i32 + gy as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = &mut pixels[py as usize * width as usize + px as usize];
                *p = (*p).max((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        });
    }
    Some(Bitmap { width, height, pixels })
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
}
