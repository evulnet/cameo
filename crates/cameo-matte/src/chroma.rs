use cameo_core::{Frame, Matter, Result};

/// A simple soft chroma key, for green-screen footage or testing without a model.
#[derive(Debug, Clone)]
pub struct ChromaKey {
    key_cb: f32,
    key_cr: f32,
    /// Chroma distance below which a pixel is fully transparent.
    pub inner: f32,
    /// Chroma distance above which a pixel is fully opaque.
    pub outer: f32,
}

impl ChromaKey {
    pub fn new([r, g, b]: [u8; 3]) -> Self {
        let (_, cb, cr) = ycbcr(r, g, b);
        Self { key_cb: cb, key_cr: cr, inner: 0.08, outer: 0.18 }
    }

    pub fn green() -> Self {
        Self::new([0, 177, 64])
    }

    fn alpha(&self, r: u8, g: u8, b: u8) -> u8 {
        let (_, cb, cr) = ycbcr(r, g, b);
        let d = ((cb - self.key_cb).powi(2) + (cr - self.key_cr).powi(2)).sqrt();
        let t = ((d - self.inner) / (self.outer - self.inner)).clamp(0.0, 1.0);
        (t * 255.0).round() as u8
    }
}

/// BT.601 full-range, normalized to 0..1 (chroma centered on 0).
fn ycbcr(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let (r, g, b) = (r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    (y, (b - y) * 0.564, (r - y) * 0.713)
}

impl Matter for ChromaKey {
    fn name(&self) -> &str {
        "chroma"
    }

    fn describe(&self) -> String {
        "Green screen (chroma key)".into()
    }

    fn process(&mut self, frame: &mut Frame) -> Result<()> {
        for px in frame.rgba.as_chunks_mut::<4>().0 {
            px[3] = self.alpha(px[0], px[1], px[2]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn keys_out_green_keeps_skin() {
        let mut k = ChromaKey::green();
        let mut f = Frame::new(2, 1, Duration::ZERO);
        f.rgba = vec![0, 177, 64, 0, 224, 172, 150, 0];
        k.process(&mut f).unwrap();
        assert_eq!(f.rgba[3], 0, "green should be transparent");
        assert_eq!(f.rgba[7], 255, "skin tone should be opaque");
    }
}
