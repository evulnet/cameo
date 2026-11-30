//! A soft shadow under the subject, so they look like they're standing on something.
//! Only drawn on screen: screengrabs and saved videos don't have it.

/// What kind of shadow, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadowStyle {
    #[default]
    Off,
    /// A soft oval on the ground under the subject's feet.
    Ground,
    /// The subject's silhouette, blurred and moved a little away from the light.
    Drop,
}

impl ShadowStyle {
    pub const ALL: [Self; 3] = [Self::Off, Self::Ground, Self::Drop];

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ground => "ground",
            Self::Drop => "drop",
        }
    }
}

impl std::fmt::Display for ShadowStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for ShadowStyle {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|style| style.name().eq_ignore_ascii_case(s.trim()))
            .ok_or_else(|| format!("expected off, ground or drop, not {s:?}"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowOptions {
    pub style: ShadowStyle,
    /// How dark, 0..1.
    pub strength: f32,
    /// How blurred its edge is, 0..1.
    pub softness: f32,
    /// Drop: where the light comes from, in degrees clockwise from straight above
    /// (-45 is the top left, so the shadow falls down and to the right).
    pub angle: f32,
    /// Drop: how far the shadow falls from the subject, as a share of the window's height.
    pub distance: f32,
}

impl Default for ShadowOptions {
    fn default() -> Self {
        Self { style: ShadowStyle::Off, strength: 0.5, softness: 0.5, angle: -45.0, distance: 0.03 }
    }
}

impl ShadowOptions {
    /// The shader's two vec4s: (style, strength, softness or blur radius in window pixels,
    /// window height), and
    /// for Ground the oval (centre x, centre y, half width, half height) or for Drop the
    /// offset (x, y), all in window pixels. `feet` is the subject's feet (left, right,
    /// bottom) in window pixels; without it, no Ground shadow.
    pub(crate) fn uniform(&self, feet: Option<[f32; 3]>, height: f32) -> [f32; 8] {
        let strength = self.strength.clamp(0.0, 1.0);
        let softness = self.softness.clamp(0.0, 1.0);
        match self.style {
            ShadowStyle::Ground => match feet {
                Some([l, r, bottom]) if strength > 0.0 => {
                    // Wider than the feet, and flat, with them a little in front of its
                    // middle. The window has room below the video for it (see `padding`).
                    let rx = ((r - l) * 0.5).max(height * 0.04) * 1.4 + height * 0.02;
                    let ry = rx * 0.22;
                    [1.0, strength, softness, height, (l + r) * 0.5, bottom - ry * 0.15, rx, ry]
                }
                _ => [0.0; 8],
            },
            ShadowStyle::Drop if strength > 0.0 => {
                let ([dx, dy], blur) = self.drop(height);
                [2.0, strength, blur, height, dx, dy, 0.0, 0.0]
            }
            _ => [0.0; 8],
        }
    }

    /// A drop shadow's offset (x, y; y down) and blur radius, in pixels of a video
    /// `height` high.
    fn drop(&self, height: f32) -> ([f32; 2], f32) {
        let d = self.distance.clamp(0.0, 0.5) * height;
        let a = self.angle.to_radians();
        // Away from the light.
        ([-a.sin() * d, a.cos() * d], self.softness.clamp(0.0, 1.0) * height * 0.04)
    }

    /// Room the shadow needs around a video `height` pixels high so the window's edges
    /// don't cut it off (left, top, right, bottom), in the same pixels. Subjects often
    /// touch the bottom of the picture, so a ground shadow needs room below it, and a drop
    /// shadow on the sides it falls towards.
    pub fn padding(&self, height: f32) -> [u32; 4] {
        if self.strength <= 0.0 {
            return [0; 4];
        }
        let pad = match self.style {
            ShadowStyle::Off => [0.0; 4],
            // The oval reaches about 0.85 of its half height below the feet: enough for
            // feet up to about 0.4 of the height apart.
            ShadowStyle::Ground => [0.0, 0.0, 0.0, height * 0.06],
            ShadowStyle::Drop => {
                let ([dx, dy], blur) = self.drop(height);
                let r = blur + 1.0;
                [(-dx).max(0.0) + r, (-dy).max(0.0) + r, dx.max(0.0) + r, dy.max(0.0) + r]
            }
        };
        pad.map(|v| v.ceil() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_styles() {
        assert_eq!("Ground".parse::<ShadowStyle>(), Ok(ShadowStyle::Ground));
        assert_eq!(" drop ".parse::<ShadowStyle>(), Ok(ShadowStyle::Drop));
        assert!("blob".parse::<ShadowStyle>().is_err());
    }

    #[test]
    fn drop_falls_away_from_the_light() {
        let opts = ShadowOptions { style: ShadowStyle::Drop, ..Default::default() };
        let u = opts.uniform(None, 1000.0);
        // Light from the top left: down and to the right.
        assert!(u[4] > 0.0 && u[5] > 0.0, "{u:?}");
        assert!((u[4].hypot(u[5]) - 30.0).abs() < 0.01);
    }

    #[test]
    fn pads_where_the_shadow_falls() {
        let drop = ShadowOptions { style: ShadowStyle::Drop, ..Default::default() };
        let [l, t, r, b] = drop.padding(1000.0);
        // Down and to the right, about 21 pixels each way, plus the blur.
        assert!(r > 30 && b > 30 && l < 25 && t < 25, "{:?}", [l, t, r, b]);
        let ground = ShadowOptions { style: ShadowStyle::Ground, ..Default::default() };
        assert_eq!(ground.padding(1000.0), [0, 0, 0, 60]);
        assert_eq!(ShadowOptions::default().padding(1000.0), [0; 4]);
        assert_eq!(ShadowOptions { strength: 0.0, ..ground }.padding(1000.0), [0; 4]);
    }

    #[test]
    fn ground_needs_feet() {
        let opts = ShadowOptions { style: ShadowStyle::Ground, ..Default::default() };
        assert_eq!(opts.uniform(None, 500.0)[0], 0.0);
        let u = opts.uniform(Some([100.0, 140.0, 480.0]), 500.0);
        assert_eq!((u[0], u[4]), (1.0, 120.0));
        assert!(u[5] < 480.0 && u[6] > 20.0);
        assert_eq!(ShadowOptions::default().uniform(Some([0.0, 1.0, 1.0]), 500.0), [0.0; 8]);
    }
}
