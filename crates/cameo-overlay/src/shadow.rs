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
                    // Wider than the feet, and flat; a little up, as the feet are often at
                    // the bottom of the window, which would cut off the lower half.
                    let rx = ((r - l) * 0.5).max(height * 0.04) * 1.4 + height * 0.02;
                    let ry = rx * 0.22;
                    [1.0, strength, softness, height, (l + r) * 0.5, bottom - ry * 0.35, rx, ry]
                }
                _ => [0.0; 8],
            },
            ShadowStyle::Drop if strength > 0.0 => {
                let d = self.distance.clamp(0.0, 0.5) * height;
                let a = self.angle.to_radians();
                // Away from the light, y down.
                let (dx, dy) = (-a.sin() * d, a.cos() * d);
                [2.0, strength, softness * height * 0.04, height, dx, dy, 0.0, 0.0]
            }
            _ => [0.0; 8],
        }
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
    fn ground_needs_feet() {
        let opts = ShadowOptions { style: ShadowStyle::Ground, ..Default::default() };
        assert_eq!(opts.uniform(None, 500.0)[0], 0.0);
        let u = opts.uniform(Some([100.0, 140.0, 480.0]), 500.0);
        assert_eq!((u[0], u[4]), (1.0, 120.0));
        assert!(u[5] < 480.0 && u[6] > 20.0);
        assert_eq!(ShadowOptions::default().uniform(Some([0.0, 1.0, 1.0]), 500.0), [0.0; 8]);
    }
}
