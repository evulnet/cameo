//! Subject matting backends.

mod chroma;
mod foreground;
#[cfg(feature = "onnx")]
mod rvm;

pub use chroma::ChromaKey;
pub use foreground::ForegroundEstimator;
#[cfg(feature = "onnx")]
pub use rvm::{Accelerator, Rvm, RvmOptions};

use cameo_core::{Frame, Matter, Result};

/// Keeps the source alpha: fully opaque for ordinary video, or the stored
/// matte for videos that already have alpha (e.g. from `cameo render`).
#[derive(Debug, Default)]
pub struct Passthrough;

impl Matter for Passthrough {
    fn name(&self) -> &str {
        "none"
    }

    fn describe(&self) -> String {
        "No matting".into()
    }

    fn process(&mut self, _frame: &mut Frame) -> Result<()> {
        Ok(())
    }
}
