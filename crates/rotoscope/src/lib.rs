//! Local, promptable SAM 2.1 image segmentation used by HopeCUT Pro's Rotoscope panel.

mod download;
mod sam2;

use std::path::Path;

use filmcraft_project::MaskPath;

pub use download::{DownloadError, DownloadProgress, download_models, models_ready};
pub use sam2::RotoscopeError;

/// The local model is downloaded only after the user chooses Download in the Rotoscope panel.
pub const MODEL_SIZE: u64 = 158_693_496;
pub const MODEL_LICENSE: &str = "Apache-2.0";
pub const MODEL_SOURCE: &str = "https://huggingface.co/fernandotonon/QtMeshEditor-sam2-onnx";

/// A positive point selects an object; negative points exclude parts of the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptPoint {
    pub x: f32,
    pub y: f32,
    pub foreground: bool,
}

/// Segment the prompted object in an RGBA8 picture and return a contour in source pixel space.
/// The frame can be a scaled preview; `source_size` maps its result to the clip's full resolution.
pub fn segment_rgba(
    model_dir: &Path,
    runtime_path: &Path,
    rgba: &[u8],
    width: u32,
    height: u32,
    source_size: (u32, u32),
    points: &[PromptPoint],
) -> Result<MaskPath, RotoscopeError> {
    sam2::segment(model_dir, runtime_path, rgba, width, height, source_size, points)
}
