//! Rotoscoping: SAM 2.1 Hiera-Large video object tracking on ONNX Runtime.
//!
//! The model is [`catalog`] (two fp32 ONNX graphs, about 909 MB); it is downloaded on first
//! use into the models directory, never bundled with the app. Inference is [`session`] +
//! [`tracker`] (feature `ort`): DirectML first so an AMD RX 6700 runs it on the GPU, CPU
//! fallback when DirectML is not there. A tracked mask is a bitmap; [`contour`] turns it into
//! the Bézier path the editor's masks already are, so the tracked mask is an ordinary mask on
//! the Roto Brush effect with one keyframed path per frame, and feather, opacity and invert
//! work on it exactly as they do on a hand-drawn mask.
//!
//! Honest limits (SAM 2's own): hair and thin objects are weak, and fast motion or a long
//! occlusion can lose the track — the user re-clicks the object to correct it. Tracking runs
//! on a background job with a progress bar and never freezes editing.

pub mod advanced;
pub mod catalog;
pub mod contour;
pub mod outline;
pub mod selection;
#[cfg(feature = "ort")]
pub mod session;
#[cfg(feature = "ort")]
pub mod tracker;

/// Why rotoscoping stopped.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RotoError {
    #[error("the Rotoscope model is not downloaded yet ({0})")]
    ModelNotInstalled(String),
    #[error("ONNX Runtime: {0}")]
    Runtime(String),
    #[error("the model files do not have the interface this build expects: {0}")]
    Interface(String),
    #[error("tracking failed: {0}")]
    Inference(String),
}
