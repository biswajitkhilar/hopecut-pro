//! The rotoscoping model: SAM 2.1 Hiera-Large as a video tracker (ONNX, fp32).
//!
//! There is no fp32 SAM 2.1 Large video export in the five-graph layout of
//! `square-zero-labs/sam2.1-tiny-video-onnx`; the same layout's Large export
//! (`diffusionstudio/sam2.1-large-video-onnx-fp16`) is fp16, and this editor ships fp32 graphs
//! only. The closest verified Large fp32 video export is the two-graph export in
//! [`SOURCE`]: an encoder run once per frame and a tracking step whose memory bank is an input
//! and an output (the app keeps the bank). Every file is pinned to a revision and checked
//! against its SHA-256 when downloaded (the downloader is [`hopecut_pro_tts::download`] (feature
//! `download`), run by the engine after the user confirms). Nothing here is bundled with
//! HopeCUT Pro or committed to the repository.
//!
//! Licences: SAM 2.1 weights and code by Meta, Apache-2.0
//! (https://github.com/facebookresearch/sam2/blob/main/LICENSE); the ONNX export by
//! tomfl/Obscura, same licence.
//! Pins verified 2026-12-22 against the model card, the file tree, the commit page and by
//! downloading both files and checking their SHA-256 (`sha256sum`).

use std::path::{Path, PathBuf};

pub use hopecut_pro_tts::catalog::ModelFile;

/// Directory name of the package under the models directory.
pub const PACKAGE_ID: &str = "sam2.1-large-video";
pub const PACKAGE_NAME: &str = "Rotoscope (SAM 2.1 Large)";
pub const LICENSE: &str = "Apache-2.0 (SAM 2.1 by Meta; ONNX export by tomfl/Obscura)";
pub const SOURCE: &str = "https://huggingface.co/tomfl/obscura-models";
/// The commit that added all eight SAM 2.1 video files (encoder + track for tiny, small,
/// base_plus and large): 2026-12-09, "Update from the monorepo".
pub const REVISION: &str = "d64a4d450b5de51c5256423b85511a64c1f2bef3";

/// SAM 2.1 Large: 224.4M parameters; the fp32 checkpoint is 898 MB. The two ONNX files total
/// 909,133,579 bytes (about 909 MB); at 200 Mbps that is about 36 seconds.
pub const ENCODER: &str = "sam2.1_large_video_encoder.onnx";
pub const TRACK: &str = "sam2.1_large_video_track.onnx";

macro_rules! hf {
    ($name:literal, $sha:literal, $size:expr) => {
        ModelFile {
            name: $name,
            url: concat!("https://huggingface.co/tomfl/obscura-models/resolve/d64a4d450b5de51c5256423b85511a64c1f2bef3/", $name),
            sha256: $sha,
            size: $size,
        }
    };
}

pub static FILES: &[ModelFile] = &[
    hf!("sam2.1_large_video_encoder.onnx", "2707bf5b3af5f46c1f3865ed72fa2088efdf25e07105e7f8c896d8de7a2c7f73", 852_356_147),
    hf!("sam2.1_large_video_track.onnx", "f35dd30fd87576a1575e9ae4453321c97db0ff0faae5f57f6079c61a4b3e6d82", 56_777_432),
];

/// Total download size.
pub fn size() -> u64 {
    FILES.iter().map(|f| f.size).sum()
}

pub fn package_dir(models_dir: &Path) -> PathBuf {
    models_dir.join(PACKAGE_ID)
}

/// Every file present with its pinned size (contents were verified when downloaded).
pub fn installed(models_dir: &Path) -> bool {
    let d = package_dir(models_dir);
    FILES.iter().all(|f| std::fs::metadata(d.join(f.name)).is_ok_and(|m| m.len() == f.size))
}

/// Bytes still to download.
pub fn missing_bytes(models_dir: &Path) -> u64 {
    let d = package_dir(models_dir);
    FILES.iter().filter(|f| !std::fs::metadata(d.join(f.name)).is_ok_and(|m| m.len() == f.size)).map(|f| f.size).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_pinned_and_resolve() {
        for f in FILES {
            assert_eq!(f.sha256.len(), 64, "{}", f.name);
            assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(
                f.url.starts_with("https://huggingface.co/tomfl/obscura-models/resolve/") && f.url.contains(REVISION) && f.url.ends_with(f.name),
                "{}",
                f.url
            );
            assert!(!f.name.contains('/'), "flat package layout: {}", f.name);
        }
        assert_eq!(size(), 909_133_579, "{}", size());
        let dir = std::env::temp_dir().join(format!("hopecut-pro-roto-cat-{}", std::process::id()));
        assert!(!installed(&dir));
        assert_eq!(missing_bytes(&dir), size());
    }
}
