//! Golden-image tests for HopeCUT Pro's renderer (test-only crate; the library is empty).
//!
//! `tests/golden.rs` builds small procedural projects (no media files), renders one frame of each
//! through the CPU reference compositor (`hopecut-pro-render`) and compares it with a committed PNG
//! in `goldens/` using `hopecut_pro_testkit::golden`. The same scenes are composited on the GPU
//! (`hopecut-pro-gpu`) when an adapter is available and compared with the CPU result.
//!
//! Regenerate references with `HOPECUT_PRO_BLESS=1 cargo test -p hopecut-pro-golden`.
