//! The tracking loop around [`crate::session::RotoSession`]: one click seeds the object, then
//! every later frame is tracked against the memory bank the app keeps.
//!
//! The loop follows the export's own layout (verified 2026-12-22 by reading both ONNX files):
//! the seed frame runs with `use_mem` 0 and the user's point, and its mask is written into
//! memory binarized; later frames run with `use_mem` 1 and a single padding point, and their
//! masks are written soft. The bank holds the seed frame plus the 6 most recent frames.
//!
//! Temporal slots (the 7 rows of the `mem_t` table): the seed frame is slot 6, and the recent
//! frames are slots 0..5 oldest to newest, so a new frame takes slot 5 and the oldest recent
//! frame drops. Each pointer token carries its frame's slot in `ptr_t`. This is the
//! convention the five-graph layout of the same model documents ("conditioning memory uses
//! temporal-PE row 6"); the export script that fixes it is not public, so the first run on a
//! real clip is the check that the convention is right, and it lives in one place
//! ([`rebuild_temporal`]) to change it.

use ndarray::{Array1, Array2, Array4};

use crate::RotoError;
use crate::contour;
use crate::session::{Bank, RotoSession, TrackArgs, TrackOut};

/// How many recent frames the bank keeps, besides the seed frame.
pub const RECENT_FRAMES: usize = 6;
/// The temporal slot of the seed (conditioning) frame.
pub const SEED_SLOT: usize = 6;
/// The model reads frames at 1024×1024 and returns masks at 256×256.
pub const MODEL_SIZE: usize = 1024;
pub const MASK_SIZE: usize = 256;

/// What one tracked frame gives back: the mask as logits (threshold 0) at `mask_w` × `mask_h`,
/// and the model's own scores. The caller turns the mask into a path with
/// [`contour::trace`] and scales it to clip pixels.
pub struct MaskOut {
    pub mask: Vec<f32>,
    pub mask_w: usize,
    pub mask_h: usize,
    /// The model's IoU estimate for this mask.
    pub iou: f32,
    /// Object score logits; ≤ 0 means the object is not visible in this frame.
    pub score: f32,
}

/// The tracker: the sessions, the bank, and whether the seed frame has run.
pub struct Tracker {
    session: RotoSession,
    bank: Bank,
    seeded: bool,
}

/// SAM 2's image normalisation (ImageNet mean and standard deviation, per channel).
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Resize an RGBA8 frame to 1024×1024 (bilinear, stretched) and normalise it for the encoder:
/// [1,3,1024,1024], float32, ImageNet mean and standard deviation. The stretch is undone
/// when the mask is scaled back to the frame, so the aspect is preserved in the result.
pub fn prepare_frame(rgba: &[u8], w: usize, h: usize) -> Array4<f32> {
    let mut out = Array4::zeros((1, 3, MODEL_SIZE, MODEL_SIZE));
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return out;
    }
    for y in 0..MODEL_SIZE {
        let sy = (y as f64 + 0.5) * h as f64 / MODEL_SIZE as f64 - 0.5;
        let y0 = sy.floor().max(0.0) as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = (sy - y0 as f64).clamp(0.0, 1.0) as f32;
        for x in 0..MODEL_SIZE {
            let sx = (x as f64 + 0.5) * w as f64 / MODEL_SIZE as f64 - 0.5;
            let x0 = sx.floor().max(0.0) as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = (sx - x0 as f64).clamp(0.0, 1.0) as f32;
            for c in 0..3 {
                let p = |xx: usize, yy: usize| rgba[(yy * w + xx) * 4 + c] as f32 / 255.0;
                let v = (p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx) * (1.0 - fy) + (p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx) * fy;
                out[[0, c, y, x]] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

/// Convert a possibly concave contour into the signed logits accepted by SAM.
fn prompt_mask(path: &[(f32, f32)]) -> Array4<f32> {
    let mut logits = Array4::from_elem((1, 1, MASK_SIZE, MASK_SIZE), -4.0);
    let step = MODEL_SIZE as f32 / MASK_SIZE as f32;
    let mut edges = Vec::new();
    for row in 0..MASK_SIZE {
        let y = (row as f32 + 0.5) * step;
        edges.clear();
        for (&(x0, y0), &(x1, y1)) in path.iter().zip(path.iter().cycle().skip(1)) {
            if (y0 > y) != (y1 > y) {
                edges.push(x0 + (x1 - x0) * (y - y0) / (y1 - y0));
            }
        }
        edges.sort_by(f32::total_cmp);
        for pair in edges.chunks_exact(2) {
            let col = |x: f32| ((x / step - 0.5).ceil() as usize).min(MASK_SIZE);
            for x in col(pair[0])..col(pair[1]) {
                logits[[0, 0, row, x]] = 4.0;
            }
        }
    }
    logits
}

impl Tracker {
    pub fn new(session: RotoSession) -> Self {
        Tracker { session, bank: Bank::empty(), seeded: false }
    }

    /// Which provider the sessions run on (DirectML when it works, CPU otherwise).
    pub fn provider(&self) -> crate::session::Provider {
        self.session.provider
    }

    /// Seed the object from a click: `point` is in 1024×1024 pixels, `frame` is the
    /// prepared frame. Returns the seed mask; the bank holds the seed frame after this.
    pub fn seed(&mut self, frame: &Array4<f32>, point: (f32, f32)) -> Result<MaskOut, RotoError> {
        self.prompt(frame, &[point], &[1.0], None)
    }

    /// Start or refine an object. Points are in model pixels. The prior is a closed
    /// polygon in the same space, not the display's downscaled preview.
    pub fn prompt(&mut self, frame: &Array4<f32>, points: &[(f32, f32)], labels: &[f32], prior: Option<&[(f32, f32)]>) -> Result<MaskOut, RotoError> {
        if points.is_empty() || points.len() != labels.len() {
            return Err(RotoError::Inference("each prompt needs a point and a label".into()));
        }
        let features = self.session.encode(frame)?;
        let mask = prior.map(prompt_mask);
        let out = self.session.track_step(TrackArgs { features: &features, bank: None, points, labels, mask_in: mask.as_ref(), binarize: true })?;
        self.bank = Bank::empty();
        push_frame(&mut self.bank, &out)?;
        self.seeded = true;
        Ok(to_mask_out(out))
    }

    /// Track the object on the next frame. The seed frame must have run first.
    pub fn step(&mut self, frame: &Array4<f32>) -> Result<MaskOut, RotoError> {
        if !self.seeded {
            return Err(RotoError::Inference("track a frame before seeding the object".into()));
        }
        let features = self.session.encode(frame)?;
        let out = self.session.track_step(TrackArgs {
            features: &features,
            bank: Some(&self.bank),
            points: &[(0.0, 0.0)],
            labels: &[-1.0],
            mask_in: None,
            binarize: false,
        })?;
        // The graph already zeroes the mask and falls back to the no-object pointer while the
        // object is occluded, so the frame's memory is still the bank's to keep.
        push_frame(&mut self.bank, &out)?;
        Ok(to_mask_out(out))
    }

    /// Frames held in the bank (seed + recent).
    pub fn bank_len(&self) -> usize {
        self.bank.len()
    }
}

/// Append one frame's memory and pointer to the bank, keeping the seed frame plus the
/// `RECENT_FRAMES` most recent frames, then rebuild the temporal slots.
///
/// No `ndarray::s!` here: that macro expands with `#[allow(unsafe_code)]`, which the
/// workspace lint (`unsafe_code = "forbid"`) rejects, so the rows are joined with
/// `concatenate` and `slice_axis` instead.
fn push_frame(bank: &mut Bank, out: &TrackOut) -> Result<(), RotoError> {
    let shape_err = |e: ndarray::ShapeError| RotoError::Inference(format!("tracking bank: {e}"));
    // Append this frame's memory [1,64,64,64] to `mem` [m,64,64,64].
    let mem_row = out.maskmem.index_axis(ndarray::Axis(0), 0).insert_axis(ndarray::Axis(0));
    bank.mem = ndarray::concatenate(ndarray::Axis(0), &[bank.mem.view(), mem_row]).map_err(shape_err)?;
    // Append this frame's pointer [1,256] to `ptrs` [p,256].
    let ptr_row = out.ptr.index_axis(ndarray::Axis(0), 0).insert_axis(ndarray::Axis(0));
    bank.ptrs = ndarray::concatenate(ndarray::Axis(0), &[bank.ptrs.view(), ptr_row]).map_err(shape_err)?;
    // Keep the seed frame (index 0) plus the most recent frames; drop the oldest recent ones.
    let keep = 1 + RECENT_FRAMES;
    let total = bank.mem.shape()[0];
    if total > keep {
        let drop = total - keep;
        let seed_mem = bank.mem.index_axis(ndarray::Axis(0), 0).insert_axis(ndarray::Axis(0));
        let recent_mem = bank.mem.slice_axis(ndarray::Axis(0), ndarray::Slice::new((1 + drop) as isize, None, 1));
        bank.mem = ndarray::concatenate(ndarray::Axis(0), &[seed_mem, recent_mem]).map_err(shape_err)?;
        let seed_ptr = bank.ptrs.index_axis(ndarray::Axis(0), 0).insert_axis(ndarray::Axis(0));
        let recent_ptr = bank.ptrs.slice_axis(ndarray::Axis(0), ndarray::Slice::new((1 + drop) as isize, None, 1));
        bank.ptrs = ndarray::concatenate(ndarray::Axis(0), &[seed_ptr, recent_ptr]).map_err(shape_err)?;
    }
    rebuild_temporal(bank);
    Ok(())
}

/// Rebuild `mem_t` and `ptr_t` from the bank's order: index 0 is the seed frame (slot 6),
/// the rest are the recent frames oldest to newest (slots 0..5). `mem_t` rows are one-hot
/// over the 7 slots; `ptr_t` carries the slot of its frame's pointer.
fn rebuild_temporal(bank: &mut Bank) {
    let n = bank.mem.shape()[0];
    let mut mem_t = Array2::zeros((n, 7));
    let mut ptr_t = Array1::zeros(n);
    for i in 0..n {
        let slot = if i == 0 { SEED_SLOT } else { i - 1 };
        mem_t[[i, slot]] = 1.0;
        ptr_t[i] = slot as f32;
    }
    bank.mem_t = mem_t;
    bank.ptr_t = ptr_t;
}

fn to_mask_out(out: TrackOut) -> MaskOut {
    MaskOut { mask: out.mask, mask_w: out.mask_w, mask_h: out.mask_h, iou: out.iou, score: out.score }
}

/// The contour of a tracked mask in mask pixels, or `None` when the object is not visible
/// (the graph zeroes the mask while it is occluded).
pub fn mask_contour(mask: &[f32], w: usize, h: usize) -> Option<Vec<hopecut_pro_geom::Vec2>> {
    contour::trace(mask, w, h, 0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    #[test]
    fn mask_prompt_keeps_a_concave_object_and_its_notch() {
        let prior = prompt_mask(&[(0., 0.), (512., 0.), (512., 128.), (128., 128.), (128., 512.), (0., 512.)]);
        assert!(prior[[0, 0, 10, 100]] > 0.0);
        assert!(prior[[0, 0, 100, 10]] > 0.0);
        assert!(prior[[0, 0, 100, 100]] < 0.0);
        assert!(prior[[0, 0, 200, 200]] < 0.0);
    }

    #[test]
    fn a_black_frame_prepares_to_negative_mean() {
        let frame = prepare_frame(&[0u8; 4 * 2 * 2], 2, 2);
        assert_eq!(frame.shape(), &[1, 3, 1024, 1024]);
        // A black pixel normalises to -mean/std on every channel.
        assert!((frame[[0, 0, 0, 0]] - (0.0 - MEAN[0]) / STD[0]).abs() < 1e-5);
    }

    #[test]
    fn a_white_frame_prepares_to_positive() {
        let frame = prepare_frame(&[255u8; 4 * 2 * 2], 2, 2);
        assert!((frame[[0, 0, 0, 0]] - (1.0 - MEAN[0]) / STD[0]).abs() < 1e-5);
    }

    #[test]
    fn the_bank_keeps_the_seed_plus_six_recent() {
        let mut bank = Bank::empty();
        let out = |v: f32| TrackOut {
            mask: vec![],
            mask_w: 0,
            mask_h: 0,
            iou: 0.0,
            ptr: Array2::from_elem((1, 256), v),
            score: 1.0,
            maskmem: Array4::from_elem((1, 64, 64, 64), v),
        };
        push_frame(&mut bank, &out(1.0)).unwrap();
        for i in 0..8 {
            push_frame(&mut bank, &out(i as f32 + 2.0)).unwrap();
        }
        assert_eq!(bank.len(), 1 + RECENT_FRAMES);
        // The seed frame is still first, with slot 6; the oldest recent frames dropped.
        assert_eq!(bank.mem_t[[0, 6]], 1.0);
        assert_eq!(bank.ptr_t[0], 6.0);
        // The newest recent frame is last, with slot 5; the oldest recent kept is value 4.0.
        assert_eq!(bank.mem_t[[bank.len() - 1, 5]], 1.0);
        assert_eq!(bank.ptr_t[bank.len() - 1], 5.0);
        // The seed's memory is untouched (value 1.0), the newest frame's is the last value.
        assert_eq!(bank.mem[[0, 0, 0, 0]], 1.0);
        assert_eq!(bank.mem[[bank.len() - 1, 0, 0, 0]], 9.0);
    }

    #[test]
    fn an_occluded_mask_has_no_contour() {
        assert!(mask_contour(&vec![-1.0; 256 * 256], 256, 256,).is_none());
    }
}
