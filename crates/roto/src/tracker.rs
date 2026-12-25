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
    recent: [Option<Footprint>; 3],
}

#[derive(Clone, Copy)]
struct Footprint {
    x: f32,
    y: f32,
    area: f32,
    solid_center: bool,
}

impl Footprint {
    fn from_output(out: &TrackOut) -> Option<Self> {
        if out.score <= 0.0 || out.mask_w != MASK_SIZE || out.mask_h != MASK_SIZE {
            return None;
        }
        let (mut x, mut y, mut n) = (0usize, 0usize, 0usize);
        for (i, &value) in out.mask.iter().enumerate() {
            if value > 0.0 {
                x += i % MASK_SIZE;
                y += i / MASK_SIZE;
                n += 1;
            }
        }
        if n < 20 { return None; }
        let solid_center = out.mask.get(y / n * MASK_SIZE + x / n).is_some_and(|v| *v > 0.0);
        Some(Self { x: x as f32 / n as f32, y: y as f32 / n as f32, area: n as f32, solid_center })
    }

    fn distance(self, other: Self) -> f32 {
        (self.x - other.x).hypot(self.y - other.y)
    }

    fn similar(self, other: Self) -> bool {
        (0.72..=1.38).contains(&(self.area / other.area))
    }
}

// Challenge a jump only after three consistent, visible masks. A second point
// inference must independently agree with the previous scale and trajectory.
fn predicted_target(history: [Option<Footprint>; 3], current: Option<Footprint>) -> Option<Footprint> {
    let [Some(a), Some(b), Some(c)] = history else { return None };
    let current = current?;
    if !c.solid_center || !a.similar(c) || !b.similar(c) || !current.similar(c) { return None; }
    let radius = (c.area / std::f32::consts::PI).sqrt();
    let expected = Footprint { x: 2.0*c.x-b.x, y: 2.0*c.y-b.y, ..c };
    let error = (a.x+c.x-2.0*b.x).hypot(a.y+c.y-2.0*b.y);
    (error < radius*0.5 && current.distance(expected) > radius*1.5
        && (0.0..MASK_SIZE as f32).contains(&expected.x)
        && (0.0..MASK_SIZE as f32).contains(&expected.y)).then_some(expected)
}

// When an occluder hides much of the subject, the longer memory can lag
// behind the visible part. Check just the original seed and the latest frame.
// Keep the long-term state unchanged so a recovery cannot compound a mistake.
fn short_memory(bank: &Bank) -> Bank {
    let slots = [0, bank.len() - 1];
    let mut short = Bank {
        mem: bank.mem.select(ndarray::Axis(0), &slots),
        ptrs: bank.ptrs.select(ndarray::Axis(0), &slots),
        ..Bank::empty()
    };
    rebuild_temporal(&mut short);
    short
}

fn partial_loss(previous: Option<Footprint>, current: Option<Footprint>, quality: f32) -> bool {
    let (Some(prev), Some(now)) = (previous, current) else { return false };
    (0.0..0.75).contains(&quality)
        && now.area < prev.area * 0.6
        && now.distance(prev) <= prev.area.sqrt()
}

fn consistent_recovery(current: &[f32], other: &[f32], prev_area: f32) -> bool {
    if other.len() != current.len() { return false; }
    let mut area = 0;
    let mut proposed = 0;
    let mut retained = 0;
    for (&a, &b) in current.iter().zip(other) {
        area += usize::from(a > 0.);
        proposed += usize::from(b > 0.);
        retained += usize::from(a > 0. && b > 0.);
    }
    proposed > area && proposed <= area * 2 && proposed as f32 <= prev_area && retained * 5 >= area * 4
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

/// Keep a correction local to the model's changed regions touched by the brush.
/// A positive brush cannot erase the old mask and a negative brush cannot add pixels.
fn constrain_correction(previous: &Array4<f32>, logits: &mut [f32], points: &[(f32, f32)], add: bool) {
    let Some(old) = previous.as_slice() else { return };
    if old.len() != logits.len() || logits.len() != MASK_SIZE * MASK_SIZE { return; }
    let mut changed: Vec<_> = logits.iter().zip(old).map(|(&new, &before)| (new > 0.) == add && (before > 0.) != add).collect();
    let mut stack = Vec::new();
    let cell = MODEL_SIZE as f32 / MASK_SIZE as f32;
    for &(x, y) in points {
        let col = ((x / cell) as usize).min(MASK_SIZE - 1);
        let row = ((y / cell) as usize).min(MASK_SIZE - 1);
        for j in row.saturating_sub(1)..=(row+1).min(MASK_SIZE-1) {
            for i in col.saturating_sub(1)..=(col+1).min(MASK_SIZE-1) {
                let index = j * MASK_SIZE + i;
                if changed[index] { stack.push(index); }
            }
        }
    }
    let mut keep = vec![false; logits.len()];
    while let Some(i) = stack.pop() {
        if !changed[i] { continue; }
        changed[i] = false;
        keep[i] = true;
        if i >= MASK_SIZE { stack.push(i - MASK_SIZE); }
        if i + MASK_SIZE < logits.len() { stack.push(i + MASK_SIZE); }
        if i % MASK_SIZE > 0 { stack.push(i - 1); }
        if i % MASK_SIZE + 1 < MASK_SIZE { stack.push(i + 1); }
    }
    for (i, value) in logits.iter_mut().enumerate() {
        if !keep[i] { *value = old[i]; }
    }
}

// Evaluate the editable outline, since a disconnected raw mask can lose
// a requested part when it is converted to a polygon.
fn accepts_guides(path: &[hopecut_pro_geom::Vec2], points: &[(f32, f32)], labels: &[f32], positives_only: bool) -> bool {
    let scale = MASK_SIZE as f64 / MODEL_SIZE as f64;
    points.iter().zip(labels).all(|(&(x,y),&label)| {
        if positives_only && label == 0. { return true; }
        let inside = contour::contains(path, hopecut_pro_geom::Vec2::new(x as f64 * scale, y as f64 * scale));
        inside == (label == 1.)
    })
}

impl Tracker {
    pub fn new(session: RotoSession) -> Self {
        Tracker { session, bank: Bank::empty(), seeded: false, recent: [None; 3] }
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
        let mut out = self.session.track_step(TrackArgs { features: &features, bank: None, points, labels, mask_in: mask.as_ref(), binarize: true })?;
        // For a mixed correction (e.g. concave lasso), an old mask can lock
        // onto the wrong subject. Retry on the same embedding only when an
        // explicitly included point is missing. Keep the original on failure.
        if mask.is_some() && labels.contains(&1.) && labels.contains(&0.) && labels.iter().all(|&l| l == 0. || l == 1.)
            && !mask_contour(&out.mask, out.mask_w, out.mask_h).is_some_and(|p| accepts_guides(&p, points, labels, true))
            && let Ok(other) = self.session.track_step(TrackArgs { features: &features, bank: None, points, labels, mask_in: None, binarize: true })
            && other.score > 0.
            && mask_contour(&other.mask, other.mask_w, other.mask_h).is_some_and(|p| accepts_guides(&p, points, labels, false))
        {
            out = other;
        }
        self.bank = Bank::empty();
        push_frame(&mut self.bank, &out)?;
        self.seeded = true;
        self.recent = [None, None, Footprint::from_output(&out)];
        let mut result = to_mask_out(out);
        if let Some(previous) = mask.as_ref()
            && (labels.iter().all(|&l| l == 1.) || labels.iter().all(|&l| l == 0.))
        {
            constrain_correction(previous, &mut result.mask, points, labels[0] == 1.);
        }
        Ok(result)
    }

    /// Track the object on the next frame. The seed frame must have run first.
    pub fn step(&mut self, frame: &Array4<f32>) -> Result<MaskOut, RotoError> {
        if !self.seeded {
            return Err(RotoError::Inference("track a frame before seeding the object".into()));
        }
        let features = self.session.encode(frame)?;
        let mut out = self.session.track_step(TrackArgs {
            features: &features,
            bank: Some(&self.bank),
            points: &[(0.0, 0.0)],
            labels: &[-1.0],
            mask_in: None,
            binarize: false,
        })?;
        let mut footprint = Footprint::from_output(&out);
        if let Some(target) = predicted_target(self.recent, footprint) {
            let scale = MODEL_SIZE as f32 / MASK_SIZE as f32;
            let candidate = self.session.track_step(TrackArgs {
                features: &features,
                bank: None,
                points: &[(target.x * scale, target.y * scale)],
                labels: &[1.0],
                mask_in: None,
                binarize: true,
            })?;
            if let Some(found) = Footprint::from_output(&candidate)
                && found.solid_center && found.similar(target)
                && found.distance(target) < 0.35 * target.area.sqrt()
                && candidate.score > 0.0 && candidate.iou >= 0.8
            {
                out = candidate;
                footprint = Some(found);
            }
        }
        let recovery = if self.bank.len() > 2
            && partial_loss(self.recent[2], footprint, out.iou)
            && let Some(prev) = self.recent[2]
        {
            let short = short_memory(&self.bank);
            self.session.track_step(TrackArgs {
                features: &features,
                bank: Some(&short),
                points: &[(0., 0.)],
                labels: &[-1.],
                mask_in: None,
                binarize: false,
            }).ok().filter(|candidate| {
                candidate.score > 0. && candidate.iou.is_finite() && candidate.iou >= out.iou + 0.02
                    && (candidate.mask_w, candidate.mask_h) == (out.mask_w, out.mask_h)
                    && consistent_recovery(&out.mask, &candidate.mask, prev.area)
            })
        } else {
            None
        };
        self.recent = [self.recent[1], self.recent[2], footprint];
        // The graph already zeroes the mask and falls back to the no-object pointer while the
        // object is occluded, so the frame's memory is still the bank's to keep.
        push_frame(&mut self.bank, &out)?;
        Ok(to_mask_out(recovery.unwrap_or(out)))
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
    fn mixed_guides_require_explicit_inclusions_and_exclusions() {
        use hopecut_pro_geom::Vec2;
        let path = [Vec2::new(0.,0.),Vec2::new(10.,0.),Vec2::new(10.,10.),Vec2::new(0.,10.)];
        let points = [(20.,20.),(80.,80.)];
        assert!(accepts_guides(&path,&points,&[1.,0.],false));
        assert!(!accepts_guides(&path,&points,&[0.,1.],true));
        assert!(!accepts_guides(&path,&[(20.,20.),(24.,24.)],&[1.,0.],false));
        assert!(!accepts_guides(&[],&points,&[1.,0.],true));
    }

    #[test]
    fn brush_edits_preserve_untouched_regions() {
        let mut old = Array4::from_elem((1,1,MASK_SIZE,MASK_SIZE), -4.);
        old[[0,0,40,40]] = 4.;
        old[[0,0,60,60]] = 4.;
        let mut logits = vec![-4.; MASK_SIZE * MASK_SIZE];
        logits[40 * MASK_SIZE + 41] = 4.;
        logits[80 * MASK_SIZE + 80] = 4.;
        constrain_correction(&old, &mut logits, &[(166.,162.)], true);
        assert!(logits[40 * MASK_SIZE + 40] > 0. && logits[40 * MASK_SIZE + 41] > 0.);
        assert!(logits[60 * MASK_SIZE + 60] > 0. && logits[80 * MASK_SIZE + 80] < 0.);
        logits.fill(-4.);
        constrain_correction(&old, &mut logits, &[(162.,162.)], false);
        assert!(logits[40 * MASK_SIZE + 40] < 0. && logits[60 * MASK_SIZE + 60] > 0.);
    }

    #[test]
    fn partial_occlusion_needs_a_visible_nearby_remnant() {
        let prev = Footprint { x: 10., y: 10., area: 200., solid_center: true };
        let small = Footprint { x: 12., area: 70., ..prev };
        assert!(partial_loss(Some(prev), Some(small), 0.61));
        assert!(!partial_loss(Some(prev), Some(small), 0.91));
        assert!(!partial_loss(Some(prev), None, 0.61));
        assert!(!partial_loss(Some(prev), Some(Footprint { x: 70., ..small }), 0.61));
        assert!(!partial_loss(Some(prev), Some(prev), 0.61));
    }

    #[test]
    fn partial_recovery_cannot_switch_targets_or_grow_past_previous_area() {
        let mut prior = [-1.; 100];
        prior[30..50].fill(1.);
        let mut revised = [-1.; 100];
        revised[30..60].fill(1.);
        assert!(consistent_recovery(&prior, &revised, 40.));
        assert!(!consistent_recovery(&prior, &revised, 25.));
        revised[30..40].fill(-1.);
        revised[60..70].fill(1.);
        assert!(!consistent_recovery(&prior, &revised, 40.));
    }

    #[test]
    fn challenge_only_implausible_jumps_on_a_stable_track() {
        let shape = |x| Some(Footprint { x, y: 64., area: 400., solid_center: true });
        let history = [shape(20.), shape(25.), shape(30.)];
        assert_eq!(predicted_target(history, shape(80.)).unwrap().x, 35.);
        assert!(predicted_target(history, shape(36.)).is_none());
        assert!(predicted_target(history, None).is_none());
        assert!(predicted_target([None, shape(25.), shape(30.)], shape(80.)).is_none());
        assert!(predicted_target([shape(90.), shape(25.), shape(30.)], shape(80.)).is_none());
        assert!(predicted_target([shape(240.), shape(246.), shape(252.)], shape(180.)).is_none());
    }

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
        let short = short_memory(&bank);
        assert_eq!(short.len(), 2);
        assert_eq!(short.mem[[0, 0, 0, 0]], 1.);
        assert_eq!(short.mem[[1, 0, 0, 0]], 9.);
        // As for a new two-frame bank, the single non-seed entry is slot 0.
        assert_eq!(short.ptr_t.to_vec(), vec![6., 0.]);
        assert_eq!(short.mem_t[[1, 0]], 1.);
        assert_eq!(short.ptrs[[1, 0]], 9.);
        // The seed's memory is untouched (value 1.0), the newest frame's is the last value.
        assert_eq!(bank.mem[[0, 0, 0, 0]], 1.0);
        assert_eq!(bank.mem[[bank.len() - 1, 0, 0, 0]], 9.0);
    }

    #[test]
    fn an_occluded_mask_has_no_contour() {
        assert!(mask_contour(&vec![-1.0; 256 * 256], 256, 256,).is_none());
    }
}
