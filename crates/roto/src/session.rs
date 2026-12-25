//! The ONNX Runtime sessions for the Rotoscope model (feature `ort`).
//!
//! The runtime library is loaded at run time from the file next to the exe
//! (`onnxruntime.dll` on Windows, staged by the installer), never linked at build time
//! (`ort` feature `load-dynamic`). DirectML is tried first so an AMD RX 6700 runs the model
//! on the GPU; when DirectML is not there the session is rebuilt on the CPU and the caller is
//! told, so the UI can say so honestly instead of pretending the GPU ran it.
//!
//! The two graphs' interface is the one the real files declare (verified 2026-12-22 by
//! reading both ONNX files): the encoder takes `image [1,3,1024,1024]` and returns
//! `feat [1,256,64,64]`, `hr0 [1,32,256,256]`, `hr1 [1,64,128,128]`; the track step takes
//! those three plus the memory bank (`mem [m,64,64,64]`, `mem_t [m,7]`, `ptrs [p,256]`,
//! `ptr_t [p]`), `use_mem [1]`, the point prompt (`coords [1,n,2]`, `labels [1,n]`), the mask
//! prompt (`mask_in [1,1,256,256]`, `has_mask [1]`), `multimask [1]` and `binarize [1]`, and
//! returns `mask` (256×256 logits, zeroed in-graph while the object is occluded), `iou`,
//! `ptr [1,256]`, `score` (object score logits; ≤ 0 means not visible) and `maskmem`
//! (`[1,64,64,64]`, this frame's memory). The session is checked against those names at open
//! time and refuses to run with a clear error if a file does not have them.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ndarray::{Array1, Array2, Array3, Array4};
use ort::environment::Environment;
use ort::ep::{CPU, DirectML};
use ort::session::Session;
use ort::value::Value;

use crate::RotoError;
use crate::catalog::{self, ENCODER, TRACK};

/// Which execution provider the sessions actually run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    DirectMl,
    Cpu,
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Provider::DirectMl => write!(f, "DirectML (GPU)"),
            Provider::Cpu => write!(f, "CPU"),
        }
    }
}

/// The two loaded graphs, and which provider they run on.
pub struct RotoSession {
    encoder: Session,
    track: Session,
    pub provider: Provider,
}

/// The encoder's three feature maps, as the track step takes them.
pub struct Features {
    pub feat: Array4<f32>,
    pub hr0: Array4<f32>,
    pub hr1: Array4<f32>,
}

/// One call of the track step.
pub struct TrackArgs<'a> {
    pub features: &'a Features,
    /// The memory bank the app keeps (`None` on the seed frame, where `use_mem` is 0).
    pub bank: Option<&'a Bank>,
    /// Point prompt in 1024×1024 pixels, with a label per point (1 = the object, 0 = not it,
    /// -1 = padding). A single padding point `([0,0], -1)` on later frames.
    pub points: &'a [(f32, f32)],
    pub labels: &'a [f32],
    /// A mask prompt at 256×256 logits, or `None` (then `has_mask` is 0 and `mask_in` is zeros).
    pub mask_in: Option<&'a Array4<f32>>,
    /// 1 = binarize the mask when writing this frame into memory (prompted frames only).
    pub binarize: bool,
}

/// What the track step returns.
pub struct TrackOut {
    /// The mask as 256×256 logits (threshold 0), with its width and height.
    pub mask: Vec<f32>,
    pub mask_w: usize,
    pub mask_h: usize,
    pub iou: f32,
    /// This frame's object pointer, [1,256].
    pub ptr: Array2<f32>,
    /// Object score logits; ≤ 0 means the object is not visible in this frame.
    pub score: f32,
    /// This frame's memory, [1,64,64,64], to append to the bank.
    pub maskmem: Array4<f32>,
}

/// The memory bank the app keeps between frames: the frame memories, their temporal slots,
/// the object pointers and their temporal slots. `mem` is [m,64,64,64], `mem_t` is [m,7]
/// (one-hot over the 7 temporal slots), `ptrs` is [p,256] and `ptr_t` is [p].
pub struct Bank {
    pub mem: Array4<f32>,
    pub mem_t: Array2<f32>,
    pub ptrs: Array2<f32>,
    pub ptr_t: Array1<f32>,
}

impl Bank {
    pub fn empty() -> Self {
        Bank { mem: Array4::zeros((0, 64, 64, 64)), mem_t: Array2::zeros((0, 7)), ptrs: Array2::zeros((0, 256)), ptr_t: Array1::zeros(0) }
    }

    pub fn len(&self) -> usize {
        self.mem.shape()[0]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The ONNX Runtime library next to the exe. On Windows the installer stages it there; the
/// path is absolute so an old copy in System32 is never picked up.
pub fn runtime_dll(exe_dir: &Path) -> PathBuf {
    if cfg!(target_os = "windows") { exe_dir.join("onnxruntime.dll") } else { exe_dir.join("libonnxruntime.so") }
}

static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

/// Load the runtime library from `dll` (absolute path) once per process and build the
/// environment the sessions are created from. A later call reuses the committed
/// environment; the environment cannot be reconfigured after it is built. `Environment`
/// is a cheap `Arc` clone, so the sessions keep their own copy and the caller never has
/// to keep one alive.
fn ensure_env(dll: &Path) -> std::result::Result<Environment, RotoError> {
    match ENV.get_or_init(|| {
        if dll.is_file() {
            ort::init_from(dll)
                .map_err(|e| format!("could not load {dll:?}: {e}"))
                .and_then(|b| b.build().map_err(|e| format!("could not start ONNX Runtime: {e}")))
        } else if cfg!(windows) {
            // Windows can resolve a system ONNX DLL with an incompatible ABI and panic.
            Err(format!("Missing HopeCUT ONNX Runtime at {dll:?}. Repair the HopeCUT installation."))
        } else {
            // On Linux use the system runtime.
            ort::init().build().map_err(|e| format!("could not start ONNX Runtime: {e}"))
        }
    }) {
        Ok(env) => Ok(env.clone()),
        Err(e) => Err(RotoError::Runtime(e.clone())),
    }
}

/// Open both graphs from `models_dir` (the `sam2.1-large-video` package), with the runtime
/// library at `dll`. DirectML first, CPU fallback; the provider that actually runs is returned
/// on the session. Fails when a file is missing, when the runtime cannot load, or when a graph
/// does not have the interface this build expects.
pub fn open(models_dir: &Path, dll: &Path) -> std::result::Result<RotoSession, RotoError> {
    let dir = catalog::package_dir(models_dir);
    for name in [ENCODER, TRACK] {
        if !dir.join(name).is_file() {
            return Err(RotoError::ModelNotInstalled(format!(
                "{} is missing from {} ({} of {} bytes still to download)",
                name,
                dir.display(),
                catalog::missing_bytes(models_dir),
                catalog::size()
            )));
        }
    }
    let env = ensure_env(dll)?;
    let (encoder, provider) = open_session(&env, &dir.join(ENCODER))?;
    let (track, _) = open_session(&env, &dir.join(TRACK))?;
    let session = RotoSession { encoder, track, provider };
    session.check_interface()?;
    Ok(session)
}

/// Build one session: DirectML first, CPU when DirectML cannot run. DirectML needs sequential
/// execution and no memory-pattern optimisation (the provider's own documentation). The CPU
/// fallback covers a session-creation failure too, not just a missing provider: 1.24.4 has
/// faulted natively on `InferenceSession` creation in another app (OpenUtau, Sep 2026), so a
/// failed DirectML commit is retried on the CPU instead of failing the track.
fn open_session(env: &Environment, path: &Path) -> std::result::Result<(Session, Provider), RotoError> {
    let build = |providers: &[ort::ep::ExecutionProviderDispatch]| -> ort::Result<Session> {
        let mut builder = Session::builder(env)?;
        builder = builder.with_execution_providers(providers)?;
        builder = builder.with_parallel_execution(false)?;
        builder = builder.with_memory_pattern(false)?;
        builder.commit_from_file(path)
    };
    match build(&[DirectML::default().build(), CPU::default().build()]) {
        Ok(session) => Ok((session, Provider::DirectMl)),
        Err(_) => build(&[CPU::default().build()])
            .map(|session| (session, Provider::Cpu))
            .map_err(|e| RotoError::Runtime(format!("could not open {}: {e}", path.display()))),
    }
}

fn tensor_shape(value_type: &ort::value::ValueType) -> Option<Vec<i64>> {
    match value_type {
        ort::value::ValueType::Tensor { shape, .. } => Some(shape.iter().copied().collect()),
        _ => None,
    }
}

/// `expected` uses -1 for a dimension that may be any size (the dynamic `m`, `p`, `n`).
fn shape_matches(actual: &[i64], expected: &[i64]) -> bool {
    actual.len() == expected.len() && actual.iter().zip(expected).all(|(a, e)| *e == -1 || a == e)
}

impl RotoSession {
    /// Refuse to run when a graph does not have the interface this build expects, naming the
    /// missing input or output instead of failing on the first frame.
    fn check_interface(&self) -> std::result::Result<(), RotoError> {
        let need = |session: &Session, io: &str, name: &str, shape: &[i64]| -> std::result::Result<(), RotoError> {
            let list = if io == "input" { session.inputs() } else { session.outputs() };
            let Some(entry) = list.iter().find(|i| i.name() == name) else {
                return Err(RotoError::Interface(format!("{io} `{name}` is missing")));
            };
            let Some(actual) = tensor_shape(entry.dtype()) else {
                return Err(RotoError::Interface(format!("{io} `{name}` is not a tensor")));
            };
            if !shape_matches(&actual, shape) {
                return Err(RotoError::Interface(format!("{io} `{name}` has shape {actual:?}, expected {shape:?} (-1 is any size)")));
            }
            Ok(())
        };
        need(&self.encoder, "input", "image", &[1, 3, 1024, 1024])?;
        need(&self.encoder, "output", "feat", &[1, 256, 64, 64])?;
        need(&self.encoder, "output", "hr0", &[1, 32, 256, 256])?;
        need(&self.encoder, "output", "hr1", &[1, 64, 128, 128])?;
        need(&self.track, "input", "feat", &[1, 256, 64, 64])?;
        need(&self.track, "input", "hr0", &[1, 32, 256, 256])?;
        need(&self.track, "input", "hr1", &[1, 64, 128, 128])?;
        need(&self.track, "input", "mem", &[-1, 64, 64, 64])?;
        need(&self.track, "input", "mem_t", &[-1, 7])?;
        need(&self.track, "input", "ptrs", &[-1, 256])?;
        need(&self.track, "input", "ptr_t", &[-1])?;
        need(&self.track, "input", "use_mem", &[1])?;
        need(&self.track, "input", "coords", &[1, -1, 2])?;
        need(&self.track, "input", "labels", &[1, -1])?;
        need(&self.track, "input", "mask_in", &[1, 1, 256, 256])?;
        need(&self.track, "input", "has_mask", &[1])?;
        need(&self.track, "input", "multimask", &[1])?;
        need(&self.track, "input", "binarize", &[1])?;
        for name in ["mask", "iou", "ptr", "score", "maskmem"] {
            if !self.track.outputs().iter().any(|o| o.name() == name) {
                return Err(RotoError::Interface(format!("output `{name}` is missing")));
            }
        }
        Ok(())
    }

    /// Run the encoder on one frame (`image` is [1,3,1024,1024], ImageNet-normalised).
    pub fn encode(&mut self, image: &Array4<f32>) -> std::result::Result<Features, RotoError> {
        let image = image.clone().into_dyn();
        let outputs = self
            .encoder
            .run(ort::inputs!["image" => Value::from_array(image).map_err(|e| RotoError::Inference(e.to_string()))?])
            .map_err(|e| RotoError::Inference(format!("encoder: {e}")))?;
        let take = |name: &str| -> std::result::Result<Array4<f32>, RotoError> {
            let value = outputs.get(name).ok_or_else(|| RotoError::Inference(format!("encoder: no output `{name}`")))?;
            let view = value.try_extract_array::<f32>().map_err(|e| RotoError::Inference(e.to_string()))?;
            view.to_owned().into_dimensionality::<ndarray::Ix4>().map_err(|e| RotoError::Inference(e.to_string()))
        };
        Ok(Features { feat: take("feat")?, hr0: take("hr0")?, hr1: take("hr1")? })
    }

    /// Run one track step. The bank is `None` on the seed frame (`use_mem` 0); on later frames
    /// it is the bank the app keeps, and `points` is the single padding point.
    pub fn track_step(&mut self, args: TrackArgs<'_>) -> std::result::Result<TrackOut, RotoError> {
        let initial = self.point_or_track(&args)?;
        if args.bank.is_some() || args.mask_in.is_some() || args.labels != [1.] || args.points.len() != 1 || initial.score <= 0. {
            return Ok(initial);
        }
        let count = initial.mask.iter().filter(|&&v| v > 0.).count();
        if count < 12 || count * 200 > initial.mask.len() {
            return Ok(initial);
        }
        // Tiny masks can represent a helmet, face or wheel. Test wider contexts
        // on the same embedding, preserving the exact click as a positive prompt.
        let (x, y) = args.points[0];
        let (w, h) = (initial.mask_w, initial.mask_h);
        if !(0.0..1024.).contains(&x) || !(0.0..1024.).contains(&y) || w == 0 || h == 0 {
            return Ok(initial);
        }
        let center = (y * h as f32 / 1024.) as usize * w + (x * w as f32 / 1024.) as usize;
        let mut alternative: Option<TrackOut> = None;
        for (half_width, above, below) in [(40., 30., 160.), (50., 40., 200.), (80., 80., 80.), (60., 200., 40.)] {
            let points = [((x - half_width).max(0.), (y - above).max(0.)), ((x + half_width).min(1023.), (y + below).min(1023.)), (x, y)];
            let Ok(candidate) =
                self.decode(&TrackArgs { features: args.features, bank: None, mask_in: None, points: &points, labels: &[2., 3., 1.], binarize: args.binarize })
            else {
                continue;
            };
            if candidate.score <= 0.
                || candidate.iou < 0.70
                || !candidate.iou.is_finite()
                || candidate.iou < initial.iou - 0.15
                || alternative.as_ref().is_some_and(|prev| prev.iou >= candidate.iou)
                || (candidate.mask_w, candidate.mask_h) != (w, h)
            {
                continue;
            }
            if nested_candidate(&initial.mask, &candidate.mask, center, count) {
                alternative = Some(candidate);
            }
        }
        Ok(alternative.unwrap_or(initial))
    }

    fn point_or_track(&mut self, args: &TrackArgs<'_>) -> std::result::Result<TrackOut, RotoError> {
        // A single click can confidently identify only one piece of an object. Probe
        // nearby points at the scale of that piece using the same frame embedding.
        // Never widen an explicit brush/box, an edited mask or a tracking step.
        let mut best = self.decode(args)?;
        if args.bank.is_some()
            || args.mask_in.is_some()
            || args.labels != [1.]
            || args.points.len() != 1
            || best.iou >= 0.90
            || best.score <= 0.
            || best.mask_w == 0
            || best.mask_h == 0
        {
            return Ok(best);
        }
        let (x, y) = args.points[0];
        let (w, h) = (best.mask_w, best.mask_h);
        let (cx, cy) = ((x * w as f32 / 1024.) as usize, (y * h as f32 / 1024.) as usize);
        if cx >= w || cy >= h {
            return Ok(best);
        }
        let center = cy * w + cx;
        let mut bounds = (w, h, 0usize, 0usize);
        let mut count = 0;
        for (i, &v) in best.mask.iter().enumerate() {
            if v >= 0. {
                count += 1;
                bounds.0 = bounds.0.min(i % w);
                bounds.1 = bounds.1.min(i / w);
                bounds.2 = bounds.2.max(i % w);
                bounds.3 = bounds.3.max(i / w);
            }
        }
        if count < 12 {
            return Ok(best);
        }
        let span = ((bounds.2 - bounds.0) as f32 / w as f32).max((bounds.3 - bounds.1) as f32 / h as f32) * 1024.;
        for radius in [(span * 0.38).min(82.), (span * 0.56).min(125.)] {
            let cross = [(x, y), (x - radius, y), (x + radius, y), (x, y - radius), (x, y + radius)];
            if cross.iter().any(|&(a, b)| !(0.0..1024.).contains(&a) || !(0.0..1024.).contains(&b)) {
                continue;
            }
            let Ok(other) =
                self.decode(&TrackArgs { features: args.features, bank: None, mask_in: None, points: &cross, labels: &[1.; 5], binarize: args.binarize })
            else {
                continue;
            };
            if other.score <= 0. || other.iou < best.iou + 0.02 || !other.mask.get(center).is_some_and(|v| *v >= 0.) {
                continue;
            }
            let area = other.mask.iter().filter(|&&v| v >= 0.).count();
            if area <= count * 24 && area * 5 < w * h * 4 && retains_subject(&best.mask, &other.mask, area) {
                best = other;
                if best.iou >= 0.90 {
                    break;
                }
            }
        }
        Ok(best)
    }

    fn decode(&mut self, args: &TrackArgs<'_>) -> std::result::Result<TrackOut, RotoError> {
        let bank = args.bank.unwrap_or(&DUMMY_BANK);
        let n = args.points.len().max(1);
        // `coords` is [1,n,2]: three dimensions, so an `Array3`, not an `Array4`.
        let mut coords = Array3::zeros((1, n, 2));
        let mut labels = Array2::zeros((1, n));
        for (i, (x, y)) in args.points.iter().enumerate() {
            coords[[0, i, 0]] = *x;
            coords[[0, i, 1]] = *y;
        }
        for (i, l) in args.labels.iter().enumerate() {
            labels[[0, i]] = *l;
        }
        let zeros = Array4::zeros((1, 1, 256, 256));
        let mask_in = args.mask_in.unwrap_or(&zeros);
        let scalar = |v: f32| Value::from_array(ndarray::arr1(&[v]).into_dyn()).map_err(|e| RotoError::Inference(e.to_string()));
        let outputs = self
            .track
            .run(ort::inputs![
                "feat" => Value::from_array(args.features.feat.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "hr0" => Value::from_array(args.features.hr0.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "hr1" => Value::from_array(args.features.hr1.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "mem" => Value::from_array(bank.mem.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "mem_t" => Value::from_array(bank.mem_t.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "ptrs" => Value::from_array(bank.ptrs.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "ptr_t" => Value::from_array(bank.ptr_t.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "use_mem" => scalar(if args.bank.is_some() { 1.0 } else { 0.0 })?,
                "coords" => Value::from_array(coords.into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "labels" => Value::from_array(labels.into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "mask_in" => Value::from_array(mask_in.clone().into_dyn()).map_err(|e| RotoError::Inference(e.to_string()))?,
                "has_mask" => scalar(if args.mask_in.is_some() { 1.0 } else { 0.0 })?,
                "multimask" => scalar(if args.bank.is_none() && args.mask_in.is_none() && args.labels == [1.] { 1. } else { 0. })?,
                "binarize" => scalar(if args.binarize { 1.0 } else { 0.0 })?,
            ])
            .map_err(|e| RotoError::Inference(format!("track step: {e}")))?;
        let mask_value = outputs.get("mask").ok_or_else(|| RotoError::Inference("track step: no output `mask`".into()))?;
        let mask_view = mask_value.try_extract_array::<f32>().map_err(|e| RotoError::Inference(e.to_string()))?;
        let mask_shape = mask_view.shape().to_vec();
        if mask_shape.len() != 4 {
            return Err(RotoError::Inference(format!("track step: `mask` has shape {mask_shape:?}, expected [1,1,H,W]")));
        }
        let (mask_h, mask_w) = (mask_shape[2], mask_shape[3]);
        let mask = mask_view.iter().copied().collect::<Vec<f32>>();
        let f32_out = |name: &str| -> std::result::Result<f32, RotoError> {
            let value = outputs.get(name).ok_or_else(|| RotoError::Inference(format!("track step: no output `{name}`")))?;
            let view = value.try_extract_array::<f32>().map_err(|e| RotoError::Inference(e.to_string()))?;
            view.first().copied().ok_or_else(|| RotoError::Inference(format!("track step: `{name}` is empty")))
        };
        let take4 = |name: &str| -> std::result::Result<Array4<f32>, RotoError> {
            let value = outputs.get(name).ok_or_else(|| RotoError::Inference(format!("track step: no output `{name}`")))?;
            let view = value.try_extract_array::<f32>().map_err(|e| RotoError::Inference(e.to_string()))?;
            view.to_owned().into_dimensionality::<ndarray::Ix4>().map_err(|e| RotoError::Inference(e.to_string()))
        };
        let take2 = |name: &str| -> std::result::Result<Array2<f32>, RotoError> {
            let value = outputs.get(name).ok_or_else(|| RotoError::Inference(format!("track step: no output `{name}`")))?;
            let view = value.try_extract_array::<f32>().map_err(|e| RotoError::Inference(e.to_string()))?;
            view.to_owned().into_dimensionality::<ndarray::Ix2>().map_err(|e| RotoError::Inference(e.to_string()))
        };
        Ok(TrackOut { mask, mask_w, mask_h, iou: f32_out("iou")?, ptr: take2("ptr")?, score: f32_out("score")?, maskmem: take4("maskmem")? })
    }
}

/// The bank the seed frame runs with (`use_mem` 0, so the values are never read): one frame
/// of zeros, because an empty bank (`m` = 0) is a shape some operators reject even when the
/// bank is unused.
static DUMMY_BANK: std::sync::LazyLock<Bank> = std::sync::LazyLock::new(|| Bank {
    mem: Array4::zeros((1, 64, 64, 64)),
    mem_t: Array2::zeros((1, 7)),
    ptrs: Array2::zeros((1, 256)),
    ptr_t: Array1::zeros(1),
});

// Nearby probes can land on the road or sky. A large expansion must still
// contain the subject of the previous prompt, even when its predicted IoU rises.
fn retains_subject(seed: &[f32], candidate: &[f32], area: usize) -> bool {
    if seed.len() != candidate.len() {
        return false;
    }
    let count = seed.iter().filter(|&&v| v >= 0.).count();
    area <= 2 * count || seed.iter().zip(candidate).filter(|(a, b)| **a >= 0. && **b >= 0.).count() * 5 >= count * 4
}

fn nested_candidate(seed: &[f32], candidate: &[f32], center: usize, count: usize) -> bool {
    if candidate.len() != seed.len() || !candidate.get(center).is_some_and(|&v| v > 0.) {
        return false;
    }
    let area = candidate.iter().filter(|&&v| v > 0.).count();
    // Large jumps are risky when a complete small subject is adjacent to a
    // larger one. Allow them only for the smallest initial fragments.
    let max_growth = if count * 500 <= seed.len() { 10 } else { 4 };
    if area < count * 2 || area > count * max_growth || area * 40 > seed.len() {
        return false;
    }
    let shared = seed.iter().zip(candidate).filter(|(a, b)| **a > 0. && **b > 0.).count();
    shared * 5 >= count * 4
}

#[cfg(test)]
mod selection_tests {
    use super::{nested_candidate, retains_subject};

    #[test]
    fn nearby_probe_must_not_trade_the_rider_for_the_road() {
        let mut rider = [-1.; 100];
        rider[..10].fill(1.);
        let mut road = [-1.; 100];
        road[5..65].fill(1.);
        assert!(!retains_subject(&rider, &road, 60));
        road[2..5].fill(1.);
        assert!(retains_subject(&rider, &road, 63));
    }

    #[test]
    fn wider_context_must_retain_click_and_original_detail() {
        let mut seed = vec![-1.; 4096];
        seed[20..40].fill(1.);
        let mut candidate = seed.clone();
        candidate[40..80].fill(1.);
        assert!(nested_candidate(&seed, &candidate, 25, 20));
        candidate[25] = -1.;
        assert!(!nested_candidate(&seed, &candidate, 25, 20));
        candidate[25] = 1.;
        candidate[30..40].fill(-1.);
        assert!(!nested_candidate(&seed, &candidate, 25, 20));
        candidate[20..110].fill(1.);
        assert!(!nested_candidate(&seed, &candidate, 25, 20));
        candidate.fill(1.);
        assert!(!nested_candidate(&seed, &candidate, 25, 20));
        assert!(!nested_candidate(&seed, &seed, 25, 20));
    }
}
