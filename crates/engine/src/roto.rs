//! Rotoscope commands (`roto.*`, feature `roto`): local video object tracking.
//!
//! Click an object in the Program monitor and the mask follows it frame by frame: `roto.seed`
//! runs the track as a background job and, when it finishes, creates a Roto Brush effect with
//! the tracked mask on the clip and selects it. The model is downloaded on first
//! use into the models directory (`roto.download`, SHA-256 checked, with a progress bar) and is
//! never bundled with the app. Inference is DirectML first (an AMD RX 6700 runs it on the GPU)
//! with a CPU fallback; a failed DirectML session build falls back to the CPU too.
//!
//! The masks panel's Track button covers the same tracking through `masks.track` with
//! `method: "rotoscope"` (see [`track_frames`]): there the seed is the mask's current path, so a
//! track can be re-run after the user corrects it.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::{sam31, sam31_catalog as local};
use hopecut_pro_project::{Mask, MaskPath, ParamValue, TrackMethod};
use hopecut_pro_roto::catalog;
use hopecut_pro_roto::session::runtime_dll;
use hopecut_pro_roto::tracker::{Tracker, mask_contour, prepare_frame};
use hopecut_pro_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, clip_p, has_seq, str_p, time_p, u64_p};
use crate::masks::MaskSel;
use crate::{EngineError, Job, JobKind, Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;

fn spec(id: &'static str, label: &'static str, params: &'static str, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled: has_seq, run, journal: true, named: crate::commands::NamedKeys::NONE }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            enabled: always,
            journal: false,
            ..spec("ai.generate", "Generate Media", r#"{"kind":"flux"|"wan","prompt":string,"sendPrompt":bool?}"#, crate::generation::start)
        },
        CommandSpec { enabled: always, journal: false, ..spec("roto.model", "Choose Tracking Model", r#"{"model":string,"sampling":string?}"#, choose_model) },
        spec(
            "roto.seed",
            "Rotoscope Object",
            r#"{"clip":id?,"point":[x,y],"brush":[[x,y]]?,"shape":"brush"|"rectangle"|"lasso"?,"proposal":[[x,y]]?,"refine":bool?,"subtract":bool?,"selectionOnly":bool?,"frames":n?,"direction":"forward"|"backward"?,"wait":bool?}"#,
            seed,
        ),
        CommandSpec { enabled: always, journal: false, ..spec("roto.download", "Download Rotoscope Model", r#"{"model":string?,"wait":bool?}"#, download) },
        CommandSpec {
            id: "roto.status",
            label: "Rotoscope Model Status",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: status,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}

/// The models directory (`<data dir>/models`), or an error when the app has none.
fn models_dir() -> Result<PathBuf> {
    crate::transcript::models_dir().ok_or_else(|| bad("roto", "no data directory for the Rotoscope model"))
}

fn choose_model(s: &mut Session, p: &Value) -> Result<Value> {
    let root = models_dir()?;
    let id = str_p(p, "model").unwrap_or_default();
    if crate::ai_models::downloading(s, id) {
        return Err(bad("roto.model", "Wait for the model download to finish"));
    }
    match id {
        local::ID if !local::installed(&root) => return Err(bad("roto.model", "Install SAM 3.1 in Preferences > AI first")),
        catalog::PACKAGE_ID if local::SUPPORTED => return Err(bad("roto.model", "Use SAM 3.1 in Edit > Preferences > AI")),
        local::ID | catalog::PACKAGE_ID => (),
        _ => return Err(bad("roto.model", "Unknown tracking model")),
    }
    if let Some(mode) = p.get("sampling") {
        let Some(mode @ ("adaptive" | "dense")) = mode.as_str().filter(|_| id == local::ID) else {
            return Err(bad("roto.model", "Choose adaptive or dense sampling for SAM 3.1"));
        };
        std::fs::write(root.join("sam31-sampling"), mode).map_err(|e| bad("roto.model", e.to_string()))?;
        // Changing only the refresh rate must preserve separate object prompts.
        if local::selected(&root) {
            return status(s, p);
        }
    }
    std::fs::create_dir_all(&root).and_then(|_| std::fs::write(root.join("tracking-model"), id)).map_err(|e| bad("roto.model", e.to_string()))?;
    s.sam31_seed = None;
    status(s, p)
}

pub(crate) enum Backend {
    Standard(Box<Tracker>),
    Local(sam31::Worker),
}

/// Open the tracker from the downloaded model, with the runtime library next to the exe.
pub(crate) fn open_tracker(models_dir: &Path, use_local: bool) -> std::result::Result<Backend, String> {
    if use_local {
        return sam31::Worker::open(models_dir).map(Backend::Local);
    }
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_default();
    hopecut_pro_roto::session::open(models_dir, &runtime_dll(&exe_dir)).map(|s| Backend::Standard(Box::new(Tracker::new(s)))).map_err(|e| e.to_string())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A running Rotoscope seed job: its tracked paths are turned into a Roto Brush effect + mask
/// when it finishes (see [`poll`]).
pub struct PendingSeed {
    pub job: u64,
    pub clip: hopecut_pro_project::ClipId,
    /// Sequence the clip lives in.
    pub seq: hopecut_pro_project::ItemId,
    selection_only: bool,
    refine: Option<(MaskSel, Mask)>,
    media: hopecut_pro_project::ItemId,
    groups: sam31::Groups,
    /// (media time, path) in tracking order.
    pub keys: Arc<Mutex<Vec<(Tick, MaskPath)>>>,
    /// `Session::document_epoch` when the job started; a different value means the project was replaced.
    epoch: u64,
}

/// What `roto.seed` tracks, and where the track starts.
pub(crate) struct RotoTrack {
    pub points: Vec<hopecut_pro_geom::Vec2>,
    pub groups: sam31::Groups,
    pub labels: Vec<f32>,
    pub prior: Option<MaskPath>,
    pub offset: u64,
    /// Clip size in clip pixels.
    pub clip_size: (f64, f64),
    pub mt0: Tick,
    pub frame_duration: Tick,
    pub steps: usize,
    pub backward: bool,
}

/// Run the tracker over `steps` frames from `mt0`. `frame` decodes (width, height, RGBA8) for a
/// media time; each tracked path is pushed in order. Returns (frames tracked, error).
///
/// A frame whose object is not visible (the model scores it ≤ 0 and zeroes the mask) pushes no
/// path: the mask keeps its previous keyframe until the object reappears, and the tracker keeps
/// the frame in its bank, so tracking recovers when it does.
pub(crate) fn track_frames(
    tracker: &mut Backend,
    cfg: &RotoTrack,
    frame: &dyn Fn(Tick) -> Option<(usize, usize, Vec<u8>)>,
    push: &mut dyn FnMut(Tick, MaskPath),
    progress: &hopecut_pro_export::Progress,
) -> (u64, Option<String>) {
    use std::sync::atomic::Ordering;
    let tracker = match tracker {
        Backend::Local(worker) => return worker.track(cfg, frame, push, progress),
        Backend::Standard(standard) => standard,
    };
    let (clip_w, clip_h) = cfg.clip_size;
    let mut parts = hopecut_pro_roto::outline::PartMemory::default();
    let mut to_clip = |out: &hopecut_pro_roto::tracker::MaskOut, seed: bool| -> Option<MaskPath> {
        if out.score <= 0. || !out.score.is_finite() {
            return None;
        }
        let pts = if !seed {
            let hits = parts.observe(&out.mask, out.mask_w, out.mask_h, None);
            hopecut_pro_roto::outline::object_outline(&out.mask, out.mask_w, out.mask_h, &hits, out.iou)?
        } else if cfg.prior.is_none() {
            use hopecut_pro_geom::Vec2;
            let prompts = if cfg.labels == [2., 3.] {
                vec![(cfg.points[0] + cfg.points[1]) * 0.5]
            } else {
                cfg.points.iter().zip(&cfg.labels).filter_map(|(p, &l)| (l == 1.).then_some(*p)).collect()
            };
            let hits = prompts.iter().map(|p| Vec2::new(p.x * out.mask_w as f64 / clip_w, p.y * out.mask_h as f64 / clip_h)).collect::<Vec<_>>();
            if cfg.labels == [1.] {
                hopecut_pro_roto::outline::object_outline(&out.mask, out.mask_w, out.mask_h, &hits, out.iou)?
            } else {
                parts.observe(&out.mask, out.mask_w, out.mask_h, Some(&hits));
                hopecut_pro_roto::contour::trace_near(&out.mask, out.mask_w, out.mask_h, 0., 0.5, &hits)?
            }
        } else {
            mask_contour(&out.mask, out.mask_w, out.mask_h)?
        };
        let scaled: Vec<hopecut_pro_geom::Vec2> =
            pts.iter().map(|p| hopecut_pro_geom::Vec2::new(p.x * clip_w / out.mask_w as f64, p.y * clip_h / out.mask_h as f64)).collect();
        Some(MaskPath::polygon(&scaled))
    };
    let Some((w, h, rgba)) = frame(cfg.mt0) else {
        return (0, Some("can't decode the clip".into()));
    };
    let prepared = prepare_frame(&rgba, w, h);
    let scale = |p: hopecut_pro_geom::Vec2| ((p.x * 1024.0 / clip_w) as f32, (p.y * 1024.0 / clip_h) as f32);
    let prior = cfg.prior.as_ref().map(|path| path.flatten(0.5).into_iter().map(scale).collect::<Vec<_>>());
    let mut points: Vec<_> = cfg.points.iter().copied().map(scale).collect();
    let mut labels = cfg.labels.clone();
    if points.is_empty() {
        // Mask-only tracking starts with the actual edited silhouette.
        points.push((0.0, 0.0));
        labels.push(-1.0);
    }
    let seed_out = match tracker.prompt(&prepared, &points, &labels, prior.as_deref()) {
        Ok(out) => out,
        Err(e) => return (0, Some(format!("Rotoscope failed on the first frame: {e}"))),
    };
    let Some(seed_path) = to_clip(&seed_out, true) else {
        return (0, Some("the click found no object to track — click inside the object".into()));
    };
    push(cfg.mt0, seed_path);
    let mut done = 0u64;
    for step in 1..=cfg.steps {
        if progress.cancel.load(Ordering::Relaxed) {
            return (done, Some("stopped".into()));
        }
        let t = if cfg.backward { cfg.mt0 - Tick(cfg.frame_duration.0 * step as i64) } else { cfg.mt0 + Tick(cfg.frame_duration.0 * step as i64) };
        let Some((w, h, rgba)) = frame(t) else {
            return (done, Some(format!("can't decode frame {step}")));
        };
        let prepared = prepare_frame(&rgba, w, h);
        let out = match tracker.step(&prepared) {
            Ok(out) => out,
            Err(e) => return (done, Some(format!("Rotoscope failed on frame {step}: {e}"))),
        };
        if let Some(path) = to_clip(&out, false) {
            push(t, path);
        }
        done += 1;
        progress.done.store(cfg.offset + done, Ordering::Relaxed);
        *lock(&progress.status) = format!("Frame {step} of {} · tracked on the {}", cfg.steps, tracker.provider());
    }
    (done, None)
}

/// Resolve the target clip: an explicit `clip`, the selected mask's clip, or the first selected
/// video clip (the same rule as `masks.track`).
pub(crate) fn target_clip(s: &Session, p: &Value) -> Result<hopecut_pro_project::ClipId> {
    if let Some(c) = clip_p(p, "clip") {
        return Ok(c);
    }
    if let Some(sel) = s.state.selected_mask {
        return Ok(sel.clip);
    }
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    s.state
        .selection
        .iter()
        .copied()
        .find(|c| seq.find_item(*c).and_then(|(t, _)| seq.track(t)).is_some_and(|t| t.kind == hopecut_pro_project::TrackKind::Video))
        .ok_or_else(|| bad("roto", "select a video clip (or pass `clip`)"))
}

/// `roto.seed`: click an object and track it. `point` is in clip pixels; the track runs forward
/// from the playhead (or `direction: "backward"`) over the rest of the clip, or `frames` frames.
/// On completion [`poll`] creates the Roto Brush effect + mask and selects it.
fn seed(s: &mut Session, p: &Value) -> Result<Value> {
    let clip = target_clip(s, p)?;
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let (_, it) = seq.find_item(clip).ok_or_else(|| bad("roto.seed", "no such clip"))?;
    let it = it.clone();
    if s.roto_seeds.iter().any(|j| j.clip == clip) {
        return Err(bad("roto.seed", "this clip is already being rotoscoped"));
    }
    let point = p
        .get("point")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 2)
        .and_then(|a| Some(hopecut_pro_geom::Vec2::new(a[0].as_f64()?, a[1].as_f64()?)))
        .ok_or_else(|| bad("roto.seed", "pass `point`: [x, y] in clip pixels"))?;
    let selection_only = bool_p(p, "selectionOnly").unwrap_or(false);
    let subtract = bool_p(p, "subtract").unwrap_or(false);
    let refine = if bool_p(p, "refine").unwrap_or(false) || subtract {
        let selected = s.state.selected_mask.filter(|m| m.clip == clip).ok_or_else(|| bad("roto.seed", "select an object mask first"))?;
        let original = it
            .effects
            .get(selected.effect)
            .filter(|e| e.effect == "roto_brush")
            .and_then(|e| e.masks.get(selected.mask))
            .ok_or_else(|| bad("roto.seed", "select a Rotoscope mask first"))?;
        if s.mask_jobs.iter().any(|job| job.target == selected) {
            return Err(bad("roto.seed", "stop tracking before correcting this object"));
        }
        Some((selected, original.clone()))
    } else {
        None
    };
    let mut points = vec![point];
    if let Some(brush) = p.get("brush").and_then(Value::as_array) {
        for v in brush.iter().take(63) {
            if let (Some(x), Some(y)) = (v[0].as_f64(), v[1].as_f64()) {
                points.push(hopecut_pro_geom::Vec2::new(x, y));
            }
        }
    }
    let models = models_dir()?;
    let use_local = local::selected(&models);
    if use_local && !local::installed(&models) {
        return Err(bad("roto.seed", "Download or repair SAM 3.1 in Edit > Preferences > AI"));
    }
    if !use_local && !catalog::installed(&models) {
        return Err(bad(
            "roto.seed",
            format!(
                "the Rotoscope model is not downloaded yet ({} of {} bytes missing) — open Edit > Preferences > AI to download it, or run `roto.download`",
                catalog::missing_bytes(&models),
                catalog::size()
            ),
        ));
    }
    let backward = match str_p(p, "direction").unwrap_or("forward") {
        "forward" => false,
        "backward" => true,
        d => return Err(bad("roto.seed", format!("direction `{d}`: forward or backward"))),
    };
    let rate = s.project.item_rate(it.item);
    let fd = rate.frame_duration();
    let ph = time_p(s, p, "").unwrap_or(s.playhead());
    let mt0 = it.source_time_at(ph.clamp(it.start, it.end() - Tick(1)));
    let (a, b) = (it.source_time_at(it.start), it.source_time_at(it.end() - Tick(1)));
    let (lo, hi) = (a.min(b), a.max(b));
    let room = if backward { (mt0 - lo).0 / fd.0.max(1) } else { (hi - mt0).0 / fd.0.max(1) };
    let prior = refine.as_ref().map(|(_, m)| m.path_at(mt0));
    let steps = match u64_p(p, "frames") {
        _ if selection_only => 0,
        Some(n) => (n as i64).min(room),
        None => room,
    }
    .max(0) as usize;
    if steps == 0 && !selection_only {
        return Err(bad("roto.seed", if backward { "already at the clip's first frame" } else { "already at the clip's last frame" }));
    }
    let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media to track".into()))?;
    let size = hopecut_pro_render::source_size(&s.project, it.item).ok_or_else(|| bad("roto.seed", "the clip has no picture"))?;
    let clip_size = (size.0 as f64, size.1 as f64);
    if !points.iter().all(|p| p.x >= 0.0 && p.x < clip_size.0 && p.y >= 0.0 && p.y < clip_size.1) {
        return Err(bad("roto.seed", "click inside the selected clip"));
    }
    use hopecut_pro_roto::selection;
    let invalid = || bad("roto.seed", "drag a larger region inside the selected clip");
    let (points, labels) = match str_p(p, "shape").unwrap_or("brush") {
        "brush" => (points.clone(), vec![if subtract { 0. } else { 1. }; points.len()]),
        "rectangle" if !subtract => (selection::rectangle(&points).ok_or_else(invalid)?, vec![2., 3.]),
        shape @ ("rectangle" | "lasso") => {
            if shape == "rectangle" {
                use hopecut_pro_geom::Vec2;
                let corners = selection::rectangle(&points).ok_or_else(invalid)?;
                let (a, b) = (corners[0], corners[1]);
                points = vec![a, Vec2::new(a.x, b.y), b, Vec2::new(b.x, a.y)];
            }
            let (samples, labels) = selection::lasso(&points).ok_or_else(invalid)?;
            if subtract { samples.into_iter().zip(labels).filter_map(|(pt, l)| (l == 1.).then_some((pt, 0.))).unzip() } else { (samples, labels) }
        }
        _ => return Err(bad("roto.seed", "shape must be brush, rectangle or lasso")),
    };
    // Commit the exact visible HQ outline. Later masks.track uses this path as its memory seed.
    let proposal = if selection_only && prior.is_none() && labels == [1.] && p["proposal"].is_array() {
        let path: Vec<[f64; 2]> = serde_json::from_value(p["proposal"].clone()).map_err(|_| invalid())?;
        if !(3..=8192).contains(&path.len())
            || !path.iter().all(|[x, y]| (0.0..=clip_size.0).contains(x) && (0.0..=clip_size.1).contains(y))
            || crate::hq::hit(std::slice::from_ref(&path), [point.x, point.y]).is_none()
        {
            return Err(invalid());
        }
        Some(MaskPath::polygon(&path.iter().map(|p| hopecut_pro_geom::Vec2::new(p[0], p[1])).collect::<Vec<_>>()))
    } else {
        None
    };
    let groups = match (&refine, &prior) {
        (Some((target, _)), Some(path)) if use_local => sam31::matching(s, *target, mt0, path),
        _ => Vec::new(),
    };
    let mut remember = groups.clone();
    if use_local && (prior.is_none() || !groups.is_empty()) && groups.len() < 16 {
        remember.push(points.iter().zip(&labels).map(|(p, l)| [p.x / clip_size.0, p.y / clip_size.1, f64::from(*l)]).collect());
    } else {
        remember.clear();
    }
    let id = s.next_job_id();
    let job = Job::new(id, format!("Rotoscope {}", it.name), JobKind::Other);
    job.progress.total.store(steps as u64, std::sync::atomic::Ordering::Relaxed);
    let keys: Arc<Mutex<Vec<(Tick, MaskPath)>>> = Arc::default();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), keys.clone());
    let run = move || {
        use std::sync::atomic::Ordering;
        let t0 = web_time::Instant::now();
        let frame = |t: Tick| -> Option<(usize, usize, Vec<u8>)> {
            // SAM 3.1 uses source pixels for edge fitting. Keep SAM 2.1 at its model size.
            let limit = if use_local { 4096.0 } else { 1024.0 };
            let scale = (limit / size.0.max(size.1) as f64).min(1.0) as f32;
            let f = src.video_frame(hopecut_pro_media::FrameRequest { time: t, scale }).ok()?;
            let rgba = f.to_rgba8();
            Some((f.width as usize, f.height as usize, rgba))
        };
        let (err, done) = if let Some(path) = proposal {
            lock(&out).push((mt0, path));
            (None, 0)
        } else {
            match open_tracker(&models, use_local) {
                Err(e) => (Some(e), 0u64),
                Ok(mut tracker) => {
                    let cfg = RotoTrack { points, groups, prior, labels, offset: 0, clip_size, mt0, frame_duration: fd, steps, backward };
                    let (d, e) = track_frames(&mut tracker, &cfg, &frame, &mut |t, path| lock(&out).push((t, path)), &prog);
                    (e, d)
                }
            }
        };
        let secs = t0.elapsed().as_secs_f64();
        let r = match &err {
            Some(e) if e != "stopped" => Err(e.clone()),
            _ => Ok(hopecut_pro_export::Report {
                path: String::new(),
                frames: done,
                seconds: secs,
                bytes: 0,
                render_fps: done as f64 / secs.max(1e-6),
                ..Default::default()
            }),
        };
        *lock(&prog.status) = match &err {
            Some(e) => format!("{e} ({done} frame(s) tracked)"),
            None => format!("Tracked {done} frame(s) in {secs:.1}s"),
        };
        *lock(&res) = Some(r);
        prog.finished.store(true, Ordering::Release);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    s.roto_seeds.push(PendingSeed { job: id, clip, seq: seq_id, keys, epoch: s.document_epoch, selection_only, refine, groups: remember, media: it.item });
    let wait = bool_p(p, "wait").unwrap_or(false);
    if wait || cfg!(target_arch = "wasm32") {
        run();
        poll(s);
    } else {
        crate::export_tools::spawn_job(s, id, "hopecut-pro-roto-seed", run)?;
    }
    let st = s.jobs.iter().find(|j| j.id == id).map(Job::to_json).unwrap_or(Value::Null);
    Ok(json!({"job": id, "frames": steps, "status": st}))
}

/// `roto.download`: download the platform tracker or an optional AI package into the models directory
/// as a background job with byte progress, SHA-256 checked, then write `LICENSE.txt` into the
/// package directory naming the licence and the source.
fn download(s: &mut Session, p: &Value) -> Result<Value> {
    let models = models_dir()?;
    let model = str_p(p, "model").unwrap_or(local::DEFAULT_DOWNLOAD);
    let (package, name, files, licence) = if model == local::ID {
        if !local::SUPPORTED {
            return Err(bad("roto.download", "SAM 3.1 requires Windows x64"));
        }
        (local::ID, local::NAME, local::FILES, format!("{}\nSource: {}\nRevision: {}\nSee LICENSE in this folder.", local::LICENSE, local::SOURCE, local::REV))
    } else if model == catalog::PACKAGE_ID {
        if local::SUPPORTED {
            return Err(bad("roto.download", "Use SAM 3.1 in Edit > Preferences > AI"));
        }
        (
            catalog::PACKAGE_ID,
            catalog::PACKAGE_NAME,
            catalog::FILES,
            format!("{}\nSource: {}\nRevision: {}\n", catalog::LICENSE, catalog::SOURCE, catalog::REVISION),
        )
    } else {
        let m = hopecut_pro_roto::advanced::PACKAGES.iter().find(|m| m.id == model).ok_or_else(|| bad("roto.download", "unknown model"))?;
        let notice = if matches!(m.id, "hq-runtime" | "wan-video") { "See included runtime notices and individual component licences." } else { "Apache-2.0" };
        (m.id, m.name, m.files, format!("{notice}\nSource: {}\n", m.source))
    };
    if crate::ai_models::downloading(s, package) {
        return Err(bad("roto.download", "this model is already downloading"));
    }
    let dir = models.join(package);
    let bytes: u64 = if package == local::ID { local::size() } else { files.iter().map(|f| f.size).sum() };
    let id = s.next_job_id();
    let mut job = Job::new(id, format!("Downloading {name}"), JobKind::Other);
    job.model_download = Some(package);
    job.progress.total.store(bytes, std::sync::atomic::Ordering::Relaxed);
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let run = move || {
        use std::sync::atomic::Ordering;
        let t0 = web_time::Instant::now();
        let r = hopecut_pro_tts::download::download_files(&dir, files, &mut |bytes, total, file| {
            prog.total.store(total, Ordering::Relaxed);
            prog.done.store(bytes, Ordering::Relaxed);
            *lock(&prog.status) = format!("Downloading {file} · {} of {} MB", bytes / 1_048_576, total / 1_048_576);
            !prog.cancel.load(Ordering::Relaxed)
        });
        let r = r.map_err(|e| e.to_string()).and_then(|()| {
            if package == local::ID {
                hopecut_pro_tts::download::download_files(&dir.join("weights"), local::WEIGHTS, &mut |got, total, file| {
                    prog.total.store(bytes, Ordering::Relaxed);
                    prog.done.store(bytes - total + got, Ordering::Relaxed);
                    *lock(&prog.status) = format!("Downloading {file}");
                    !prog.cancel.load(Ordering::Relaxed)
                })
                .map_err(|e| e.to_string())?;
                if prog.cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                prog.total.store(0, Ordering::Relaxed);
                *lock(&prog.status) = "Installing the private SAM 3.1 runtime…".into();
                crate::hq::install(&dir, local::REQUIREMENTS, &prog.cancel)?;
            } else if package == "hq-runtime" {
                prog.total.store(0, Ordering::Relaxed);
                *lock(&prog.status) = "Installing the private CPU runtime…".into();
                crate::hq::install(&dir, include_str!("hq-requirements.txt"), &prog.cancel)?;
            }
            Ok(())
        });
        let r = match r {
            Ok(()) => match std::fs::write(dir.join("LICENSE.txt"), licence) {
                Ok(()) => Ok(hopecut_pro_export::Report {
                    path: dir.display().to_string(),
                    frames: 0,
                    seconds: t0.elapsed().as_secs_f64(),
                    bytes,
                    render_fps: 0.0,
                    ..Default::default()
                }),
                Err(e) => Err(format!("downloaded, but could not write LICENSE.txt: {e}")),
            },
            Err(e) => Err(e.to_string()),
        };
        match &r {
            Ok(_) => *lock(&prog.status) = format!("Downloaded {name} ({} MB)", bytes / 1_048_576),
            Err(e) => {
                *lock(&prog.error) = Some(e.clone());
                *lock(&prog.status) = e.clone();
            }
        }
        *lock(&res) = Some(r);
        prog.finished.store(true, Ordering::Release);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    let wait = bool_p(p, "wait").unwrap_or(false);
    if wait || cfg!(target_arch = "wasm32") {
        run();
    } else {
        crate::export_tools::spawn_job(s, id, "hopecut-pro-roto-download", run)?;
    }
    let st = s.jobs.iter().find(|j| j.id == id).map(Job::to_json).unwrap_or(Value::Null);
    Ok(json!({"job": id, "bytes": bytes, "status": st}))
}

/// `roto.status`: whether the model is installed, how much is still missing, and the licence.
fn status(_s: &mut Session, _p: &Value) -> Result<Value> {
    let models = models_dir()?;
    if local::selected(&models) {
        let dir = models.join(local::ID);
        let missing: u64 = local::FILES
            .iter()
            .map(|f| (dir.join(f.name), f))
            .chain(local::WEIGHTS.iter().map(|f| (dir.join("weights").join(f.name), f)))
            .filter(|(p, f)| !p.metadata().is_ok_and(|m| m.len() == f.size))
            .map(|(_, f)| f.size)
            .sum();
        return Ok(json!({"id":local::ID,"name":local::NAME,"installed":local::installed(&models),"missingBytes":missing,
             "sampling":if local::every_frame(&models) { "dense" } else { "adaptive" },
             "size":local::size(),"license":local::LICENSE,"source":local::SOURCE,"revision":local::REV}));
    }
    Ok(json!({
        "id":catalog::PACKAGE_ID,
        "name": catalog::PACKAGE_NAME,
        "installed": catalog::installed(&models),
        "missingBytes": catalog::missing_bytes(&models),
        "size": catalog::size(),
        "license": catalog::LICENSE,
        "source": catalog::SOURCE,
        "revision": catalog::REVISION,
    }))
}

/// Turn finished seed jobs into a Roto Brush effect + mask on their clip (one undo step per
/// job) and drop them; a job that failed reports its error as a toast instead. Called from
/// [`Session::poll_persistence`] (once per UI frame) and before each headless command.
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.roto_seeds.len() {
        if s.roto_seeds[i].epoch != s.document_epoch {
            // the project was replaced under the job: its result belongs to a document that is gone
            s.error_toast("roto.seed", "the project was replaced; rotoscoping stopped");
            if let Some(j) = s.jobs.iter().find(|j| j.id == s.roto_seeds[i].job) {
                j.progress.cancel.store(true, Ordering::Relaxed);
            }
            s.roto_seeds.remove(i);
            continue;
        }
        let finished = s.jobs.iter().find(|j| j.id == s.roto_seeds[i].job).is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let pj = &s.roto_seeds[i];
        let (target, seq_id, job_id) = (pj.clip, pj.seq, pj.job);
        let (selection_only, refine, media) = (pj.selection_only, pj.refine.clone(), pj.media);
        let failed = s.jobs.iter().find(|j| j.id == job_id).and_then(|j| lock(&j.result).clone()).and_then(|r| r.err());
        let keys: Vec<(Tick, MaskPath)> = lock(&pj.keys).clone();
        let prompts = s.roto_seeds.remove(i).groups;
        if let Some(e) = failed {
            s.error_toast("roto.seed", e);
            continue;
        }
        if keys.is_empty() {
            s.error_toast("roto.seed", "nothing was tracked — click inside the object and try again");
            continue;
        }
        let seed = (!prompts.is_empty()).then(|| (keys[0].0, keys[0].1.clone()));
        // SAM already fits the source boundary. Scale the small remaining
        // anti-aliasing margin in source pixels (0.9 at HD, 1.8 at UHD).
        let local_feather = seed.as_ref().and_then(|_| s.project.source_size(media))
            .map(|(w, h)| (f64::from(w.max(h)) * 1.8 / 3840.0).clamp(0.5, 1.8));
        let key = format!("roto-seed-{job_id}");
        let r = s.edit_merged("Rotoscope", &key, move |pr, _| {
            let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
            let (_, it) = q.find_item_mut(target).ok_or(hopecut_pro_edit::EditError::NoItem(target))?;
            if it.item != media {
                return Err(bad("roto.seed", "the clip was replaced"));
            }
            if let Some((sel, before)) = refine {
                let mask = it
                    .effects
                    .get_mut(sel.effect)
                    .filter(|e| e.effect == "roto_brush")
                    .and_then(|e| e.masks.get_mut(sel.mask))
                    .filter(|m| **m == before)
                    .ok_or_else(|| bad("roto.seed", "the mask changed while selecting the object"))?;
                for (t, path) in keys {
                    mask.path.put_keyframe(t, ParamValue::Path(path));
                }
                return Ok((sel.effect, sel.mask));
            }
            let ei = match it.effects.iter().position(|e| e.effect == "roto_brush") {
                Some(ei) => ei,
                None => {
                    let def = hopecut_pro_project::find_effect("roto_brush").ok_or_else(|| EngineError::Other("the Roto Brush effect is missing".into()))?;
                    let mut effect = def.instance();
                    effect.enabled = !selection_only;
                    it.effects.push(effect);
                    it.effects.len() - 1
                }
            };
            let e = &mut it.effects[ei];
            let mut mask = Mask::new(format!("Object Mask ({:02})", e.masks.len() + 1), keys[0].1.clone());
            mask.track_method = TrackMethod::Rotoscope;
            if let Some(feather) = local_feather {
                mask.feather.value = ParamValue::Float(feather);
            }
            for (t, path) in &keys {
                mask.path.put_keyframe(*t, ParamValue::Path(path.clone()));
            }
            e.masks.push(mask);
            Ok((ei, e.masks.len() - 1))
        });
        match r {
            Ok((ei, mi)) => {
                let target = MaskSel { clip: target, effect: ei, mask: mi };
                s.state.selected_mask = Some(target);
                s.sam31_seed = seed.map(|(time, path)| sam31::Seed { target, time, path, groups: prompts, epoch: s.document_epoch });
            }
            Err(e) => s.error_toast("roto.seed", e.to_string()),
        }
    }
}
