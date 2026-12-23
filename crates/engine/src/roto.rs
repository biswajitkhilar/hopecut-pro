//! Rotoscope commands (`roto.*`, feature `roto`): SAM 2.1 Large video object tracking.
//!
//! Click an object in the Program monitor and the mask follows it frame by frame: `roto.seed`
//! runs the track as a background job and, when it finishes, creates a Roto Brush effect with
//! the tracked mask on the clip and selects it. The model (about 909 MB) is downloaded on first
//! use into the models directory (`roto.download`, SHA-256 checked, with a progress bar) and is
//! never bundled with the app. Inference is DirectML first (an AMD RX 6700 runs it on the GPU)
//! with a CPU fallback; a failed DirectML session build falls back to the CPU too.
//!
//! The masks panel's Track button covers the same tracking through `masks.track` with
//! `method: "rotoscope"` (see [`track_frames`]): there the seed is the mask's current path, so a
//! track can be re-run after the user corrects it.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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
        spec("roto.seed", "Rotoscope Object", r#"{"clip":id?,"point":[x,y],"frames":n?,"direction":"forward"|"backward"?,"wait":bool?}"#, seed),
        spec("roto.download", "Download Rotoscope Model", r#"{"wait":bool?}"#, download),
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

/// Open the tracker from the downloaded model, with the runtime library next to the exe.
pub(crate) fn open_tracker(models_dir: &Path) -> std::result::Result<Tracker, String> {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_default();
    hopecut_pro_roto::session::open(models_dir, &runtime_dll(&exe_dir)).map(Tracker::new).map_err(|e| e.to_string())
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
    /// (media time, path) in tracking order.
    pub keys: Arc<Mutex<Vec<(Tick, MaskPath)>>>,
    /// `Session::document_epoch` when the job started; a different value means the project was replaced.
    epoch: u64,
}

/// What `roto.seed` tracks, and where the track starts.
pub(crate) struct RotoTrack {
    /// The click (or the mask's centre) in clip pixels.
    pub seed: hopecut_pro_geom::Vec2,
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
    tracker: &mut Tracker,
    cfg: &RotoTrack,
    frame: &dyn Fn(Tick) -> Option<(usize, usize, Vec<u8>)>,
    push: &mut dyn FnMut(Tick, MaskPath),
    progress: &hopecut_pro_export::Progress,
) -> (u64, Option<String>) {
    use std::sync::atomic::Ordering;
    let (clip_w, clip_h) = cfg.clip_size;
    let to_clip = |out: &hopecut_pro_roto::tracker::MaskOut| -> Option<MaskPath> {
        let pts = mask_contour(&out.mask, out.mask_w, out.mask_h)?;
        let scaled: Vec<hopecut_pro_geom::Vec2> =
            pts.iter().map(|p| hopecut_pro_geom::Vec2::new(p.x * clip_w / out.mask_w as f64, p.y * clip_h / out.mask_h as f64)).collect();
        Some(MaskPath::polygon(&scaled))
    };
    let Some((w, h, rgba)) = frame(cfg.mt0) else {
        return (0, Some("can't decode the clip".into()));
    };
    let prepared = prepare_frame(&rgba, w, h);
    let point = (cfg.seed.x as f32 * 1024.0 / clip_w as f32, cfg.seed.y as f32 * 1024.0 / clip_h as f32);
    let seed_out = match tracker.seed(&prepared, point) {
        Ok(out) => out,
        Err(e) => return (0, Some(format!("Rotoscope failed on the first frame: {e}"))),
    };
    let Some(seed_path) = to_clip(&seed_out) else {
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
        if let Some(path) = to_clip(&out) {
            push(t, path);
        }
        done += 1;
        progress.done.store(done, Ordering::Relaxed);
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
    let models = models_dir()?;
    if !catalog::installed(&models) {
        return Err(bad(
            "roto.seed",
            format!(
                "the Rotoscope model is not downloaded yet ({} of {} bytes missing) — run `roto.download` first",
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
    let steps = match u64_p(p, "frames") {
        Some(n) => (n as i64).min(room),
        None => room,
    }
    .max(0) as usize;
    if steps == 0 {
        return Err(bad("roto.seed", if backward { "already at the clip's first frame" } else { "already at the clip's last frame" }));
    }
    let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media to track".into()))?;
    let size = hopecut_pro_render::source_size(&s.project, it.item).ok_or_else(|| bad("roto.seed", "the clip has no picture"))?;
    let clip_size = (size.0 as f64, size.1 as f64);
    let id = s.next_job_id();
    let job = Job::new(id, format!("Rotoscope {}", it.name), JobKind::Other);
    job.progress.total.store(steps as u64, std::sync::atomic::Ordering::Relaxed);
    let keys: Arc<Mutex<Vec<(Tick, MaskPath)>>> = Arc::default();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), keys.clone());
    let run = move || {
        use std::sync::atomic::Ordering;
        let t0 = web_time::Instant::now();
        let frame = |t: Tick| -> Option<(usize, usize, Vec<u8>)> {
            // Decode small: the tracker resizes to 1024×1024 itself.
            let scale = (1024.0 / size.0.max(size.1) as f64).min(1.0) as f32;
            let f = src.video_frame(hopecut_pro_media::FrameRequest { time: t, scale }).ok()?;
            let rgba = f.to_rgba8();
            Some((f.width as usize, f.height as usize, rgba))
        };
        let (err, done) = match open_tracker(&models) {
            Err(e) => (Some(e), 0u64),
            Ok(mut tracker) => {
                let cfg = RotoTrack { seed: point, clip_size, mt0, frame_duration: fd, steps, backward };
                let (d, e) = track_frames(&mut tracker, &cfg, &frame, &mut |t, path| lock(&out).push((t, path)), &prog);
                (e, d)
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
        prog.finished.store(true, Ordering::Relaxed);
        *lock(&res) = Some(r);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    s.roto_seeds.push(PendingSeed { job: id, clip, seq: seq_id, keys, epoch: s.document_epoch });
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

/// `roto.download`: download the SAM 2.1 Large model (about 909 MB) into the models directory
/// as a background job with byte progress, SHA-256 checked, then write `LICENSE.txt` into the
/// package directory naming the licence and the source.
fn download(s: &mut Session, p: &Value) -> Result<Value> {
    let models = models_dir()?;
    let dir = catalog::package_dir(&models);
    let id = s.next_job_id();
    let job = Job::new(id, "Download Rotoscope Model".to_string(), JobKind::Other);
    job.progress.total.store(catalog::size(), std::sync::atomic::Ordering::Relaxed);
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let run = move || {
        use std::sync::atomic::Ordering;
        let t0 = web_time::Instant::now();
        let mut done = 0u64;
        let r = hopecut_pro_tts::download::download_files(&dir, catalog::FILES, &mut |bytes, _, file| {
            done = bytes;
            prog.done.store(done, Ordering::Relaxed);
            *lock(&prog.status) = format!("Downloading {file} · {} of {} MB", bytes / 1_048_576, catalog::size() / 1_048_576);
            !prog.cancel.load(Ordering::Relaxed)
        });
        let r = match r {
            Ok(()) => {
                let licence = format!(
                    "{}\nSource: {}\nRevision: {}\nFiles: {} ({} bytes), {} ({} bytes)\n",
                    catalog::LICENSE,
                    catalog::SOURCE,
                    catalog::REVISION,
                    catalog::ENCODER,
                    catalog::FILES[0].size,
                    catalog::TRACK,
                    catalog::FILES[1].size
                );
                match std::fs::write(dir.join("LICENSE.txt"), licence) {
                    Ok(()) => Ok(hopecut_pro_export::Report {
                        path: dir.display().to_string(),
                        frames: 0,
                        seconds: t0.elapsed().as_secs_f64(),
                        bytes: catalog::size(),
                        render_fps: 0.0,
                        ..Default::default()
                    }),
                    Err(e) => Err(format!("downloaded, but could not write LICENSE.txt: {e}")),
                }
            }
            Err(e) => Err(e.to_string()),
        };
        match &r {
            Ok(_) => *lock(&prog.status) = format!("Downloaded the Rotoscope model ({} MB)", catalog::size() / 1_048_576),
            Err(e) => *lock(&prog.status) = e.clone(),
        }
        prog.finished.store(true, Ordering::Relaxed);
        *lock(&res) = Some(r);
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
    Ok(json!({"job": id, "bytes": catalog::size(), "status": st}))
}

/// `roto.status`: whether the model is installed, how much is still missing, and the licence.
fn status(_s: &mut Session, _p: &Value) -> Result<Value> {
    let models = models_dir()?;
    Ok(json!({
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
        let failed = s.jobs.iter().find(|j| j.id == job_id).and_then(|j| lock(&j.result).clone()).and_then(|r| r.err());
        let keys: Vec<(Tick, MaskPath)> = lock(&pj.keys).clone();
        s.roto_seeds.remove(i);
        if let Some(e) = failed {
            s.error_toast("roto.seed", e);
            continue;
        }
        if keys.is_empty() {
            s.error_toast("roto.seed", "nothing was tracked — click inside the object and try again");
            continue;
        }
        let key = format!("roto-seed-{job_id}");
        let r = s.edit_merged("Rotoscope", &key, move |pr, _| {
            let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
            let (_, it) = q.find_item_mut(target).ok_or(hopecut_pro_edit::EditError::NoItem(target))?;
            let ei = match it.effects.iter().position(|e| e.effect == "roto_brush") {
                Some(ei) => ei,
                None => {
                    let def = hopecut_pro_project::find_effect("roto_brush").ok_or_else(|| EngineError::Other("the Roto Brush effect is missing".into()))?;
                    it.effects.push(def.instance());
                    it.effects.len() - 1
                }
            };
            let e = &mut it.effects[ei];
            let mut mask = Mask::new("Rotoscope", keys[0].1.clone());
            mask.track_method = TrackMethod::Rotoscope;
            for (t, path) in &keys {
                mask.path.put_keyframe(*t, ParamValue::Path(path.clone()));
            }
            e.masks.push(mask);
            Ok((ei, e.masks.len() - 1))
        });
        match r {
            Ok((ei, mi)) => {
                s.state.selected_mask = Some(MaskSel { clip: target, effect: ei, mask: mi });
            }
            Err(e) => s.error_toast("roto.seed", e.to_string()),
        }
    }
}
