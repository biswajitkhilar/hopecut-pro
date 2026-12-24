//! Read-only SAM preview. A worker keeps one encoded frame and accepts at most one
//! waiting request. Dropping the handle disconnects the worker on frame/tool changes.
use crate::Session;
use hopecut_pro_project::ClipId;
use std::sync::{Arc, Mutex, mpsc};

type Point = [f64; 2];
type Answer = (Point, Vec<Point>);
#[derive(Clone, Debug)]
pub struct Preview {
    requests: mpsc::SyncSender<Point>,
    results: Arc<Mutex<Vec<Answer>>>,
    last: Option<Point>,
    error: Arc<Mutex<Option<String>>>,
}

impl Preview {
    /// None while the worker is busy. An empty polygon is a completed miss.
    pub fn at(&mut self, point: Point) -> Result<Option<Vec<Point>>, String> {
        let results = self.results.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(error) = self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            return Err(format!("Object preview failed: {error}"));
        }
        let near = |p: Point| (point[0] - p[0]).abs() < 2. && (point[1] - p[1]).abs() < 2.;
        if let Some((_, outline)) = results.iter().rev().find(|(p, _)| near(*p)) {
            return Ok(Some(outline.clone()));
        }
        if !self.last.is_some_and(near) {
            match self.requests.try_send(point) {
                Ok(()) => self.last = Some(point),
                Err(mpsc::TrySendError::Full(_)) => {}
                Err(_) => return Err("Object preview stopped. Toggle preview to try again.".into()),
            }
        }
        Ok(None)
    }
}

pub fn selecting(session: &Session) -> bool {
    #[cfg(feature = "roto")]
    {
        !session.roto_seeds.is_empty()
    }
    #[cfg(not(feature = "roto"))]
    {
        let _ = session;
        false
    }
}

#[cfg(not(feature = "roto"))]
pub fn start(_: &Session, _: ClipId) -> Result<Preview, String> {
    Err("Rotoscope is not in this build".into())
}

#[cfg(feature = "roto")]
pub fn start(session: &Session, clip: ClipId) -> Result<Preview, String> {
    use hopecut_pro_geom::Vec2;
    use hopecut_pro_roto::session::{TrackArgs, runtime_dll};
    let models = crate::transcript::models_dir()
        .filter(|d| hopecut_pro_roto::catalog::installed(d))
        .ok_or("Download Rotoscope in Edit > Preferences > AI to enable previews.")?;
    let (_, item) = session.active_sequence().and_then(|s| s.find_item(clip)).ok_or("Select a video clip")?;
    let time = item.source_time_at(session.playhead());
    let source = session.source(item.item).ok_or("The clip has no video source")?;
    let (width, height) = hopecut_pro_render::source_size(&session.project, item.item).ok_or("No picture")?;
    let (w, h) = (width.max(1) as f64, height.max(1) as f64);
    let (requests, rx) = mpsc::sync_channel::<Point>(1);
    let results = Arc::new(Mutex::new(Vec::new()));
    let cache = results.clone();
    let error = Arc::new(Mutex::new(None));
    let failure = error.clone();
    std::thread::Builder::new()
        .name("object-preview".into())
        .spawn(move || {
            // Avoid loading multiple copies when scrubbing between slow-to-decode frames.
            static WORKER: Mutex<()> = Mutex::new(());
            let _permit = WORKER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if Arc::strong_count(&cache) == 1 {
                return;
            }
            let preview = || -> Result<(), String> {
                let scale = (1024. / w.max(h)).min(1.) as f32;
                let f = source.video_frame(hopecut_pro_media::FrameRequest { time, scale }).map_err(|e| e.to_string())?;
                let image = hopecut_pro_roto::tracker::prepare_frame(&f.to_rgba8(), f.width as usize, f.height as usize);
                let exe = std::env::current_exe().map_err(|e| e.to_string())?;
                let dll = runtime_dll(exe.parent().ok_or("No runtime folder")?);
                let mut sam = hopecut_pro_roto::session::open(&models, &dll).map_err(|e| e.to_string())?;
                if Arc::strong_count(&cache) == 1 {
                    return Ok(());
                }
                let features = sam.encode(&image).map_err(|e| e.to_string())?;
                while let Ok(point) = rx.recv() {
                    if Arc::strong_count(&cache) == 1 {
                        break;
                    }
                    let (x, y) = (point[0] / w, point[1] / h);
                    let out = sam
                        .track_step(TrackArgs {
                            features: &features,
                            bank: None,
                            points: &[((x * 1024.) as f32, (y * 1024.) as f32)],
                            labels: &[1.],
                            mask_in: None,
                            binarize: true,
                        })
                        .map_err(|e| e.to_string())?;
                    let (mw, mh) = (out.mask_w as f64, out.mask_h as f64);
                    let polygon = hopecut_pro_roto::contour::trace_near(&out.mask, out.mask_w, out.mask_h, 0., 0.5, &[Vec2::new(x * mw, y * mh)])
                        .unwrap_or_default()
                        .into_iter()
                        .map(|p| [p.x * w / mw, p.y * h / mh])
                        .collect();
                    let mut answers = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if answers.len() >= 8 {
                        answers.remove(0);
                    }
                    answers.push((point, polygon));
                }
                Ok(())
            };
            if let Err(error) = preview() {
                *failure.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(Preview { requests, results, last: None, error })
}
