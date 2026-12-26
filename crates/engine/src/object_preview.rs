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
    analyzing: Arc<std::sync::atomic::AtomicBool>,
    proposals: Arc<Mutex<Vec<Vec<Point>>>>,
    error: Arc<Mutex<Option<String>>>,
}

pub fn advanced_available() -> bool {
    #[cfg(feature = "roto")]
    {
        crate::transcript::models_dir().is_some_and(|d| {
            if crate::sam31_catalog::selected(&d) {
                crate::sam31_catalog::installed(&d)
            } else {
                crate::hq::ready(&d) && crate::ai_models::runtime_installed(&d)
            }
        })
    }
    #[cfg(not(feature = "roto"))]
    {
        false
    }
}

fn same_pixel(a: Point, b: Point) -> bool {
    a[0].floor() == b[0].floor() && a[1].floor() == b[1].floor()
}

impl Preview {
    pub fn analyzing(&self) -> bool {
        self.analyzing.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn cached_object(&self, point: Point) -> Option<Vec<Point>> {
        #[cfg(feature = "roto")]
        {
            let detected = crate::hq::hit(&self.proposals.lock().unwrap_or_else(std::sync::PoisonError::into_inner), point);
            detected.or_else(|| {
                let results = self.results.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (_, path) = results.iter().rev().find(|(p, _)| same_pixel(*p, point))?;
                crate::hq::hit(std::slice::from_ref(path), point)
            })
        }
        #[cfg(not(feature = "roto"))]
        {
            let _ = (&self.proposals, point);
            None
        }
    }
    /// During pointer travel only, reuse a recent SAM result while still inside
    /// its contour. Settling or clicking always uses the precise point path.
    pub fn moving_outline(&self, point: Point) -> Option<Vec<Point>> {
        let exact = self.cached_object(point);
        #[cfg(feature = "roto")]
        if exact.is_none() {
            let results = self.results.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            return results.iter().rev().find_map(|(p, path)| {
                if (p[0] - point[0]).hypot(p[1] - point[1]) > 16.0 {
                    return None;
                }
                crate::hq::hit(std::slice::from_ref(path), point)
            });
        }
        exact
    }

    /// None while the worker is busy. An empty polygon is a completed miss.
    pub fn at(&mut self, point: Point) -> Result<Option<Vec<Point>>, String> {
        if let Some(path) = self.cached_object(point) {
            return Ok(Some(path));
        }
        let results = self.results.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(error) = self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            return Err(format!("Object preview failed: {error}"));
        }
        // Do not reuse a nearby point across a thin edge or an adjacent object.
        let near = |p: Point| same_pixel(point, p);
        if results.iter().any(|(p, _)| near(*p)) {
            // cached_object already checked containment. Never show a disconnected island.
            return Ok(Some(Vec::new()));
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
        .filter(|d| if crate::sam31_catalog::selected(d) { crate::sam31_catalog::installed(d) } else { hopecut_pro_roto::catalog::installed(d) })
        .ok_or("Download Rotoscope in Edit > Preferences > AI to enable previews.")?;
    let use_local = crate::sam31_catalog::selected(&models);
    let (_, item) = session.active_sequence().and_then(|s| s.find_item(clip)).ok_or("Select a video clip")?;
    let time = item.source_time_at(session.playhead());
    let source = session.source(item.item).ok_or("The clip has no video source")?;
    let (width, height) = hopecut_pro_render::source_size(&session.project, item.item).ok_or("No picture")?;
    let (w, h) = (width.max(1) as f64, height.max(1) as f64);
    let (requests, rx) = mpsc::sync_channel::<Point>(1);
    let results = Arc::new(Mutex::new(Vec::new()));
    let proposals = Arc::new(Mutex::new(Vec::new()));
    let objects = proposals.clone();
    let analyzing = Arc::new(std::sync::atomic::AtomicBool::new(advanced_available()));
    let busy = analyzing.clone();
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
                let rgba = f.to_rgba8();
                if use_local {
                    let mut model = crate::sam31::Worker::open(&models)?;
                    let mut first = true;
                    let stale = || Arc::strong_count(&cache) == 1;
                    while let Ok(point) = rx.recv() {
                        if stale() {
                            break;
                        }
                        let path =
                            model.preview([point[0] / w, point[1] / h], (f.width as usize, f.height as usize), if first { &rgba } else { &[] }, &stale)?;
                        first = false;
                        let polygon = path.into_iter().map(|[x, y]| [x * w, y * h]).collect();
                        let mut answers = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if answers.len() >= 8 {
                            answers.remove(0);
                        }
                        answers.push((point, polygon));
                        busy.store(false, std::sync::atomic::Ordering::Release);
                    }
                    return Ok(());
                }
                if busy.load(std::sync::atomic::Ordering::Acquire) {
                    let root = models.clone();
                    let (fw, fh) = (f.width as usize, f.height as usize);
                    let pixels = rgba.clone();
                    let active = busy.clone();
                    std::thread::Builder::new()
                        .name("hq-detection".into())
                        .spawn(move || {
                            static DETECTOR: Mutex<()> = Mutex::new(());
                            let _permit = DETECTOR.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            let stale = || Arc::strong_count(&objects) == 1;
                            if stale() {
                                return;
                            }
                            match crate::hq::run(&root, &pixels, fw, fh, (w, h), stale) {
                                Ok(paths) => *objects.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = paths,
                                Err(e) => log::warn!("Advanced object detection unavailable, using SAM point preview: {e}"),
                            }
                            active.store(false, std::sync::atomic::Ordering::Release);
                        })
                        .map_err(|e| e.to_string())?;
                }
                let image = hopecut_pro_roto::tracker::prepare_frame(&rgba, f.width as usize, f.height as usize);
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
                    let polygon = hopecut_pro_roto::outline::object_outline(&out.mask, out.mask_w, out.mask_h, &[Vec2::new(x * mw, y * mh)], out.iou)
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
                busy.store(false, std::sync::atomic::Ordering::Release);
                *failure.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(Preview { requests, results, last: None, error, proposals, analyzing })
}

#[cfg(all(test, feature = "roto"))]
mod tests {
    use super::Preview;
    use std::sync::{Arc, Mutex, mpsc};

    #[test]
    fn cached_sam_outline_stays_on_the_selected_pixel() {
        let (requests, rx) = mpsc::sync_channel(1);
        let outline = vec![[0., 0.], [20., 0.], [20., 10.], [0., 10.]];
        let mut preview = Preview {
            requests,
            results: Arc::new(Mutex::new(vec![([10.8, 5.], outline.clone())])),
            last: None,
            analyzing: Arc::default(),
            proposals: Arc::default(),
            error: Arc::default(),
        };
        assert_eq!(preview.cached_object([10.9, 5.]), Some(outline.clone()));
        assert_eq!(preview.at([10.9, 5.]).unwrap(), Some(outline.clone()));
        assert_eq!(preview.moving_outline([11.1, 5.]), Some(outline.clone()));
        assert_eq!(preview.moving_outline([11.1, 10.2]), None);
        assert_eq!(preview.at([11.1, 5.]).unwrap(), None);
        assert_eq!(rx.try_recv().unwrap(), [11.1, 5.]);
        let smaller = vec![[10., 4.], [12., 4.], [12., 6.], [10., 6.]];
        preview.proposals.lock().unwrap().push(smaller.clone());
        assert_eq!(preview.at([10.9, 5.]).unwrap(), Some(smaller));
        assert_eq!(preview.cached_object([21., 5.]), None);
        preview.results.lock().unwrap().push(([21., 5.], outline));
        assert_eq!(preview.at([21., 5.]).unwrap(), Some(vec![]));
    }
}
