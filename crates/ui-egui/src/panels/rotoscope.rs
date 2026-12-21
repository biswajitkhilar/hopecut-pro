//! Local SAM 2.1 object selection. Points are painted on the selected source frame; the resulting
//! contour becomes an ordinary, editable opacity mask on the timeline clip.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};

use filmcraft_engine::project::{ClipId, MaskPath, TrackItem};
use serde_json::json;

use crate::FilmcraftApp;
use crate::frames::{FrameKey, Rgba, Target};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptMode {
    Include,
    Exclude,
}

enum Event {
    DownloadProgress(u64, u64),
    DownloadDone(Result<(), String>),
    SegmentDone(ClipId, FrameKey, Result<MaskPath, String>),
}

pub(crate) struct State {
    events_tx: Sender<Event>,
    events_rx: Receiver<Event>,
    clip: Option<ClipId>,
    key: Option<FrameKey>,
    texture: Option<egui::TextureHandle>,
    points: Vec<filmcraft_rotoscope::PromptPoint>,
    mode: PromptMode,
    result: Option<(ClipId, FrameKey, MaskPath)>,
    applied: Option<(ClipId, usize, usize)>,
    processing: bool,
    downloading: bool,
    download: (u64, u64),
    notice: String,
    last_brush_pixel: Option<egui::Pos2>,
}

impl Default for State {
    fn default() -> Self {
        let (events_tx, events_rx) = mpsc::channel();
        Self {
            events_tx,
            events_rx,
            clip: None,
            key: None,
            texture: None,
            points: Vec::new(),
            mode: PromptMode::Include,
            result: None,
            applied: None,
            processing: false,
            downloading: false,
            download: (0, 0),
            notice: String::new(),
            last_brush_pixel: None,
        }
    }
}

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, _rect: egui::Rect) {
    drain_events(app);
    ui.horizontal(|ui| {
        ui.heading("Rotoscope");
        ui.separator();
        ui.selectable_value(&mut app.rotoscope.mode, PromptMode::Include, "Include");
        ui.selectable_value(&mut app.rotoscope.mode, PromptMode::Exclude, "Exclude");
        if ui.button("Clear").clicked() {
            app.rotoscope.points.clear();
            app.rotoscope.result = None;
            app.rotoscope.applied = None;
            app.rotoscope.notice.clear();
        }
    });

    let Some(root) = filmcraft_engine::autosave::default_data_dir() else {
        ui.label("The local AI model folder is unavailable.");
        return;
    };
    let model_dir = root.join("models").join("rotoscope");
    let ready = filmcraft_rotoscope::models_ready(&model_dir);
    ui.horizontal(|ui| {
        if ready {
            ui.label("SAM 2.1 · Ready · Runs locally");
        } else if app.rotoscope.downloading {
            ui.label(format!("Downloading SAM 2.1 · {:.0}%", percent(app.rotoscope.download.0, app.rotoscope.download.1)));
        } else {
            ui.label("Download SAM 2.1 for any-object selection (about 152 MiB)");
            if ui.button("Download Model").clicked() {
                start_download(&mut app.rotoscope, model_dir, ui.ctx().clone());
            }
        }
    });
    if app.rotoscope.downloading {
        ui.add(egui::ProgressBar::new(ratio(app.rotoscope.download.0, app.rotoscope.download.1)).show_percentage());
    }
    if !app.rotoscope.notice.is_empty() {
        ui.label(&app.rotoscope.notice);
    }

    let selected = selected_clip(app);
    let Some((clip, item, media_time, source_size)) = selected else {
        app.rotoscope.clip = None;
        ui.label("Select a video clip in the timeline to start a rotoscope.");
        return;
    };
    if app.rotoscope.clip != Some(clip) {
        app.rotoscope.clip = Some(clip);
        app.rotoscope.points.clear();
        app.rotoscope.result = None;
        app.rotoscope.applied = None;
        app.rotoscope.key = None;
        app.rotoscope.texture = None;
    }
    if let Some((texture_id, image_rect, frame, key)) = source_frame(app, ui, &item, media_time, source_size) {
        if app.rotoscope.key != Some(key) {
            app.rotoscope.key = Some(key);
            app.rotoscope.points.clear();
            app.rotoscope.result = None;
            app.rotoscope.applied = None;
        }
        let response = ui.interact(image_rect, ui.scope_id().with("rotoscope-source-frame"), egui::Sense::click_and_drag());
        if response.dragged() {
            if let Some(pos) = response.interact_pointer_pos() {
                add_brush_point(&mut app.rotoscope, pos, image_rect, frame.w as f32, frame.h as f32);
            }
        } else if response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                app.rotoscope.last_brush_pixel = None;
                add_brush_point(&mut app.rotoscope, pos, image_rect, frame.w as f32, frame.h as f32);
                app.rotoscope.last_brush_pixel = None;
            }
        }
        if response.drag_stopped() {
            app.rotoscope.last_brush_pixel = None;
        }
        let painter = ui.painter_at(image_rect);
        painter.image(texture_id, image_rect, egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
        draw_prompts(&painter, &app.rotoscope.points, image_rect, frame.w as f32, frame.h as f32);
        if let Some((result_clip, result_key, path)) = &app.rotoscope.result
            && *result_clip == clip
            && *result_key == key
        {
            draw_result(&painter, path, image_rect, source_size);
        }
    } else {
        ui.label("Loading the selected clip frame…");
    }

    ui.horizontal(|ui| {
        if ui.add_enabled(ready && !app.rotoscope.processing && !app.rotoscope.points.is_empty(), egui::Button::new("Segment Object")).clicked() {
            start_segmentation(app, &item, source_size, ui.ctx().clone());
        }
        let has_result = app.rotoscope.result.as_ref().is_some_and(|(c, k, _)| *c == clip && Some(*k) == app.rotoscope.key);
        if ui.add_enabled(has_result && app.rotoscope.applied.is_none(), egui::Button::new("Add Mask to Clip")).clicked() {
            apply_mask(app, clip);
        }
        if app.rotoscope.processing {
            ui.spinner();
            ui.label("Segmenting locally…");
        }
        if let Some((applied_clip, effect, mask)) = app.rotoscope.applied
            && applied_clip == clip
        {
            if ui.button("Track Forward").clicked() {
                track(app, clip, effect, mask, "forward");
            }
            if ui.button("Track Backward").clicked() {
                track(app, clip, effect, mask, "backward");
            }
        }
    });
    ui.label("Click or brush Include on the object; use Exclude to remove areas. Segment creates a mask on this frame. Track Forward/Backward propagates it with HopeCUT's motion tracker; refine frames where the shape changes.");
}

fn selected_clip(app: &FilmcraftApp) -> Option<(ClipId, TrackItem, filmcraft_engine::time::Tick, (u32, u32))> {
    let sequence = app.session.active_sequence()?;
    let playhead = app.session.playhead();
    app.session.state.selection.iter().copied().find_map(|clip| {
        let (_, item) = sequence.find_item(clip)?;
        if playhead < item.start || playhead >= item.end() {
            return None;
        }
        let size = app.session.project.source_size(item.item)?;
        let source_time = item.source_time_at(playhead);
        Some((clip, item.clone(), source_time, size))
    })
}

fn source_frame(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    item: &TrackItem,
    time: filmcraft_engine::time::Tick,
    source_size: (u32, u32),
) -> Option<(egui::TextureId, egui::Rect, std::sync::Arc<Rgba>, FrameKey)> {
    let rate = app.session.project.item(item.item)?.frame_rate();
    let frame = rate.frame_at(time);
    let width = source_size.0.min(960).max(1);
    let key = FrameKey { target: Target::Item(item.item), frame, size: width, revision: app.item_revision(item.item), draft: false };
    let scale = (width as f32 / source_size.0.max(1) as f32).min(1.0);
    if let Some(image) = app.frames.get(&key) {
        let texture =
            app.rotoscope.texture.get_or_insert_with(|| ui.ctx().load_texture("rotoscope-source", image.color_image(false), egui::TextureOptions::LINEAR));
        if app.rotoscope.key != Some(key) {
            texture.set(image.color_image(false), egui::TextureOptions::LINEAR);
        }
        let size = egui::vec2(image.w as f32, image.h as f32);
        let available = ui.available_size_before_wrap().max(egui::vec2(160.0, 120.0));
        let fit = (available.x / size.x).min(available.y / size.y).min(1.0).max(0.1);
        let draw_size = size * fit;
        let (slot, _) = ui.allocate_exact_size(available, egui::Sense::hover());
        let image_rect = egui::Rect::from_center_size(slot.center(), draw_size);
        Some((texture.id(), image_rect, image, key))
    } else {
        app.frames.request(key, rate.tick_of(frame), scale, &app.session.project, 0);
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
        None
    }
}

fn add_brush_point(state: &mut State, pos: egui::Pos2, rect: egui::Rect, width: f32, height: f32) {
    let x = ((pos.x - rect.left()) / rect.width().max(1.0) * width).clamp(0.0, width);
    let y = ((pos.y - rect.top()) / rect.height().max(1.0) * height).clamp(0.0, height);
    let pixel = egui::pos2(x, y);
    if state.last_brush_pixel.is_none_or(|last| last.distance(pixel) >= 5.0) && state.points.len() < 96 {
        state.points.push(filmcraft_rotoscope::PromptPoint { x, y, foreground: state.mode == PromptMode::Include });
        state.result = None;
        state.applied = None;
    }
    state.last_brush_pixel = Some(pixel);
}

fn draw_prompts(painter: &egui::Painter, points: &[filmcraft_rotoscope::PromptPoint], rect: egui::Rect, width: f32, height: f32) {
    for point in points {
        let p = egui::pos2(rect.left() + point.x / width.max(1.0) * rect.width(), rect.top() + point.y / height.max(1.0) * rect.height());
        let color = if point.foreground { egui::Color32::from_rgb(50, 220, 110) } else { egui::Color32::from_rgb(255, 80, 80) };
        painter.circle_filled(p, 3.5, color);
        painter.circle_stroke(p, 6.0, egui::Stroke::new(1.0, egui::Color32::BLACK));
    }
}

fn draw_result(painter: &egui::Painter, path: &MaskPath, rect: egui::Rect, source: (u32, u32)) {
    if path.vertices.len() < 3 {
        return;
    }
    let points: Vec<_> = path
        .vertices
        .iter()
        .map(|vertex| {
            egui::pos2(
                rect.left() + vertex.p.x as f32 / source.0.max(1) as f32 * rect.width(),
                rect.top() + vertex.p.y as f32 / source.1.max(1) as f32 * rect.height(),
            )
        })
        .collect();
    painter.add(egui::Shape::closed_line(points, egui::Stroke::new(2.0, egui::Color32::from_rgb(80, 235, 130))));
}

fn start_download(state: &mut State, dir: PathBuf, ctx: egui::Context) {
    state.downloading = true;
    state.download = (0, filmcraft_rotoscope::MODEL_SIZE);
    state.notice.clear();
    let tx = state.events_tx.clone();
    std::thread::spawn(move || {
        let mut progress = |done, total| {
            let sent = tx.send(Event::DownloadProgress(done, total)).is_ok();
            ctx.request_repaint();
            sent
        };
        let result = filmcraft_rotoscope::download_models(&dir, &mut progress).map_err(|e| e.to_string());
        let _ = tx.send(Event::DownloadDone(result));
        ctx.request_repaint();
    });
}

fn start_segmentation(app: &mut FilmcraftApp, item: &TrackItem, source_size: (u32, u32), ctx: egui::Context) {
    let Some(key) = app.rotoscope.key else { return };
    let Some(frame) = app.frames.get(&key) else { return };
    let Some(root) = filmcraft_engine::autosave::default_data_dir() else { return };
    let points = app.rotoscope.points.clone();
    let clip = app.rotoscope.clip.unwrap_or(ClipId(0));
    let dir = root.join("models").join("rotoscope");
    let runtime_path = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|parent| parent.join("onnxruntime.dll")));
    let Some(runtime_path) = runtime_path else {
        app.rotoscope.notice = "The local AI runtime was not found beside HopeCUT Pro.".into();
        return;
    };
    let width = frame.w as u32;
    let height = frame.h as u32;
    let rgba = frame.px.clone();
    let tx = app.rotoscope.events_tx.clone();
    let _ = item;
    app.rotoscope.processing = true;
    app.rotoscope.result = None;
    std::thread::spawn(move || {
        let result = filmcraft_rotoscope::segment_rgba(&dir, &runtime_path, &rgba, width, height, source_size, &points).map_err(|e| e.to_string());
        let _ = tx.send(Event::SegmentDone(clip, key, result));
        ctx.request_repaint();
    });
}

fn apply_mask(app: &mut FilmcraftApp, clip: ClipId) {
    let Some((result_clip, key, path)) = app.rotoscope.result.clone() else { return };
    if result_clip != clip || Some(key) != app.rotoscope.key {
        return;
    }
    match app.session.execute("masks.add", json!({"clip": clip.0, "effect": "opacity", "path": filmcraft_engine::masks::path_to_json(&path)})) {
        Ok(value) => {
            let effect = value["effect"].as_u64().unwrap_or(0) as usize;
            let mask = value["mask"].as_u64().unwrap_or(0) as usize;
            if let Err(error) = app.session.execute("masks.set", json!({"clip": clip.0, "effect": effect, "mask": mask, "name": "Rotoscope"})) {
                app.rotoscope.notice = error.to_string();
            }
            app.rotoscope.applied = Some((clip, effect, mask));
            app.ui.status = "Rotoscope mask added to the selected clip.".into();
        }
        Err(error) => app.rotoscope.notice = error.to_string(),
    }
}

fn track(app: &mut FilmcraftApp, clip: ClipId, effect: usize, mask: usize, direction: &str) {
    match app.session.execute("masks.track", json!({"clip": clip.0, "effect": effect, "mask": mask, "direction": direction})) {
        Ok(_) => app.ui.status = format!("Rotoscope mask tracking {direction}…"),
        Err(error) => app.rotoscope.notice = error.to_string(),
    }
}

fn drain_events(app: &mut FilmcraftApp) {
    for event in app.rotoscope.events_rx.try_iter() {
        match event {
            Event::DownloadProgress(done, total) => app.rotoscope.download = (done, total),
            Event::DownloadDone(Ok(())) => {
                app.rotoscope.downloading = false;
                app.rotoscope.notice = "SAM 2.1 is ready. Paint Include strokes on the selected object.".into();
            }
            Event::DownloadDone(Err(error)) => {
                app.rotoscope.downloading = false;
                app.rotoscope.notice = error;
            }
            Event::SegmentDone(clip, key, Ok(path)) => {
                app.rotoscope.processing = false;
                if app.rotoscope.clip == Some(clip) && app.rotoscope.key == Some(key) {
                    app.rotoscope.result = Some((clip, key, path));
                    app.rotoscope.notice = "Object outline ready. Add it as a mask or refine it with Include/Exclude strokes.".into();
                }
            }
            Event::SegmentDone(_, _, Err(error)) => {
                app.rotoscope.processing = false;
                app.rotoscope.notice = error;
            }
        }
    }
}

fn ratio(done: u64, total: u64) -> f32 {
    if total == 0 { 0.0 } else { (done as f64 / total as f64).clamp(0.0, 1.0) as f32 }
}
fn percent(done: u64, total: u64) -> f64 {
    f64::from(ratio(done, total) * 100.0)
}
