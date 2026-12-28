//! Source and Program monitors.
//!
//! Frames come from the background [`FrameServer`](crate::frames::FrameServer) at the *smaller* of
//! the playback resolution and the on-screen resolution (so a small monitor never pays for 4K).
//! While playing we prefetch the next frames in priority order; while scrubbing the exact frame is
//! requested first and the nearest cached frame is shown until it arrives (no black flashes), or
//! failing that the frame asked for a refresh earlier, so the picture follows a scrub or a value
//! that is dragged instead of waiting for the mouse to rest.

use webyt::theme::TypeRole;
use webyt_ui::contract::{Props as _, Show as _, ShowContainer as _};
use webyt_ui::display::{Shade, Text};
use webyt_ui::layout_components::Stack;
use egui::{Rect, pos2, vec2};
use hopecut_pro_project::ItemKind;
use hopecut_pro_time::{Tick, TimeDisplay, format_time};
use serde_json::json;

use crate::HopeCutApp;
use crate::frames::{FrameKey, Target};
use crate::panels::monitor_view;
use crate::state::DisplayMode;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Which {
    Source,
    Program,
}

/// A monitor's transient runtime state in `UiState::monitors`: Source is slot 0, Program slot 1.
pub(crate) fn runtime(app: &HopeCutApp, which: Which) -> &crate::state::MonitorRuntime {
    &app.ui.monitors[match which {
        Which::Source => 0,
        Which::Program => 1,
    }]
}

/// [`runtime`], mutable.
pub(crate) fn runtime_mut(app: &mut HopeCutApp, which: Which) -> &mut crate::state::MonitorRuntime {
    &mut app.ui.monitors[match which {
        Which::Source => 0,
        Which::Program => 1,
    }]
}

#[derive(Clone, Copy)]
struct FrameRequest {
    target: Target,
    rate: hopecut_pro_time::FrameRate,
    time: Tick,
    duration: Tick,
    prefix: &'static str,
    compare: bool,
}

struct PreparedPicture {
    shown: Option<egui::TextureId>,
    reference: Option<egui::TextureId>,
}

/// Request the frame and update playback state before painting the picture.
fn prepare_picture(app: &mut HopeCutApp, ctx: &egui::Context, which: Which, mv: &crate::state::MonitorView, pc: &FrameRequest) -> PreparedPicture {
    let FrameRequest { target, rate, time, duration, prefix, .. } = *pc;
    let display = mv.display_mode().unwrap_or(DisplayMode::Composite);
    let playing = if which == Which::Program { app.playback.playing } else { app.source_playback.clock.playing };
    let res = mv.effective_res(playing);
    // Frames render at the resolution's fraction of the frame size, and the monitor scales them to
    // fit. Capping at the on-screen size made Full, 1/2 and often 1/4 render the same frame on a
    // small monitor, so the setting did nothing (#1420).
    let frame = rate.frame_at(time);
    let rev = match target {
        Target::Item(i) => app.item_revision(i),
        _ => app.session.render_revision(),
    };
    let channel = display.is_channel();
    // Keep the alpha channel underneath the editable Program canvas, including partial gaps.
    let canvas = which == Which::Program && mv.display == DisplayMode::Composite && !app.ui.fullscreen_program;
    let grid = (mv.transparency_grid || canvas) && !channel;
    let use_gpu = monitor_view::uses_gpu_compositor(app, which, mv);
    let res = monitor_view::compositor_resolution(res, use_gpu);
    // A timeline scrub stops the clock. Track only drags that change the
    // requested picture, leaving unrelated pointer gestures at paused quality.
    let dragging = !playing && ctx.input(|i| i.pointer.primary_down() && i.pointer.is_decidedly_dragging());
    let rt = runtime_mut(app, which);
    let previous = rt.last_picture.replace((frame, rev));
    rt.editing_picture = dragging && (rt.editing_picture || previous.is_some_and(|last| last != (frame, rev)));
    let editing = rt.editing_picture;
    let auto = res == crate::state::PlaybackRes::Auto && !mv.high_quality;
    let meter = if which == Which::Program { &mut app.playback.meter } else { &mut app.source_playback.clock.meter };
    let pressure = editing || (auto && playing && mv.cpu_preview == webyt_preview_policy::Mode::Adaptive && meter.adaptive_pressure());
    let limit = mv.cpu_preview.scale_limit(auto, playing || editing, pressure);
    let scale = quantize_scale(res.scale().min(limit as f32));
    let size_key = (scale * 1000.0) as u32;
    // render previews are opaque, so the grid and Display Mode ▸ Alpha take live renders
    let live = grid || display == DisplayMode::Alpha;
    let cpu_target = target;
    let target = match (app.gpu.as_ref().filter(|_| use_gpu), target) {
        (Some(g), Target::Sequence(s)) => {
            let caps = hopecut_pro_render::plan::DeviceCaps {
                resident_nv12: g.resident_nv12.as_ref().is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)),
                ..g.compositor.caps()
            };
            if canvas { Target::SequencePlanLive(s, caps) } else { Target::SequencePlan(s, caps) }
        }
        (None, Target::Sequence(s)) if live => Target::SequenceLive(s),
        (_, t) => t,
    };
    // Draft decoding (opt-in): only while playing at 1/2 resolution or lower.
    let draft = crate::frames::draft_playback(
        playing,
        scale,
        app.session.prefs.playback.draft_decode && (use_gpu || mv.cpu_preview != webyt_preview_policy::Mode::Accuracy),
    );
    let key = FrameKey { target, frame, size: size_key, revision: rev, draft };
    let project = app.session.project.clone();
    let speed = if which == Which::Program { app.playback.speed } else { app.source_playback.clock.speed };
    // while playing, which way: frames on the other side of the playhead are not due yet
    let dir = playing.then(|| play_direction(speed));
    if playing {
        let preroll = which == Which::Program && app.playback.preroll.is_some();
        app.frames.schedule_playback(key, rate, scale, &project, speed, preroll);
        if preroll {
            app.playback.preroll_ready = app.frames.preroll_ready(key, app.playback.speed, rate.frame_at(duration) - 1);
            if app.playback.preroll_ready {
                ctx.request_repaint();
            }
        }
    } else {
        app.frames.request(key, rate.tick_of(frame), scale, &project, 0);
    }
    let asked = asked_before(app, prefix, key, playing);
    let tex_name = if channel {
        format!("monitor-{prefix}-{display:?}")
    } else if grid {
        format!("monitor-{prefix}-grid")
    } else {
        format!("monitor-{prefix}")
    };
    // behind the playhead in the play direction: in reverse playback the pictures still
    // finishing (kept running by `schedule_playback`) are above it
    let back = crate::frames::Lookback { frames: app.frames.plan_lookback(key.target, rate.as_f64()), dir: dir.unwrap_or(1) };
    let (shown, on_screen) = if use_gpu {
        let found = app
            .frames
            .get_plan(&key)
            .map(|p| (key, p))
            .or_else(|| app.frames.nearest_plan(key, back))
            .or_else(|| asked.iter().find_map(|k| app.frames.get_plan(k).map(|p| (*k, p))))
            .or_else(|| playing_recent(app, key, dir).and_then(|k| app.frames.get_plan(&k).map(|p| (k, p))));
        match found {
            // a frame the GPU couldn't show (over its texture limit) is not on screen
            Some((k, plan)) => app.gpu_present(k, &plan).map_or((None, None), |(id, _)| (Some(id), Some(k))),
            None => (app.gpu.as_ref().and_then(|g| g.texture), app.gpu.as_ref().and_then(|g| g.last_key)),
        }
    } else if grid {
        let recent = playing_recent(app, key, dir);
        cpu_texture_as(app, ctx, &tex_name, key, &asked, recent, display, true, back)
    } else {
        let recent = playing_recent(app, key, dir);
        cpu_texture_as(app, ctx, &tex_name, key, &asked, recent, display, false, back)
    };
    let exact = on_screen == Some(key);
    if which == Which::Program {
        app.program_shown = on_screen;
    }
    if !playing && !exact {
        app.monitor_inexact = true;
    }
    if playing {
        let clock = if which == Which::Program { &mut app.playback } else { &mut app.source_playback.clock };
        if std::mem::take(&mut clock.hidden) {
            clock.meter.resync(frame, exact);
        } else {
            clock.meter.refresh(frame, exact);
        }
    }
    let reference = if pc.compare {
        let rf = rate.frame_at(Tick(mv.compare_ref.unwrap_or(time.0)));
        let rtarget = match cpu_target {
            Target::Sequence(s) if mv.transparency_grid => Target::SequenceLive(s),
            t => t,
        };
        let rkey = FrameKey { target: rtarget, frame: rf, size: size_key, revision: rev, draft: false };
        app.frames.request_shown(rkey, rate.tick_of(rf), scale, &project, 1);
        if mv.transparency_grid {
            cpu_texture_as(app, ctx, &format!("monitor-{prefix}-ref-grid"), rkey, &[], None, DisplayMode::Composite, true, crate::frames::Lookback::backward(6))
                .0
        } else {
            cpu_texture(app, ctx, &format!("monitor-{prefix}-ref"), rkey, &[], None, DisplayMode::Composite).0
        }
    } else {
        None
    };
    PreparedPicture { shown, reference }
}

/// Show a prepared frame and the controls that act on its canvas.
struct PicturePass<'a> {
    area: Rect,
    which: Which,
    mv: &'a crate::state::MonitorView,
    frame: (u32, u32),
    texture: Option<egui::TextureId>,
    reference: bool,
    cinema: bool,
    name: &'a str,
}

/// Behind transparent pixels only. Opaque black footage keeps its original colour.
const EMPTY_PREVIEW: egui::Color32 = egui::Color32::from_rgb(245, 245, 245);

fn timeline_gap(app: &HopeCutApp) -> bool {
    let time = app.session.playhead();
    app.session.active_sequence().is_none_or(|seq| {
        !seq.video_tracks.iter().any(|track| track.enabled && track.items.iter().any(|item| item.enabled && item.start <= time && time < item.end()))
            && !seq.caption_tracks.iter().any(|track| track.enabled && track.captions.iter().any(|c| c.start <= time && time < c.end()))
    })
}

pub(super) fn object_tools(app: &mut HopeCutApp, ui: &mut egui::Ui) {
    use crate::state::Tool;
    use webyt::behavior::IconId;
    use webyt::ui::buttons::IconButton;
    use webyt::ui::contract::{Props as _, Show as _, clicked};
    let active = app.ui.tool == Tool::Rotoscope;
    let mut button = |icon: &'static str, key: &'static str, tip: &'static str, on: bool| {
        clicked(&IconButton::new(IconId::new(icon)).label(tip).tooltip(tip).selected(on).automation_key(key).show(ui))
    };
    let toggle = button("layer_mask", "program.objectSelection", tl!("Object selection"), active);
    let rt = runtime(app, Which::Program);
    let subtract = rt.roto_subtract;
    let rectangle = active && button("rectangle", "program.objectBox", tl!("Rectangle selection · click again for brush"), rt.roto_shape == "rectangle");
    let lasso = active && button("lasso", "program.objectLasso", tl!("Lasso selection · click again for brush"), rt.roto_shape == "lasso");
    let hover = active && button("eye", "program.objectHover", tl!("Preview object on hover while paused"), rt.roto_hover);
    let add = active && button("plus", "program.objectAdd", tl!("Add to object selection"), !subtract);
    let remove = active && button("minus", "program.objectSubtract", tl!("Subtract from object selection"), subtract);
    let new = active && button("square", "program.objectNew", tl!("Start a new object mask"), false);
    if toggle {
        super::graphics::select_tool(app, ui.ctx(), if active { Tool::Selection } else { Tool::Rotoscope });
        runtime_mut(app, Which::Program).roto_stroke.clear();
        runtime_mut(app, Which::Program).roto_subtract = false;
        if !active && hopecut_pro_engine::object_preview::advanced_available(){runtime_mut(app, Which::Program).roto_hover=true;}
    }
    let rt = runtime_mut(app, Which::Program);
    if rectangle || lasso {
        let shape = if rectangle { "rectangle" } else { "lasso" };
        rt.roto_shape = if rt.roto_shape == shape { "" } else { shape };
        rt.roto_stroke.clear();
    }
    if hover {
        rt.roto_hover = !rt.roto_hover;
    }
    if add || remove || new {
        runtime_mut(app, Which::Program).roto_subtract = remove;
    }
    if new {
        let _ = app.session.execute("masks.select", json!({"none": true}));
    }
}

/// Paint in screen coordinates after drawing the image. Even-odd spans preserve concavities.
fn object_overlay(painter: &egui::Painter, mut points: Vec<egui::Pos2>, rect: Rect) {
    if points.len() < 3 || !points.iter().all(|p| p.is_finite()) {
        return;
    }
    let painter = painter.with_clip_rect(rect.intersect(painter.clip_rect()));
    let bounds = Rect::from_points(&points).intersect(painter.clip_rect());
    if !bounds.is_positive() {
        return;
    }
    points.push(points[0]);
    let mut cuts = Vec::new();
    let mut mesh = egui::Mesh::default();
    for row in bounds.top().floor() as i32..bounds.bottom().ceil() as i32 {
        let y = row as f32 + 0.5;
        cuts.clear();
        for edge in points.windows(2) {
            let (a, b) = (edge[0], edge[1]);
            if (a.y > y) != (b.y > y) {
                cuts.push(a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y));
            }
        }
        cuts.sort_by(f32::total_cmp);
        for pair in cuts.chunks_exact(2) {
            let span = Rect::from_min_max(pos2(pair[0], y - 0.5), pos2(pair[1], y + 0.5));
            mesh.add_colored_rect(span, egui::Color32::from_rgba_unmultiplied(251, 59, 62, 71));
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    // Compound masks close each ring before returning to the outer anchor.
    // Dot each ring in screen space so zoom never changes the marker size.
    // Keep the connectors across holes and separate objects invisible.
    let mut start = 0;
    while start + 3 < points.len() {
        let end = (start + 3..points.len()).find(|&i| points[i] == points[start]).unwrap_or(points.len() - 1);
        let ring = &points[start..=end];
        painter.extend(egui::Shape::dotted_line(ring, egui::Color32::from_black_alpha(100), 6.5, 1.85));
        painter.extend(egui::Shape::dotted_line(ring, egui::Color32::WHITE, 6.5, 1.25));
        start = end + 1;
        if start < points.len() && points[start] == points[0] {
            start += 1;
        }
    }
}

/// Keep the hot spot at the sampled pixel. The dark rim keeps the white tool
/// visible over bright footage and the off-white canvas.
fn object_cursor(ui: &egui::Ui, area: Rect, subtract: bool) {
    let Some(at) = ui.ctx().pointer_hover_pos().filter(|p| area.contains(*p)) else { return };
    if ui.ctx().layer_id_at(at) != Some(ui.layer_id()) || !ui.is_enabled() { return; }
    ui.ctx().set_cursor_icon(egui::CursorIcon::None);
    let painter = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, ui.scope_id().with("object-cursor")));
    let dx = vec2(3.0, 0.0);
    let dy = vec2(0.0, 3.0);
    for stroke in [egui::Stroke::new(2.75, egui::Color32::BLACK), egui::Stroke::new(1.1, egui::Color32::WHITE)] {
        painter.circle_stroke(at, 7.5, stroke);
        painter.line_segment([at-dx,at+dx],stroke);
        if !subtract { painter.line_segment([at-dy,at+dy],stroke); }
    }
}

fn hover_outline(
    app: &mut HopeCutApp, ctx: &egui::Context, cursor: egui::Pos2, point: webyt::behavior::kurbo::Point,
) -> Option<Vec<webyt::behavior::kurbo::Point>> {
    use webyt::behavior::kurbo::Point;
    let now = ctx.input(|i| i.time);
    let rt = runtime_mut(app, Which::Program);
    let (last, since) = *rt.hover_start.get_or_insert((cursor, now));
    if last.distance(cursor) > 2.0 {
        rt.hover_start = Some((cursor, now));
    }
    let moving = last.distance(cursor) > 2.0 || now - since < 0.12;
    let ph = app.session.playhead();
    let seq = app.session.active_sequence()?;
    let (_, item) = app.session.state.selection.iter().filter_map(|c| seq.find_item(*c))
        .find(|(t, it)| ph >= it.start && ph < it.end() && seq.track(*t).is_some_and(|tr| tr.kind == hopecut_pro_project::TrackKind::Video))?;
    let transform = super::masks::clip_to_doc(app, item, item.effect_time_at(ph))?;
    let p = transform.inverse() * point;
    let (width,height) = app.session.project.source_size(item.item)?;
    if !(0.0..width as f64).contains(&p.x) || !(0.0..height as f64).contains(&p.y) { return None; }
    let key = (app.session.document_epoch, app.session.render_revision(), item.id, ph);
    let rt = runtime(app, Which::Program);
    if moving {
        ctx.request_repaint_after(std::time::Duration::from_millis(130));
        if rt.hover_frame != Some(key) {return None;}
        return rt.hover_worker.as_ref()?.moving_outline([p.x,p.y]).map(|path|path.into_iter().map(|[x,y]|transform*Point::new(x,y)).collect());
    }
    if rt.hover_frame != Some(key) || rt.hover_worker.is_none() {
        let worker = hopecut_pro_engine::object_preview::start(&app.session, item.id);
        let rt = runtime_mut(app, Which::Program);
        rt.hover_frame = Some(key);
        match worker {
            Ok(worker) => rt.hover_worker = Some(worker),
            Err(e) => { rt.roto_hover = false; app.ui.status = e; return None; }
        }
    }
    let rt = runtime_mut(app, Which::Program);
    let analyzing=rt.hover_worker.as_ref()?.analyzing();
    let response=rt.hover_worker.as_mut()?.at([p.x,p.y]);
    if analyzing {
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
        app.ui.status=tl!("Detecting objects on this frame…").into();
    }
    else if app.ui.status==tl!("Detecting objects on this frame…"){app.ui.status=tl!("Object preview ready").into();}
    match response {
        Ok(Some(path)) => Some(path.into_iter().map(|[x,y]| transform * Point::new(x,y)).collect()),
        Ok(None) => { ctx.request_repaint_after(std::time::Duration::from_millis(100)); None }
        Err(e) => { runtime_mut(app,Which::Program).roto_hover = false; app.ui.status = e; None }
    }
}

fn roto_seed_click(app: &mut HopeCutApp, stroke: &[webyt::behavior::kurbo::Point], subtract: bool) {
    if !hopecut_pro_engine::masks::roto_available() {
        app.ui.status = tl!("Rotoscope is not in this build").into();
        return;
    }
    let ph = app.session.playhead();
    let Some(seq) = app.session.active_sequence() else {
        app.ui.status = tl!("Select a video clip first").into();
        return;
    };
    let Some((_, item)) = app
        .session
        .state
        .selection
        .iter()
        .filter_map(|c| seq.find_item(*c))
        .find(|(t, it)| ph >= it.start && ph < it.end() && seq.track(*t).is_some_and(|tr| tr.kind == hopecut_pro_project::TrackKind::Video))
    else {
        app.ui.status = tl!("Select a video clip under the playhead first").into();
        return;
    };
    let item = item.clone();
    let mt = item.effect_time_at(ph);
    let Some(to_clip) = crate::panels::masks::clip_to_doc(app, &item, mt).map(|m| m.inverse()) else {
        app.ui.status = tl!("The click could not be placed on the clip").into();
        return;
    };
    if !hopecut_pro_engine::ai_models::roto_installed() {
        if let Err(e) = crate::panels::settings::open(app, "ai") {
            app.ui.status = e;
        }
        return;
    }
    let mut points = stroke.iter().map(|&point| to_clip * point).map(|p| [p.x, p.y]);
    let Some(point) = points.next() else { return };
    let refine = app.session.state.selected_mask.is_some_and(|sel| {
        sel.clip == item.id && item.effects.get(sel.effect).is_some_and(|e| e.effect == "roto_brush" && sel.mask < e.masks.len())
    });
    let frame_key=(app.session.document_epoch,app.session.render_revision(),item.id,ph);
    let rt = runtime_mut(app, Which::Program);
    let proposal=if !refine && !subtract && stroke.len()==1 && rt.roto_hover && rt.hover_frame==Some(frame_key) {
        rt.hover_worker.as_ref().and_then(|worker|worker.cached_object(point))
    } else {None};
    rt.hover_worker = None;
    let shape = if stroke.len() > 1 && !rt.roto_shape.is_empty() { rt.roto_shape } else { "brush" };
    let params = json!({"clip": item.id.0, "point": point, "shape": shape, "proposal": proposal, "brush": points.collect::<Vec<_>>(), "refine": refine,
                        "subtract": subtract, "selectionOnly": true});
    match app.session.execute("roto.seed", params) {
        Ok(_) => {
            app.ui.status = tl!("Selecting object…").into();
            app.show_panel(crate::dock::PanelKind::EffectControls);
        }
        Err(error) => app.ui.status = error.to_string(),
    }
}

fn picture_canvas(app: &mut HopeCutApp, ui: &mut egui::Ui, picture: PicturePass<'_>) {
    let PicturePass { area, which, mv, frame, texture, reference, cinema, name } = picture;
    use webyt::behavior::{
        Axis, PixelSize, ZoomScheme,
        geometry::{SnapOptions, SnapTargets},
        kurbo::{Point, Rect as DocRect},
    };
    use webyt::ui::canvas::{
        AppPaint, Canvas, HandTool, NavigationOptions, RasterDisplay, Rulers, Snap, ToolHost, ViewCommands, ViewFit, WheelScheme, canvas_space, tool_pass,
    };
    use webyt::ui::canvas_controls::{Guides, SafeMargins};
    use webyt::ui::contract::{Bind, Pad, RowAlign};
    use webyt::ui::layout_components::{Row, Stack};
    use webyt::ui::primitives::Checker;
    use webyt::ui::runtime::{env::Env, focus::FocusRequest};
    use std::sync::Arc;

    let ctx = ui.ctx().clone();
    if !webyt::ui::runtime::measure::effect(&ctx, "monitor canvas") {
        return;
    }
    let prefix = if which == Which::Program { "program" } else { "source" };
    let canvas_id = ui.make_persistent_id((prefix, if reference { "reference-canvas" } else { "picture-canvas" }));
    // The document is in square pixels (the frame's width times its pixel aspect), as the canvas
    // controls of graphics, masks and transform handles place their parts.
    let aspect = monitor_view::pixel_aspect(app, which);
    let doc = DocRect::new(0.0, 0.0, f64::from(frame.0) * aspect, f64::from(frame.1));
    let size = PixelSize::new(doc.width().round() as u32, frame.1);
    let scheme = Env::of_root(&ctx).view().get::<ZoomScheme>();
    let force_fit = reference || cinema || mv.display == DisplayMode::Comparison;
    let mut held = if force_fit { webyt::ui::dialog::FullWindowView::new() } else { runtime(app, which).view };
    held = held.settled(area, size, ctx.pixels_per_point(), &scheme).fitting(ViewFit::EdgeToEdge);
    if !force_fit {
        match mv.zoom {
            None if !held.is_fit() => {
                held.apply(ViewCommands::FitOnScreen);
            }
            Some(zoom) if held.is_fit() || (held.device_zoom() - f64::from(zoom)).abs() > 1e-6 => {
                held.set_device_zoom(f64::from(zoom));
            }
            _ => {}
        }
        if mv.zoom.is_some() {
            let mut view = held.view();
            let pan = egui::vec2(mv.pan[0], mv.pan[1]);
            view.center = doc.center() - view.unmap_vec(pan);
            held = held.took(view);
        }
    }
    // the saved guides are in frame pixels: a vertical guide's x is stretched into the document
    let mut guides = monitor_view::canvas_guides(&mv.guides);
    for guide in &mut guides {
        if guide.along == Axis::Y {
            guide.position *= aspect;
        }
    }
    let shown_guides = guides.clone();
    let mut options = SnapOptions::default();
    options.on = which == Which::Program && mv.snap && !reference && !cinema;
    options.guides = mv.show_guides;
    options.grid = false;
    options.layers = false;
    options.selection = false;
    let targets = SnapTargets::new().with_document(&options, doc, guides.iter().map(|g| (g.along, g.position)), None);
    let mut navigation = NavigationOptions::default();
    navigation.wheel = WheelScheme::Zoom;
    let mut zero = Point::ZERO;
    let rulers = (mv.show_rulers && !reference && !cinema).then(|| {
        // The monitors' rulers count from the frame's corner, as production's did: no zero point to drag.
        Rulers::new(tl!("Rulers"), Bind::bound(&mut zero))
            .origin_locked(true)
            .automation_key(format!("{prefix}.ruler"))
            .top_key(format!("{prefix}.ruler.top"))
            .left_key(format!("{prefix}.ruler.left"))
    });
    let mut canvas = Canvas::new(tl!("Picture"))
        .id(canvas_id)
        .view(held.view())
        .fitted(held.is_fit())
        .document(held.target())
        .navigation(navigation)
        .snap(Snap::new(Arc::new(targets), options))
        .with_rulers(rulers);
    if which == Which::Program && !reference && app.eyedropper.focus {
        canvas = canvas.request_focus(FocusRequest::Take);
    }
    let armed = which == Which::Program && !reference && !cinema && app.ui.eyedropper.is_some();
    if armed {
        crate::panels::eyedropper::prepare(app);
    }
    if which == Which::Source && !reference && !cinema {
        let payload = crate::panels::source_drag::payload(app, true, true);
        if let Some(payload) = payload {
            runtime_mut(app, which).drag_tool.preview = crate::drag::DragPayload::Source(payload).preview(app);
        }
        runtime_mut(app, which).drag_tool.payload = payload;
    }
    let path = if which == Which::Program && !reference && !cinema && !armed { crate::panels::motion_path::path(app) } else { None };
    let selecting = which == Which::Program && !reference && !cinema && !armed && app.ui.tool == crate::state::Tool::Rotoscope && app.mask_pen.is_none();
    let mut hosted = None;
    let mut background = false;
    let mut source_double_click = false;
    let output = canvas
        .show_at(ui, area, |ui, body| {
            if !reference && !cinema && mv.show_guides {
                Guides::new(tl!("Guides"), canvas_id, Bind::bound(&mut guides)).automation_key(prefix).interactive(!mv.lock_guides).show_at(ui, body.rect);
            }
            if which == Which::Program && !reference && !cinema && !armed && !selecting {
                crate::panels::graphics::canvas_controls(app, ui, body);
                crate::panels::graphics::session::show(app, ui);
                crate::panels::masks::canvas_controls(app, ui);
                crate::panels::transform_handles::canvas_controls(app, ui, frame);
            }
            if !reference && !cinema {
                if let Some(space) = canvas_space(&body.env) {
                    background = which == Which::Program && space.background().pressed.is_some();
                }
                if let Some(pass) = tool_pass(&body.env) {
                    if which == Which::Source {
                        use webyt::behavior::{PointerButton, PressPhase};
                        source_double_click = matches!(pass.press.phase, PressPhase::Release { start, click: true, .. }
                        if start.button == PointerButton::Primary && start.clicks == 2
                            && pass.space.as_ref().is_some_and(|space| {
                                let point = space.view.to_doc(start.origin);
                                point.x >= 0.0 && point.y >= 0.0 && point.x < doc.x1 && point.y < doc.y1
                            }));
                    }
                    if armed {
                        if let Some(tool) = crate::panels::eyedropper::tool(app) {
                            hosted = Some(ToolHost::new().run(ui, &pass, tool));
                        }
                    } else if which == Which::Program && app.mask_pen.is_some() {
                        if let Some(tool) = crate::panels::masks::pen_tool(app) {
                            hosted = Some(ToolHost::new().run(ui, &pass, tool));
                        }
                        crate::panels::masks::pen_holds_deletes(app, ui.ctx(), pass.id);
                    } else if app.ui.tool == crate::state::Tool::Hand {
                        let tool = runtime_mut(app, which).hand_tool.get_or_insert_with(|| HandTool::new(navigation));
                        hosted = Some(ToolHost::new().run(ui, &pass, tool));
                    } else if selecting {
                        use webyt::behavior::{PointerButton, PressPhase};
                        let rt = runtime_mut(app, which);
                        match &pass.press.phase {
                            PressPhase::Down { .. } | PressPhase::Cancel { .. } => rt.roto_stroke.clear(),
                            PressPhase::DragStart { start, pos, .. } | PressPhase::Drag { start, pos, .. }
                                if start.button == PointerButton::Primary => {
                                if rt.roto_stroke.is_empty() {
                                    rt.roto_stroke.push(start.origin);
                                }
                                if rt.roto_shape == "rectangle" {
                                    rt.roto_stroke.truncate(1);
                                    rt.roto_stroke.push(*pos);
                                } else if rt.roto_stroke.last().is_some_and(|p| p.distance(*pos) >= 8.0) {
                                    // Keep the entire gesture even on large monitors. Leave space for release.
                                    if rt.roto_stroke.len() >= 63 {
                                        rt.roto_stroke = rt.roto_stroke.iter().step_by(2).copied().collect();
                                    }
                                    rt.roto_stroke.push(*pos);
                                }
                            }
                            PressPhase::Release { start, pos, .. } if start.button == PointerButton::Primary => {
                                if let Some(space) = canvas_space(&body.env) {
                                    let mut stroke = std::mem::take(&mut rt.roto_stroke);
                                    if stroke.is_empty() {
                                        stroke.push(start.origin);
                                    } else {
                                        if rt.roto_shape == "rectangle" { stroke.truncate(1); }
                                        stroke.push(*pos);
                                    }
                                    let points: Vec<_> = stroke.into_iter().map(|p| space.view.to_doc(p))
                                        .filter(|p| p.x >= 0.0 && p.y >= 0.0 && p.x < doc.x1 && p.y < doc.y1).collect();
                                    let subtract = rt.roto_subtract || ui.input(|i| i.modifiers.alt);
                                    if !points.is_empty() {
                                        roto_seed_click(app, &points, subtract);
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else if which == Which::Source {
                        let response = ToolHost::new().run(ui, &pass, &mut runtime_mut(app, which).drag_tool);
                        if matches!(pass.press.phase, webyt::behavior::PressPhase::DragStart { .. })
                            && matches!(response.gesture, Some(webyt::behavior::GesturePhase::Update))
                        {
                            app.stop_source();
                        }
                        hosted = Some(response);
                    } else if let Some(tool) = crate::panels::graphics::active_tool(app, pass.id) {
                        hosted = Some(ToolHost::new().run(ui, &pass, tool));
                    }
                }
            }
            // the motion path's keyframe squares, registered for automation once the picture is painted
            let mut path_keys: Vec<(Rect, String)> = Vec::new();
            // The picture's rectangle on screen, captured from the same quad that paints it: the
            // grid follows the letterbox, zoom and pan instead of marking the viewport's thirds.
            let empty_preview = which == Which::Program && !reference && !cinema && !mv.transparency_grid
                && (texture.is_none() || (mv.display == DisplayMode::Composite && timeline_gap(app)));
            let outline = if selecting {
                app.session.state.selected_mask.and_then(|sel| {
                    if !app.session.state.selection.contains(&sel.clip) { return None; }
                    let (_, item) = app.session.active_sequence()?.find_item(sel.clip)?;
                    let ph = app.session.playhead();
                    if ph < item.start || ph >= item.end() { return None; }
                    let effect = item.effects.get(sel.effect).filter(|e| e.effect == "roto_brush")?;
                    let time = item.effect_time_at(ph);
                    let transform = super::masks::clip_to_doc(app, item, time)?;
                    let path = effect.masks.get(sel.mask)?.path_at(time);
                    Some(path.flatten(0.5).into_iter().map(|p| transform * Point::new(p.x, p.y)).collect::<Vec<_>>())
                })
            } else { None };
            if selecting {
                let ph=app.session.playhead();
                let revision=app.session.render_revision();
                let rt=runtime_mut(app,which);
                if rt.hover_frame.is_some_and(|(_,rev,_,time)| time!=ph || rev!=revision){
                    rt.hover_worker=None;
                    rt.hover_start=None;
                }
            }
            let rt = runtime(app, which);
            let shape = rt.roto_shape;
            let preview = selecting && rt.roto_hover && !app.playback.playing && outline.is_none()
                && !hopecut_pro_engine::object_preview::selecting(&app.session)
                && app.program_shown.is_some_and(|key| rt.last_picture == Some((key.frame, key.revision)))
                && rt.roto_stroke.is_empty() && !ui.input(|i| i.pointer.primary_down());
            let outline = if preview {
                ui.ctx().pointer_hover_pos().filter(|p| body.rect.contains(*p)).and_then(|p| {
                    let space = canvas_space(&body.env)?;
                    let point = space.view.to_doc(p);
                    if point.x < 0. || point.y < 0. || point.x >= doc.x1 || point.y >= doc.y1 { return None; }
                    hover_outline(app, ui.ctx(), p, point)
                })
            } else {
                if which == Which::Program && !reference && (!selecting || !rt.roto_hover || app.playback.playing || outline.is_some()) {
                    let rt = runtime_mut(app, which);
                    rt.hover_worker = None;
                    rt.hover_start = None;
                }
                outline
            };
            let brush = selecting.then(|| runtime(app, which).roto_stroke.clone());
            let mut picture_rect = None;
            let paint = AppPaint::new(|painter: &webyt::ui::primitives::ContentPainterCx<'_>, view: webyt::behavior::CanvasView| {
                let rect = Rect::from_points(&view.quad(doc));
                picture_rect = Some(rect);
                if cinema {
                    painter.painter.rect_filled(view.rect, 0.0, egui::Color32::BLACK);
                } else if empty_preview || (which == Which::Program && !reference && !mv.transparency_grid && mv.display == DisplayMode::Composite) {
                    painter.painter.rect_filled(rect, 0.0, EMPTY_PREVIEW);
                }
                if let Some(texture) = texture.filter(|_| !empty_preview) {
                    painter.picture(texture, rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), 0.0);
                }
                if let Some(points) = &outline {
                    object_overlay(&painter.painter, points.iter().map(|p| view.to_screen(*p)).collect(), rect);
                }
                if let Some(brush) = &brush && brush.len() >= 2 {
                    let mut path = brush.clone();
                    if shape == "rectangle" {
                        let bounds = Rect::from_two_pos(path[0], path[path.len()-1]);
                        path = vec![bounds.min, bounds.right_top(), bounds.max, bounds.left_bottom(), bounds.min];
                    } else if shape == "lasso" {
                        path.push(path[0]);
                    }
                    let width = if shape.is_empty() { 1.5 } else { 1.0 };
                    painter.painter.add(egui::Shape::line(path, (width, egui::Color32::WHITE)));
                }
                if let Some(path) = &path {
                    path_keys = path.paint(painter, &view);
                }
            });
            let key = if reference { "program.compare.reference".to_owned() } else { format!("{prefix}.picture") };
            let mut raster = RasterDisplay::painted(tl!("Picture"), size, paint).automation_key(key).picture();
            if mv.transparency_grid {
                raster = raster.checkerboard(Checker::new());
            }
            raster.show_at(ui, body.rect);
            if selecting && let Some(rect) = picture_rect {
                let subtract = runtime(app, which).roto_subtract || ui.input(|i| i.modifiers.alt);
                object_cursor(ui, rect.intersect(body.rect).intersect(ui.clip_rect()), subtract);
            }
            for (rect, id) in path_keys {
                crate::automation::access_region(ui, &id, rect, "motion path keyframe");
            }
            if mv.safe_margins && !reference && !cinema {
                SafeMargins::new(tl!("Safe Margins")).cross().show_at(ui, body.rect);
            }
            if mv.center_grid && !reference && !cinema {
                let rect = picture_rect.unwrap_or(body.rect);
                crate::panels::monitor_view::center_grid(ui.painter(), rect, mv.center_grid_pattern);
            }
            if !reference && !cinema && mv.display != DisplayMode::Composite && mv.display != DisplayMode::Comparison {
                let label = match mv.display {
                    DisplayMode::Alpha => tl!("Alpha"),
                    DisplayMode::Red => tl!("Red"),
                    DisplayMode::Green => tl!("Green"),
                    DisplayMode::Blue => tl!("Blue"),
                    DisplayMode::AudioWaveform => tl!("Audio Waveform"),
                    DisplayMode::VideoAndWaveform => tl!("Video and Waveform"),
                    _ => tl!("Composite"),
                };
                // the mode's name sits in the picture area's top end corner
                Stack::new().fill().pad(Pad::Control).show_at(ui, body.rect, |ui, _| {
                    Row::new().fill_width().align(RowAlign::End).show(ui, |ui, _| {
                        Text::new(label).role(TypeRole::Caption).shade(Shade::Faint).show(ui);
                    });
                });
            }
        })
        .output;
    if !reference && !cinema {
        // The canvas reports every press its tool region receives as a background press; a hosted
        // Selection or Type tool lets go of the layers itself on a click on empty picture (its
        // press and release), so only a press nothing but the background took is handled here.
        let tool_has_it = hosted.is_some() && app.ui.tool != crate::state::Tool::Hand;
        if background && !armed && !tool_has_it && !selecting {
            crate::panels::graphics::deselect_on_monitor(app);
        }
        if which == Which::Program && !armed {
            crate::panels::masks::pen_events(app);
            crate::panels::graphics::finish(app);
        }
        if source_double_click {
            app.ui.status = name.to_owned();
        }
        if mv.show_guides && guides != shown_guides {
            for guide in &mut guides {
                if guide.along == Axis::Y {
                    guide.position /= aspect;
                }
            }
            monitor_view::view_mut(app, which).guides = monitor_view::app_guides(&guides);
        }
        if !force_fit {
            if let Some(view) = hosted.and_then(|response| response.view).or(output.view) {
                held = held.took(view);
            }
            runtime_mut(app, which).view = held;
            let view = held.view();
            let pan = view.map_vec(doc.center() - view.center);
            let saved = monitor_view::view_mut(app, which);
            saved.zoom = (!held.is_fit()).then_some(held.device_zoom() as f32);
            saved.pan = [pan.x, pan.y];
        }
    }
    if armed {
        app.eyedropper.focus = false;
        crate::panels::eyedropper::finish(app);
    }
}

fn reference_bar(app: &mut HopeCutApp, ui: &mut egui::Ui, rate: hopecut_pro_time::FrameRate, drop_frame: bool, display: TimeDisplay) {
    use webyt::ui::bars::{Bar, BarKind};
    use webyt::ui::buttons::Button;

    let reference = Tick(app.ui.program.compare_ref.unwrap_or(app.session.playhead().0));
    let tc = format_time(reference, rate, drop_frame, display, 48_000);
    // Production's bar: the reference time at the start, then previous, next and Set as small filled buttons at the end.
    let filled = webyt::ui::buttons::FILLED;
    let app = std::cell::RefCell::new(app);
    Bar::new(tl!("Reference"), BarKind::Status)
        .trailing(|ui, _| {
            if Button::new("◀").variant(filled).tooltip(tl!("Reference: previous frame")).automation_key("program.compare.prev").show(ui).clicked() {
                app.borrow_mut().ui.program.compare_ref = Some((reference - rate.frame_duration()).max(Tick::ZERO).0);
            }
            if Button::new("▶").variant(filled).tooltip(tl!("Reference: next frame")).automation_key("program.compare.next").show(ui).clicked() {
                app.borrow_mut().ui.program.compare_ref = Some((reference + rate.frame_duration()).0);
            }
            let set = Button::new(tl!("Set"))
                .variant(filled)
                .tooltip(tl!("Set the reference to the playhead"))
                .automation_key("program.compare.set")
                .show(ui)
                .clicked();
            if set {
                let mut app = app.borrow_mut();
                if let Some(Err(error)) = monitor_view::route(&mut app, ui.ctx(), "view.compare.setReference", &json!({"monitor": "program"})) {
                    app.ui.status = error;
                }
            }
        })
        .show(ui, |ui, _| {
            Text::new(tlf!("Reference  {tc}", tc)).role(TypeRole::Caption).shade(Shade::Faint).show(ui);
        });
}

/// The monitor's settings as drawn: cinema mode shows the finished picture, and the saved settings
/// are back when it ends.
fn shown_view(saved: &crate::state::MonitorView, cinema: bool) -> crate::state::MonitorView {
    let mut mv = saved.clone();
    if cinema {
        mv.display = DisplayMode::Composite;
        mv.multicam = false;
        mv.safe_margins = false;
        mv.center_grid = false;
        mv.transparency_grid = false;
        mv.zoom = None;
        mv.show_rulers = false;
    }
    mv
}

/// The Source panel's menu rows: `source.open {item}` per history entry, `source.close` and
/// `source.closeAll`, the two Close rows together after the clips as production listed them. The clip's Close is keyed
/// `closeClip`: a host row keyed `close` stands for Close Panel and the dock lifts it into the closing rows.
pub fn source_panel_rows(app: &HopeCutApp) -> Vec<webyt_ui::menu::PanelRow> {
    use webyt::keymap::CommandRef;
    use webyt_ui::menu::PanelRow;

    let mut rows: Vec<_> = app
        .session
        .state
        .source_history
        .iter()
        .filter(|id| app.session.project.item(**id).is_some())
        .map(|id| {
            PanelRow::keyed(format!("recent.{}", id.0), PanelRow::Command(CommandRef::with_params("source.open", json!({"item": id.0, "ifDifferent": true}))))
        })
        .collect();
    if !rows.is_empty() {
        rows.push(PanelRow::Separator);
    }
    rows.push(PanelRow::keyed("closeClip", PanelRow::Command(CommandRef::new("source.close"))));
    rows.push(PanelRow::keyed("closeAll", PanelRow::Command(CommandRef::new("source.closeAll"))));
    rows
}

/// The In/Out draft in progress on a monitor.
pub fn range_draft(app: &HopeCutApp, which: Which) -> Option<hopecut_pro_time::TimeRange> {
    let item = match which {
        Which::Source => app.session.state.source_item,
        Which::Program => app.session.state.active_sequence,
    }?;
    runtime(app, which).range.filter(|draft| draft.item == item.0 && draft.revision == app.session.revision).map(|draft| draft.preview)
}

pub(crate) fn empty_monitor(ui: &mut egui::Ui, rect: Rect, text: &str) {
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    super::empty_state(text.to_owned()).show(&mut child);
}

pub fn show(app: &mut HopeCutApp, ui: &mut egui::Ui, rect: Rect, which: Which) {
    // The voice-over countdown and recording badge stand at the top of the Program monitor, as production's.
    if which == Which::Program {
        super::voiceover::overlay(app, ui, rect);
    }
    let cinema = app.ui.fullscreen_program && which == Which::Program;
    let show_transport = monitor_view::view(app, which).show_transport;
    // the Source monitor's time ruler starts at `origin` (a subclip restricted to its range)
    let mut origin = Tick::ZERO;
    let (target, frame_size, rate, time, duration, drop_frame, mark_in, mark_out, name) = match which {
        Which::Program => {
            let Some(seq_id) = app.session.state.active_sequence else {
                empty_monitor(ui, rect, tl!("(no sequences)"));
                return;
            };
            // A damaged project can name an active sequence that no longer exists.
            let Some(q) = app.session.active_sequence() else {
                empty_monitor(ui, rect, tl!("(no sequences)"));
                return;
            };
            (
                Target::Sequence(seq_id),
                (q.settings.width, q.settings.height),
                q.settings.frame_rate,
                app.session.playhead(),
                q.duration(),
                q.settings.drop_frame,
                q.mark_in,
                q.mark_out,
                app.session.project.item(seq_id).map(|i| i.name.clone()).unwrap_or_default(),
            )
        }
        Which::Source => {
            let Some(item) = app.session.state.source_item else {
                empty_monitor(ui, rect, tl!("(no clips)"));
                return;
            };
            let Some(pi) = app.session.project.item(item) else { return };
            let Some(view) = hopecut_pro_engine::clip_ops::source_view(&app.session, item) else { return };
            // a subclip shows its parent media's frames
            let size = match app.session.project.item(view.media).map(|i| &i.kind) {
                Some(ItemKind::Media(m)) => m.info.video.as_ref().map(|v| (v.width, v.height)).unwrap_or((0, 0)),
                Some(ItemKind::Sequence(s)) => (s.settings.width, s.settings.height),
                _ => (1920, 1080),
            };
            let mut view = view;
            if let Some(range) = range_draft(app, which) {
                view.mark_in = Some(range.start);
                view.mark_out = Some(Tick(range.end().0.saturating_sub(view.rate.frame_duration().0)).max(view.start));
            }
            origin = view.start;
            (Target::Item(item), size, view.rate, app.session.state.source_playhead, view.end, false, view.mark_in, view.mark_out, pi.name.clone())
        }
    };
    // both monitors show time in the active sequence's Display Format
    let time_display = app.session.active_sequence().map(|q| q.settings.display).unwrap_or_default();
    // Display implicit full-clip marks without writing them into the project on open.
    let draft = range_draft(app, which);
    let (mark_in, mark_out) = if which == Which::Source {
        (
            Some(draft.map(|r| r.start).unwrap_or(mark_in.unwrap_or(origin))),
            Some(
                draft
                    .map(|r| Tick(r.end().0.saturating_sub(rate.frame_duration().0)))
                    .unwrap_or_else(|| mark_out.unwrap_or_else(|| (duration - rate.frame_duration()).max(origin))),
            ),
        )
    } else {
        (
            mark_in.map(|m| draft.map(|r| r.start).unwrap_or(m)),
            mark_out.map(|m| draft.map(|r| Tick(r.end().0.saturating_sub(rate.frame_duration().0))).unwrap_or(m)),
        )
    };
    let strip = crate::panels::monitor_time::StripCtx {
        origin,
        end: duration,
        time,
        rate,
        format: webyt::timeline::TimeFormat::timecode(rate).drop_frame(drop_frame).display(time_display),
        mark_in,
        mark_out,
    };
    let data = PictureContent { which, target, frame_size, rate, time, duration, drop_frame, time_display, name: &name, strip, cinema };
    if cinema {
        picture_content(app, ui, rect, &data);
    } else {
        let app = std::cell::RefCell::new(app);
        Stack::new()
            .fill()
            .footer(|ui, _| {
                let mut app = app.borrow_mut();
                crate::panels::monitor_controls::controls(&mut app, ui, which, &strip);
                // The strip stands in from the panel's sides as the controls bar's content does, as production's.
                Stack::new()
                    .fill_width()
                    .pad(webyt::ui::contract::Pad::Regular)
                    .pad_edges(webyt::ui::contract::PadEdges::Inline)
                    .show(ui, |ui, _| crate::panels::monitor_time::strip(&mut app, ui, which, &strip));
                if show_transport {
                    crate::panels::monitor_transport::row(&mut app, ui, which);
                }
            })
            .show_at(ui, rect, |ui, body| {
                // The picture stands clear of the timecode row under it.
                let mut area = body.rect;
                area.max.y -= webyt::ui::runtime::env::Env::of(ui).tokens.tokens().space.gap.row.min(area.height());
                picture_content(&mut app.borrow_mut(), ui, area, &data);
            });
    }
}

#[derive(Clone, Copy)]
struct PictureContent<'a> {
    which: Which,
    target: Target,
    frame_size: (u32, u32),
    rate: hopecut_pro_time::FrameRate,
    time: Tick,
    duration: Tick,
    drop_frame: bool,
    time_display: TimeDisplay,
    name: &'a str,
    strip: crate::panels::monitor_time::StripCtx,
    cinema: bool,
}

fn picture_content(app: &mut HopeCutApp, ui: &mut egui::Ui, area: Rect, data: &PictureContent<'_>) {
    use webyt::ui::contract::Gap;
    use webyt::ui::layout_components::Row;

    let mv = shown_view(monitor_view::view(app, data.which), data.cinema);
    let multicam = !data.cinema && data.which == Which::Program && mv.multicam;
    if !multicam {
        picture_video(app, ui, area, data);
        return;
    }
    let preview = app.session.state.multicam_view.show_preview;
    // The grid and the preview are two equal cells the area's height, a tight gap apart, as production's.
    let app = std::cell::RefCell::new(app);
    Row::new().fill().gap(Gap::Tight).show_at(ui, area, |ui, _| {
        Stack::new().fill().show(ui, |ui, _| crate::panels::multicam::grid(&mut app.borrow_mut(), ui));
        if preview {
            Stack::new().fill().show(ui, |ui, body| picture_video(&mut app.borrow_mut(), ui, body.rect, data));
        }
    });
}

fn picture_video(app: &mut HopeCutApp, ui: &mut egui::Ui, video_area: Rect, data: &PictureContent<'_>) {
    let PictureContent { which, target, frame_size, rate, time, duration, drop_frame, time_display, name, strip, cinema } = *data;
    let prefix = if which == Which::Program { "program" } else { "source" };
    let ctx = ui.ctx().clone();
    if !webyt::ui::runtime::measure::effect(&ctx, "monitor picture") {
        return;
    }
    let mv = shown_view(monitor_view::view(app, which), cinema);
    let display = mv.display_mode().unwrap_or(DisplayMode::Composite);
    let has_video = frame_size.0 > 0 && frame_size.1 > 0;
    // Source waveform modes: Audio Waveform (or an audio-only clip) and the video/waveform split.
    let source_item = if which == Which::Source { app.session.state.source_item } else { None };
    let wave_only = source_item.is_some() && (!has_video || display == DisplayMode::AudioWaveform);
    let (video_area, wave_area) = if wave_only {
        (video_area, Some(video_area))
    } else if source_item.is_some() && display == DisplayMode::VideoAndWaveform {
        let (video, wave) = video_area.split_top_bottom_at_fraction(0.62);
        (video, Some(wave))
    } else {
        (video_area, None)
    };
    if let Some(wa) = wave_area {
        Stack::new().fill().show_at(ui, wa, |ui, _| crate::panels::monitor_time::waveform(app, ui, which, &strip));
    }
    let show_picture = has_video && !wave_only;
    let compare = !cinema && which == Which::Program && show_picture && display == DisplayMode::Comparison;
    if !show_picture {
        return;
    }
    if compare {
        use webyt::ui::contract::Gap;
        use webyt::ui::layout_components::Row;
        let app = std::cell::RefCell::new(app);
        Stack::new()
            .fill()
            // One bar under both pictures, as production's.
            .footer(|ui, _| reference_bar(&mut app.borrow_mut(), ui, rate, drop_frame, time_display))
            .show_at(ui, video_area, |ui, body| {
                if !webyt::ui::runtime::measure::effect(ui.ctx(), "comparison frame request") {
                    return;
                }
                let request = FrameRequest { target, rate, time, duration, prefix, compare: true };
                let current = shown_view(monitor_view::view(&app.borrow(), which), cinema);
                let prepared = prepare_picture(&mut app.borrow_mut(), &ctx, which, &current, &request);
                // Two equal cells the body's height, a tight gap apart, as production's: each picture fits its cell.
                Row::new().fill().gap(Gap::Tight).show_at(ui, body.rect, |ui, _| {
                    for (texture, reference) in [(prepared.reference, true), (prepared.shown, false)] {
                        Stack::new().fill().show(ui, |ui, body| {
                            let pass = PicturePass { area: body.rect, which, mv: &current, frame: frame_size, texture, reference, cinema: false, name };
                            picture_canvas(&mut app.borrow_mut(), ui, pass);
                        });
                    }
                });
            });
    } else {
        let request = FrameRequest { target, rate, time, duration, prefix, compare: false };
        let prepared = prepare_picture(app, &ctx, which, &mv, &request);
        picture_canvas(app, ui, PicturePass { area: video_area, which, mv: &mv, frame: frame_size, texture: prepared.shown, reference: false, cinema, name });
    }
}

const ASKED_KEYS: usize = 64;

/// Note that the monitor `prefix` asks for `key`, and return the frames it asked for on the passes
/// before, newest first: the stand-ins for `key` while it renders.
///
/// A value that is dragged asks for a new revision on every pass, and a scrub for a new frame, so
/// the frame asked for is never the one that is ready; the one asked for a pass earlier usually
/// is, and showing it keeps the picture one pass behind the mouse instead of frozen until the
/// mouse rests. Playback has its own schedule and remembers nothing (what was on screen before
/// Play is no stand-in for where it stopped).
pub(crate) fn asked_before(app: &mut HopeCutApp, prefix: &str, key: FrameKey, playing: bool) -> Vec<FrameKey> {
    let asked = app.monitor_asked.entry(prefix.to_string()).or_default();
    if playing {
        asked.clear();
        return Vec::new();
    }
    // another sequence or clip: its pictures are not this one's
    asked.retain(|k| k.target == key.target && *k != key);
    let before: Vec<FrameKey> = asked.iter().rev().copied().collect();
    asked.push_back(key);
    while asked.len() > ASKED_KEYS {
        asked.pop_front();
    }
    before
}

/// 1 when playing forward, -1 backward.
fn play_direction(speed: f64) -> i64 {
    if speed < 0.0 { -1 } else { 1 }
}

/// While playing, a frame to show when the one due is not ready at the project's revision: the
/// same frame (or one just played) rendered for one of the last few revisions (#1673).
fn playing_recent(app: &HopeCutApp, key: FrameKey, dir: Option<i64>) -> Option<FrameKey> {
    dir.and_then(|dir| app.frames.recent(key, dir, crate::frames::PLAYING_RECENT_BACK, crate::frames::PLAYING_REVISION_LAG))
}

/// A monitor texture from the CPU frame path: the exact frame, else the nearest cached one before
/// it, else the newest ready one of `asked` (see [`asked_before`]), else `recent` (while playing),
/// with the display mode's channel mapping. Returns the texture and the frame it shows. The monitor
/// itself calls [`cpu_texture_as`] with the GPU path's look-back while playing.
pub(crate) fn cpu_texture(
    app: &mut HopeCutApp,
    ctx: &egui::Context,
    name: &str,
    key: FrameKey,
    asked: &[FrameKey],
    recent: Option<FrameKey>,
    mode: DisplayMode,
) -> (Option<egui::TextureId>, Option<FrameKey>) {
    cpu_texture_as(app, ctx, name, key, asked, recent, mode, false, crate::frames::Lookback::backward(6))
}

/// [`cpu_texture`], looking back `back` frames (in the play direction) instead of six earlier
/// ones, and keeping the frame's alpha when `alpha` is set (the Transparency Grid).
#[allow(clippy::too_many_arguments)]
fn cpu_texture_as(
    app: &mut HopeCutApp,
    ctx: &egui::Context,
    name: &str,
    key: FrameKey,
    asked: &[FrameKey],
    recent: Option<FrameKey>,
    mode: DisplayMode,
    alpha: bool,
    back: crate::frames::Lookback,
) -> (Option<egui::TextureId>, Option<FrameKey>) {
    let found = app
        .frames
        .get(&key)
        .map(|img| (key, img))
        .or_else(|| back.frames_before(key.frame).map(|frame| FrameKey { frame, ..key }).find_map(|k| app.frames.get(&k).map(|img| (k, img))))
        .or_else(|| asked.iter().find_map(|k| app.frames.get(k).map(|img| (*k, img))))
        .or_else(|| recent.and_then(|k| app.frames.get(&k).map(|img| (k, img))));
    match found {
        Some((k, img)) => {
            let tex = if mode.is_channel() {
                app.texture_for_mapped(ctx, name, k, &img, |i| monitor_view::channel_view(i, mode))
            } else if alpha {
                app.texture_with_alpha(ctx, name, k, &img)
            } else {
                app.texture_for(ctx, name, k, &img)
            };
            (Some(tex), Some(k))
        }
        None => (app.texture_existing(name).map(|(id, _)| id), app.texture_key(name)),
    }
}

pub fn quantize_scale(s: f32) -> f32 {
    // Buckets keep the cache effective while resizing the panel.
    let buckets = [1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0];
    *buckets.iter().find(|b| **b >= s - 1e-4).unwrap_or(&1.0)
}

pub fn fit(area: Rect, w: f32, h: f32) -> Rect {
    let s = (area.width() / w).min(area.height() / h);
    Rect::from_center_size(area.center(), vec2(w * s, h * s))
}
