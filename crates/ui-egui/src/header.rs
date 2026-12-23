//! Window chrome in three independent rows: identity and captions, menus, then modes and tools.

use webyt::behavior::{DisplayOrder, IconId, ItemSource, SelectionChange};
use webyt::menu::MenuBarUi;
use webyt::ui::bars::{Bar, BarKind};
use webyt::ui::buttons::IconButton;
use webyt::ui::contract::{BodyCx, CollectionEvent, PopupKind, Props as _, Show as _, ShowCollection as _, ShowContainer as _, Sizing, clicked};
use webyt::ui::display::{Picture, PictureSize, Text};
use webyt::ui::layout_components::Row;
use webyt::ui::list::ThumbSize;
use webyt::ui::patterns::dock::{SwitcherActions, SwitcherKind, WorkspaceSwitcher};
use webyt::ui::runtime::commands::CommandRef;
use webyt::ui::runtime::env::with_env;
use webyt::ui::shell::{Title, TitleBar, TitleCentre};
use webyt::ui::style::{GlyphRole, SurfaceKind, TypeRole};
use webyt::ui::tabs::{Tab, TabKind, TabStrip, TextTabLook};

use crate::HopeCutApp;
use crate::state::Mode;

/// The modes in tab order; a tab's key is its index here. Home is a separate command.
const MODES: [Mode; 4] = [Mode::Import, Mode::Edit, Mode::Color, Mode::Export];

/// The mode tabs' source: every mode, in order, keyed by its place in [`MODES`]. With no project open the tabs show,
/// disabled: each page is an open project's.
struct ModeTabs {
    project_open: bool,
}

impl DisplayOrder<usize> for ModeTabs {
    fn len(&self) -> usize {
        MODES.len()
    }

    fn key(&self, at: usize) -> usize {
        at
    }

    fn enabled(&self, _: usize) -> bool {
        self.project_open
    }
}

impl ItemSource<usize> for ModeTabs {}

/// The workspace commands of the switcher's list, after the workspaces themselves. The ids are the
/// automation keys' tails as well (`header.workspaces.<action>`).
const WORKSPACE_ACTIONS: [&str; 4] = ["reset", "saveChanges", "saveAs", "edit"];

/// The mode a tab names, as its automation key's tail.
fn mode_key(mode: Mode) -> &'static str {
    match mode {
        Mode::Home => "home",
        Mode::Import => "import",
        Mode::Edit => "edit",
        Mode::Color => "color",
        Mode::Export => "export",
    }
}

/// The picture widget caches the decoded app icon at the window's display scale.
fn brand(ui: &mut egui::Ui) {
    Picture::new("", 0x4843_5052_4f48_4452, || {
        let bytes = include_bytes!("../../../assets/app-icon/hopecut-pro-48.png");
        let Ok(icon) = image::load_from_memory(bytes) else {
            return egui::ColorImage::filled([1, 1], egui::Color32::TRANSPARENT);
        };
        let rgba = icon.into_rgba8();
        egui::ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], rgba.as_raw())
    })
    .extent(PictureSize::Thumb(ThumbSize::Custom(22.into())))
    .show(ui);
    Text::new(crate::os_window::name()).role(TypeRole::BodyStrong).automation_key("header.brand").show(ui);
}

pub fn show(app: &mut HopeCutApp, ui: &mut egui::Ui, _cx: &mut BodyCx<'_>) {
    let title = app.document_title();
    let title = if !app.project_open() && title == crate::os_window::name() { String::new() } else { title };
    let bar = TitleBar::new().surface(SurfaceKind::Raised).title_when_native().title_centre(TitleCentre::Gap).show_titled(
        ui,
        Title::new(title),
        |ui, _| brand(ui),
        |_, _| {},
    );
    // Keep the normal unsaved-project prompt on close.
    if bar.close_requested {
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

pub fn menus(app: &HopeCutApp, ui: &mut egui::Ui) {
    MenuBarUi::new(&app.menu_bar).show(ui);
}

pub fn modes(app: &mut HopeCutApp, ui: &mut egui::Ui) {
    let project_open = app.project_open();
    let active = app.ui.mode;
    let mut selection = None;
    Bar::new(tl!("Mode"), BarKind::Tool).trailing(|ui, _| tools(app, ui, project_open)).show(ui, |ui, _| selection = mode_tabs(ui, active, project_open));
    if let Some(mode) = selection {
        // Use the regular mode switch so Export stops the transports before previewing.
        app.set_mode(mode);
    }
}

fn mode_tabs(ui: &mut egui::Ui, active: Mode, project_open: bool) -> Option<Mode> {
    let current = MODES.iter().position(|mode| *mode == active);
    let mut strip = TabStrip::new(tl!("Mode").to_string()).kind(TabKind::Text).sizing(Sizing::Content);
    // On Home no tab is the shown one.
    if let Some(current) = current {
        strip = strip.shown(current);
    }
    let tabs = with_env(
        ui,
        |overrides| {
            overrides.values.set(TextTabLook::Mode);
        },
        |ui| {
            strip.show_items(ui, &ModeTabs { project_open }, &mut |at, _| {
                let mode = MODES[*at];
                let label = match mode {
                    Mode::Home => tl!("Home"),
                    Mode::Import => tl!("Import"),
                    Mode::Edit => tl!("Edit"),
                    Mode::Color => tl!("Color"),
                    Mode::Export => tl!("Export"),
                };
                let tab = Tab::new(label.to_string()).automation_key(format!("header.mode.{}", mode_key(mode)));
                if project_open { tab } else { tab.enabled(false).tooltip(needs_project(label)) }
            })
        },
    );
    let double_clicked = tabs.response.activation_clicks == 2;
    let mut selected = None;
    for event in tabs.response.events {
        if let CollectionEvent::Selection { change: SelectionChange::Set(keys), .. } = event
            && project_open
            && let Some(at) = keys.into_iter().last()
        {
            selected = MODES.get(at).copied();
        }
    }
    // Double-clicking a mode tab toggles the native window's maximized state, matching
    // the title-bar maximize control while leaving a single click's mode switch intact.
    if double_clicked {
        let maximized = ui.ctx().input(|i| i.viewport().maximized.unwrap_or(false));
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
    }
    selected
}

fn tools(app: &mut HopeCutApp, ui: &mut egui::Ui, project_open: bool) {
    let home = app.ui.mode == Mode::Home;
    let house = IconButton::new(IconId::new("home"))
        .label(tl!("Home").to_string())
        .tooltip(tl!("Home").to_string())
        .selected(home)
        .glyphs(GlyphRole::Header)
        .automation_key("header.home")
        .show(ui);
    if clicked(&house) {
        app.ui.mode = Mode::Home;
    }
    let ctx = ui.ctx().clone();
    let rows: Vec<CommandRef> = WORKSPACE_ACTIONS.iter().map(|action| CommandRef::new(format!("window.workspace.{action}"))).collect();
    // The workspace lays out the editor's panels; picked on Home, it is the layout the editor opens in.
    let switched = WorkspaceSwitcher::new(&app.workspaces)
        // The name with the workspaces glyph after it, one face that opens the list.
        .kind(SwitcherKind::CapsMark)
        // The header's list shows Reset, Save Changes, Save as New and Edit under the names.
        .actions(SwitcherActions::Inline)
        .commands(rows)
        .automation_keys("header.workspaceName", "header.workspaces")
        .show(ui)
        .switched;
    if let Some(name) = switched {
        app.set_workspace(&name);
    }
    // Appearance Mode: click for the next one (Auto, Light, Dark); the icon shows the current one.
    // The mode the theme selection shows, which a theme picked from any surface sets, not the saved preference.
    let (icon, mode) = match app.theme.shown().mode {
        Some(webyt::theme::ModeChoice::System) => ("monitor", tl!("Sync with system")),
        Some(webyt::theme::ModeChoice::Light) => ("sun", tl!("Light")),
        _ => ("moon", tl!("Dark")),
    };
    let tip = format!("{}: {mode}", tl!("Appearance Mode"));
    let appearance = IconButton::new(IconId::new(icon)).label(tip.clone()).tooltip(tip).glyphs(GlyphRole::Header).automation_key("header.appearance").show(ui);
    let _ = webyt::ui::menu::Menu::context(tl!("Appearance Mode"), &appearance).show(ui, |ui, _| crate::panels::settings::appearance_context_menu(app, ui));
    if clicked(&appearance) {
        crate::panels::settings::cycle_appearance(app, &ctx);
    }
    // Preserve the four mode tabs and Home when the window gets narrow.
    Row::new().fit_rank(1).show(ui, |ui, _| quick_actions(app, ui, project_open));
    let full = IconButton::new(IconId::new("maximize_2"))
        .label(tl!("Full screen").to_string())
        .tooltip(tl!("Full screen").to_string())
        .glyphs(GlyphRole::Header)
        .automation_key("header.fullscreen")
        .show(ui);
    if clicked(&full) {
        let fullscreen = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!fullscreen));
    }
}

/// The tooltip of a control that acts on a project while none is open.
fn needs_project(name: &str) -> String {
    tlf!("{name}: open or create a project first", name = name)
}

/// The quick actions: Quick Export, Progress, Search and Volume. With no project open, Quick Export, Search and Volume
/// show disabled and say why, and Progress shows only while a job runs.
fn quick_actions(app: &mut HopeCutApp, ui: &mut egui::Ui, project_open: bool) {
    let tip = |name: &str| if project_open { name.to_string() } else { needs_project(name) };
    // The button shows the on look while its popover is open.
    let quick_open = app.ui.export.quick_open && project_open;
    let quick = IconButton::new(IconId::new("export"))
        .label(tl!("Quick Export").to_string())
        .tooltip(tip(tl!("Quick Export")))
        .enabled(project_open)
        .popup(PopupKind::Dialog)
        .expanded(quick_open)
        .selected(quick_open)
        .glyphs(GlyphRole::Header)
        .automation_key("header.quickExport")
        .show(ui);
    if project_open {
        crate::panels::export_mode::quick_export(app, ui, &quick);
    }
    if project_open || app.background_job_running() {
        progress_button(app, ui);
    }
    let search = IconButton::new(IconId::new("search"))
        .label(tl!("Search").to_string())
        .tooltip(tip(tl!("Search")))
        .enabled(project_open)
        .glyphs(GlyphRole::Header)
        .automation_key("header.search")
        .show(ui);
    if project_open && clicked(&search) {
        // The Effects panel is the editor's: from Home or another page, the editor shows it.
        app.set_mode(Mode::Edit);
        app.show_panel(crate::dock::PanelKind::Effects);
    }
    let volume = IconButton::new(IconId::new("volume"))
        .label(tl!("Volume").to_string())
        .tooltip(tip(tl!("Volume")))
        .enabled(project_open)
        .glyphs(GlyphRole::Header)
        .automation_key("header.volume")
        .show(ui);
    if project_open && clicked(&volume) {
        app.ui.status = tl!("Master volume: use the Audio Track Mixer").into();
    }
}

/// Progress: the Export page, where the queue's jobs show.
fn progress_button(app: &mut HopeCutApp, ui: &mut egui::Ui) {
    let progress = IconButton::new(IconId::new("bell"))
        .label(tl!("Progress").to_string())
        .tooltip(tl!("Progress").to_string())
        .glyphs(GlyphRole::Header)
        .automation_key("header.notifications")
        .show(ui);
    if clicked(&progress) {
        app.set_mode(Mode::Export);
    }
}
