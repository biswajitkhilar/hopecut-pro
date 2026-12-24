//! Local model manager. Downloads belong to the session and outlive this dialog.
use super::{SettingsModel, mb, text_line};
use egui::Ui;
use hopecut_pro_engine::ai_models::ModelState;
use hopecut_pro_engine::ai_models::{self, Model};
use serde_json::json;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

type Results = std::collections::HashMap<&'static str, ModelState>;
use std::time::Duration;
use webyt::ui::buttons::Button;
use webyt::ui::contract::{Props as _, Show as _, ShowContainer as _};
use webyt::ui::display::{Progress, Text};
use webyt::ui::layout_components::Row;
use webyt::ui::style::TypeRole;

#[derive(Clone, Debug, Default)]
pub(super) struct Page {
    models: Vec<Model>,
    verified: Results,
    checking: Option<Arc<Mutex<Option<Results>>>>,
    refresh_at: f64,
    error: Option<(&'static str, String)>,
}

impl SettingsModel<'_> {
    pub(super) fn ai_models(&mut self, ui: &mut Ui) -> bool {
        let now = ui.ctx().input(|input| input.time);
        // File metadata is refreshed only while this page is visible. Job progress is live.
        if self.draft.ai.models.is_empty() || now >= self.draft.ai.refresh_at {
            self.draft.ai.models = ai_models::catalogue();
            self.draft.ai.refresh_at = now + 1.0;
        }
        text_line(ui, tl!("Download once to use these models on this computer. Downloads continue when you close Preferences."));
        let page = &mut self.draft.ai;
        let ready = page.checking.as_ref().and_then(|pending| pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take());
        if let Some(results) = ready {
            page.verified = results;
            page.checking = None;
        }
        let downloading =
            page.models.iter().any(|m| ai_models::latest(&self.app.session, m.id).is_some_and(|job| !job.progress.finished.load(Ordering::Acquire)));
        let label = if page.checking.is_some() { tl!("Checking model files…") } else { tl!("Check for model updates") };
        if Button::new(label).enabled(page.checking.is_none() && !downloading).automation_key("settings.ai.checkUpdates").show(ui).clicked() {
            let models = page.models.clone();
            let pending = Arc::new(Mutex::new(None));
            let output = pending.clone();
            let ctx = ui.ctx().clone();
            match std::thread::Builder::new().name("model-check".into()).spawn(move || {
                let results = models.iter().map(|m| (m.id, m.check_update())).collect();
                *output.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(results);
                ctx.request_repaint();
            }) {
                Ok(_) => {
                    page.checking = Some(pending);
                    page.error = None;
                }
                Err(e) => page.error = Some(("", e.to_string())),
            }
        }
        text_line(ui, tl!("Checks installed files against the model versions included with this HopeCUT Pro release."));
        if let Some(("", message)) = &page.error {
            text_line(ui, message);
        }
        let models = std::mem::take(&mut self.draft.ai.models);
        for model in &models {
            self.model_row(ui, model);
        }
        self.draft.ai.models = models;
        ui.ctx().request_repaint_after(Duration::from_secs(1));
        false
    }

    fn model_row(&mut self, ui: &mut Ui, model: &Model) {
        let id = model.id;
        let state = self.draft.ai.verified.get(id).copied();
        let job = ai_models::latest(&self.app.session, id);
        let running = job.filter(|job| !job.progress.finished.load(Ordering::Acquire));
        let stopped = job.is_some_and(|job| job.progress.cancel.load(Ordering::Relaxed));
        let failed = job.is_some_and(|j| running.is_none() && j.progress.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some());
        let repair = state == Some(ModelState::UpdateOrRepair) || (model.installed && state != Some(ModelState::Current) && (failed || stopped));
        let error = self.draft.ai.error.as_ref().filter(|(key, _)| *key == id).map(|(_, e)| e.clone()).or_else(|| {
            job.filter(|_| running.is_none() && !stopped && (!model.installed || repair))
                .and_then(|j| j.progress.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone())
        });
        let key = format!("settings.ai.{id}");
        let heading = format!("{}  ·  {}", model.name, mb(model.bytes));
        Text::new(heading).role(TypeRole::BodyStrong).automation_key(format!("{key}.name")).show(ui);
        text_line(ui, model.source);
        text_line(ui, model.license);
        if let Some(job) = running {
            let job_id = job.id;
            let done = job.progress.done.load(Ordering::Relaxed);
            let total = job.progress.total.load(Ordering::Relaxed);
            let (progress, label) = if total == 0 {
                (Progress::indeterminate(), tl!("Checking files…").to_string())
            } else {
                let fraction = (done as f32 / total as f32).clamp(0.0, 1.0);
                (Progress::new(fraction), format!("{:.0}%  ·  {} / {}", fraction * 100.0, mb(done), mb(total)))
            };
            progress.automation_key(format!("{key}.progress")).show(ui);
            let mut cancel = false;
            Row::new().show(ui, |ui, _| {
                Text::new(label.clone()).show(ui);
                let action = if stopped { tl!("Stopping…") } else { tl!("Cancel") };
                cancel = Button::new(action).enabled(!stopped).automation_key(format!("{key}.cancel")).show(ui).clicked();
            });
            if cancel && let Err(e) = self.app.session.execute("jobs.cancel", json!({"job": job_id})) {
                self.draft.ai.error = Some((id, e.to_string()));
            }
            ui.ctx().request_repaint_after(Duration::from_millis(150));
        } else if state == Some(ModelState::Unreadable) {
            text_line(ui, tl!("Could not read the model files. Check folder access and try again."));
        } else if model.installed && !repair {
            let status = if state == Some(ModelState::Current) { tl!("Up to date") } else { tl!("Installed") };
            Text::new(status).automation_key(format!("{key}.installed")).show(ui);
        } else if !model.supported {
            Text::new(tl!("Unavailable in this build")).automation_key(format!("{key}.unavailable")).show(ui);
        } else {
            if let Some(message) = &error {
                text_line(ui, message);
            }
            let action = if repair {
                tl!("Update or repair")
            } else if error.is_some() || stopped {
                tl!("Retry")
            } else {
                tl!("Download")
            };
            if Button::new(action).enabled(self.draft.ai.checking.is_none()).automation_key(format!("{key}.download")).show(ui).clicked() {
                self.draft.ai.error = model.download(&mut self.app.session).err().map(|e| (id, e.to_string()));
                if self.draft.ai.error.is_none() {
                    self.draft.ai.verified.remove(id);
                }
                self.draft.ai.refresh_at = 0.0;
                ui.ctx().request_repaint();
            }
        }
    }
}
