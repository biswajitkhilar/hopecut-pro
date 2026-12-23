//! Downloadable local AI packages for Preferences. Register new model families here.
//! The UI uses the same identifiers, sizes and installation checks as the editing tools.
use crate::{Job, Session, masks, narration, transcript};
use hopecut_pro_roto::catalog as roto;
use hopecut_pro_tts::catalog as voices;
use std::sync::atomic::Ordering;

#[derive(Clone, Debug)]
pub struct Model {
    pub id: &'static str,
    pub name: &'static str,
    pub source: &'static str,
    pub license: &'static str,
    pub bytes: u64,
    pub installed: bool,
    pub supported: bool,
    pub command: &'static str,
}

impl Model {
    /// Start the registered transfer without blocking the editor or starting an edit.
    pub fn download(&self, session: &mut Session) -> crate::Result<serde_json::Value> {
        let mut params = serde_json::json!({"wait": false});
        if self.command == "transcript.downloadModel" {
            params["model"] = serde_json::json!(self.id);
        }
        session.execute(self.command, params)
    }
}

pub fn roto_installed() -> bool {
    transcript::models_dir().as_deref().is_some_and(roto::installed)
}

/// Only checks file metadata. Downloads retain their own integrity and licence checks.
pub fn catalogue() -> Vec<Model> {
    let root = transcript::models_dir();
    let dir = root.as_deref();
    let mut rows = vec![Model {
        id: roto::PACKAGE_ID,
        name: roto::PACKAGE_NAME,
        source: roto::SOURCE,
        license: roto::LICENSE,
        bytes: roto::size(),
        installed: dir.is_some_and(roto::installed),
        supported: masks::roto_available(),
        command: "roto.download",
    }];
    rows.extend(webyt_asr::transcribe::models::catalogue().iter().map(|model| Model {
        id: model.id,
        name: model.name,
        source: model.source,
        license: model.license,
        bytes: model.size(),
        installed: dir.is_some_and(|path| transcript::present_in(path, model).1),
        supported: cfg!(feature = "speech-download"),
        command: "transcript.downloadModel",
    }));
    rows.push(Model {
        id: voices::PACKAGE_ID,
        name: voices::PACKAGE_NAME,
        source: voices::SOURCE,
        license: voices::LICENSE,
        bytes: voices::size(),
        installed: dir.is_some_and(voices::installed),
        supported: narration::natural_voices_available(),
        command: "tts.downloadVoices",
    });
    rows
}

/// Transfers are session jobs so reopening Preferences or switching panels retains progress.
pub fn latest<'a>(session: &'a Session, id: &str) -> Option<&'a Job> {
    session.jobs.iter().rev().find(|job| job.model_download == Some(id))
}

pub(crate) fn downloading(session: &Session, id: &str) -> bool {
    latest(session, id).is_some_and(|job| !job.progress.finished.load(Ordering::Acquire))
}
