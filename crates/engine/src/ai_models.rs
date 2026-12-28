//! Downloadable local AI packages for Preferences. Register new model families here.
//! The UI uses the same identifiers, sizes and installation checks as the editing tools.
use crate::{Job, Session, masks, narration, sam31_catalog as local, transcript};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelState {
    Missing,
    Current,
    UpdateOrRepair,
    Unreadable,
}

fn check_files(directory: &std::path::Path, files: &[(&str, u64, &str)]) -> ModelState {
    use ModelState::*;
    let mut present = false;
    let mut missing = false;
    for &(name, size, digest) in files {
        let path = directory.join(name);
        match std::fs::metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                missing = true;
                continue;
            }
            Err(_) => return Unreadable,
            Ok(m) if !m.is_file() => return Unreadable,
            Ok(m) if m.len() != size => return UpdateOrRepair,
            Ok(_) => present = true,
        }
        match webyt_asr::manifest::sha256_file(&path) {
            Err(_) => return Unreadable,
            Ok((len, hash)) if len != size || !hash.eq_ignore_ascii_case(digest) => return UpdateOrRepair,
            _ => {}
        }
    }
    if !present {
        Missing
    } else if missing {
        UpdateOrRepair
    } else {
        Current
    }
}

pub(crate) fn runtime_installed(root: &std::path::Path) -> bool {
    let dir = root.join("hq-runtime");
    dir.join("env/Scripts/python.exe").is_file()
        && std::fs::read_to_string(dir.join("ready")).is_ok_and(|s| s == webyt_asr::manifest::sha256_hex(include_bytes!("hq-requirements.txt")))
}

impl Model {
    /// Compare against the verified catalogue bundled with this release. Reads every byte
    /// of installed packages, so call from a worker, never from the display loop.
    pub fn check_update(&self) -> ModelState {
        let Some(root) = transcript::models_dir() else { return ModelState::Unreadable };
        if self.id == local::ID {
            let inspect =
                |dir: &std::path::Path, files: &[roto::ModelFile]| check_files(dir, &files.iter().map(|f| (f.name, f.size, f.sha256)).collect::<Vec<_>>());
            let dir = root.join(local::ID);
            return match (inspect(&dir, local::FILES), inspect(&dir.join("weights"), local::WEIGHTS)) {
                (ModelState::Unreadable, _) | (_, ModelState::Unreadable) => ModelState::Unreadable,
                (ModelState::Missing, ModelState::Missing) => ModelState::Missing,
                (ModelState::Current, ModelState::Current) if local::installed(&root) => ModelState::Current,
                _ => ModelState::UpdateOrRepair,
            };
        }
        let files: Vec<_> = match self.id {
            roto::PACKAGE_ID => roto::FILES.iter().map(|f| (f.name, f.size, f.sha256)).collect(),
            voices::PACKAGE_ID => voices::FILES.iter().map(|f| (f.name, f.size, f.sha256)).collect(),
            id if self.command == "roto.download" => {
                hopecut_pro_roto::advanced::PACKAGES.iter().filter(|m| m.id == id).flat_map(|m| m.files).map(|f| (f.name, f.size, f.sha256)).collect()
            }
            id => match webyt_asr::transcribe::models::find(id) {
                Some(m) => m.files.iter().map(|f| (f.name, f.size, f.sha256)).collect(),
                None => return ModelState::Unreadable,
            },
        };
        let status = check_files(&root.join(self.id), &files);
        if self.id == "hq-runtime" && status == ModelState::Current && !runtime_installed(&root) { ModelState::UpdateOrRepair } else { status }
    }

    /// Start the registered transfer without blocking the editor or starting an edit.
    pub fn download(&self, session: &mut Session) -> crate::Result<serde_json::Value> {
        let mut params = serde_json::json!({"wait": false});
        if self.command == "tts.downloadVoices" {
            params["verify"] = serde_json::json!(true);
        }
        if self.command == "transcript.downloadModel" || self.command == "roto.download" {
            params["model"] = serde_json::json!(self.id);
        }
        session.execute(self.command, params)
    }
}

pub fn roto_installed() -> bool {
    transcript::models_dir().as_deref().is_some_and(|root| if local::selected(root) { local::installed(root) } else { roto::installed(root) })
}

/// Active tracking model, independent of pending downloads.
pub fn tracking_model() -> &'static str {
    if transcript::models_dir().as_deref().is_some_and(local::selected) { local::ID } else { roto::PACKAGE_ID }
}

/// Preference for new SAM 3.1 tracking jobs. A running job keeps its own mode.
pub fn every_frame() -> bool {
    transcript::models_dir().as_deref().is_some_and(local::every_frame)
}

/// Only checks file metadata. Downloads retain their own integrity and licence checks.
pub fn catalogue() -> Vec<Model> {
    let root = transcript::models_dir();
    let dir = root.as_deref();
    let tracker = if local::SUPPORTED {
        Model {
            id: local::ID,
            name: local::NAME,
            source: local::SOURCE,
            license: local::LICENSE,
            bytes: local::size(),
            installed: dir.is_some_and(local::installed),
            supported: masks::roto_available(),
            command: "roto.download",
        }
    } else {
        Model {
            id: roto::PACKAGE_ID,
            name: roto::PACKAGE_NAME,
            source: roto::SOURCE,
            license: roto::LICENSE,
            bytes: roto::size(),
            installed: dir.is_some_and(roto::installed),
            supported: masks::roto_available(),
            command: "roto.download",
        }
    };
    let mut rows = vec![tracker];
    for pack in hopecut_pro_roto::advanced::PACKAGES {
        rows.push(Model {
            id: pack.id,
            name: pack.name,
            source: pack.source,
            license: if pack.id == "wan-video" {
                "Wan 2.1 and UMT5 · Local video · Windows x64 Vulkan · allow 8 GB of disk space"
            } else if pack.id == "hq-runtime" {
                "Installer only · Downloads Python and CPU libraries separately. Allow 4 GB of disk space."
            } else {
                "Apache-2.0"
            },
            bytes: pack.files.iter().map(|f| f.size).sum(),
            installed: dir.is_some_and(|d| {
                (pack.id != "hq-runtime" || runtime_installed(d))
                    && pack.files.iter().all(|f| d.join(pack.id).join(f.name).metadata().is_ok_and(|m| m.len() == f.size))
            }),
            supported: masks::roto_available(),
            command: "roto.download",
        });
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_tracking_download_matches_the_platform_default() {
        let trackers: Vec<_> = catalogue().into_iter().filter(|m| matches!(m.id, local::ID | roto::PACKAGE_ID)).map(|m| m.id).collect();
        assert_eq!(trackers, [local::DEFAULT_DOWNLOAD]);
        let root = tempfile::tempdir().unwrap();
        assert_eq!(local::selected(root.path()), local::SUPPORTED);
        std::fs::write(root.path().join("tracking-model"), roto::PACKAGE_ID).unwrap();
        std::fs::create_dir(root.path().join(local::ID)).unwrap();
        std::fs::write(root.path().join(local::ID).join("ready"), "test").unwrap();
        assert_eq!(local::selected(root.path()), local::SUPPORTED);
    }

    #[test]
    fn model_check_detects_partial_and_same_size_stale_files() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("part");
        let hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let files = [("part", 3, hash), ("second", 3, hash)];
        assert_eq!(check_files(root.path(), &files), ModelState::Missing);
        std::fs::write(&file, b"abc").unwrap();
        assert_eq!(check_files(root.path(), &files), ModelState::UpdateOrRepair);
        assert_eq!(check_files(root.path(), &files[..1]), ModelState::Current);
        std::fs::write(&file, b"bad").unwrap();
        assert_eq!(check_files(root.path(), &files[..1]), ModelState::UpdateOrRepair);
    }
}
