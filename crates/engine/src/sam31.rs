//! A persistent private ONNX worker. Only decoded pixels and normalised
//! coordinates cross the pipe. A driver crash must not take the editor down.
use crate::{masks::MaskSel, roto::RotoTrack, sam31_catalog as catalog};
use hopecut_pro_geom::Vec2;
use hopecut_pro_project::MaskPath;
use hopecut_pro_time::Tick;
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub type Groups = Vec<Vec<[f64; 3]>>;

/// Remember the prompts for one active mask so touching subjects can be
/// seeded independently. A manual edit, a different time or a different
/// document invalidates this hint. Saved projects always have a full path.
pub struct Seed {
    pub target: MaskSel,
    pub epoch: u64,
    pub time: Tick,
    pub path: MaskPath,
    pub groups: Groups,
}

pub fn matching(session: &crate::Session, target: MaskSel, time: Tick, path: &MaskPath) -> Groups {
    session
        .sam31_seed
        .as_ref()
        .filter(|seed| seed.epoch == session.document_epoch && seed.target == target && seed.time == time && &seed.path == path)
        .map(|v| v.groups.clone())
        .unwrap_or_default()
}

#[derive(serde::Deserialize)]
struct Reply {
    #[serde(default)]
    path: Vec<[f64; 2]>,
    #[serde(default)]
    gpu: bool,
    error: Option<String>,
}

pub struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    gpu: bool,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    pub fn open(root: &Path) -> Result<Self, String> {
        if !catalog::installed(root) {
            return Err("Download or repair SAM 3.1 in Edit > Preferences > AI.".into());
        }
        let dir = root.join(catalog::ID);
        let mut cmd = Command::new(dir.join("env/Scripts/python.exe"));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd
            .args(["-I", "-B", "-u", "-c", include_str!("sam31.py")])
            .arg(&dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("SAM 3.1 runtime: {e}"))?;
        let input = child.stdin.take().ok_or("Missing model input")?;
        let output = BufReader::new(child.stdout.take().ok_or("Missing model output")?);
        Ok(Self { child, input, output, gpu: false })
    }

    fn request(&mut self, header: serde_json::Value, rgba: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<[f64; 2]>, String> {
        let input = &mut self.input;
        let output = &mut self.output;
        let reply = std::thread::scope(|scope| -> Result<Reply, String> {
            let task = scope.spawn(move || -> Result<Reply, String> {
                let line = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
                input
                    .write_all(&line)
                    .and_then(|_| input.write_all(b"\n"))
                    .and_then(|_| input.write_all(rgba))
                    .and_then(|_| input.flush())
                    .map_err(|e| format!("SAM 3.1 input: {e}"))?;
                let mut message = String::new();
                output.take(1_048_576).read_line(&mut message).map_err(|e| e.to_string())?;
                if !message.ends_with('\n') {
                    return Err("SAM 3.1 stopped unexpectedly. Check the model installation and graphics driver.".into());
                }
                serde_json::from_str(&message).map_err(|e| format!("Invalid SAM 3.1 result: {e}"))
            });
            let start = Instant::now();
            while !task.is_finished() {
                let stopped = cancel();
                if stopped || start.elapsed() > Duration::from_secs(180) {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return Err(if stopped { "stopped" } else { "SAM 3.1 timed out" }.into());
                }
                std::thread::sleep(Duration::from_millis(8));
            }
            task.join().map_err(|_| "SAM 3.1 pipe stopped")?
        })?;
        if let Some(error) = reply.error {
            return Err(format!("SAM 3.1: {error}"));
        }
        if reply.path.len() > 8192 || !reply.path.iter().flatten().all(|v| (0.0..=1.0).contains(v)) {
            return Err("SAM 3.1 returned an invalid outline".into());
        }
        self.gpu = reply.gpu;
        Ok(reply.path)
    }

    pub fn preview(&mut self, point: [f64; 2], size: (usize, usize), rgba: &[u8], cancel: &dyn Fn() -> bool) -> Result<Vec<[f64; 2]>, String> {
        self.request(json!({"op":"preview","width":size.0,"height":size.1,"frame":!rgba.is_empty(),"groups":[[[point[0],point[1],1]]]}), rgba, cancel)
    }

    pub fn track(
        &mut self,
        cfg: &RotoTrack,
        frame: &dyn Fn(Tick) -> Option<(usize, usize, Vec<u8>)>,
        push: &mut dyn FnMut(Tick, MaskPath),
        progress: &hopecut_pro_export::Progress,
    ) -> (u64, Option<String>) {
        let (cw, ch) = cfg.clip_size;
        let cancel = || progress.cancel.load(Ordering::Relaxed);
        let prior: Vec<_> = cfg
            .prior
            .as_ref()
            .filter(|_| cfg.groups.is_empty())
            .map(|p| p.flatten(0.5).into_iter().map(|p| [p.x / cw, p.y / ch]).collect())
            .unwrap_or_default();
        let mut groups = cfg.groups.clone();
        if !cfg.points.is_empty() {
            groups.push(cfg.points.iter().zip(&cfg.labels).map(|(p, l)| [p.x / cw, p.y / ch, f64::from(*l)]).collect());
        }
        let mut done = 0;
        for step in 0..=cfg.steps {
            if cancel() {
                return (done, Some("stopped".into()));
            }
            let delta = Tick(cfg.frame_duration.0 * step as i64);
            let t = if cfg.backward { cfg.mt0 - delta } else { cfg.mt0 + delta };
            let Some((width, height, pixels)) = frame(t) else { return (done, Some(format!("Cannot decode frame {step}"))) };
            if width.checked_mul(height).and_then(|v| v.checked_mul(4)) != Some(pixels.len()) {
                return (done, Some("Invalid frame size".into()));
            }
            let mut header = json!({"op":"step","width":width,"height":height,"frame":true});
            if step == 0 {
                header["op"] = json!(if cfg.steps == 0 { "select" } else { "begin" });
                header["groups"] = json!(groups);
                header["path"] = json!(prior);
            }
            let polygon = match self.request(header, &pixels, &cancel) {
                Ok(p) => p,
                Err(e) => return (done, Some(e)),
            };
            if step == 0 && polygon.len() < 3 {
                return (0, Some("No visible object. Click inside the subject.".into()));
            }
            let scaled: Vec<_> = polygon.into_iter().map(|[x, y]| Vec2::new(x * cw, y * ch)).collect();
            let mask =
                if step == 0 && cfg.points.is_empty() { cfg.prior.clone().unwrap_or_else(|| MaskPath::polygon(&scaled)) } else { MaskPath::polygon(&scaled) };
            push(t, mask);
            done = step as u64;
            progress.done.store(cfg.offset + done, Ordering::Relaxed);
            let device = if self.gpu { "DirectML + CPU" } else { "CPU" };
            *progress.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = format!("SAM 3.1 · Frame {step} of {} · {device}", cfg.steps);
        }
        (done, None)
    }
}
