//! Explicit prompt-only generation. No timeline media or project state leaves the computer.
use crate::{EngineError, Session};
use base64::Engine as _;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
};

fn image_bytes(body: Vec<u8>) -> Result<Vec<u8>, String> {
    let image = if body.starts_with(b"{") {
        let doc: Value = serde_json::from_slice(&body).map_err(|_| "Invalid image response")?;
        let data = doc["result"]["image"].as_str().or_else(|| doc["image"].as_str()).ok_or("Cloudflare returned no image")?;
        base64::engine::general_purpose::STANDARD.decode(data).map_err(|_| "Invalid image data")?
    } else {
        body
    };
    if !image.starts_with(&[255, 216, 255]) || !image.ends_with(&[255, 217]) {
        return Err("Expected a complete JPEG image".into());
    }
    Ok(image)
}

fn flux(prompt: &str, dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, String> {
    #[cfg(windows)]
    let (id, token) = hopecut_pro_platform::workers_credentials::workers_credentials()?;
    #[cfg(not(windows))]
    let (id, token) = (std::env::var("CLOUDFLARE_ACCOUNT_ID").unwrap_or_default(), std::env::var("CLOUDFLARE_API_TOKEN").unwrap_or_default());
    if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || token.is_empty() || token.chars().any(char::is_control) {
        return Err("Check the Workers AI account ID and token.".into());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let url = format!("https://api.cloudflare.com/client/v4/accounts/{id}/ai/run/@cf/black-forest-labs/flux-1-schnell");
    let mut response = hopecut_pro_tts::download::agent()
        .post(&url)
        .config()
        .max_redirects(0)
        .build()
        .header("Authorization", format!("Bearer {token}"))
        .header("Content-Type", "application/json")
        .send(json!({"prompt":prompt,"steps":4}).to_string().as_bytes())
        .map_err(|_| "Cloudflare request failed. Check API access and available quota.")?;
    let bytes = response.body_mut().with_config().limit(24 * 1024 * 1024).read_to_vec().map_err(|_| "Could not read Cloudflare image")?;
    let image = image_bytes(bytes)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let path = dir.join("Flux.jpg");
    fs::write(&path, image).map_err(|e| e.to_string())?;
    Ok(path)
}

fn unpack(dir: &Path, out: &Path) -> Result<(), String> {
    let bytes = fs::read(dir.join("vulkan.zip")).map_err(|e| e.to_string())?;
    if webyt_asr::manifest::sha256_hex(&bytes) != "cf6b9b5a947d8f718fa1a1473ebadcc82658d300082cb5eceb071ca72f06d3a5" {
        return Err("Runtime checksum mismatch. Repair Wan in Preferences > AI.".into());
    }
    let mut archive = webyt_zip::Archive::open(&bytes, webyt_zip::Limits { max_entries: 128, max_total_bytes: 180_000_000 }).map_err(|e| e.to_string())?;
    let names: Vec<_> = archive.names().map(|s| s.into_owned()).collect();
    for name in names {
        if !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"-._".contains(&c))
            || !(name == "sd-cli.exe" || name.ends_with(".dll") || name.ends_with(".txt"))
        {
            continue;
        }
        let data = archive.read(&name, 64_000_000).map_err(|e| e.to_string())?.ok_or("Missing Vulkan library")?;
        fs::write(out.join(name), data).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn wan(prompt: &str, dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, String> {
    let models = crate::transcript::models_dir().ok_or("No models directory")?.join("wan-video");
    render_wan(&models, prompt, dir, cancel)
}

fn render_wan(models: &Path, prompt: &str, dir: &Path, cancel: &AtomicBool) -> Result<PathBuf, String> {
    let temp = dir.join("runtime");
    fs::create_dir(&temp).map_err(|e| e.to_string())?;
    let render = || -> Result<PathBuf, String> {
        unpack(models, &temp)?;
        let path = dir.join("Wan.avi");
        let mut cmd = Command::new(temp.join("sd-cli.exe"));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd
            .current_dir(&temp)
            .env_remove("CLOUDFLARE_API_TOKEN")
            .args(["--mode", "vid_gen", "--diffusion-model"])
            .arg(models.join("wan.safetensors"))
            .arg("--vae")
            .arg(models.join("vae.safetensors"))
            .arg("--t5xxl")
            .arg(models.join("umt5.gguf"))
            .args([
                "--width",
                "640",
                "--height",
                "352",
                "--video-frames",
                "33",
                "--fps",
                "16",
                "--steps",
                "20",
                "--offload-to-cpu",
                "--vae-tiling",
                "--disable-image-metadata",
                "--output",
            ])
            .arg(&path)
            .arg("--prompt")
            .arg(prompt)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Video generation cancelled".into());
            }
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                if !status.success() || !path.metadata().is_ok_and(|m| m.len() > 1024) {
                    return Err("Wan failed to produce a clip. Check Vulkan support and available memory.".into());
                }
                return Ok(path);
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
    };
    let result = render();
    // This private directory was just created in this job's unique output directory.
    let _ = fs::remove_dir_all(&temp);
    result
}

pub(crate) fn start(s: &mut Session, p: &Value) -> crate::Result<Value> {
    let prompt = p["prompt"].as_str().unwrap_or_default().trim().to_owned();
    if prompt.is_empty() || prompt.len() > 2000 || prompt.contains('\0') || prompt.starts_with('-') {
        return Err(EngineError::Other("Enter a prompt up to 2,000 bytes.".into()));
    }
    let cloud = match p["kind"].as_str() {
        Some("flux") if p["sendPrompt"] == true => true,
        Some("wan") => false,
        _ => return Err(EngineError::Other("Choose Wan or explicitly approve sending this prompt to Cloudflare.".into())),
    };
    if !cloud && !crate::ai_models::catalogue().iter().any(|m| m.id == "wan-video" && m.installed) {
        return Err(EngineError::Other("Download Wan 2.1 in Preferences > AI first.".into()));
    }
    let root = crate::autosave::default_data_dir().ok_or_else(|| EngineError::Other("No output folder".into()))?.join("Generated");
    let label = if cloud { "Generate image · Cloudflare FLUX" } else { "Generate video · Wan 2.1" };
    if s.jobs.iter().any(|j| j.label == label && !j.progress.finished.load(Ordering::Acquire)) {
        return Err(EngineError::Other("Generation is already running".into()));
    }
    let job = crate::narration::new_job(s, label.into());
    let (progress, result) = (job.progress.clone(), job.result.clone());
    let dir = root.join(format!("{}-{}", chrono::Utc::now().timestamp_millis(), job.id));
    let id = crate::narration::spawn(s, job, false, "hopecut-generate", move || {
        let time = web_time::Instant::now();
        let outcome = fs::create_dir_all(&root)
            .and_then(|_| fs::create_dir(&dir))
            .map_err(|e| e.to_string())
            .and_then(|_| if cloud { flux(&prompt, &dir, &progress.cancel) } else { wan(&prompt, &dir, &progress.cancel) });
        crate::narration::finish(&progress, &result, outcome.map(|p| p.to_string_lossy().into_owned()), time);
    })?;
    Ok(json!({"job":id}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Requires an authorized Workers Free account and uses one image request"]
    fn flux_live_free() {
        let out = tempfile::tempdir().unwrap();
        let image = flux("A yellow ceramic cup on a wooden table in daylight", out.path(), &AtomicBool::new(false)).unwrap();
        assert!(image.metadata().unwrap().len() > 1024);
        fs::copy(image, PathBuf::from(std::env::var_os("HOPECUT_TEST_OUTPUT").unwrap()).join("Flux-test.jpg")).unwrap();
    }

    #[test]
    fn flux_accepts_wrapped_or_binary_jpeg_only() {
        let bytes = vec![255, 216, 255, 224, 0, 2, 255, 217];
        let body = json!({"result":{"image":base64::engine::general_purpose::STANDARD.encode(&bytes)}});
        assert_eq!(image_bytes(body.to_string().into_bytes()).unwrap(), bytes);
        assert_eq!(image_bytes(bytes.clone()).unwrap(), bytes);
        assert!(image_bytes(b"{}".to_vec()).is_err());
        assert!(image_bytes(b"error".to_vec()).is_err());
    }

    #[test]
    #[ignore = "Runs the pinned local Wan model with Vulkan and decodes the output"]
    fn wan_end_to_end() {
        let root = PathBuf::from(std::env::var_os("HOPECUT_TEST_VULKAN").unwrap());
        let output = tempfile::tempdir_in(&root).unwrap();
        let path = render_wan(
            &root,
            "A single shiny red ball rolls across a sunlit wooden floor. Static camera, soft natural light.",
            output.path(),
            &AtomicBool::new(false),
        )
        .unwrap();
        let source = hopecut_pro_codecs::open_bytes("Wan.avi", fs::read(&path).unwrap().into()).unwrap();
        // For this specific red-ball fixture, flicker and compression noise are not movement.
        let mut positions = Vec::new();
        for i in 0..33 {
            let frame =
                source.video_frame(hopecut_pro_media::FrameRequest { time: hopecut_pro_time::Tick::from_seconds_f64(i as f64 / 16.), scale: 1. }).unwrap();
            assert_eq!((frame.width, frame.height), (640, 352));
            let rgba = frame.to_rgba8();
            let mut xs: Vec<_> = rgba.chunks_exact(4).enumerate().filter_map(|(index, pixel)| {
                let red = u16::from(pixel[0]);
                let other = u16::from(pixel[1].max(pixel[2]));
                (red > 170 && red * 5 > other * 12).then_some(index % 640)
            }).collect();
            assert!(xs.len() > 200, "Red subject lost at frame {i}");
            let mid = xs.len() / 2;
            positions.push(*xs.select_nth_unstable(mid).1);
        }
        eprintln!("Red subject x positions: {positions:?}");
        assert!(positions.iter().max().unwrap() - positions.iter().min().unwrap() >= 32, "Insufficient travel");
        assert!(positions.windows(2).filter(|p| p[0].abs_diff(p[1]) >= 2).count() >= 8, "Motion is too intermittent");
        assert!(positions.windows(2).all(|p| p[0].abs_diff(p[1]) < 100), "Abrupt position jump");
        fs::copy(path, root.join("verified-clip.avi")).unwrap();
    }
    #[test]
    #[ignore = "requires downloaded Vulkan CLI archive"]
    fn verified_runtime_unpacks() {
        let root = PathBuf::from(std::env::var_os("HOPECUT_TEST_VULKAN").unwrap());
        let temp = tempfile::tempdir().unwrap();
        unpack(&root, temp.path()).unwrap();
        for item in ["sd-cli.exe", "ggml-vulkan.dll", "stable-diffusion.dll"] {
            assert!(temp.path().join(item).is_file());
        }
        assert!(!temp.path().join("sd-server.exe").exists());
    }
}
