//! Local detection and matte inference. A frame never goes to a remote provider.
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub type Polygon = Vec<[f64; 2]>;

pub fn hit(paths: &[Polygon], [x, y]: [f64; 2]) -> Option<Polygon> {
    paths
        .iter()
        .find(|path| {
            path.iter()
                .zip(path.iter().cycle().skip(1))
                .filter(|(a, b)| (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
                .count()
                % 2
                == 1
        })
        .cloned()
}

pub fn ready(root: &Path) -> bool {
    hopecut_pro_roto::advanced::PACKAGES
        .iter()
        .filter(|m| matches!(m.id,"dino"|"hq"|"matte"))
        .all(|m| m.files.iter().all(|f| root.join(m.id).join(f.name).metadata().is_ok_and(|v| v.len() == f.size)))
}

pub fn run(root: &Path, rgba: &[u8], w: usize, h: usize, size: (f64, f64), cancelled: impl Fn() -> bool) -> Result<Vec<Polygon>, String> {
    let python = root.join("hq-runtime/env/Scripts/python.exe");
    if !python.is_absolute() || !python.is_file() {
        return Err("Install the Object Selection runtime in Preferences > AI.".into());
    }
    let mut command = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command
        .args(["-I", "-B", "-c", include_str!("select_hq.py")])
        .arg(root)
        .arg(w.to_string())
        .arg(h.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    // Read both pipes concurrently so diagnostics or large polygons cannot stall cancellation.
    let mut input = child.stdin.take().ok_or("No frame input")?;
    let mut output = child.stdout.take().ok_or("No mask output")?;
    let mut errors = child.stderr.take().ok_or("No diagnostic output")?;
    let mut json = Vec::new();
    let mut log = Vec::new();
    let status = std::thread::scope(|s| -> Result<_, String> {
        use std::io::Read;
        let write = s.spawn(move || input.write_all(rgba));
        let read = s.spawn(|| output.read_to_end(&mut json));
        let diag = s.spawn(|| errors.read_to_end(&mut log));
        let start = std::time::Instant::now();
        let status = loop {
            if cancelled() || start.elapsed().as_secs() > 240 {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Object analysis cancelled or timed out".into());
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(100)),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(e.to_string());
                }
            }
        };
        if status.success() {
            write.join().map_err(|_| "Frame input stopped")?.map_err(|e| e.to_string())?;
        }
        read.join().map_err(|_| "Mask output stopped")?.map_err(|e| e.to_string())?;
        diag.join().map_err(|_| "Diagnostics stopped")?.map_err(|e| e.to_string())?;
        Ok(status)
    })?;
    if !status.success() {
        return Err(format!("HQ selection: {}", String::from_utf8_lossy(&log).lines().last().unwrap_or("inference failed")));
    }
    let mut paths: Vec<Polygon> = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
    for p in paths.iter_mut().flatten() {
        p[0] *= size.0 / w as f64;
        p[1] *= size.1 / h as f64;
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Requires locally verified HQ packages and the first frame of OpenCV vtest.avi"]
    fn pedestrian_hover() {
        let root = std::path::PathBuf::from(std::env::var_os("HOPECUT_TEST_MODELS").unwrap());
        assert!(ready(&root));
        let rgba = std::fs::read(root.parent().unwrap().join("hc217-0.rgba")).unwrap();
        let paths = run(&root, &rgba, 768, 576, (768., 576.), || false).unwrap();
        let path = hit(&paths, [265., 250.]).unwrap();
        assert_eq!(hit(&paths, [267., 244.]).unwrap(), path);
        assert_ne!(hit(&paths, [514., 184.]).unwrap(), path);
        assert!(hit(&paths, [145., 303.]).is_none());
    }
    #[test]
    fn nested_hover_chooses_small_object() {
        let square = |n| vec![[0., 0.], [n, 0.], [n, n], [0., n]];
        let paths = vec![square(2.), square(8.)];
        assert_eq!(hit(&paths, [1., 1.]), Some(square(2.)));
        assert_eq!(hit(&paths, [6., 1.]), Some(square(8.)));
        assert!(hit(&paths, [9., 1.]).is_none());
    }
}

/// Install into a private directory. No global Python, PATH or registry changes.
pub fn install(dir: &Path, cancel: &std::sync::atomic::AtomicBool) -> Result<(), String> {
    let wheel = std::fs::read(dir.join("uv.whl")).map_err(|e| e.to_string())?;
    let mut zip = webyt_zip::Archive::open(&wheel, webyt_zip::Limits { max_entries: 256, max_total_bytes: 100_000_000 }).map_err(|e| e.to_string())?;
    let name = zip.names().find(|n| n.ends_with("/scripts/uv.exe")).ok_or("Missing uv binary")?.into_owned();
    let bytes = zip.read(&name, 40_000_000).map_err(|e| e.to_string())?.ok_or("Invalid uv package")?;
    if webyt_asr::manifest::sha256_hex(&bytes) != "6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646" {
        return Err("Unexpected runtime installer".into());
    }
    let exe = dir.join("uv.exe");
    let req = include_str!("hq-requirements.txt");
    std::fs::write(&exe, bytes).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("requirements.txt"), req).map_err(|e| e.to_string())?;
    let execute = |args: &[&str]| -> Result<(), String> {
        let mut cmd = Command::new(&exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut process = cmd
            .args(["--no-config", "--no-progress"])
            .args(args)
            .current_dir(dir)
            .env("UV_PYTHON_INSTALL_DIR", dir.join("python"))
            .env("UV_CACHE_DIR", dir.join("cache"))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(std::fs::File::create(dir.join("setup.log")).map_err(|e| e.to_string())?))
            .spawn()
            .map_err(|e| e.to_string())?;
        loop {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = process.kill();
                let _ = process.wait();
                return Err("Cancelled".into());
            }
            if let Some(status) = process.try_wait().map_err(|e| e.to_string())? {
                return if status.success() { Ok(()) } else { Err(format!("Runtime setup failed. See {}", dir.join("setup.log").display())) };
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    };
    execute(&["venv", "--allow-existing", "--managed-python", "--python", "3.12.16", "env"])?;
    execute(&["pip", "install", "--python", "env/Scripts/python.exe", "--only-binary", ":all:", "--require-hashes", "-r", "requirements.txt"])?;
    std::fs::write(dir.join("ready"), webyt_asr::manifest::sha256_hex(req.as_bytes())).map_err(|e| e.to_string())
}
