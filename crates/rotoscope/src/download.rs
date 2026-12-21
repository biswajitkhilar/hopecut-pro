use std::io::{Read, Write};
use std::path::Path;

use sha2::Digest;

const REV: &str = "91561031ae32ba17e88cc91aa754e58ff74c945b";
const FILES: [(&str, u64, &str); 2] = [
    ("sam2.1_hiera_small_encoder.onnx", 138_018_765, "78145ad60deed0a7587fff296d8e29bbec458e2a0b5dc65a9a7b31e3f5af3c9b"),
    ("sam2.1_hiera_small_decoder.onnx", 20_664_731, "ad1e4f9c547b27eeec396d2bd8e3ca94a60eb6692666b20a088ebe74c7a62295"),
];

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DownloadError {
    #[error("download stopped")]
    Cancelled,
    #[error("model download failed: {0}")]
    Download(String),
    #[error("model file error: {0}")]
    Io(String),
}

impl From<std::io::Error> for DownloadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

pub type DownloadProgress<'a> = &'a mut dyn FnMut(u64, u64) -> bool;

pub fn models_ready(dir: &Path) -> bool {
    FILES.iter().all(|(name, size, _)| std::fs::metadata(dir.join(name)).is_ok_and(|m| m.is_file() && m.len() == *size))
}

pub fn download_models(dir: &Path, progress: DownloadProgress<'_>) -> Result<(), DownloadError> {
    std::fs::create_dir_all(dir)?;
    let total = FILES.iter().map(|(_, size, _)| *size).sum::<u64>();
    let agent = agent();
    let mut done = 0;
    for (name, size, expected_hash) in FILES {
        let dest = dir.join(name);
        if valid_file(&dest, size, expected_hash) {
            done += size;
            continue;
        }
        let url = format!("https://huggingface.co/fernandotonon/QtMeshEditor-sam2-onnx/resolve/{REV}/{name}");
        let part = dir.join(format!("{name}.part"));
        let response = agent.get(&url).call().map_err(|e| DownloadError::Download(e.to_string()))?;
        let mut body = response.into_body();
        let mut reader = body.as_reader();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut hasher = sha2::Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = reader.read(&mut buffer).map_err(|e| DownloadError::Download(e.to_string()))?;
            if n == 0 {
                break;
            }
            got += n as u64;
            hasher.update(&buffer[..n]);
            out.write_all(&buffer[..n])?;
            if !progress(done + got, total) {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(DownloadError::Cancelled);
            }
        }
        out.flush()?;
        drop(out);
        let hash = format!("{:x}", hasher.finalize());
        if got != size || !hash.eq_ignore_ascii_case(expected_hash) {
            let _ = std::fs::remove_file(&part);
            return Err(DownloadError::Download(format!("{name}: file verification failed")));
        }
        if dest.exists() {
            std::fs::remove_file(&dest)?;
        }
        std::fs::rename(&part, &dest)?;
        done += size;
    }
    Ok(())
}

fn valid_file(path: &Path, size: u64, expected_hash: &str) -> bool {
    if !std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == size) {
        return false;
    }
    let Ok(mut file) = std::fs::File::open(path) else { return false };
    let mut hasher = sha2::Sha256::new();
    if std::io::copy(&mut file, &mut hasher).is_err() {
        return false;
    }
    format!("{:x}", hasher.finalize()).eq_ignore_ascii_case(expected_hash)
}

fn agent() -> ureq::Agent {
    let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_per_read(Some(std::time::Duration::from_secs(60)))
        .build()
        .into()
}
