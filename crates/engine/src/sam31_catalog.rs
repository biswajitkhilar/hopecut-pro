//! Optional external model. No checkpoint or Python binaries ship with the editor.
use hopecut_pro_roto::catalog::ModelFile;
use std::path::Path;

pub const ID: &str = "sam31-local";
pub const SUPPORTED: bool = cfg!(all(target_os = "windows", target_arch = "x86_64"));
pub const DEFAULT_DOWNLOAD: &str = if SUPPORTED { ID } else { hopecut_pro_roto::catalog::PACKAGE_ID };
pub const NAME: &str = "Object tracking · SAM 3.1 (experimental)";
pub const SOURCE: &str = "https://huggingface.co/promc/sam3.1-onnx";
pub const REV: &str = "a36cd450dce5e9f4a766f5708877aa94bf723833";
pub const LICENSE: &str =
    "SAM License · Community ONNX conversion · Windows x64. Downloads a private Python runtime. Review the model licence before downloading.";
pub const REQUIREMENTS: &str = include_str!("sam31-requirements.txt");

macro_rules! file {
    ($name:literal, $path:literal, $hash:literal, $size:literal) => {
        ModelFile {
            name: $name,
            url: concat!("https://huggingface.co/promc/sam3.1-onnx/resolve/a36cd450dce5e9f4a766f5708877aa94bf723833/", $path),
            sha256: $hash,
            size: $size,
        }
    };
}
pub static FILES: &[ModelFile] = &[
    file!("LICENSE", "LICENSE", "bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448", 7352),
    file!("encoder-fp16-504-tracking.onnx", "onnx/encoder-fp16-504-tracking.onnx", "661b5f069d51a9f3a7e30eda0cf027d9efa9534107c5c02e53ef523405b88464", 5450323),
    file!("interactive-504.onnx", "onnx/interactive-504.onnx", "495f41a07908a17cd0fb32c7b038a43ae292399b22497bbfb61e788bbd94156f", 174501),
    file!("tracking-seed.onnx", "onnx/tracking-seed.onnx", "a633e22e7e4101626531dfaba73d18de86d1f955c1e8abca893444f9d21551fd", 309661),
    file!("tracking-step-fixed.onnx", "onnx/tracking-step-fixed.onnx", "3cf351bee90aa69ea8b1aafbfe0ef19a2012fe411386faa6f05a48588741a618", 10753017),
    file!("tracking-step.onnx", "onnx/tracking-step.onnx", "a33f8312ad82e0545039c68e37623febd66ed8c7bd55373a7d14e54584216d3b", 1296819),
    ModelFile {
        name: "uv.whl",
        url: "https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl",
        sha256: "bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3",
        size: 15904029,
    },
];
pub static WEIGHTS: &[ModelFile] = &[
    file!("backbone-fp16.bin", "onnx/weights/backbone-fp16.bin", "8d2d99c813f2989d814323285a756082d0a441900b064c65324b49dff356f826", 889192448),
    file!("encoder-common.bin", "onnx/weights/encoder-common.bin", "b05874d85f7678b74cc51d702fbf4f0f5457b31d07dcf54a0865e7b965dd18a2", 16046080),
    file!("fp16-interactive-504.bin", "onnx/weights/fp16-interactive-504.bin", "c9eb004caa02e19bfc1427e54320197b9d087d8f87b15b59ac3a891aade8e752", 1327104),
    file!("interactive.bin", "onnx/weights/interactive.bin", "6393879916479258ffcc12b57d795555bcc7dfa8325c589fbd1f246ba5d6816b", 362496),
    file!("resolution-504.bin", "onnx/weights/resolution-504.bin", "cfca2c525209d1125b86eab44cd3b2a56f0ece289527f1bbd63f744fd9ffcebd", 2654208),
    file!(
        "shared-f16-i1008-f16-i504.bin",
        "onnx/weights/shared-f16-i1008-f16-i504.bin",
        "f82cabfb1e9c4997f5b5115ffc7f1518901b559c04899691cf35b1c5dfbf9e1d",
        15869952
    ),
    file!(
        "shared-f16-t504-q4-i1008-q4-t504.bin",
        "onnx/weights/shared-f16-t504-q4-i1008-q4-t504.bin",
        "c2bdff1ca7f8188071c4deb7a9f1213d43a4b470c6f1c8b0f2747236f8e0d112",
        2361344
    ),
    file!("tracking.bin", "onnx/weights/tracking.bin", "8e35bf16ae826e21a3f4899cc8ec5869a0868304b15a155a969422368568a24a", 60596736),
];

pub fn size() -> u64 {
    FILES.iter().chain(WEIGHTS).map(|f| f.size).sum()
}

pub fn installed(root: &Path) -> bool {
    let dir = root.join(ID);
    let valid = |d: &Path, files: &[ModelFile]| files.iter().all(|f| d.join(f.name).metadata().is_ok_and(|m| m.is_file() && m.len() == f.size));
    dir.join("env/Scripts/python.exe").is_file()
        && std::fs::read_to_string(dir.join("ready")).is_ok_and(|v| v == webyt_asr::manifest::sha256_hex(REQUIREMENTS.as_bytes()))
        && valid(&dir, FILES)
        && valid(&dir.join("weights"), WEIGHTS)
}

pub fn selected(root: &Path) -> bool {
    // Existing trackers keep working during migration. New profiles and completed downloads use SAM 3.1.
    SUPPORTED
        && (root.join(ID).join("ready").is_file()
            || std::fs::read_to_string(root.join("tracking-model")).is_ok_and(|v| v.trim() == ID)
            || !hopecut_pro_roto::catalog::installed(root))
}

pub fn every_frame(root: &Path) -> bool {
    std::fs::read_to_string(root.join("sam31-sampling")).is_ok_and(|v| v.trim() == "dense")
}
