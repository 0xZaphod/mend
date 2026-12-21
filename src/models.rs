//! Model catalogue and on-demand download into the user data directory.

use anyhow::{Context, Result, bail};
use std::io::{Read, Write};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ModelId {
    Lama,
    Migan,
}

pub struct ModelInfo {
    pub id: ModelId,
    pub name: &'static str,
    pub blurb: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

pub const MODELS: &[ModelInfo] = &[
    ModelInfo {
        id: ModelId::Lama,
        name: "LaMa",
        blurb: "Best quality for objects, people and text (208 MB)",
        file: "lama_fp32.onnx",
        url: "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        sha256: "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        size: 208_044_816,
    },
    ModelInfo {
        id: ModelId::Migan,
        name: "MI-GAN",
        blurb: "Fast and small, good for small blemishes (28 MB)",
        file: "migan_pipeline_v2.onnx",
        url: "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        sha256: "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
        size: 28_079_181,
    },
];

impl ModelId {
    pub fn info(self) -> &'static ModelInfo {
        MODELS.iter().find(|m| m.id == self).expect("model in catalogue")
    }
    pub fn from_name(s: &str) -> Option<Self> {
        MODELS
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(s) || m.file.starts_with(&s.to_ascii_lowercase()))
            .map(|m| m.id)
    }
}

pub fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MEND_MODELS_DIR") {
        return PathBuf::from(dir);
    }
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("mend")
        .join("models")
}

pub fn model_path(id: ModelId) -> PathBuf {
    models_dir().join(id.info().file)
}

pub fn is_downloaded(id: ModelId) -> bool {
    std::fs::metadata(model_path(id)).is_ok_and(|m| m.len() == id.info().size)
}

/// Downloads a model, reporting `(bytes_done, bytes_total)`. Verifies the SHA-256
/// before moving the file into place, so a partial or corrupt file is never used.
pub fn download(id: ModelId, mut progress: impl FnMut(u64, u64)) -> Result<PathBuf> {
    let info = id.info();
    let dest = model_path(id);
    std::fs::create_dir_all(models_dir()).context("creating models directory")?;
    let tmp = dest.with_extension("part");

    let resp = ureq::get(info.url).call().with_context(|| format!("requesting {}", info.url))?;
    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(info.size);
    let mut reader = resp.into_body().into_reader();
    let mut file = std::fs::File::create(&tmp).context("creating temp file")?;
    let mut hasher = sha256::Hasher::default();
    let mut buf = vec![0u8; 1 << 16];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf).context("downloading")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        done += n as u64;
        progress(done, total);
    }
    file.flush()?;
    drop(file);

    let digest = hasher.finish_hex();
    if digest != info.sha256 {
        let _ = std::fs::remove_file(&tmp);
        bail!("checksum mismatch for {} (got {digest})", info.file);
    }
    std::fs::rename(&tmp, &dest)?;
    Ok(dest)
}

mod sha256 {
    use sha2::{Digest, Sha256};

    #[derive(Default)]
    pub struct Hasher(Sha256);
    impl Hasher {
        pub fn update(&mut self, b: &[u8]) {
            self.0.update(b);
        }
        pub fn finish_hex(self) -> String {
            self.0.finalize().iter().map(|b| format!("{b:02x}")).collect()
        }
    }
}
