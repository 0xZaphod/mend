//! Model catalogue and on-demand download into the user data directory.

use anyhow::{Context, Result, bail};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ModelId {
    Lama,
    Migan,
    Sam,
    BiRefNet,
    EsrganFast,
    EsrganQuality,
    Depth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Inpaint,
    Segment,
    Matte,
    Upscale,
    Depth,
}

/// One downloaded file. If `unzip` is set, `url` is a zip archive and these
/// members (zip path → local file name) are extracted from it.
pub struct Download {
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    pub file: &'static str,
    pub unzip: &'static [(&'static str, &'static str)],
}

pub struct ModelInfo {
    pub id: ModelId,
    pub kind: Kind,
    pub name: &'static str,
    pub blurb: &'static str,
    pub licence: &'static str,
    /// Sub-directory of the models dir ("" = top level).
    pub dir: &'static str,
    pub downloads: &'static [Download],
    /// ONNX graphs to load, in order (e.g. encoder, decoder). Their external weight
    /// files must sit next to them, which `downloads` takes care of.
    pub graphs: &'static [&'static str],
}

pub const MODELS: &[ModelInfo] = &[
    ModelInfo {
        id: ModelId::Lama,
        kind: Kind::Inpaint,
        name: "LaMa",
        blurb: "Best quality for objects, people and text (208 MB)",
        licence: "Apache-2.0",
        dir: "",
        downloads: &[Download {
            url: "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
            sha256: "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
            size: 208_044_816,
            file: "lama_fp32.onnx",
            unzip: &[],
        }],
        graphs: &["lama_fp32.onnx"],
    },
    ModelInfo {
        id: ModelId::Migan,
        kind: Kind::Inpaint,
        name: "MI-GAN",
        blurb: "Fast and small, good for small blemishes (28 MB)",
        licence: "MIT",
        dir: "",
        downloads: &[Download {
            url: "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
            sha256: "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
            size: 28_079_181,
            file: "migan_pipeline_v2.onnx",
            unzip: &[],
        }],
        graphs: &["migan_pipeline_v2.onnx"],
    },
    ModelInfo {
        id: ModelId::Sam,
        kind: Kind::Segment,
        name: "SAM 2.1 tiny",
        blurb: "Click an object to select it (149 MB)",
        licence: "Apache-2.0",
        dir: "sam2.1-hiera-tiny",
        downloads: &[
            Download {
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder.onnx",
                sha256: "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
                size: 354_238,
                file: "vision_encoder.onnx",
                unzip: &[],
            },
            Download {
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder.onnx_data",
                sha256: "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc",
                size: 134_084_864,
                file: "vision_encoder.onnx_data",
                unzip: &[],
            },
            Download {
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx",
                sha256: "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
                size: 213_114,
                file: "prompt_encoder_mask_decoder.onnx",
                unzip: &[],
            },
            Download {
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx_data",
                sha256: "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
                size: 20_958_208,
                file: "prompt_encoder_mask_decoder.onnx_data",
                unzip: &[],
            },
        ],
        graphs: &["vision_encoder.onnx", "prompt_encoder_mask_decoder.onnx"],
    },
    ModelInfo {
        id: ModelId::BiRefNet,
        kind: Kind::Matte,
        name: "BiRefNet lite",
        blurb: "Background removal with fine edges and hair (115 MB)",
        licence: "MIT",
        dir: "birefnet-lite",
        downloads: &[Download {
            url: "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model_fp16.onnx",
            sha256: "d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402",
            size: 114_538_221,
            file: "model_fp16.onnx",
            unzip: &[],
        }],
        graphs: &["model_fp16.onnx"],
    },
    ModelInfo {
        id: ModelId::Depth,
        kind: Kind::Depth,
        name: "Depth Anything V2 small",
        blurb: "Estimates distance, so blur grows with depth like a real lens (50 MB)",
        licence: "Apache-2.0",
        dir: "depth-anything-v2-small",
        downloads: &[Download {
            url: "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx",
            sha256: "2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04",
            size: 49_642_442,
            file: "model_fp16.onnx",
            unzip: &[],
        }],
        graphs: &["model_fp16.onnx"],
    },
    ModelInfo {
        id: ModelId::EsrganFast,
        kind: Kind::Upscale,
        name: "Real-ESRGAN general",
        blurb: "Fast 4× upscaler (5 MB)",
        licence: "BSD-3-Clause",
        dir: "realesrgan-general-x4v3",
        downloads: &[Download {
            url: "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_general_x4v3/releases/v0.70.0/real_esrgan_general_x4v3-onnx-float.zip",
            sha256: "b9201fd659b77335fcd746bde63d30a989c86a6f479744127a7678df806682c5",
            size: 4_541_756,
            file: "real_esrgan_general_x4v3.zip",
            unzip: &[
                ("real_esrgan_general_x4v3-onnx-float/real_esrgan_general_x4v3_onnx/real_esrgan_general_x4v3.onnx", "real_esrgan_general_x4v3.onnx"),
                ("real_esrgan_general_x4v3-onnx-float/real_esrgan_general_x4v3_onnx/real_esrgan_general_x4v3.data", "real_esrgan_general_x4v3.data"),
            ],
        }],
        graphs: &["real_esrgan_general_x4v3.onnx"],
    },
    ModelInfo {
        id: ModelId::EsrganQuality,
        kind: Kind::Upscale,
        name: "Real-ESRGAN x4plus",
        blurb: "Sharper 4× upscaler, slower (62 MB)",
        licence: "BSD-3-Clause",
        dir: "realesrgan-x4plus",
        downloads: &[Download {
            url: "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_x4plus/releases/v0.70.0/real_esrgan_x4plus-onnx-float.zip",
            sha256: "c3fa2805b924272fc881de98cfbbeb343e9d1192fa93f2b1dfe8753b9ab65018",
            size: 62_176_233,
            file: "real_esrgan_x4plus.zip",
            unzip: &[
                ("real_esrgan_x4plus-onnx-float/real_esrgan_x4plus_onnx/real_esrgan_x4plus.onnx", "real_esrgan_x4plus.onnx"),
                ("real_esrgan_x4plus-onnx-float/real_esrgan_x4plus_onnx/real_esrgan_x4plus.data", "real_esrgan_x4plus.data"),
            ],
        }],
        graphs: &["real_esrgan_x4plus.onnx"],
    },
];

impl ModelId {
    pub fn info(self) -> &'static ModelInfo {
        MODELS.iter().find(|m| m.id == self).expect("model in catalogue")
    }
    /// Short CLI names: lama, migan, sam, birefnet, fast, quality.
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "lama" => ModelId::Lama,
            "migan" | "mi-gan" => ModelId::Migan,
            "sam" => ModelId::Sam,
            "birefnet" => ModelId::BiRefNet,
            "fast" | "general" => ModelId::EsrganFast,
            "quality" | "x4plus" => ModelId::EsrganQuality,
            "depth" => ModelId::Depth,
            _ => return None,
        })
    }
    pub fn of_kind(kind: Kind) -> impl Iterator<Item = &'static ModelInfo> {
        MODELS.iter().filter(move |m| m.kind == kind)
    }
}

impl ModelInfo {
    pub fn download_size(&self) -> u64 {
        self.downloads.iter().map(|d| d.size).sum()
    }
}

pub fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MEND_MODELS_DIR") {
        return PathBuf::from(dir);
    }
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("mend").join("models")
}

fn model_dir(id: ModelId) -> PathBuf {
    models_dir().join(id.info().dir)
}

/// Path of the `i`-th ONNX graph of a model.
pub fn graph_path(id: ModelId, i: usize) -> PathBuf {
    model_dir(id).join(id.info().graphs[i])
}

/// Marker written once a zip download has been verified and extracted.
fn done_marker(id: ModelId, d: &Download) -> PathBuf {
    model_dir(id).join(format!("{}.ok", d.file))
}

pub fn is_downloaded(id: ModelId) -> bool {
    id.info().downloads.iter().all(|d| {
        if d.unzip.is_empty() {
            std::fs::metadata(model_dir(id).join(d.file)).is_ok_and(|m| m.len() == d.size)
        } else {
            done_marker(id, d).exists() && d.unzip.iter().all(|(_, f)| model_dir(id).join(f).exists())
        }
    })
}

/// Removes a model's files to free disk space.
pub fn delete(id: ModelId) -> Result<()> {
    let info = id.info();
    let dir = model_dir(id);
    if info.dir.is_empty() {
        for d in info.downloads {
            let _ = std::fs::remove_file(dir.join(d.file));
        }
    } else if dir.exists() {
        std::fs::remove_dir_all(&dir).with_context(|| format!("removing {}", dir.display()))?;
    }
    Ok(())
}

impl Kind {
    pub const ALL: [Kind; 5] = [Kind::Inpaint, Kind::Segment, Kind::Matte, Kind::Depth, Kind::Upscale];
    pub fn label(self) -> &'static str {
        match self {
            Kind::Inpaint => "Object removal",
            Kind::Segment => "Click to select (Select tool)",
            Kind::Matte => "Background removal and blur (Background menu)",
            Kind::Upscale => "Upscaling (Upscale menu)",
            Kind::Depth => "Depth-aware blur (Background menu)",
        }
    }
}

/// Downloads every missing file of a model, reporting `(bytes_done, bytes_total)` over
/// all of them. Each file's SHA-256 is verified before it is moved into place, so a
/// partial or corrupt file is never used.
pub fn download(id: ModelId, mut progress: impl FnMut(u64, u64)) -> Result<()> {
    let info = id.info();
    let dir = model_dir(id);
    std::fs::create_dir_all(&dir).context("creating models directory")?;
    let total = info.download_size();
    let mut base = 0u64;
    for d in info.downloads {
        let dest = dir.join(d.file);
        let present = if d.unzip.is_empty() {
            std::fs::metadata(&dest).is_ok_and(|m| m.len() == d.size)
        } else {
            done_marker(id, d).exists()
        };
        if !present {
            fetch(d, &dest, |n| progress(base + n, total))?;
            if !d.unzip.is_empty() {
                let r = extract(&dest, d.unzip, &dir);
                let _ = std::fs::remove_file(&dest);
                r?;
                std::fs::write(done_marker(id, d), d.sha256)?;
            }
        }
        base += d.size;
        progress(base, total);
    }
    Ok(())
}

/// HTTP client for large downloads.
pub fn download_agent() -> ureq::Agent {
    // Timeouts so a stalled connection fails instead of hanging the download forever.
    ureq::Agent::config_builder()
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_recv_response(Some(std::time::Duration::from_secs(60)))
        .timeout_recv_body(Some(std::time::Duration::from_secs(60 * 60)))
        .build()
        .into()
}

fn fetch(d: &Download, dest: &Path, mut progress: impl FnMut(u64)) -> Result<()> {
    let tmp = dest.with_extension("part");
    let resp = download_agent().get(d.url).call().with_context(|| format!("requesting {}", d.url))?;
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
        progress(done);
    }
    file.flush()?;
    drop(file);
    let digest = hasher.finish_hex();
    if digest != d.sha256 {
        let _ = std::fs::remove_file(&tmp);
        bail!("checksum mismatch for {} (got {digest})", d.file);
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

fn extract(zip_path: &Path, members: &[(&str, &str)], dir: &Path) -> Result<()> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(zip_path)?).context("opening model archive")?;
    for (member, file) in members {
        let mut entry = zip.by_name(member).with_context(|| format!("{member} missing from archive"))?;
        let tmp = dir.join(format!("{file}.part"));
        let mut out = std::fs::File::create(&tmp)?;
        std::io::copy(&mut entry, &mut out)?;
        out.flush()?;
        std::fs::rename(&tmp, dir.join(file))?;
    }
    Ok(())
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
