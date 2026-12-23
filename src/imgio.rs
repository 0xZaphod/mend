//! Loading images the way they're meant to look, and writing files without ever leaving
//! a damaged one behind.

use crate::exif::Exif;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageBuffer, ImageDecoder, ImageReader, Rgba};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Photos are 16 bits per channel throughout, so a 16-bit TIFF from a raw editor comes back
/// with its untouched pixels exactly as they were. 8-bit files convert there and back exactly.
pub type Photo = ImageBuffer<Rgba<u16>, Vec<u16>>;

/// Full scale of a `Photo` channel.
pub const WHITE: f32 = 65535.0;

pub struct Loaded {
    pub image: Photo,
    pub meta: Meta,
}

/// What a file says about its image, to be written back on export.
#[derive(Clone, Default)]
pub struct Meta {
    /// Embedded RGB colour profile.
    pub icc: Option<Vec<u8>>,
    pub exif: Option<Exif>,
}

/// Opens an image by its content (the extension may be wrong), turned upright according
/// to its orientation tag, together with its colour profile
/// and metadata.
pub fn load(path: &Path) -> Result<Loaded> {
    let (img, meta) = decode(path)?;
    Ok(Loaded { image: img.into_rgba16(), meta })
}

pub fn decode(path: &Path) -> Result<(DynamicImage, Meta)> {
    let reader = ImageReader::open(path)?.with_guessed_format()?;
    let is_tiff = reader.format() == Some(image::ImageFormat::Tiff);
    let mut decoder = reader.into_decoder()?;
    // The same allocation limit `image::open` applies: a corrupt header mustn't be able
    // to request an absurd amount of memory.
    if decoder.total_bytes() > 512 << 20 {
        bail!("the image is too large");
    }
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let icc = decoder.icc_profile().ok().flatten().filter(|p| is_rgb_profile(p));
    let exif = if is_tiff {
        std::fs::File::open(path).ok().and_then(|f| Exif::read(std::io::BufReader::new(f)))
    } else {
        // Some WebP files wrongly keep JPEG's "Exif" prefix.
        let block = decoder.exif_metadata().ok().flatten();
        block.and_then(|b| Exif::read(std::io::Cursor::new(b.strip_prefix(b"Exif\0\0").unwrap_or(&b))))
    };
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    Ok((img, Meta { icc, exif }))
}

/// We always write RGB, so a CMYK or greyscale source's profile must not be attached.
/// Bytes 16..20 of an ICC header name the profile's colour space.
fn is_rgb_profile(icc: &[u8]) -> bool {
    icc.get(16..20) == Some(b"RGB ".as_slice())
}

/// Writes `data` to `path`, replacing an existing file only once everything is safely on
/// disk: a failure (disk full, no permission) leaves the old file as it was.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    // Write through symlinks instead of replacing the link.
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let existing = std::fs::metadata(&target).ok();
    if existing.as_ref().is_some_and(|m| !m.is_file()) {
        // Pipes and devices can't be replaced; write to them directly.
        let mut f = std::fs::OpenOptions::new().write(true).open(&target)?;
        f.write_all(data)?;
        return Ok(f.flush()?);
    }
    let name = target.file_name().context("no file name")?.to_string_lossy().into_owned();
    let tmp = target.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let write = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        if let Some(m) = &existing {
            // Best effort: keep the replaced file's permissions.
            let _ = std::fs::set_permissions(&tmp, m.permissions());
        }
        drop(f);
        std::fs::rename(&tmp, &target)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(())
}

/// The file to write for the name picked in a save dialog. An extension we can write is
/// kept as confirmed; otherwise `ext` is appended (never substituted: `holiday.v2` must
/// not become `holiday.jpg`). The dialog asked about overwriting the picked name, not
/// this new one, so if it exists a free name is used.
pub fn save_target(picked: PathBuf, ext: &str, known: impl Fn(&Path) -> bool) -> PathBuf {
    if known(&picked) {
        return picked;
    }
    let base = picked.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
    (1..)
        .map(|n| picked.with_file_name(if n == 1 { format!("{base}.{ext}") } else { format!("{base}-{n}.{ext}") }))
        .find(|p| !p.exists())
        .expect("some name is free")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mend-io-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn save_target_never_lands_on_an_unconfirmed_file() {
        let d = dir("target");
        let jpg = |p: &Path| p.extension().is_some_and(|e| e == "jpg");
        assert_eq!(save_target(d.join("a.jpg"), "jpg", jpg), d.join("a.jpg"));
        assert_eq!(save_target(d.join("holiday.v2"), "jpg", jpg), d.join("holiday.v2.jpg"));
        std::fs::write(d.join("holiday.v2.jpg"), b"x").unwrap();
        assert_eq!(save_target(d.join("holiday.v2"), "jpg", jpg), d.join("holiday.v2-2.jpg"));
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp_files() {
        let d = dir("atomic");
        let p = d.join("out.bin");
        write_atomic(&p, b"one").unwrap();
        write_atomic(&p, b"two").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
        assert!(write_atomic(&d.join("missing/out.bin"), b"x").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn full_disk_is_reported() {
        assert!(write_atomic(Path::new("/dev/full"), b"data").is_err());
    }

    #[test]
    fn only_rgb_profiles_are_kept() {
        let mut p = vec![0u8; 128];
        p[16..20].copy_from_slice(b"RGB ");
        assert!(is_rgb_profile(&p));
        p[16..20].copy_from_slice(b"CMYK");
        assert!(!is_rgb_profile(&p));
        assert!(!is_rgb_profile(&[]));
    }
}
