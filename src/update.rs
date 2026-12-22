//! Update check, and updating the running AppImage in place.
//!
//! The check asks GitHub for the latest release. An AppImage is a single file, so Mend
//! can replace its own: the download is verified against the SHA-256 GitHub lists for it
//! and then renamed over the old file. The running copy keeps using the old one until it
//! exits, and the path stays the same, so launcher entries keep working. Other package
//! types get a link to the release.

use anyhow::{Context, Result, bail};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const LATEST: &str = "https://api.github.com/repos/0xZaphod/mend/releases/latest";

#[derive(Clone, Debug)]
pub struct Update {
    pub version: String,
    /// Release page.
    pub url: String,
    /// The AppImage for this machine, if the release has one with a checksum.
    file: Option<Asset>,
}

#[derive(Clone, Debug)]
struct Asset {
    url: String,
    size: u64,
    sha256: String,
}

#[derive(serde::Deserialize)]
struct Release {
    tag_name: String,
    html_url: String,
    assets: Vec<ReleaseAsset>,
}

#[derive(serde::Deserialize)]
struct ReleaseAsset {
    name: String,
    browser_download_url: String,
    size: u64,
    digest: Option<String>,
}

pub fn current_version() -> String {
    // Lets the self-test build pretend to be an older version.
    #[cfg(feature = "selftest")]
    if let Ok(v) = std::env::var("MEND_SELFTEST_VERSION") {
        return v;
    }
    env!("CARGO_PKG_VERSION").to_string()
}

/// `None` if this is the latest version.
pub fn check() -> Result<Option<Update>> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).build().into();
    let body = agent
        .get(LATEST)
        .header("Accept", "application/vnd.github+json")
        .header("User-Agent", "mend-update-check")
        .call()
        .context("asking GitHub for the latest release")?
        .body_mut()
        .read_to_string()?;
    newer_release(&body, &current_version())
}

fn newer_release(json: &str, current: &str) -> Result<Option<Update>> {
    let r: Release = serde_json::from_str(json).context("unexpected answer from GitHub")?;
    let version = r.tag_name.trim_start_matches('v').to_string();
    let latest = parse_version(&version).with_context(|| format!("unexpected version {version}"))?;
    if parse_version(current).is_some_and(|c| c >= latest) {
        return Ok(None);
    }
    let name = format!("Mend-{version}-{}.AppImage", std::env::consts::ARCH);
    let file = r.assets.into_iter().find(|a| a.name == name).and_then(|a| {
        let sha256 = a.digest?.strip_prefix("sha256:")?.to_ascii_lowercase();
        Some(Asset { url: a.browser_download_url, size: a.size, sha256 })
    });
    Ok(Some(Update { version, url: r.html_url, file }))
}

fn parse_version(v: &str) -> Option<[u32; 3]> {
    let mut it = v.split('.').map(|p| p.parse().ok());
    let v = [it.next()??, it.next()??, it.next()??];
    it.next().is_none().then_some(v)
}

/// The AppImage file we're running from. `$APPIMAGE` alone isn't proof: a Mend installed
/// another way inherits it when started from some other AppImage (a terminal, say), and
/// must not overwrite that one.
pub fn running_appimage() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    own_appimage(&var("APPIMAGE")?, &var("APPDIR")?, &std::env::current_exe().ok()?)
}

fn own_appimage(file: &Path, mount: &Path, exe: &Path) -> Option<PathBuf> {
    if !exe.starts_with(mount.canonicalize().ok()?) {
        return None;
    }
    let file = file.canonicalize().ok()?;
    is_appimage(&file).then_some(file)
}

fn is_appimage(file: &Path) -> bool {
    let mut magic = [0u8; 11];
    std::fs::File::open(file).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic[..4] == b"\x7fELF" && &magic[8..] == b"AI\x02"
}

impl Update {
    /// Whether `install` can replace `running_appimage`.
    pub fn installable(&self) -> bool {
        self.file.is_some() && running_appimage().is_some()
    }

    /// Downloads and verifies the new AppImage and puts it in place of the running one.
    pub fn install(&self, progress: impl FnMut(u64, u64)) -> Result<()> {
        let asset = self.file.as_ref().context("the release has no AppImage for this system")?;
        let target = running_appimage().context("not running from an AppImage")?;
        let resp = crate::models::download_agent().get(&asset.url).call().context("downloading the update")?;
        replace(&target, resp.into_body().into_reader(), asset, progress)
    }
}

fn replace(target: &Path, mut data: impl Read, asset: &Asset, mut progress: impl FnMut(u64, u64)) -> Result<()> {
    use sha2::{Digest, Sha256};
    // Next to the target, so that the rename is atomic.
    let name = target.file_name().context("no file name")?.to_string_lossy();
    let tmp = target.with_file_name(format!(".{name}.{}.part", std::process::id()));
    let mut run = || -> Result<()> {
        // Stays open until after the rename: AppImageLauncher integrates AppImages when
        // it sees them closed after writing, and must not pick up the temporary file.
        let mut f = std::fs::File::create(&tmp).with_context(|| format!("can't write to {}", target.parent().unwrap_or(target).display()))?;
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 16];
        let mut done = 0u64;
        loop {
            let n = data.read(&mut buf).context("downloading the update")?;
            if n == 0 {
                break;
            }
            done += n as u64;
            if done > asset.size {
                bail!("the download is larger than expected");
            }
            f.write_all(&buf[..n])?;
            hash.update(&buf[..n]);
            progress(done, asset.size);
        }
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if done != asset.size || digest != asset.sha256 {
            bail!("the download is incomplete or damaged; nothing was changed");
        }
        if !is_appimage(&tmp) {
            bail!("the download isn't an AppImage; nothing was changed");
        }
        f.set_permissions(std::fs::metadata(target)?.permissions())?;
        f.sync_all()?;
        std::fs::rename(&tmp, target).context("replacing the AppImage")
    };
    run().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(version: &str, digest: &str) -> String {
        format!(
            r#"{{"tag_name":"v{version}","html_url":"https://example.com","assets":[
                {{"name":"Mend-{version}-{}.AppImage","browser_download_url":"https://example.com/a","size":3,"digest":{digest}}}]}}"#,
            std::env::consts::ARCH
        )
    }

    #[test]
    fn only_newer_versions_are_offered() {
        let d = r#""sha256:AB""#;
        assert!(newer_release(&release("0.1.1", d), "0.1.1").unwrap().is_none());
        assert!(newer_release(&release("0.1.1", d), "0.2.0").unwrap().is_none());
        let u = newer_release(&release("0.1.10", d), "0.1.9").unwrap().unwrap();
        assert_eq!((u.version.as_str(), u.file.unwrap().sha256.as_str()), ("0.1.10", "ab"));
        // Without a checksum there's only the link.
        assert!(newer_release(&release("0.2.0", "null"), "0.1.9").unwrap().unwrap().file.is_none());
        assert!(newer_release("{}", "0.1.9").is_err());
    }

    fn appimage(content: &[u8]) -> Vec<u8> {
        [b"\x7fELF\x02\x01\x01\x00AI\x02".as_slice(), content].concat()
    }

    fn asset(data: &[u8]) -> Asset {
        use sha2::{Digest, Sha256};
        Asset { url: String::new(), size: data.len() as u64, sha256: Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect() }
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mend-update-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.canonicalize().unwrap()
    }

    #[test]
    fn replaces_only_with_verified_downloads() {
        let d = dir("replace");
        let target = d.join("Mend.AppImage");
        let (old, new) = (appimage(b"old"), appimage(b"new version"));
        std::fs::write(&target, &old).unwrap();
        let good = asset(&new);
        // Damaged, cut short, too long, and correct but not an AppImage.
        let mut bad = new.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(replace(&target, &bad[..], &good, |_, _| {}).is_err());
        assert!(replace(&target, &new[..5], &good, |_, _| {}).is_err());
        assert!(replace(&target, &[&new[..], b"x"].concat()[..], &good, |_, _| {}).is_err());
        assert!(replace(&target, &b"plain text"[..], &asset(b"plain text"), |_, _| {}).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), old);

        replace(&target, &new[..], &good, |_, _| {}).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), new);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "temporary files left behind");
    }

    #[test]
    fn never_targets_an_appimage_we_dont_run_from() {
        let d = dir("own");
        let file = d.join("Other.AppImage");
        std::fs::write(&file, appimage(b"")).unwrap();
        let mount = d.join("mount");
        std::fs::create_dir_all(&mount).unwrap();
        assert_eq!(own_appimage(&file, &mount, &mount.join("usr/bin/mend")), Some(file.clone()));
        assert_eq!(own_appimage(&file, &mount, Path::new("/usr/bin/mend")), None);
        std::fs::write(&file, b"something else entirely").unwrap();
        assert_eq!(own_appimage(&file, &mount, &mount.join("usr/bin/mend")), None);
    }
}
