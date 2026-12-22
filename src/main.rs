#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

#[cfg(target_os = "linux")]
mod activate;
mod app;
mod engine;
mod imgio;
mod models;
mod update;

use anyhow::{Context, Result, bail};
use engine::{Device, Engine, SamPoint};
use image::{GrayImage, Luma};
use models::ModelId;
use std::path::Path;

const USAGE: &str = "\
Mend: AI object removal / inpainting

USAGE:
  mend [IMAGE]                                     open the editor
  mend --version
  mend inpaint IMAGE MASK OUTPUT [--model lama|migan]
  mend segment IMAGE OUT_MASK.png X,Y [-X,Y ...]   select the object at X,Y (-X,Y excludes)
  mend remove-bg IMAGE OUTPUT.png [--mask OUT_MASK.png]
  mend blur-bg IMAGE OUTPUT [--type gaussian|lens|motion|zoom] [--strength 1-100] [--angle DEG]
               [--depth [--dof 0-100] [--focus X,Y]]   blur by distance, like a real lens
  mend upscale IMAGE OUTPUT [--scale 2|4] [--model fast|quality]
  mend download [lama|migan|sam|birefnet|depth|fast|quality]

All commands take --device auto|gpu|cpu. MASK is an image of the same size; white
(or opaque) pixels are removed. Written masks are 8-bit greyscale PNGs (white =
masked), usable as layer masks in other editors.";

fn main() -> Result<()> {
    // Warnings (e.g. from the file dialog) go to stderr; RUST_LOG=info shows more.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,ort=error,mend::activate=info")).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("-V" | "--version") => {
            println!("mend {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("inpaint") => cli_inpaint(&args[1..]),
        Some("segment") => cli_segment(&args[1..]),
        Some("remove-bg") => cli_remove_bg(&args[1..]),
        Some("upscale") => cli_upscale(&args[1..]),
        Some("blur-bg") => cli_blur_bg(&args[1..]),
        Some("download") => cli_download(&args[1..]),
        _ => app::run(args.first().map(Into::into)),
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// Flags without a value.
const SWITCHES: [&str; 2] = ["--depth", "--no-grain"];

/// Positional arguments: everything that isn't a `--flag` or a flag's value.
fn positional(args: &[String]) -> Vec<&String> {
    let takes_value = |a: &String| a.starts_with("--") && !SWITCHES.contains(&a.as_str());
    args.iter().enumerate().filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !takes_value(&args[i - 1]))).map(|(_, a)| a).collect()
}

fn engine_for(args: &[String], model: ModelId) -> Result<Engine> {
    let device = flag(args, "--device").map_or(Some(Device::Auto), Device::from_name).context("unknown --device")?;
    if !models::is_downloaded(model) {
        cli_download_one(model)?;
    }
    let mut engine = Engine::new(device)?;
    let t = std::time::Instant::now();
    let backend = engine.load(model)?;
    eprintln!("loaded {} on {} in {:.1?}", model.info().name, backend.label(), t.elapsed());
    Ok(engine)
}

fn open_image(path: &str) -> Result<imgio::Loaded> {
    imgio::load(Path::new(path)).with_context(|| format!("opening {path}"))
}

fn save_mask(mask: &GrayImage, path: &str) -> Result<()> {
    app::save_mask(mask, Path::new(path)).with_context(|| format!("writing {path}"))
}

fn cli_segment(args: &[String]) -> Result<()> {
    let pos = positional(args);
    let [input, output, pts @ ..] = &pos[..] else { bail!("{USAGE}") };
    let points = pts
        .iter()
        .map(|p| {
            let (include, xy) = match p.strip_prefix('-') {
                Some(rest) => (false, rest),
                None => (true, p.trim_start_matches('+')),
            };
            let (x, y) = xy.split_once(',').with_context(|| format!("bad point {p}, expected X,Y"))?;
            Ok(SamPoint { x: x.parse()?, y: y.parse()?, include })
        })
        .collect::<Result<Vec<_>>>()?;
    if points.is_empty() {
        bail!("give at least one X,Y point");
    }
    let imgio::Loaded { image: img, .. } = open_image(input)?;
    let mut engine = engine_for(args, ModelId::Sam)?;
    let t = std::time::Instant::now();
    engine.sam_embed(&img, 0)?;
    let e = t.elapsed();
    let t = std::time::Instant::now();
    let mask = engine.sam_mask(0, &points)?;
    eprintln!("encoded in {e:.1?}, decoded in {:.1?}", t.elapsed());
    save_mask(&mask, output)
}

fn cli_remove_bg(args: &[String]) -> Result<()> {
    let [input, output] = positional(args)[..] else { bail!("{USAGE}") };
    let imgio::Loaded { image: img, icc } = open_image(input)?;
    let mut engine = engine_for(args, ModelId::BiRefNet)?;
    let t = std::time::Instant::now();
    let (matte, _) = engine.matte(&img)?;
    eprintln!("matted in {:.1?}", t.elapsed());
    if let Some(m) = flag(args, "--mask") {
        save_mask(&matte, m)?;
    }
    let out = app::apply_matte(&img, &matte);
    app::save_image(&out, Path::new(output), &app::ExportOptions::default(), icc.as_deref())
}

fn cli_blur_bg(args: &[String]) -> Result<()> {
    let [input, output] = positional(args)[..] else { bail!("{USAGE}") };
    let strength: f32 = flag(args, "--strength").unwrap_or("30").parse().context("--strength must be a number")?;
    let angle: f32 = flag(args, "--angle").unwrap_or("0").parse().context("--angle must be a number")?;
    let kind = engine::BlurKind::from_name(flag(args, "--type").unwrap_or("lens"), angle).context("unknown --type")?;
    let use_depth = args.iter().any(|a| a == "--depth");
    let dof: f32 = flag(args, "--dof").unwrap_or("25").parse().context("--dof must be a number")?;
    let focus = match flag(args, "--focus") {
        Some(f) => {
            let (x, y) = f.split_once(',').context("--focus expects X,Y")?;
            Some((x.parse()?, y.parse()?))
        }
        None => None,
    };
    let imgio::Loaded { image: img, icc } = open_image(input)?;
    let mut engine = engine_for(args, ModelId::BiRefNet)?;
    let t = std::time::Instant::now();
    let (matte, _) = engine.matte(&img)?;
    let depth = if use_depth {
        if !models::is_downloaded(ModelId::Depth) {
            cli_download_one(ModelId::Depth)?;
        }
        Some(engine.depth(&img)?.0)
    } else {
        None
    };
    let opts = engine::DepthOptions { focus, dof };
    let out = engine::blur_background(&img, &matte, depth.as_ref().map(|d| (d, &opts)), kind, strength, !args.iter().any(|a| a == "--no-grain"));
    eprintln!("blurred in {:.1?}", t.elapsed());
    app::save_image(&out, Path::new(output), &app::ExportOptions::default(), icc.as_deref())
}

fn cli_upscale(args: &[String]) -> Result<()> {
    let [input, output] = positional(args)[..] else { bail!("{USAGE}") };
    let model = flag(args, "--model").map_or(Some(ModelId::EsrganFast), ModelId::from_name).context("unknown --model")?;
    let factor: u32 = flag(args, "--scale").unwrap_or("4").parse().ok().filter(|f| [2, 4].contains(f)).context("--scale must be 2 or 4")?;
    let imgio::Loaded { image: img, icc } = open_image(input)?;
    let mut engine = engine_for(args, model)?;
    let t = std::time::Instant::now();
    let (out, _) = engine.upscale(&img, model, factor, |_| {})?;
    eprintln!("upscaled to {}x{} in {:.1?}", out.width(), out.height(), t.elapsed());
    app::save_image(&out, Path::new(output), &app::ExportOptions::default(), icc.as_deref())
}

fn cli_inpaint(args: &[String]) -> Result<()> {
    let [input, mask, output] = positional(args)[..] else { bail!("{USAGE}") };
    let model = flag(args, "--model").map_or(Some(ModelId::Lama), ModelId::from_name).context("unknown --model")?;
    let imgio::Loaded { image: img, icc } = open_image(input)?;
    let (m, _) = imgio::decode(Path::new(mask)).with_context(|| format!("opening {mask}"))?;
    let m = if m.color().has_alpha() {
        // Painted-on-transparent masks: use alpha.
        let a = m.to_rgba8();
        GrayImage::from_fn(a.width(), a.height(), |x, y| Luma([a.get_pixel(x, y).0[3]]))
    } else {
        m.to_luma8()
    };
    if m.dimensions() != img.dimensions() {
        bail!("mask is {:?} but image is {:?}", m.dimensions(), img.dimensions());
    }
    let mut engine = engine_for(args, model)?;
    let t = std::time::Instant::now();
    let (out, _) = engine.inpaint(&img, &m, model)?;
    eprintln!("inpainted in {:.1?}", t.elapsed());
    app::save_image(&out, Path::new(output), &app::ExportOptions::default(), icc.as_deref())
}

fn cli_download(args: &[String]) -> Result<()> {
    let ids: Vec<ModelId> = if args.is_empty() {
        models::MODELS.iter().map(|m| m.id).collect()
    } else {
        args.iter().map(|a| ModelId::from_name(a).with_context(|| format!("unknown model {a}"))).collect::<Result<_>>()?
    };
    for id in ids {
        if models::is_downloaded(id) {
            eprintln!("{} already present", id.info().name);
        } else {
            cli_download_one(id)?;
        }
    }
    Ok(())
}

fn cli_download_one(id: ModelId) -> Result<()> {
    let mut last = 0;
    models::download(id, |d, t| {
        let pct = d * 100 / t.max(1);
        if pct != last {
            last = pct;
            eprint!("\rdownloading {} {pct}%", id.info().name);
        }
    })?;
    eprintln!();
    Ok(())
}
