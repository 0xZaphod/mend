#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

mod app;
mod engine;
mod models;

use anyhow::{Context, Result, bail};
use engine::{Device, Engine};
use models::ModelId;

const USAGE: &str = "\
Mend: AI object removal / inpainting

USAGE:
  mend [IMAGE]                                  open the editor
  mend inpaint IMAGE MASK OUTPUT [--model lama|migan] [--device auto|gpu|cpu]
  mend download [lama|migan]                     fetch models ahead of time

MASK is an image of the same size; white (or opaque) pixels are removed.";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("inpaint") => cli_inpaint(&args[1..]),
        Some("download") => cli_download(&args[1..]),
        _ => app::run(args.first().map(Into::into)),
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn cli_inpaint(args: &[String]) -> Result<()> {
    let pos: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--")))
        .map(|(_, a)| a)
        .collect();
    let [input, mask, output] = pos[..] else { bail!("{USAGE}") };
    let model = flag(args, "--model").map_or(Some(ModelId::Lama), ModelId::from_name).context("unknown --model")?;
    let device = flag(args, "--device").map_or(Some(Device::Auto), Device::from_name).context("unknown --device")?;

    if !models::is_downloaded(model) {
        cli_download_one(model)?;
    }
    let img = image::open(input).with_context(|| format!("opening {input}"))?.to_rgba8();
    let m = image::open(mask).with_context(|| format!("opening {mask}"))?;
    let m = if m.color().has_alpha() {
        // Painted-on-transparent masks: use alpha.
        let a = m.to_rgba8();
        image::GrayImage::from_fn(a.width(), a.height(), |x, y| image::Luma([a.get_pixel(x, y).0[3]]))
    } else {
        m.to_luma8()
    };
    if m.dimensions() != img.dimensions() {
        bail!("mask is {:?} but image is {:?}", m.dimensions(), img.dimensions());
    }
    let mut engine = Engine::new(device)?;
    let t = std::time::Instant::now();
    let backend = engine.load(model)?;
    eprintln!("loaded {} on {} in {:.1?}", model.info().name, backend.label(), t.elapsed());
    let t = std::time::Instant::now();
    let (out, _) = engine.inpaint(&img, &m, model)?;
    eprintln!("inpainted in {:.1?}", t.elapsed());
    app::save_image(&out, std::path::Path::new(output), &app::ExportOptions::default())?;
    Ok(())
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
