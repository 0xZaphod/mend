//! Inference engine: ONNX Runtime sessions on WebGPU (Vulkan / D3D12 / Metal, so any
//! AMD, NVIDIA, Intel or Apple GPU) with automatic CPU fallback, plus the crop /
//! resize / blend strategy that lets 512px models work on arbitrarily large photos.

use crate::models::{self, ModelId};
use anyhow::{Context, Result, anyhow, bail};
use crate::imgio::{Photo, WHITE};
use image::{GrayImage, Luma, imageops};
use ort::{
    environment::Environment,
    ep,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use std::collections::HashMap;

/// Set when the app is closing: long loops stop early so the worker can shut down
/// (and drop ONNX Runtime / Dawn) before the process exits.
pub static CANCEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn check_cancel() -> Result<()> {
    if CANCEL.load(std::sync::atomic::Ordering::Relaxed) {
        bail!("cancelled");
    }
    Ok(())
}

/// Error text when the worker has no SAM embedding for the requested image version.
pub const SAM_CACHE_MISS: &str = "image changed; select again";

/// Edge length every supported model is run at.
const MODEL_SIZE: u32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Device {
    /// GPU when available, otherwise CPU.
    Auto,
    Gpu,
    Cpu,
}

impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Device::Auto => "Auto",
            Device::Gpu => "GPU",
            Device::Cpu => "CPU",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(Device::Auto),
            "gpu" => Some(Device::Gpu),
            "cpu" => Some(Device::Cpu),
            _ => None,
        }
    }
}

/// The backend a session actually ended up on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Gpu,
    Cpu,
}

impl Backend {
    pub fn label(self) -> &'static str {
        match self {
            Backend::Gpu => gpu_api_label(),
            Backend::Cpu => "CPU",
        }
    }
}

fn gpu_api_label() -> &'static str {
    if cfg!(target_os = "windows") {
        "GPU (WebGPU · D3D12)"
    } else if cfg!(target_os = "macos") {
        "GPU (WebGPU · Metal)"
    } else {
        "GPU (WebGPU · Vulkan)"
    }
}

pub struct Engine {
    env: Environment,
    device: Device,
    /// Loaded graphs of each model (e.g. SAM's encoder and decoder) and their backend.
    sessions: HashMap<ModelId, (Vec<Session>, Backend)>,
    sam: Option<SamCache>,
}

/// SAM image embeddings for one image version (`generation`), so clicks only run the decoder.
struct SamCache {
    generation: u64,
    size: (u32, u32),
    embeddings: Vec<(Vec<usize>, Vec<f32>)>,
}

/// A SAM prompt point in image pixels; `include` false marks an area to exclude.
#[derive(Clone, Copy, Debug)]
pub struct SamPoint {
    pub x: f32,
    pub y: f32,
    pub include: bool,
}

/// Nodes that exceed WebGPU's per-shader storage-buffer limit and must run on CPU.
fn force_cpu_nodes(id: ModelId) -> Option<String> {
    match id {
        // BiRefNet's decoder splits tensors into more outputs than WebGPU allows.
        ModelId::BiRefNet => Some(std::iter::once("/decoder/Split".to_string()).chain((1..=49).map(|i| format!("/decoder/Split_{i}"))).collect::<Vec<_>>().join("\n")),
        _ => None,
    }
}

impl Engine {
    pub fn new(device: Device) -> Result<Self> {
        let env = ort::init()
            .with_name("mend")
            .build()
            .map_err(|e| anyhow!("initialising ONNX Runtime: {e}"))?;
        Ok(Self { env, device, sessions: HashMap::new(), sam: None })
    }

    pub fn set_device(&mut self, device: Device) {
        if device != self.device {
            self.device = device;
            self.sessions.clear();
            self.sam = None;
        }
    }

    /// Loads (or returns the cached) sessions for `id`, returning the backend in use.
    pub fn load(&mut self, id: ModelId) -> Result<Backend> {
        if let Some((_, b)) = self.sessions.get(&id) {
            return Ok(*b);
        }
        if !models::is_downloaded(id) {
            bail!("{} is not downloaded yet", id.info().name);
        }
        let try_gpu = matches!(self.device, Device::Auto | Device::Gpu);
        let mut last_err = None;
        if try_gpu {
            match self.build_all(id, true) {
                Ok(s) => {
                    self.sessions.insert(id, (s, Backend::Gpu));
                    return Ok(Backend::Gpu);
                }
                Err(e) if self.device == Device::Auto => {
                    eprintln!("mend: GPU unavailable for {}, falling back to CPU: {e:#}", id.info().name);
                    last_err = Some(e);
                }
                Err(e) => return Err(e.context("GPU (WebGPU) initialisation failed")),
            }
        }
        let s = self.build_all(id, false).map_err(|e| match last_err {
            Some(g) => e.context(format!("GPU also failed: {g:#}")),
            None => e,
        })?;
        self.sessions.insert(id, (s, Backend::Cpu));
        Ok(Backend::Cpu)
    }

    fn build_all(&self, id: ModelId, gpu: bool) -> Result<Vec<Session>> {
        (0..id.info().graphs.len()).map(|i| self.build(&models::graph_path(id, i), gpu, force_cpu_nodes(id))).collect()
    }

    fn build(&self, path: &std::path::Path, gpu: bool, force_cpu: Option<String>) -> Result<Session> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let mut b = Session::builder(&self.env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("{e}"))?;
        if gpu {
            let mut w = ep::WebGPU::default();
            if let Some(nodes) = force_cpu {
                w = w.with_force_cpu_node_names(nodes);
            }
            b = b.with_execution_providers([w.build().error_on_failure()]).map_err(|e| anyhow!("{e}"))?;
        }
        b.commit_from_file(path).with_context(|| format!("loading {}", path.display()))
    }

    /// Inpaints every masked region of `image`. `mask` is image-sized; >127 means "remove".
    /// Pixels outside the (feathered) mask are returned untouched.
    pub fn inpaint(&mut self, image: &Photo, mask: &GrayImage, id: ModelId) -> Result<(Photo, Backend)> {
        let regions = mask_regions(mask);
        if regions.is_empty() {
            bail!("nothing is masked");
        }
        let backend = self.load(id)?;
        let sessions = &mut self.sessions.get_mut(&id).expect("loaded").0;
        let mut out = image.clone();
        for r in regions {
            check_cancel()?;
            let crop = crop_for(r, image.width(), image.height());
            let src = imageops::crop_imm(&out, crop.x, crop.y, crop.w, crop.h).to_image();
            let m = imageops::crop_imm(mask, crop.x, crop.y, crop.w, crop.h).to_image();
            let filled = run_model(&mut sessions[0], id, &src, &m)?;
            blend(&mut out, &filled, &m, crop);
        }
        Ok((out, backend))
    }

    // ------------------------------------------------------------ segmentation (SAM 2.1)

    /// Runs the SAM image encoder unless embeddings for `generation` are cached.
    pub fn sam_embed(&mut self, image: &Photo, generation: u64) -> Result<Backend> {
        let backend = self.load(ModelId::Sam)?;
        let sessions = &mut self.sessions.get_mut(&ModelId::Sam).expect("loaded").0;
        if self.sam.as_ref().is_some_and(|c| c.generation == generation) {
            return Ok(backend);
        }
        let n = SAM_SIZE as usize;
        let px = normalized_nchw(image, SAM_SIZE, SAM_SIZE, IMAGENET_MEAN, IMAGENET_STD);
        let outs = sessions[0].run(ort::inputs![Tensor::from_array(([1usize, 3, n, n], px))?])?;
        let mut embeddings = Vec::new();
        for i in 0..3 {
            let (shape, data) = outs[format!("image_embeddings.{i}").as_str()].try_extract_tensor::<f32>()?;
            embeddings.push((shape.iter().map(|&d| d as usize).collect(), data.to_vec()));
        }
        self.sam = Some(SamCache { generation, size: image.dimensions(), embeddings });
        Ok(backend)
    }

    /// Mask (255 = selected) for the clicked points, at image size. Needs `sam_embed` first.
    pub fn sam_mask(&mut self, generation: u64, points: &[SamPoint]) -> Result<GrayImage> {
        if points.is_empty() {
            bail!("no points");
        }
        let _backend = self.load(ModelId::Sam)?;
        let sessions = &mut self.sessions.get_mut(&ModelId::Sam).expect("loaded").0;
        let cache = self.sam.as_ref().filter(|c| c.generation == generation).context(SAM_CACHE_MISS)?;
        let (w, h) = cache.size;
        let (sx, sy) = (SAM_SIZE as f32 / w as f32, SAM_SIZE as f32 / h as f32);
        let coords: Vec<f32> = points.iter().flat_map(|p| [p.x * sx, p.y * sy]).collect();
        let labels: Vec<i64> = points.iter().map(|p| p.include as i64).collect();
        let k = points.len();
        let emb = |i: usize| Tensor::from_array((cache.embeddings[i].0.clone(), cache.embeddings[i].1.clone()));
        let outs = sessions[1].run(ort::inputs![
            "input_points" => Tensor::from_array(([1usize, 1, k, 2], coords))?,
            "input_labels" => Tensor::from_array(([1usize, 1, k], labels))?,
            "input_boxes" => Tensor::from_array(([1usize, 0, 4], Vec::<f32>::new()))?,
            "image_embeddings.0" => emb(0)?,
            "image_embeddings.1" => emb(1)?,
            "image_embeddings.2" => emb(2)?,
        ])?;
        let (_, iou) = outs["iou_scores"].try_extract_tensor::<f32>()?;
        let (mshape, masks) = outs["pred_masks"].try_extract_tensor::<f32>()?;
        // pred_masks: [1, 1, 3, mh, mw] logits; take the candidate SAM scores best.
        let (mh, mw) = (mshape[3] as usize, mshape[4] as usize);
        let best = (0..iou.len()).max_by(|&a, &b| iou[a].total_cmp(&iou[b])).unwrap_or(0);
        let logits = &masks[best * mh * mw..(best + 1) * mh * mw];
        // Upsample logits bilinearly to image size, then threshold at 0.
        let lo = image::ImageBuffer::<Luma<f32>, Vec<f32>>::from_raw(mw as u32, mh as u32, logits.to_vec()).context("mask shape")?;
        let up = imageops::resize(&lo, w, h, imageops::FilterType::Triangle);
        Ok(GrayImage::from_fn(w, h, |x, y| Luma([if up.get_pixel(x, y).0[0] > 0.0 { 255 } else { 0 }])))
    }

    // ------------------------------------------------------------ background removal

    /// Foreground matte (255 = subject) at image size.
    pub fn matte(&mut self, image: &Photo) -> Result<(GrayImage, Backend)> {
        let backend = self.load(ModelId::BiRefNet)?;
        let (w, h) = image.dimensions();
        let full = self.matte_pass(image)?;
        // Second pass on a crop around the subject: the model works at 1024², so on a
        // big photo a crop shows fine detail (horns, hair) at a higher resolution.
        let Some(r) = bbox_above(&full, 128) else { return Ok((full, backend)) };
        let pad = (r.w.max(r.h) / 8).max(16);
        let x0 = r.x.saturating_sub(pad);
        let y0 = r.y.saturating_sub(pad);
        let x1 = (r.x + r.w + pad).min(w);
        let y1 = (r.y + r.h + pad).min(h);
        let (cw, ch) = (x1 - x0, y1 - y0);
        if cw.max(ch) as f32 > w.max(h) as f32 * 0.85 || cw.max(ch) <= MATTE_SIZE {
            return Ok((full, backend));
        }
        let crop = imageops::crop_imm(image, x0, y0, cw, ch).to_image();
        let detail = self.matte_pass(&crop)?;
        // Use the crop's matte inside, feathering into the full-image matte at the border.
        let feather = (pad / 2).max(1) as f32;
        let mut out = full;
        for y in 0..ch {
            for x in 0..cw {
                // Feather only from crop edges inside the image; at the image border the
                // crop's matte is used as is.
                let far = u32::MAX;
                let edge = [
                    if x0 > 0 { x } else { far },
                    if y0 > 0 { y } else { far },
                    if x1 < w { cw - 1 - x } else { far },
                    if y1 < h { ch - 1 - y } else { far },
                ]
                .into_iter()
                .min()
                .unwrap() as f32;
                let t = (edge / feather).min(1.0);
                let p = out.get_pixel_mut(x0 + x, y0 + y);
                p.0[0] = (p.0[0] as f32 * (1.0 - t) + detail.get_pixel(x, y).0[0] as f32 * t).round() as u8;
            }
        }
        Ok((out, backend))
    }

    fn matte_pass(&mut self, image: &Photo) -> Result<GrayImage> {
        let sessions = &mut self.sessions.get_mut(&ModelId::BiRefNet).expect("loaded").0;
        let n = MATTE_SIZE as usize;
        let px = normalized_nchw(image, MATTE_SIZE, MATTE_SIZE, IMAGENET_MEAN, IMAGENET_STD);
        let outs = sessions[0].run(ort::inputs![Tensor::from_array(([1usize, 3, n, n], px))?])?;
        let (_, d) = outs[0].try_extract_tensor::<f32>()?;
        // The export returns logits; squash to 0..1.
        let small = image::ImageBuffer::<Luma<f32>, Vec<f32>>::from_raw(MATTE_SIZE, MATTE_SIZE, d.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect())
            .context("matte shape")?;
        let (w, h) = image.dimensions();
        let up = imageops::resize(&small, w, h, imageops::FilterType::CatmullRom);
        Ok(GrayImage::from_fn(w, h, |x, y| Luma([(up.get_pixel(x, y).0[0].clamp(0.0, 1.0) * 255.0).round() as u8])))
    }

    // ------------------------------------------------------------ depth

    /// Relative depth at image size (1 = nearest). Depth Anything V2 takes the image
    /// with its short side at 518 px and both sides a multiple of 14.
    pub fn depth(&mut self, image: &Photo) -> Result<(DepthMap, Backend)> {
        let backend = self.load(ModelId::Depth)?;
        let sessions = &mut self.sessions.get_mut(&ModelId::Depth).expect("loaded").0;
        let (w, h) = image.dimensions();
        // Short side 518 as trained, but cap the long side too: attention memory grows
        // with the square of the token count, so panoramas would need many GB.
        let s = (518.0 / w.min(h).max(1) as f32).min(1036.0 / w.max(h).max(1) as f32);
        let m14 = |v: f32| ((v / 14.0).round() as u32).max(1) * 14;
        let (rw, rh) = (m14(w as f32 * s), m14(h as f32 * s));
        let px = normalized_nchw(image, rw, rh, IMAGENET_MEAN, IMAGENET_STD);
        let outs = sessions[0].run(ort::inputs![Tensor::from_array(([1usize, 3, rh as usize, rw as usize], px))?])?;
        let (shape, d) = outs[0].try_extract_tensor::<f32>()?;
        let (oh, ow) = (shape[1] as u32, shape[2] as u32);
        let (lo, hi) = d.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let span = (hi - lo).max(1e-6);
        let small = DepthMap::from_raw(ow, oh, d.iter().map(|v| (v - lo) / span).collect()).context("depth shape")?;
        Ok((imageops::resize(&small, w, h, imageops::FilterType::Triangle), backend))
    }

    // ------------------------------------------------------------ upscaling

    /// Upscales by `factor` (2 or 4; the model is 4×, 2× is downsampled from it) in
    /// overlapping tiles. `progress` gets 0..1.
    pub fn upscale(&mut self, image: &Photo, id: ModelId, factor: u32, mut progress: impl FnMut(f32)) -> Result<(Photo, Backend)> {
        let backend = self.load(id)?;
        let sessions = &mut self.sessions.get_mut(&id).expect("loaded").0;
        let session = &mut sessions[0];
        let (w, h) = image.dimensions();
        let t = UPSCALE_TILE;
        let step = t - 2 * UPSCALE_PAD;
        let (nx, ny) = (w.div_ceil(step), h.div_ceil(step));
        let mut out = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(w * 4, h * 4);
        let plane = (t * t) as usize;
        for ty in 0..ny {
            for tx in 0..nx {
                check_cancel()?;
                // Tile origin in source pixels (may hang off the edge; edges are replicated).
                let ox = (tx * step) as i64 - UPSCALE_PAD as i64;
                let oy = (ty * step) as i64 - UPSCALE_PAD as i64;
                let mut buf = vec![0f32; 3 * plane];
                for y in 0..t {
                    for x in 0..t {
                        let sx = (ox + x as i64).clamp(0, w as i64 - 1) as u32;
                        let sy = (oy + y as i64).clamp(0, h as i64 - 1) as u32;
                        let p = image.get_pixel(sx, sy).0;
                        let i = (y * t + x) as usize;
                        for c in 0..3 {
                            buf[c * plane + i] = p[c] as f32 / WHITE;
                        }
                    }
                }
                let outs = session.run(ort::inputs![Tensor::from_array(([1usize, 3, t as usize, t as usize], buf))?])?;
                let (_, d) = outs[0].try_extract_tensor::<f32>()?;
                let ot = (t * 4) as usize;
                let oplane = ot * ot;
                // Copy the tile's centre (without the padding) into place.
                for y in UPSCALE_PAD * 4..(UPSCALE_PAD + step) * 4 {
                    let gy = (oy * 4 + y as i64) as u32;
                    if gy >= h * 4 {
                        break;
                    }
                    for x in UPSCALE_PAD * 4..(UPSCALE_PAD + step) * 4 {
                        let gx = (ox * 4 + x as i64) as u32;
                        if gx >= w * 4 {
                            break;
                        }
                        let i = y as usize * ot + x as usize;
                        let px = std::array::from_fn(|c| (d[c * oplane + i].clamp(0.0, 1.0) * WHITE).round() as u16);
                        out.put_pixel(gx, gy, image::Rgb(px));
                    }
                }
                progress((ty * nx + tx + 1) as f32 / (nx * ny) as f32);
            }
        }
        // Alpha isn't modelled: scale it conventionally.
        let alpha_used = image.pixels().any(|p| p.0[3] < u16::MAX);
        let (fw, fh) = (w * factor, h * factor);
        let rgb = if factor == 4 { out } else { imageops::resize(&out, fw, fh, imageops::FilterType::Lanczos3) };
        let alpha = alpha_used.then(|| {
            let a = image::ImageBuffer::<Luma<u16>, Vec<u16>>::from_fn(w, h, |x, y| Luma([image.get_pixel(x, y).0[3]]));
            imageops::resize(&a, fw, fh, imageops::FilterType::Lanczos3)
        });
        let res = Photo::from_fn(fw, fh, |x, y| {
            let p = rgb.get_pixel(x, y).0;
            image::Rgba([p[0], p[1], p[2], alpha.as_ref().map_or(u16::MAX, |a| a.get_pixel(x, y).0[0])])
        });
        Ok((res, backend))
    }
}

const SAM_SIZE: u32 = 1024;
const MATTE_SIZE: u32 = 1024;
const UPSCALE_TILE: u32 = 128;
const UPSCALE_PAD: u32 = 8;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Bounding box of pixels above `threshold`.
fn bbox_above(m: &GrayImage, threshold: u8) -> Option<Rect> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in m.enumerate_pixels() {
        if p.0[0] > threshold {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    (x0 <= x1).then(|| Rect { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 })
}

/// Resizes to `w`×`h` (aspect not kept, as SAM/BiRefNet expect) and returns
/// mean/std-normalised NCHW floats.
fn normalized_nchw(image: &Photo, w: u32, h: u32, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let r = imageops::resize(image, w, h, imageops::FilterType::Triangle);
    let plane = (w * h) as usize;
    let mut v = vec![0f32; 3 * plane];
    for (i, p) in r.pixels().enumerate() {
        for c in 0..3 {
            v[c * plane + i] = (p.0[c] as f32 / WHITE - mean[c]) / std[c];
        }
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    fn x1(&self) -> u32 {
        self.x + self.w
    }
    fn y1(&self) -> u32 {
        self.y + self.h
    }
    fn overlaps(&self, o: &Rect) -> bool {
        self.x < o.x1() && o.x < self.x1() && self.y < o.y1() && o.y < self.y1()
    }
    fn union(&self, o: &Rect) -> Rect {
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Rect { x, y, w: self.x1().max(o.x1()) - x, h: self.y1().max(o.y1()) - y }
    }
}

/// Bounding boxes of separate masked areas (on an 8px grid), merged when their
/// context windows would overlap. Processing them separately keeps small fixes at
/// full resolution even when strokes are far apart on a large photo.
fn mask_regions(mask: &GrayImage) -> Vec<Rect> {
    const CELL: u32 = 8;
    let (w, h) = mask.dimensions();
    let (gw, gh) = (w.div_ceil(CELL), h.div_ceil(CELL));
    let mut grid = vec![false; (gw * gh) as usize];
    for (x, y, p) in mask.enumerate_pixels() {
        if p.0[0] > 127 {
            grid[((y / CELL) * gw + x / CELL) as usize] = true;
        }
    }
    let mut seen = vec![false; grid.len()];
    let mut boxes = Vec::new();
    for start in 0..grid.len() {
        if !grid[start] || seen[start] {
            continue;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            let (cx, cy) = (i as u32 % gw, i as u32 / gw);
            x0 = x0.min(cx);
            y0 = y0.min(cy);
            x1 = x1.max(cx);
            y1 = y1.max(cy);
            for (dx, dy) in [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
                if nx < 0 || ny < 0 || nx >= gw as i32 || ny >= gh as i32 {
                    continue;
                }
                let j = (ny as u32 * gw + nx as u32) as usize;
                if grid[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        let x = x0 * CELL;
        let y = y0 * CELL;
        boxes.push(Rect { x, y, w: ((x1 + 1) * CELL).min(w) - x, h: ((y1 + 1) * CELL).min(h) - y });
    }
    // Merge boxes whose crop windows overlap, until stable.
    loop {
        let mut merged = false;
        'outer: for i in 0..boxes.len() {
            for j in i + 1..boxes.len() {
                if crop_for(boxes[i], w, h).overlaps(&crop_for(boxes[j], w, h)) {
                    boxes[i] = boxes[i].union(&boxes[j]);
                    boxes.swap_remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            return boxes;
        }
    }
}

/// The context window around a masked box: the box plus a margin of half its size,
/// at least the model size (so small fixes run at native resolution), clamped to the image.
fn crop_for(r: Rect, img_w: u32, img_h: u32) -> Rect {
    let extent = r.w.max(r.h);
    let side = (extent + 2 * (extent / 2).max(32)).max(MODEL_SIZE);
    let (cw, ch) = (side.min(img_w), side.min(img_h));
    let cx = r.x + r.w / 2;
    let cy = r.y + r.h / 2;
    let x = cx.saturating_sub(cw / 2).min(img_w - cw);
    let y = cy.saturating_sub(ch / 2).min(img_h - ch);
    Rect { x, y, w: cw, h: ch }
}

/// Runs the model on one crop: letterboxes it into a 512² canvas (edge-replicated
/// padding, unmasked), and returns the result at the crop's original size.
fn run_model(session: &mut Session, id: ModelId, src: &Photo, mask: &GrayImage) -> Result<Photo> {
    let (cw, ch) = src.dimensions();
    let n = MODEL_SIZE;
    let scale = n as f32 / cw.max(ch) as f32;
    let rw = ((cw as f32 * scale).round() as u32).clamp(1, n);
    let rh = ((ch as f32 * scale).round() as u32).clamp(1, n);
    let src_r = if (rw, rh) == (cw, ch) { src.clone() } else { imageops::resize(src, rw, rh, imageops::FilterType::Lanczos3) };
    // Shrinking a large crop turns the edge of the mask, or all of a thin stroke, into
    // partly covered cells. Those still contain what's being removed, so any coverage
    // counts as hole; otherwise the model sees the object and paints it back.
    let binary = GrayImage::from_fn(cw, ch, |x, y| Luma([if mask.get_pixel(x, y).0[0] > 127 { 255 } else { 0 }]));
    let shrunk = rw < cw || rh < ch;
    let mask_r = if (rw, rh) == (cw, ch) { binary } else { imageops::resize(&binary, rw, rh, imageops::FilterType::Triangle) };
    let threshold = if shrunk { 0 } else { 127 };

    let plane = (n * n) as usize;
    let mut rgb = vec![0u16; 3 * plane];
    let mut hole = vec![false; plane];
    for y in 0..n {
        for x in 0..n {
            let i = (y * n + x) as usize;
            let p = src_r.get_pixel(x.min(rw - 1), y.min(rh - 1)).0;
            rgb[i] = p[0];
            rgb[plane + i] = p[1];
            rgb[2 * plane + i] = p[2];
            hole[i] = x < rw && y < rh && mask_r.get_pixel(x, y).0[0] > threshold;
        }
    }

    let shape = [1usize, 3, n as usize, n as usize];
    let mshape = [1usize, 1, n as usize, n as usize];
    let out_rgb: Vec<u16> = match id {
        ModelId::Lama => {
            // LaMa: image 0..1 float, mask 1 = hole; output 0..255 float.
            let img: Vec<f32> = rgb.iter().map(|&v| v as f32 / WHITE).collect();
            let m: Vec<f32> = hole.iter().map(|&h| if h { 1.0 } else { 0.0 }).collect();
            let outs = session.run(ort::inputs![Tensor::from_array((shape, img))?, Tensor::from_array((mshape, m))?])?;
            let (_, d) = outs[0].try_extract_tensor::<f32>()?;
            d.iter().map(|&v| (v.clamp(0.0, 255.0) / 255.0 * WHITE).round() as u16).collect()
        }
        ModelId::Migan => {
            // MI-GAN pipeline: uint8 image, uint8 mask with 255 = keep, 0 = hole; uint8 output.
            let rgb8: Vec<u8> = rgb.iter().map(|&v| ((v as u32 + 128) / 257) as u8).collect();
            let m: Vec<u8> = hole.iter().map(|&h| if h { 0 } else { 255 }).collect();
            let outs = session.run(ort::inputs![Tensor::from_array((shape, rgb8.clone()))?, Tensor::from_array((mshape, m))?])?;
            let (_, d) = outs[0].try_extract_tensor::<u8>()?;
            // Where the model passed the photo through, keep its full 16 bits.
            d.iter().enumerate().map(|(i, &v)| if rgb8.get(i) == Some(&v) { rgb[i] } else { v as u16 * 257 }).collect()
        }
        other => bail!("{} is not an inpainting model", other.info().name),
    };
    if out_rgb.len() != 3 * plane {
        bail!("unexpected model output size {}", out_rgb.len());
    }

    let mut res = Photo::new(rw, rh);
    for (x, y, p) in res.enumerate_pixels_mut() {
        let i = (y * n + x) as usize;
        *p = image::Rgba([out_rgb[i], out_rgb[plane + i], out_rgb[2 * plane + i], u16::MAX]);
    }
    Ok(if (rw, rh) == (cw, ch) { res } else { imageops::resize(&res, cw, ch, imageops::FilterType::Lanczos3) })
}

/// Copies `filled` into `out` inside the mask, with a slightly grown and feathered
/// edge so the patch blends without a seam. Alpha of the original is preserved.
fn blend(out: &mut Photo, filled: &Photo, mask: &GrayImage, at: Rect) {
    let grow = 3.0f32;
    let mut alpha = GrayImage::from_fn(mask.width(), mask.height(), |x, y| Luma([if mask.get_pixel(x, y).0[0] > 127 { 255 } else { 0 }]));
    alpha = imageops::blur(&alpha, grow);
    for (x, y, a) in alpha.enumerate_pixels() {
        // Re-saturate the blurred mask: full strength inside, soft ramp just outside.
        // Everything masked is replaced completely, however small the spot.
        let t = if mask.get_pixel(x, y).0[0] > 127 { 1.0 } else { ((a.0[0] as f32 / 255.0) * 2.5).min(1.0) };
        if t <= 0.0 {
            continue;
        }
        let f = filled.get_pixel(x, y).0;
        let o = out.get_pixel_mut(at.x + x, at.y + y);
        for c in 0..3 {
            o.0[c] = (o.0[c] as f32 * (1.0 - t) + f[c] as f32 * t).round() as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_spots_are_replaced_completely() {
        let mut out = Photo::from_pixel(40, 40, image::Rgba([0, 0, 0, u16::MAX]));
        let filled = Photo::from_pixel(40, 40, image::Rgba([36_000, 36_000, 36_000, u16::MAX]));
        let mask = GrayImage::from_fn(40, 40, |x, y| Luma([if x == 20 && y == 20 { 255 } else { 0 }]));
        blend(&mut out, &filled, &mask, Rect { x: 0, y: 0, w: 40, h: 40 });
        assert_eq!(out.get_pixel(20, 20).0[0], 36_000);
    }

    #[test]
    fn crop_is_clamped_and_covers_box() {
        let r = Rect { x: 990, y: 5, w: 10, h: 10 };
        let c = crop_for(r, 1000, 300);
        assert_eq!((c.w, c.h), (512, 300));
        assert!(c.x <= r.x && c.x1() >= r.x1() && c.x1() <= 1000);
    }

    #[test]
    fn far_apart_strokes_are_separate_regions() {
        let mut m = GrayImage::new(4000, 3000);
        for (x, y) in [(100, 100), (3800, 2800)] {
            for dy in 0..20 {
                for dx in 0..20 {
                    m.put_pixel(x + dx, y + dy, Luma([255]));
                }
            }
        }
        assert_eq!(mask_regions(&m).len(), 2);
        m.put_pixel(300, 120, Luma([255]));
        assert_eq!(mask_regions(&m).len(), 2, "nearby stroke merges into first region");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum BlurKind {
    Gaussian,
    /// Disc-shaped (bokeh) blur that turns highlights into discs, like a wide aperture.
    Lens,
    /// Straight streaks at `angle` degrees (0 = horizontal).
    Motion { angle: f32 },
    /// Radial streaks towards the subject, like zooming during the exposure.
    Zoom,
}

impl BlurKind {
    pub fn from_name(s: &str, angle: f32) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "gaussian" => BlurKind::Gaussian,
            "lens" | "bokeh" => BlurKind::Lens,
            "motion" => BlurKind::Motion { angle },
            "zoom" | "radial" => BlurKind::Zoom,
            _ => return None,
        })
    }
}

/// Relative depth per pixel, 0 = farthest, 1 = nearest (normalised disparity).
pub type DepthMap = image::ImageBuffer<Luma<f32>, Vec<f32>>;

/// How depth controls the blur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthOptions {
    /// Point (image pixels) whose distance stays sharp; `None` = the subject's distance.
    pub focus: Option<(f32, f32)>,
    /// 0–100: how much depth around the focus stays sharp.
    pub dof: f32,
}

/// Depth slices on each side of the focus (far and near); pixels split between neighbours.
const DEPTH_LEVELS: usize = 4;
/// Depth distance (normalised disparity) over which blur ramps from none to full.
const DEPTH_RAMP: f32 = 0.3;
/// Clipped point highlights get up to this much extra energy before blurring.
const HIGHLIGHT_GAIN: f32 = 3.0;

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// Highlight reconstruction for blurring: bright spots much brighter than their
/// surroundings (lights, glints) were clipped by the sensor and really carried more
/// light, so they get extra energy and blur into bright bokeh instead of fading.
/// Large bright areas (sky, snow) aren't brighter than their surroundings and stay as is.
fn expand_highlights(lin: &Planes, w: usize, h: usize) -> Planes {
    let lum: Vec<f32> = (0..w * h).map(|i| 0.2126 * lin[0][i] + 0.7152 * lin[1][i] + 0.0722 * lin[2][i]).collect();
    let bright: Vec<f32> = lum.iter().map(|l| ((l - 0.6) / 0.35).clamp(0.0, 1.0)).collect();
    // Share of the neighbourhood that is bright: small for a point light, large for a
    // bright surface or texture.
    let r = (w.max(h) / 100).max(2);
    let mut share = bright.clone();
    let mut t = vec![0f32; w * h];
    box_blur_h(&share, &mut t, w, h, r);
    box_blur_v(&t, &mut share, w, h, r);
    let gain: Vec<f32> = (0..w * h)
        .map(|i| {
            let isolated = (1.0 - share[i] / 0.15).clamp(0.0, 1.0);
            1.0 + HIGHLIGHT_GAIN * bright[i] * bright[i] * isolated
        })
        .collect();
    std::array::from_fn(|c| lin[c].iter().zip(&gain).map(|(v, g)| v * g).collect())
}

/// Three full-resolution float planes.
type Planes = [Vec<f32>; 3];

/// Blurs everything but the subject (`matte`: 255 = subject). `strength` 1–100 scales
/// with image size (100 ≈ a 10 %-of-the-longer-side blur radius).
///
/// Rendering works like a camera: in linear light with clipped highlights expanded
/// (so bokeh stays bright), and as depth layers composited back to front, so blur of
/// near things spreads over what's behind them. Without depth, everything but the
/// subject is one far layer. With depth, blur (the circle of confusion) grows with the
/// disparity difference from the focus, in front and behind.
///
/// The subject mask is snapped to image edges (guided filter) and the subject's edge
/// colours are separated from the background (colour decontamination), so no background
/// ghosts through hair, horns or fur. `grain` re-adds noise matching the photo's own in
/// blurred areas, which otherwise look unnaturally clean.
pub fn blur_background(
    image: &Photo,
    matte: &GrayImage,
    depth: Option<(&DepthMap, &DepthOptions)>,
    kind: BlurKind,
    strength: f32,
    grain: bool,
) -> Photo {
    let (w, h) = image.dimensions();
    let radius = (strength.clamp(0.0, 100.0) / 100.0) * 0.1 * w.max(h) as f32;
    if w == 0 || h == 0 || radius < 1.0 {
        return image.clone();
    }
    let n = (w * h) as usize;
    // Focused on a picked point rather than the subject: depth alone decides, so the
    // subject is treated like everything else.
    let picked_focus = depth.is_some_and(|(_, o)| o.focus.is_some());
    let alpha: Vec<f32> = if picked_focus {
        vec![0.0; n]
    } else if matte.dimensions() == (w, h) {
        matte.pixels().map(|p| p.0[0] as f32 / 255.0).collect()
    } else {
        imageops::resize(matte, w, h, imageops::FilterType::Triangle).pixels().map(|p| p.0[0] as f32 / 255.0).collect()
    };

    // Linear light.
    let lin: Planes = std::array::from_fn(|c| image.pixels().map(|p| srgb_to_linear(p.0[c] as f32 / WHITE)).collect());
    let luma: Vec<f32> = image.pixels().map(|p| (0.299 * p.0[0] as f32 + 0.587 * p.0[1] as f32 + 0.114 * p.0[2] as f32) / WHITE).collect();

    // Subject mask snapped to edges, and the subject's own colour at its edges.
    let has_subject = alpha.iter().any(|&a| a > 0.5);

    let alpha = if has_subject { refine_matte(&alpha, &luma, w as usize, h as usize) } else { alpha };
    let fg = if has_subject { decontaminate_edges(&lin, &alpha, w as usize, h as usize) } else { lin.clone() };

    // Signed defocus per pixel: -1 = farthest blur, 0 = sharp, +1 = nearest blur.
    let defocus: Vec<f32> = match depth {
        None => vec![-1.0; n],
        Some((dmap, opts)) => {
            let resized;
            let dmap = if dmap.dimensions() == (w, h) {
                dmap
            } else {
                resized = imageops::resize(dmap, w, h, imageops::FilterType::Triangle);
                &resized
            };
            let mask_img = GrayImage::from_fn(w, h, |x, y| Luma([(alpha[(y * w + x) as usize] * 255.0) as u8]));
            let focus = focus_depth(dmap, &mask_img, opts.focus);
            let tolerance = opts.dof.clamp(0.0, 100.0) / 100.0 * 0.3;
            dmap.pixels()
                .map(|d| {
                    let s = d.0[0] - focus;
                    s.signum() * ((s.abs() - tolerance) / DEPTH_RAMP).clamp(0.0, 1.0)
                })
                .collect()
        }
    };

    // The depth model's edges are crisp steps; blurred through a lens, the change from
    // sharp to defocused is gradual. Smooth the defocus map in proportion to the blur
    // radius (subject excluded, so the area around it gets no sharp halo).
    let defocus: Vec<f32> = if depth.is_some() {
        let (wu, hu) = (w as usize, h as usize);
        let sigma = radius / 5.0;
        let mut wsum: Vec<f32> = alpha.iter().map(|a| 1.0 - a).collect();
        let mut dsum: Vec<f32> = defocus.iter().zip(&wsum).map(|(d, w)| d * w).collect();
        gaussian_approx(&mut wsum, wu, hu, sigma);
        gaussian_approx(&mut dsum, wu, hu, sigma);
        (0..n).map(|i| if wsum[i] > 1e-4 { (dsum[i] / wsum[i]).clamp(-1.0, 1.0) } else { defocus[i] }).collect()
    } else {
        defocus
    };

    // Values that get blurred: linear light with clipped point highlights expanded.
    let bright = expand_highlights(&lin, w as usize, h as usize);

    let centre = depth.and_then(|(_, o)| o.focus).unwrap_or_else(|| {
        let (mut sx, mut sy, mut sm) = (0f64, 0f64, 0f64);
        for (i, &a) in alpha.iter().enumerate() {
            sx += (i % w as usize) as f64 * a as f64;
            sy += (i / w as usize) as f64 * a as f64;
            sm += a as f64;
        }
        if sm > 0.0 { ((sx / sm) as f32, (sy / sm) as f32) } else { (w as f32 / 2.0, h as f32 / 2.0) }
    });

    // Slice j ∈ [-L, L] sits at defocus j/L; each pixel's weight is split between the two
    // nearest slices. The subject belongs entirely to the sharp slice 0.
    let l = DEPTH_LEVELS as i32;
    let membership = |i: usize, j: i32| -> f32 {
        let t = defocus[i] * l as f32;
        (1.0 - (t - j as f32).abs()).max(0.0) * (1.0 - alpha[i])
    };
    let wu = w as usize;
    let field = |j: i32| {
        blur_field(&bright, wu, h as usize, |i| membership(i, j), kind, radius * j.unsigned_abs() as f32 / l as f32, centre)
    };
    // What shows through where layers don't fully cover, mostly behind out-of-focus
    // near objects: an estimate of the hidden background from everything that isn't
    // near (in-focus surroundings included), blurred moderately. Using the near objects
    // themselves would make them look like flat cut-outs; using the subject would make
    // it glow into its surroundings.
    let near_share = |i: usize| -> f32 { (1..=l).map(|j| membership(i, j)).sum::<f32>() };
    let fallback = blur_field(&lin, wu, h as usize, |i| (1.0 - near_share(i)).max(0.0) * (1.0 - alpha[i]), BlurKind::Gaussian, radius * 0.5, centre)
        .or_else(|| blur_field(&bright, wu, h as usize, |i| 1.0 - alpha[i], kind, radius, centre));
    // Back to front: far slices (largest blur first), sharp slice, near slices.
    let order: Vec<i32> = (-l..0).chain(1..=l).collect();
    let fields: Vec<(i32, Option<BlurField>)> = std::thread::scope(|sc| {
        let handles: Vec<_> = order.iter().map(|&j| (j, sc.spawn(move || field(j)))).collect();
        handles.into_iter().map(|(j, hd)| (j, hd.join().ok().flatten())).collect()
    });

    // Grain: blurring removes the photo's noise; add matching noise back where blurred.
    let sigma = if grain { estimate_noise(&luma, wu, h as usize) } else { 0.0 };

    // Composite back to front and convert to sRGB, in parallel row bands.
    // Weights per pixel: the sharp slice (in-focus background + subject) occludes the far
    // slices, far slices are summed (a pixel's weight is split between neighbouring
    // slices, so stacking them with "over" would let the fill leak through), the fill
    // only takes what nothing else covers, and near slices go on top of it all.
    let composite = |i: usize| -> [f32; 3] {
        let (x, y) = ((i % wu) as u32, (i / wu) as u32);
        let fill: [f32; 3] = match &fallback {
            Some(f) => f.sample(x, y),
            None => std::array::from_fn(|c| lin[c][i]),
        };
        // Per side: coverage-weighted colour, and two coverage measures: the union of what
        // spreads in from each slice (1 - Π(1 - cov)), and this pixel's own share of that
        // side. Coverage from different slices overlaps, so summing it would overstate it;
        // but a pixel split between two slices of the same side is fully covered.
        let (mut far_s, mut far_c, mut far_u, mut near_s, mut near_c, mut near_u) = ([0f32; 3], 0f32, 1f32, [0f32; 3], 0f32, 1f32);
        for (j, f) in &fields {
            if let Some(f) = f {
                let cov = f.coverage(x, y);
                if cov <= 0.0 {
                    continue;
                }
                let col = f.sample(x, y);
                let (sum, c, u) = if *j < 0 { (&mut far_s, &mut far_c, &mut far_u) } else { (&mut near_s, &mut near_c, &mut near_u) };
                for k in 0..3 {
                    sum[k] += col[k] * cov;
                }
                *c += cov;
                *u *= 1.0 - cov;
            }
        }
        let own = |js: std::ops::RangeInclusive<i32>| js.map(|j| membership(i, j)).sum::<f32>();
        // A side too small to be rendered as a layer (e.g. a tiny corner of background) has
        // no colour here; giving it weight would paint it black. The fill covers it.
        let far_cov = if far_c > 0.0 { (1.0 - far_u).max(own(-l..=-1)) } else { 0.0 };
        let near_cov = if near_c > 0.0 { (1.0 - near_u).max(own(1..=l)) } else { 0.0 };
        let (m0, a) = (membership(i, 0), alpha[i]);
        let sharp_w = (m0 + a).min(1.0);
        // Sharp parts use the unexpanded values, so they come out exactly as they were.
        let sharp: [f32; 3] = if m0 + a > 0.0 { std::array::from_fn(|c| (lin[c][i] * m0 + fg[c][i] * a) / (m0 + a)) } else { [0.0; 3] };
        let near_w = near_cov.min(1.0);
        let far_w = far_cov.min(1.0 - sharp_w).max(0.0);
        let fill_w = (1.0 - sharp_w - far_w - near_w).max(0.0);
        let den = sharp_w + far_w + fill_w;
        let back: [f32; 3] = std::array::from_fn(|c| {
            if den <= 0.0 {
                return fill[c];
            }
            let far = if far_c > 0.0 { far_s[c] / far_c } else { 0.0 };
            (sharp[c] * sharp_w + far * far_w + fill[c] * fill_w) / den
        });
        let px: [f32; 3] = std::array::from_fn(|c| {
            let near = if near_c > 0.0 { near_s[c] / near_c } else { 0.0 };
            near * near_w + back[c] * (1.0 - near_w)
        });
        // Like a sensor: anything brighter than white clips.
        px.map(|v| v.min(1.0))
    };
    let mut res = image.clone();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let band = (n.div_ceil(threads)).div_ceil(wu).max(1) * wu * 4;
    std::thread::scope(|sc| {
        for (bi, chunk) in res.as_mut().chunks_mut(band).enumerate() {
            let composite = &composite;
            let (defocus, alpha) = (&defocus, &alpha);
            sc.spawn(move || {
                // Per-band seed: deterministic, so re-renders look the same.
                let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((bi as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407));
                let first = bi * band / 4;
                for (k, p) in chunk.chunks_mut(4).enumerate() {
                    let i = first + k;
                    let col = composite(i);
                    let blurred = defocus[i].abs() * (1.0 - alpha[i]);
                    let noise = if sigma > 0.0 && blurred > 0.0 { gaussian(&mut rng) * sigma * blurred.min(1.0) * WHITE } else { 0.0 };
                    for c in 0..3 {
                        let v = (linear_to_srgb(col[c]) * WHITE + noise).round().clamp(0.0, WHITE) as u16;
                        // Sharp pixels went to linear light and back, which can be off by a
                        // step or two of 65535; keep those exactly as they were.
                        if v.abs_diff(p[c]) > 2 {
                            p[c] = v;
                        }
                    }
                }
            });
        }
    });
    res
}

/// Guided filter (He et al.): snaps a soft, upsampled mask to the image's luminance
/// edges. Radius scales with the image; small epsilon follows edges closely.
fn refine_matte(alpha: &[f32], guide: &[f32], w: usize, h: usize) -> Vec<f32> {
    let r = (w.max(h) / 500).max(2);
    let eps = 1e-3f32;
    let boxf = |v: &[f32]| {
        let mut a = v.to_vec();
        let mut t = vec![0f32; v.len()];
        box_blur_h(&a, &mut t, w, h, r);
        box_blur_v(&t, &mut a, w, h, r);
        a
    };
    let mean_i = boxf(guide);
    let mean_p = boxf(alpha);
    let corr_ii = boxf(&guide.iter().map(|v| v * v).collect::<Vec<_>>());
    let corr_ip = boxf(&guide.iter().zip(alpha).map(|(g, p)| g * p).collect::<Vec<_>>());
    let mut a = vec![0f32; w * h];
    let mut b = vec![0f32; w * h];
    for i in 0..w * h {
        let var = corr_ii[i] - mean_i[i] * mean_i[i];
        let cov = corr_ip[i] - mean_i[i] * mean_p[i];
        a[i] = cov / (var + eps);
        b[i] = mean_p[i] - a[i] * mean_i[i];
    }
    let (ma, mb) = (boxf(&a), boxf(&b));
    (0..w * h).map(|i| (ma[i] * guide[i] + mb[i]).clamp(0.0, 1.0)).collect()
}

/// `decontaminate` on the bounding box of the subject's soft edge only (plus the blur
/// radius it needs): everywhere else the result would be the pixel itself, and running
/// it on the whole photo costs several full-resolution planes.
fn decontaminate_edges(lin: &Planes, alpha: &[f32], w: usize, h: usize) -> Planes {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, &a) in alpha.iter().enumerate() {
        if a > 0.002 && a < 0.998 {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    let mut out = lin.clone();
    if x0 > x1 {
        return out;
    }
    let pad = w.max(h) / 40 + 4;
    let (x0, y0) = (x0.saturating_sub(pad), y0.saturating_sub(pad));
    let (x1, y1) = ((x1 + pad + 1).min(w), (y1 + pad + 1).min(h));
    let (cw, ch) = (x1 - x0, y1 - y0);
    let crop = |v: &[f32]| -> Vec<f32> { (y0..y1).flat_map(|y| v[y * w + x0..y * w + x1].iter().copied()).collect() };
    let lin_c: Planes = std::array::from_fn(|c| crop(&lin[c]));
    let f = decontaminate(&lin_c, &crop(alpha), cw, ch);
    for c in 0..3 {
        for y in 0..ch {
            out[c][(y0 + y) * w + x0..(y0 + y) * w + x1].copy_from_slice(&f[c][y * cw..(y + 1) * cw]);
        }
    }
    out
}

/// Foreground colour estimation by blur fusion (Germer et al. 2020): in edge pixels the
/// observed colour is a mix of subject and background; recover the subject's part.
fn decontaminate(lin: &Planes, alpha: &[f32], w: usize, h: usize) -> Planes {
    let mut f = lin.clone();
    let mut b = lin.clone();
    for r in [(w.max(h) / 40).max(4), 3] {
        let blur = |v: &[f32]| {
            let mut a = v.to_vec();
            let mut t = vec![0f32; v.len()];
            box_blur_h(&a, &mut t, w, h, r);
            box_blur_v(&t, &mut a, w, h, r);
            a
        };
        let ba = blur(alpha);
        let b1a = blur(&alpha.iter().map(|a| 1.0 - a).collect::<Vec<_>>());
        for c in 0..3 {
            let fa = blur(&f[c].iter().zip(alpha).map(|(v, a)| v * a).collect::<Vec<_>>());
            let bb = blur(&b[c].iter().zip(alpha).map(|(v, a)| v * (1.0 - a)).collect::<Vec<_>>());
            for i in 0..w * h {
                let a = alpha[i];
                let fh = if ba[i] > 1e-5 { fa[i] / ba[i] } else { lin[c][i] };
                let bh = if b1a[i] > 1e-5 { bb[i] / b1a[i] } else { lin[c][i] };
                let corr = lin[c][i] - a * fh - (1.0 - a) * bh;
                f[c][i] = (fh + a * corr).clamp(0.0, 1.0);
                b[c][i] = (bh + (1.0 - a) * corr).clamp(0.0, 1.0);
            }
        }
    }
    // Where the subject is opaque its colour is simply the pixel.
    for c in 0..3 {
        for i in 0..w * h {
            if alpha[i] >= 0.999 {
                f[c][i] = lin[c][i];
            }
        }
    }
    f
}

/// Noise level (σ, 0..1) of the photo's luminance: median absolute deviation of the
/// difference to a 3×3 mean, which ignores edges and smooth gradients.
fn estimate_noise(luma: &[f32], w: usize, h: usize) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let mut d = Vec::with_capacity(w * h / 16);
    for y in (1..h - 1).step_by(2) {
        for x in (1..w - 1).step_by(2) {
            let mut s = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    s += luma[(y + dy - 1) * w + x + dx - 1];
                }
            }
            d.push((luma[y * w + x] - s / 9.0).abs());
        }
    }
    // MAD → σ, and the residual of a 3×3 mean keeps √(8/9) of white noise.
    median(&mut d) * 1.4826 / (8.0f32 / 9.0).sqrt()
}

/// Standard normal sample (xorshift + Box–Muller); deterministic, so re-renders match.
fn gaussian(state: &mut u64) -> f32 {
    let mut next = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
    };
    let (u1, u2) = (next(), next());
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Depth that stays sharp: around the focus point if given, else the median depth of
/// the subject, else the nearest quarter of the scene.
fn focus_depth(dmap: &DepthMap, matte: &GrayImage, point: Option<(f32, f32)>) -> f32 {
    let (w, h) = dmap.dimensions();
    if let Some((fx, fy)) = point {
        // Median of a small window, robust to edges.
        let (cx, cy) = (fx.clamp(0.0, (w - 1) as f32) as i64, fy.clamp(0.0, (h - 1) as f32) as i64);
        let r = (w.max(h) as i64 / 200).max(2);
        let mut v: Vec<f32> = Vec::new();
        for y in (cy - r).max(0)..=(cy + r).min(h as i64 - 1) {
            for x in (cx - r).max(0)..=(cx + r).min(w as i64 - 1) {
                v.push(dmap.get_pixel(x as u32, y as u32).0[0]);
            }
        }
        return median(&mut v);
    }
    let mut v: Vec<f32> = dmap.pixels().zip(matte.pixels()).filter(|(_, m)| m.0[0] > 127).map(|(d, _)| d.0[0]).collect();
    if v.is_empty() {
        v = dmap.pixels().map(|d| d.0[0]).collect();
        v.sort_by(f32::total_cmp);
        return v[(v.len() * 3 / 4).min(v.len() - 1)];
    }
    median(&mut v)
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// One blurred layer at low resolution: its normalised colour and how much it covers
/// each point, both sampled bilinearly.
struct BlurField {
    lw: usize,
    lh: usize,
    k: f32,
    colour: Vec<Vec<f32>>,
    coverage: Vec<f32>,
}

impl BlurField {
    fn bilinear(&self, pl: &[f32], x: u32, y: u32) -> f32 {
        let (lw, lh) = (self.lw, self.lh);
        let fx = ((x as f32 + 0.5) / self.k - 0.5).clamp(0.0, (lw - 1) as f32);
        let fy = ((y as f32 + 0.5) / self.k - 0.5).clamp(0.0, (lh - 1) as f32);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(lw - 1), (y0 + 1).min(lh - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let a = pl[y0 * lw + x0] * (1.0 - tx) + pl[y0 * lw + x1] * tx;
        let b = pl[y1 * lw + x0] * (1.0 - tx) + pl[y1 * lw + x1] * tx;
        a * (1.0 - ty) + b * ty
    }

    fn sample(&self, x: u32, y: u32) -> [f32; 3] {
        std::array::from_fn(|c| self.bilinear(&self.colour[c], x, y))
    }

    fn coverage(&self, x: u32, y: u32) -> f32 {
        self.bilinear(&self.coverage, x, y).clamp(0.0, 1.0)
    }
}

/// Blurs one layer: `src` weighted by `weight(i)` (i = pixel index), blur radius
/// `radius` in full-res pixels. Colour is renormalised by the blurred weight; coverage is
/// the blurred weight relative to the kernel. `None` if the layer is empty.
fn blur_field(src: &Planes, w: usize, h: usize, weight: impl Fn(usize) -> f32, kind: BlurKind, radius: f32, centre: (f32, f32)) -> Option<BlurField> {
    // Work at a scale where the blur radius is ~8 px (blurred content has no fine detail).
    let k = ((radius / 8.0).floor() as usize).max(1);
    let (lw, lh) = (w.div_ceil(k), h.div_ceil(k));
    let lr = radius / k as f32;

    // Low-res sums over k×k blocks: weighted colour, weight, and pixel count.
    let mut planes = vec![vec![0f32; lw * lh]; 5];
    let mut total = 0f64;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let wt = weight(i);
            let j = (y / k) * lw + x / k;
            planes[4][j] += 1.0;
            if wt > 0.0 {
                total += wt as f64;
                planes[3][j] += wt;
                for c in 0..3 {
                    planes[c][j] += src[c][i] * wt;
                }
            }
        }
    }
    if total < 1.0 {
        return None;
    }
    let centre = (centre.0 / k as f32, centre.1 / k as f32);
    let blur = |mut p: Vec<f32>| -> Vec<f32> {
        if lr < 0.5 {
            return p;
        }
        match kind {
            BlurKind::Gaussian => {
                gaussian_approx(&mut p, lw, lh, lr / 2.0);
                p
            }
            BlurKind::Lens => disc_blur(&p, lw, lh, lr),
            BlurKind::Motion { angle } => {
                let (s, c) = angle.to_radians().sin_cos();
                line_blur(&p, lw, lh, |_, _| (c * lr, s * lr))
            }
            BlurKind::Zoom => {
                // Streak length grows with distance from the centre.
                let scale = (lr / (lw.max(lh) as f32 * 0.5)).min(0.5);
                line_blur(&p, lw, lh, |x, y| ((centre.0 - x) * scale, (centre.1 - y) * scale))
            }
        }
    };
    let planes: Vec<Vec<f32>> = planes.into_iter().map(blur).collect();

    // Renormalise. Cells with almost no weight are unreliable, so fill their colour from
    // neighbours instead of dividing by ~0 (which would smear noise along edges); their
    // coverage stays low, so they barely show anyway.
    let mut colour = vec![vec![0f32; lw * lh]; 3];
    let mut valid = vec![false; lw * lh];
    let mut coverage = vec![0f32; lw * lh];
    for i in 0..lw * lh {
        let (wt, cnt) = (planes[3][i], planes[4][i]);
        coverage[i] = if cnt > 0.0 { (wt / cnt).clamp(0.0, 1.0) } else { 0.0 };
        if cnt > 0.0 && wt / cnt > 0.02 {
            valid[i] = true;
            for c in 0..3 {
                colour[c][i] = planes[c][i] / wt;
            }
        }
    }
    if !valid.iter().any(|&v| v) {
        return None;
    }
    fill_invalid(&mut colour, &mut valid, lw, lh);
    Some(BlurField { lw, lh, k: k as f32, colour, coverage })
}

/// Fills cells where `valid` is false from their surroundings (push-pull: average the
/// valid values down a pyramid, then fill holes from coarser levels on the way up).
/// Linear time however large the holes are.
fn fill_invalid(colour: &mut [Vec<f32>], valid: &mut [bool], w: usize, h: usize) {
    if valid.iter().all(|&v| v) || !valid.iter().any(|&v| v) {
        return;
    }
    // Level 0 = input; each level halves the size and keeps (sum of colour, count).
    type Level = (usize, usize, Vec<[f32; 3]>, Vec<f32>);
    let mut levels: Vec<Level> = Vec::new();
    let base_c: Vec<[f32; 3]> = (0..w * h).map(|i| if valid[i] { [colour[0][i], colour[1][i], colour[2][i]] } else { [0.0; 3] }).collect();
    let base_n: Vec<f32> = valid.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
    levels.push((w, h, base_c, base_n));
    while levels.last().is_some_and(|(lw, lh, _, _)| *lw > 1 || *lh > 1) {
        let (pw, ph, pc, pn) = levels.last().unwrap();
        let (nw, nh) = (pw.div_ceil(2), ph.div_ceil(2));
        let mut c = vec![[0f32; 3]; nw * nh];
        let mut n = vec![0f32; nw * nh];
        for y in 0..*ph {
            for x in 0..*pw {
                let (i, j) = (y * pw + x, (y / 2) * nw + x / 2);
                n[j] += pn[i];
                for k in 0..3 {
                    c[j][k] += pc[i][k];
                }
            }
        }
        levels.push((nw, nh, c, n));
    }
    // Normalise every level to mean colours.
    for (_, _, c, n) in levels.iter_mut() {
        for (ci, ni) in c.iter_mut().zip(n.iter_mut()) {
            if *ni > 0.0 {
                *ci = ci.map(|v| v / *ni);
                *ni = 1.0;
            }
        }
    }
    // Pull: from the coarsest level down, cells without data take their parent level's
    // colour, interpolated bilinearly (nearest-parent copying would leave square blocks).
    for li in (0..levels.len() - 1).rev() {
        let (lower, upper) = levels.split_at_mut(li + 1);
        let (cw, ch, cc, cn) = &mut lower[li];
        let (pw, ph, pc, _) = &upper[0];
        let (pw, ph) = (*pw, *ph);
        for y in 0..*ch {
            for x in 0..*cw {
                let i = y * *cw + x;
                if cn[i] > 0.0 {
                    continue;
                }
                // Centre of this cell in parent coordinates.
                let fx = ((x as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (pw - 1) as f32);
                let fy = ((y as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (ph - 1) as f32);
                let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
                let (x1, y1) = ((x0 + 1).min(pw - 1), (y0 + 1).min(ph - 1));
                let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
                let at = |xx: usize, yy: usize| pc[yy * pw + xx];
                cc[i] = std::array::from_fn(|k| {
                    let a = at(x0, y0)[k] * (1.0 - tx) + at(x1, y0)[k] * tx;
                    let b = at(x0, y1)[k] * (1.0 - tx) + at(x1, y1)[k] * tx;
                    a * (1.0 - ty) + b * ty
                });
                cn[i] = 1.0;
            }
        }
    }
    let (_, _, c0, _) = &levels[0];
    for i in 0..w * h {
        if !valid[i] {
            for k in 0..3 {
                colour[k][i] = c0[i][k];
            }
            valid[i] = true;
        }
    }
}

/// Sum over a disc of radius `r` (zero outside the image; callers renormalise by the
/// equally blurred weight plane). O(pixels × r) via per-row prefix sums.
fn disc_blur(src: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    let mut pre = vec![0f32; (w + 1) * h];
    for y in 0..h {
        for x in 0..w {
            pre[y * (w + 1) + x + 1] = pre[y * (w + 1) + x] + src[y * w + x];
        }
    }
    let ri = r.ceil() as i64;
    let spans: Vec<(i64, i64)> = (-ri..=ri).filter_map(|dy| {
        let hw2 = r * r - (dy * dy) as f32;
        (hw2 >= 0.0).then(|| (dy, hw2.sqrt().floor() as i64))
    }).collect();
    let mut out = vec![0f32; w * h];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let mut acc = 0.0;
            for &(dy, hw) in &spans {
                let yy = y + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                let a = (x - hw).max(0) as usize;
                let b = ((x + hw + 1).min(w as i64)) as usize;
                let row = yy as usize * (w + 1);
                acc += pre[row + b] - pre[row + a];
            }
            out[y as usize * w + x as usize] = acc;
        }
    }
    out
}

/// Averages bilinear samples along a line centred on each pixel; `dir(x, y)` gives the
/// half-length vector. Samples outside the image count as zero (renormalised later).
fn line_blur(src: &[f32], w: usize, h: usize, dir: impl Fn(f32, f32) -> (f32, f32)) -> Vec<f32> {
    let at = |x: f32, y: f32| -> f32 {
        if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
            return 0.0;
        }
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let a = src[y0 * w + x0] * (1.0 - tx) + src[y0 * w + x1] * tx;
        let b = src[y1 * w + x0] * (1.0 - tx) + src[y1 * w + x1] * tx;
        a * (1.0 - ty) + b * ty
    };
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = dir(x as f32, y as f32);
            let n = ((dx * dx + dy * dy).sqrt().ceil() as i32).max(1);
            let mut acc = 0.0;
            for i in -n..=n {
                let t = i as f32 / n as f32;
                acc += at(x as f32 + dx * t, y as f32 + dy * t);
            }
            out[y * w + x] = acc / (2 * n + 1) as f32;
        }
    }
    out
}

/// Three box blurs ≈ Gaussian with standard deviation `sigma`, O(pixels) for any sigma.
fn gaussian_approx(data: &mut [f32], w: usize, h: usize, sigma: f32) {
    // Box widths for 3 passes (Kovesi / Wells).
    let ideal = (12.0 * sigma * sigma / 3.0 + 1.0).sqrt();
    let mut wl = ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wu = wl + 2;
    let m = ((12.0 * sigma * sigma - 3.0 * (wl * wl) as f32 - 12.0 * wl as f32 - 9.0) / (-4.0 * wl as f32 - 4.0)).round() as i64;
    let mut tmp = vec![0f32; data.len()];
    for pass in 0..3 {
        let r = (((if pass < m { wl } else { wu }) - 1) / 2).max(0) as usize;
        if r == 0 {
            continue;
        }
        box_blur_h(data, &mut tmp, w, h, r);
        box_blur_v(&tmp, data, w, h, r);
    }
}

/// Horizontal running-mean blur with edge clamping.
fn box_blur_h(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let inv = 1.0 / (2 * r + 1) as f32;
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        let at = |i: i64| row[i.clamp(0, w as i64 - 1) as usize];
        // f64 running sum: f32 drifts over very wide rows.
        let mut acc: f64 = (-(r as i64)..=r as i64).map(|i| at(i) as f64).sum();
        for (x, o) in out.iter_mut().enumerate() {
            *o = acc as f32 * inv;
            acc += (at(x as i64 + r as i64 + 1) - at(x as i64 - r as i64)) as f64;
        }
    }
}

/// Vertical running-mean blur with edge clamping.
fn box_blur_v(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let inv = 1.0 / (2 * r + 1) as f32;
    let mut acc = vec![0f64; w];
    let at = |x: usize, y: i64| src[y.clamp(0, h as i64 - 1) as usize * w + x];
    for (x, a) in acc.iter_mut().enumerate() {
        *a = (-(r as i64)..=r as i64).map(|y| at(x, y) as f64).sum();
    }
    for y in 0..h {
        for x in 0..w {
            dst[y * w + x] = acc[x] as f32 * inv;
            acc[x] += (at(x, y as i64 + r as i64 + 1) - at(x, y as i64 - r as i64)) as f64;
        }
    }
}

#[cfg(test)]
mod blur_tests {
    use super::*;

    #[test]
    fn box_blur_keeps_constant_and_mass() {
        let (w, h) = (50, 30);
        let mut d = vec![1.0f32; w * h];
        gaussian_approx(&mut d, w, h, 4.0);
        assert!(d.iter().all(|v| (v - 1.0).abs() < 1e-4));
    }

    #[test]
    fn subject_stays_sharp_background_blurs() {
        // Checkerboard image; subject = left half.
        let img = Photo::from_fn(200, 100, |x, y| {
            let v = if (x / 4 + y / 4) % 2 == 0 { u16::MAX } else { 0 };
            image::Rgba([v, v, v, u16::MAX])
        });
        let matte = GrayImage::from_fn(200, 100, |x, _| Luma([if x < 100 { 255 } else { 0 }]));
        for kind in [BlurKind::Gaussian, BlurKind::Lens, BlurKind::Motion { angle: 30.0 }, BlurKind::Zoom] {
            check_kind(&img, &matte, kind);
        }
    }

    #[test]
    fn tiny_background_corner_is_not_painted_black() {
        let img = Photo::from_pixel(600, 450, image::Rgba([90 * 257, 150 * 257, 90 * 257, u16::MAX]));
        let matte = GrayImage::from_fn(600, 450, |x, y| Luma([if x < 6 && y < 6 { 0 } else { 255 }]));
        for kind in [BlurKind::Gaussian, BlurKind::Lens, BlurKind::Motion { angle: 30.0 }, BlurKind::Zoom] {
            let out = blur_background(&img, &matte, None, kind, 100.0, false);
            let g = out.get_pixel(1, 1).0[1] / 257;
            assert!((140..=160).contains(&g), "{kind:?}: corner became {g}");
        }
    }

    #[test]
    fn depth_blur_keeps_focus_plane_sharp() {
        // Checkerboard; depth rises left→right; no subject; focus on the left edge.
        let img = Photo::from_fn(300, 100, |x, y| {
            let v = if (x / 3 + y / 3) % 2 == 0 { u16::MAX } else { 0 };
            image::Rgba([v, v, v, u16::MAX])
        });
        let matte = GrayImage::new(300, 100);
        let depth = DepthMap::from_fn(300, 100, |x, _| Luma([x as f32 / 299.0]));
        let opts = DepthOptions { focus: Some((5.0, 50.0)), dof: 25.0 };
        let out = blur_background(&img, &matte, Some((&depth, &opts)), BlurKind::Gaussian, 60.0, false);
        // In focus: untouched.
        assert_eq!(out.get_pixel(10, 50), img.get_pixel(10, 50));
        // Far from the focus depth: blurred (neighbours of a 3px checker end up similar).
        let (p, q) = ((out.get_pixel(280, 50).0[0] / 257) as i32, (out.get_pixel(283, 50).0[0] / 257) as i32);
        assert!((p - q).abs() < 25 && (150..=230).contains(&p), "far pixels {p} {q}");
    }

    fn check_kind(img: &Photo, matte: &GrayImage, kind: BlurKind) {
        let out = blur_background(img, matte, None, kind, 50.0, false);
        // Subject pixels unchanged.
        assert_eq!(out.get_pixel(10, 10), img.get_pixel(10, 10));
        // Background deep inside is blurred: neighbouring pixels of a 4px checker end up
        // similar, around 188: the average of black and white in linear light (a dense
        // bright texture isn't a point light, so no highlight boost).
        let (p, q) = ((out.get_pixel(170, 50).0[0] / 257) as i32, (out.get_pixel(174, 50).0[0] / 257) as i32);
        assert!((p - q).abs() < 25 && (150..=230).contains(&p), "{kind:?}: background pixels {p} {q}");
        // Alpha preserved.
        assert_eq!(out.get_pixel(170, 50).0[3], u16::MAX);
    }
}
