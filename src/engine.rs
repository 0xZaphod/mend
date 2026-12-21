//! Inference engine: ONNX Runtime sessions on WebGPU (Vulkan / D3D12 / Metal, so any
//! AMD, NVIDIA, Intel or Apple GPU) with automatic CPU fallback, plus the crop /
//! resize / blend strategy that lets 512px models work on arbitrarily large photos.

use crate::models::{self, ModelId};
use anyhow::{Context, Result, anyhow, bail};
use image::{GrayImage, Luma, RgbaImage, imageops};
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
    pub fn inpaint(&mut self, image: &RgbaImage, mask: &GrayImage, id: ModelId) -> Result<(RgbaImage, Backend)> {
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
    pub fn sam_embed(&mut self, image: &RgbaImage, generation: u64) -> Result<Backend> {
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
    pub fn matte(&mut self, image: &RgbaImage) -> Result<(GrayImage, Backend)> {
        let backend = self.load(ModelId::BiRefNet)?;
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
        Ok((GrayImage::from_fn(w, h, |x, y| Luma([(up.get_pixel(x, y).0[0].clamp(0.0, 1.0) * 255.0).round() as u8])), backend))
    }

    // ------------------------------------------------------------ depth

    /// Relative depth at image size (1 = nearest). Depth Anything V2 takes the image
    /// with its short side at 518 px and both sides a multiple of 14.
    pub fn depth(&mut self, image: &RgbaImage) -> Result<(DepthMap, Backend)> {
        let backend = self.load(ModelId::Depth)?;
        let sessions = &mut self.sessions.get_mut(&ModelId::Depth).expect("loaded").0;
        let (w, h) = image.dimensions();
        let s = 518.0 / w.min(h).max(1) as f32;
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
    pub fn upscale(&mut self, image: &RgbaImage, id: ModelId, factor: u32, mut progress: impl FnMut(f32)) -> Result<(RgbaImage, Backend)> {
        let backend = self.load(id)?;
        let sessions = &mut self.sessions.get_mut(&id).expect("loaded").0;
        let session = &mut sessions[0];
        let (w, h) = image.dimensions();
        let t = UPSCALE_TILE;
        let step = t - 2 * UPSCALE_PAD;
        let (nx, ny) = (w.div_ceil(step), h.div_ceil(step));
        let mut out = image::RgbImage::new(w * 4, h * 4);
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
                            buf[c * plane + i] = p[c] as f32 / 255.0;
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
                        let px = std::array::from_fn(|c| (d[c * oplane + i].clamp(0.0, 1.0) * 255.0).round() as u8);
                        out.put_pixel(gx, gy, image::Rgb(px));
                    }
                }
                progress((ty * nx + tx + 1) as f32 / (nx * ny) as f32);
            }
        }
        // Alpha isn't modelled: scale it conventionally.
        let alpha_used = image.pixels().any(|p| p.0[3] < 255);
        let (fw, fh) = (w * factor, h * factor);
        let rgb = if factor == 4 { out } else { imageops::resize(&out, fw, fh, imageops::FilterType::Lanczos3) };
        let alpha = alpha_used.then(|| {
            let a = GrayImage::from_fn(w, h, |x, y| Luma([image.get_pixel(x, y).0[3]]));
            imageops::resize(&a, fw, fh, imageops::FilterType::Lanczos3)
        });
        let res = RgbaImage::from_fn(fw, fh, |x, y| {
            let p = rgb.get_pixel(x, y).0;
            image::Rgba([p[0], p[1], p[2], alpha.as_ref().map_or(255, |a| a.get_pixel(x, y).0[0])])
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

/// Resizes to `w`×`h` (aspect not kept, as SAM/BiRefNet expect) and returns
/// mean/std-normalised NCHW floats.
fn normalized_nchw(image: &RgbaImage, w: u32, h: u32, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let r = imageops::resize(image, w, h, imageops::FilterType::Triangle);
    let plane = (w * h) as usize;
    let mut v = vec![0f32; 3 * plane];
    for (i, p) in r.pixels().enumerate() {
        for c in 0..3 {
            v[c * plane + i] = (p.0[c] as f32 / 255.0 - mean[c]) / std[c];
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
fn run_model(session: &mut Session, id: ModelId, src: &RgbaImage, mask: &GrayImage) -> Result<RgbaImage> {
    let (cw, ch) = src.dimensions();
    let n = MODEL_SIZE;
    let scale = n as f32 / cw.max(ch) as f32;
    let rw = ((cw as f32 * scale).round() as u32).clamp(1, n);
    let rh = ((ch as f32 * scale).round() as u32).clamp(1, n);
    let src_r = if (rw, rh) == (cw, ch) { src.clone() } else { imageops::resize(src, rw, rh, imageops::FilterType::Lanczos3) };
    let mask_r = if (rw, rh) == (cw, ch) {
        mask.clone()
    } else {
        imageops::resize(mask, rw, rh, imageops::FilterType::Triangle)
    };

    let plane = (n * n) as usize;
    let mut rgb = vec![0u8; 3 * plane];
    let mut hole = vec![false; plane];
    for y in 0..n {
        for x in 0..n {
            let i = (y * n + x) as usize;
            let p = src_r.get_pixel(x.min(rw - 1), y.min(rh - 1)).0;
            rgb[i] = p[0];
            rgb[plane + i] = p[1];
            rgb[2 * plane + i] = p[2];
            hole[i] = x < rw && y < rh && mask_r.get_pixel(x, y).0[0] > 127;
        }
    }

    let shape = [1usize, 3, n as usize, n as usize];
    let mshape = [1usize, 1, n as usize, n as usize];
    let out_rgb: Vec<u8> = match id {
        ModelId::Lama => {
            // LaMa: image 0..1 float, mask 1 = hole; output 0..255 float.
            let img: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
            let m: Vec<f32> = hole.iter().map(|&h| if h { 1.0 } else { 0.0 }).collect();
            let outs = session.run(ort::inputs![Tensor::from_array((shape, img))?, Tensor::from_array((mshape, m))?])?;
            let (_, d) = outs[0].try_extract_tensor::<f32>()?;
            d.iter().map(|&v| v.clamp(0.0, 255.0).round() as u8).collect()
        }
        ModelId::Migan => {
            // MI-GAN pipeline: uint8 image, uint8 mask with 255 = keep, 0 = hole; uint8 output.
            let m: Vec<u8> = hole.iter().map(|&h| if h { 0 } else { 255 }).collect();
            let outs = session.run(ort::inputs![Tensor::from_array((shape, rgb))?, Tensor::from_array((mshape, m))?])?;
            let (_, d) = outs[0].try_extract_tensor::<u8>()?;
            d.to_vec()
        }
        other => bail!("{} is not an inpainting model", other.info().name),
    };
    if out_rgb.len() != 3 * plane {
        bail!("unexpected model output size {}", out_rgb.len());
    }

    let mut res = RgbaImage::new(rw, rh);
    for (x, y, p) in res.enumerate_pixels_mut() {
        let i = (y * n + x) as usize;
        *p = image::Rgba([out_rgb[i], out_rgb[plane + i], out_rgb[2 * plane + i], 255]);
    }
    Ok(if (rw, rh) == (cw, ch) { res } else { imageops::resize(&res, cw, ch, imageops::FilterType::Lanczos3) })
}

/// Copies `filled` into `out` inside the mask, with a slightly grown and feathered
/// edge so the patch blends without a seam. Alpha of the original is preserved.
fn blend(out: &mut RgbaImage, filled: &RgbaImage, mask: &GrayImage, at: Rect) {
    let grow = 3.0f32;
    let mut alpha = GrayImage::from_fn(mask.width(), mask.height(), |x, y| Luma([if mask.get_pixel(x, y).0[0] > 127 { 255 } else { 0 }]));
    alpha = imageops::blur(&alpha, grow);
    for (x, y, a) in alpha.enumerate_pixels() {
        // Re-saturate the blurred mask: full strength inside, soft ramp just outside.
        let t = ((a.0[0] as f32 / 255.0) * 2.5).min(1.0);
        if t <= 0.0 {
            continue;
        }
        let f = filled.get_pixel(x, y).0;
        let o = out.get_pixel_mut(at.x + x, at.y + y);
        for c in 0..3 {
            o.0[c] = (o.0[c] as f32 * (1.0 - t) + f[c] as f32 * t).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

/// Highlight emphasis for the lens blur: blur in a space where bright values dominate.
const LENS_GAMMA: f32 = 3.0;

/// Relative depth per pixel, 0 = farthest, 1 = nearest (normalised disparity).
pub type DepthMap = image::ImageBuffer<Luma<f32>, Vec<f32>>;

/// How depth controls the blur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthOptions {
    /// Point (image pixels) whose distance stays sharp; `None` = the subject's distance.
    pub focus: Option<(f32, f32)>,
    /// 0–100: how much depth around the focus distance stays sharp.
    pub dof: f32,
}

/// Number of blur strengths rendered for depth mode; pixels mix between neighbours.
const DEPTH_LEVELS: usize = 4;
/// Depth distance (normalised disparity) over which blur ramps from none to full.
const DEPTH_RAMP: f32 = 0.3;

/// Blurs everything but the subject (`matte`: 255 = subject). `strength` 1–100 scales
/// with image size (100 ≈ a 10 %-of-the-longer-side blur radius).
///
/// Without depth, all background gets the full blur. With depth, blur grows with the
/// distance from the focus depth, in front of and behind it, like a real lens: blur
/// (the circle of confusion) is roughly proportional to the disparity difference, which
/// is what the depth model estimates.
///
/// The background is blurred with the subject masked out and renormalised, so the
/// subject doesn't bleed into a halo. Large blurs run on a downscaled copy (blurred
/// content has no fine detail) and are upsampled; the subject stays full resolution.
pub fn blur_background(
    image: &RgbaImage,
    matte: &GrayImage,
    depth: Option<(&DepthMap, &DepthOptions)>,
    kind: BlurKind,
    strength: f32,
) -> RgbaImage {
    let (w, h) = image.dimensions();
    let resized;
    let matte = if matte.dimensions() == (w, h) {
        matte
    } else {
        resized = imageops::resize(matte, w, h, imageops::FilterType::Triangle);
        &resized
    };
    let radius = (strength.clamp(0.0, 100.0) / 100.0) * 0.1 * w.max(h) as f32;
    if w == 0 || h == 0 || radius < 1.0 {
        return image.clone();
    }

    // Centre for the zoom blur: the focus point, else the subject's centroid.
    let centre = depth.and_then(|(_, o)| o.focus).unwrap_or_else(|| {
        let (mut sx, mut sy, mut sm) = (0f64, 0f64, 0f64);
        for (x, y, p) in matte.enumerate_pixels() {
            let m = p.0[0] as f64;
            sx += x as f64 * m;
            sy += y as f64 * m;
            sm += m;
        }
        if sm > 0.0 { ((sx / sm) as f32, (sy / sm) as f32) } else { (w as f32 / 2.0, h as f32 / 2.0) }
    });

    let Some((dmap, opts)) = depth else {
        // Uniform: one full-strength field.
        let bg_weight = |x, y| 1.0 - matte.get_pixel(x, y).0[0] as f32 / 255.0;
        let Some(field) = blur_field(image, bg_weight, kind, radius, centre) else { return image.clone() };
        let mut out = image.clone();
        for (x, y, px) in out.enumerate_pixels_mut() {
            let a = matte.get_pixel(x, y).0[0] as f32 / 255.0;
            if a < 1.0 {
                let bg = field.sample(x, y);
                for c in 0..3 {
                    px.0[c] = (px.0[c] as f32 * a + bg[c] * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        return out;
    };

    // Focused on a picked point rather than the subject: depth alone decides, so the
    // subject blurs too if it's off the focus plane.
    let no_subject;
    let matte = if opts.focus.is_some() {
        no_subject = GrayImage::new(w, h);
        &no_subject
    } else {
        matte
    };
    let dmap_resized;
    let dmap = if dmap.dimensions() == (w, h) {
        dmap
    } else {
        dmap_resized = imageops::resize(dmap, w, h, imageops::FilterType::Triangle);
        &dmap_resized
    };
    let focus = focus_depth(dmap, matte, opts.focus);
    let tolerance = opts.dof.clamp(0.0, 100.0) / 100.0 * 0.3;
    // Fields at 1/4, 2/4, 3/4 and full strength; level 0 is the sharp original.
    let bg_weight = |x, y| 1.0 - matte.get_pixel(x, y).0[0] as f32 / 255.0;
    let fields: Vec<Option<BlurField>> =
        (1..=DEPTH_LEVELS).map(|i| blur_field(image, bg_weight, kind, radius * i as f32 / DEPTH_LEVELS as f32, centre)).collect();
    let mut out = image.clone();
    for (x, y, px) in out.enumerate_pixels_mut() {
        let a = matte.get_pixel(x, y).0[0] as f32 / 255.0;
        if a >= 1.0 {
            continue;
        }
        let dist = (dmap.get_pixel(x, y).0[0] - focus).abs();
        let t = ((dist - tolerance) / DEPTH_RAMP).clamp(0.0, 1.0) * DEPTH_LEVELS as f32;
        if t <= 0.0 {
            continue;
        }
        let lo = t.floor() as usize;
        let f = t - lo as f32;
        let level = |i: usize| -> [f32; 3] {
            match i {
                0 => std::array::from_fn(|c| px.0[c] as f32),
                i => fields[i - 1].as_ref().map_or_else(|| std::array::from_fn(|c| px.0[c] as f32), |fd| fd.sample(x, y)),
            }
        };
        let a0 = level(lo);
        let bg: [f32; 3] = if f > 0.0 && lo < DEPTH_LEVELS {
            let a1 = level(lo + 1);
            std::array::from_fn(|c| a0[c] * (1.0 - f) + a1[c] * f)
        } else {
            a0
        };
        for c in 0..3 {
            px.0[c] = (px.0[c] as f32 * a + bg[c] * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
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
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// A blurred, renormalised background at low resolution, sampled bilinearly.
struct BlurField {
    lw: usize,
    lh: usize,
    k: f32,
    colour: Vec<Vec<f32>>,
    lens: bool,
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
        std::array::from_fn(|c| {
            let v = self.bilinear(&self.colour[c], x, y);
            if self.lens { v.max(0.0).powf(1.0 / LENS_GAMMA) * 255.0 } else { v * 255.0 }
        })
    }
}

/// Blurs the background (subject weighted out) with blur radius `radius` in full-res
/// pixels. `None` if there is no background at all.
fn blur_field(image: &RgbaImage, weight: impl Fn(u32, u32) -> f32, kind: BlurKind, radius: f32, centre: (f32, f32)) -> Option<BlurField> {
    let (w, h) = image.dimensions();
    if radius < 0.5 {
        return None;
    }
    // Work at a scale where the blur radius is ~12 px.
    let k = ((radius / 12.0).floor() as u32).max(1);
    let (lw, lh) = (w.div_ceil(k) as usize, h.div_ceil(k) as usize);
    let lr = radius / k as f32;
    let lens = kind == BlurKind::Lens;
    let encode = |v: u8| if lens { (v as f32 / 255.0).powf(LENS_GAMMA) } else { v as f32 / 255.0 };

    // Low-res planes: weighted colour and weight (sums over k×k blocks).
    let mut planes = vec![vec![0f32; lw * lh]; 4];
    for (x, y, p) in image.enumerate_pixels() {
        let wt = weight(x, y);
        let i = (y / k) as usize * lw + (x / k) as usize;
        planes[3][i] += wt;
        for c in 0..3 {
            planes[c][i] += encode(p.0[c]) * wt;
        }
    }
    let centre = (centre.0 / k as f32, centre.1 / k as f32);
    let planes: Vec<Vec<f32>> = planes
        .into_iter()
        .map(|mut p| match kind {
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
        })
        .collect();

    // Renormalise at low resolution. Cells with almost no background (inside or right
    // next to the subject) are unreliable, so fill them from their neighbours instead of
    // dividing by ~0, which would smear noise along the subject's edge.
    let mut colour = vec![vec![0f32; lw * lh]; 3];
    let mut valid = vec![false; lw * lh];
    for i in 0..lw * lh {
        let wt = planes[3][i];
        if wt > 0.05 {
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
    Some(BlurField { lw, lh, k: k as f32, colour, lens })
}

/// Fills cells where `valid` is false with the mean of valid neighbours, growing inwards
/// until everything is filled (a simple push of known colour into the holes).
fn fill_invalid(colour: &mut [Vec<f32>], valid: &mut [bool], w: usize, h: usize) {
    if !valid.iter().any(|&v| v) {
        return;
    }
    let mut pending: Vec<usize> = (0..w * h).filter(|&i| !valid[i]).collect();
    while !pending.is_empty() {
        let mut filled = Vec::new();
        for &i in &pending {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let (mut sum, mut n) = ([0f32; 3], 0);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if valid[j] {
                    for c in 0..3 {
                        sum[c] += colour[c][j];
                    }
                    n += 1;
                }
            }
            if n > 0 {
                filled.push((i, sum.map(|v| v / n as f32)));
            }
        }
        if filled.is_empty() {
            break;
        }
        for (i, c) in &filled {
            for k in 0..3 {
                colour[k][*i] = c[k];
            }
            valid[*i] = true;
        }
        pending.retain(|&i| !valid[i]);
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
        let img = RgbaImage::from_fn(200, 100, |x, y| {
            let v = if (x / 4 + y / 4) % 2 == 0 { 255 } else { 0 };
            image::Rgba([v, v, v, 255])
        });
        let matte = GrayImage::from_fn(200, 100, |x, _| Luma([if x < 100 { 255 } else { 0 }]));
        for kind in [BlurKind::Gaussian, BlurKind::Lens, BlurKind::Motion { angle: 30.0 }, BlurKind::Zoom] {
            check_kind(&img, &matte, kind);
        }
    }

    #[test]
    fn depth_blur_keeps_focus_plane_sharp() {
        // Checkerboard; depth rises left→right; no subject; focus on the left edge.
        let img = RgbaImage::from_fn(300, 100, |x, y| {
            let v = if (x / 3 + y / 3) % 2 == 0 { 255 } else { 0 };
            image::Rgba([v, v, v, 255])
        });
        let matte = GrayImage::new(300, 100);
        let depth = DepthMap::from_fn(300, 100, |x, _| Luma([x as f32 / 299.0]));
        let opts = DepthOptions { focus: Some((5.0, 50.0)), dof: 25.0 };
        let out = blur_background(&img, &matte, Some((&depth, &opts)), BlurKind::Gaussian, 60.0);
        // In focus: untouched.
        assert_eq!(out.get_pixel(10, 50), img.get_pixel(10, 50));
        // Far from the focus depth: averaged towards grey.
        let p = out.get_pixel(280, 50).0[0];
        assert!((60..=200).contains(&p), "far pixel {p}");
    }

    fn check_kind(img: &RgbaImage, matte: &GrayImage, kind: BlurKind) {
        let out = blur_background(img, matte, None, kind, 50.0);
        // Subject pixels unchanged.
        assert_eq!(out.get_pixel(10, 10), img.get_pixel(10, 10));
        // Background deep inside is averaged towards grey.
        let p = out.get_pixel(170, 50).0[0];
        // Lens blur averages in a highlight-weighted space, so it lands brighter.
        assert!((60..=215).contains(&p), "{kind:?}: background pixel {p}");
        // Alpha preserved.
        assert_eq!(out.get_pixel(170, 50).0[3], 255);
    }
}
