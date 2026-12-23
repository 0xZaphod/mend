//! The editor window: open an image, paint over what should go, and the model fills it in.

use crate::engine::{Backend, BlurKind, DepthMap, DepthOptions, Device, Engine, SamPoint};
use crate::imgio;
use crate::models::{self, Kind, ModelId};
use crate::update::{self, Update};
use anyhow::Result;
use eframe::egui::{
    self, Align2, Color32, ColorImage, Key, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2, pos2, vec2,
};
use crate::exif::{self, Exif};
use crate::imgio::{Meta, Photo};
use image::{GrayImage, Luma};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

/// Largest texture side we upload; bigger photos are shown downscaled (editing stays full-res).
const MAX_TEX: u32 = 8192;
const MAX_UNDO: usize = 30;
/// Rough memory budget for undo history.
const MAX_UNDO_BYTES: usize = 3 << 29;
/// Refuse upscales larger than this many output pixels.
const MAX_UPSCALE_PIXELS: u64 = 200_000_000;
/// Default brush overlay colour (unmultiplied RGBA).
const DEFAULT_MASK_COLOR: [u8; 4] = [130, 70, 230, 150];

pub fn run(initial: Option<PathBuf>) -> Result<()> {
    // Announce the end of the launch before the window exists (see activate.rs). Only
    // for X11/XWayland, which is what we use whenever DISPLAY is set.
    #[cfg(target_os = "linux")]
    let launch_token = crate::activate::take_launch_token()
        .filter(|_| std::env::var_os("MEND_WAYLAND").is_none() && std::env::var_os("DISPLAY").is_some())
        .and_then(|t| crate::activate::announce(t).map_err(|e| log::warn!("startup notification failed: {e:#}")).ok());
    #[allow(unused_mut)]
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Mend")
            .with_app_id("mend")
            .with_inner_size([1280.0, 860.0])
            .with_min_inner_size([640.0, 420.0])
            .with_drag_and_drop(true)
            .with_icon(app_icon()),
        ..Default::default()
    };
    // winit 0.30 only delivers dropped files on X11, Windows and macOS, so on Linux run
    // through XWayland when it's available. MEND_WAYLAND=1 opts back into native Wayland
    // (sharper on fractional scaling, but no drag and drop).
    #[cfg(target_os = "linux")]
    if std::env::var_os("MEND_WAYLAND").is_none() && std::env::var_os("DISPLAY").is_some() {
        options.event_loop_builder = Some(Box::new(|b| {
            use winit::platform::x11::EventLoopBuilderExtX11;
            b.with_x11();
        }));
    }
    eframe::run_native(
        "Mend",
        options,
        Box::new(move |cc| {
            let mut app = MendApp::new(cc);
            #[cfg(target_os = "linux")]
            {
                app.launch_token = launch_token;
            }
            // Opened in the first frame: only then does egui know the GPU's texture limit
            // (before that it assumes 2048 px, and the photo would be shown blurry).
            app.initial = initial;
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

fn app_icon() -> egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/icon.png")).map(|i| i.to_rgba8()).unwrap_or_default();
    egui::IconData { width: img.width(), height: img.height(), rgba: img.into_raw() }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Settings {
    model: ModelId,
    device: Device,
    brush: f32,
    auto_run: bool,
    last_dir: Option<PathBuf>,
    /// Brush overlay colour, unmultiplied RGBA (alpha = overlay opacity).
    mask_color: [u8; 4],
    export: ExportOptions,
    upscaler: ModelId,
    mask_export: MaskExportOptions,
    /// Background blur strength, 1–100.
    /// Ask GitHub for a newer version at startup.
    check_updates: bool,
    blur_strength: f32,
    blur_type: BlurType,
    /// Blur by estimated distance instead of uniformly behind the subject.
    blur_depth: bool,
    /// 0–100: how much depth around the focus stays sharp.
    blur_dof: f32,
    /// Add noise matching the photo's to blurred areas.
    blur_grain: bool,
    /// Motion blur direction in degrees.
    blur_angle: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum BlurType {
    Gaussian,
    Lens,
    Motion,
    Zoom,
}

impl BlurType {
    const ALL: [BlurType; 4] = [BlurType::Gaussian, BlurType::Lens, BlurType::Motion, BlurType::Zoom];
    fn label(self) -> &'static str {
        match self {
            BlurType::Gaussian => "Gaussian",
            BlurType::Lens => "Lens",
            BlurType::Motion => "Motion",
            BlurType::Zoom => "Zoom",
        }
    }
    fn hint(self) -> &'static str {
        match self {
            BlurType::Gaussian => "Smooth, even blur",
            BlurType::Lens => "Like a wide aperture: bright spots become discs (bokeh)",
            BlurType::Motion => "Streaks in one direction",
            BlurType::Zoom => "Streaks radiating from the subject",
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: ModelId::Lama,
            device: Device::Auto,
            brush: 40.0,
            auto_run: true,
            last_dir: None,
            mask_color: DEFAULT_MASK_COLOR,
            export: ExportOptions::default(),
            upscaler: ModelId::EsrganFast,
            mask_export: MaskExportOptions::default(),
            check_updates: true,
            blur_strength: 30.0,
            blur_type: BlurType::Lens,
            blur_angle: 0.0,
            blur_depth: true,
            blur_dof: 25.0,
            blur_grain: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum MaskSource {
    Subject,
    Selection,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct MaskExportOptions {
    source: MaskSource,
    /// Clockwise rotation in degrees (0, 90, 180, 270).
    rotate: u16,
    invert: bool,
}

impl Default for MaskExportOptions {
    fn default() -> Self {
        Self { source: MaskSource::Subject, rotate: 0, invert: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tool {
    Brush,
    Select,
}

/// Something the user asked for that needs a model (and may wait for its download).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Select,
    Cutout,
    ExportMask,
    Upscale(u32),
    BlurBackground,
}

impl Action {
    /// Every model the action needs; missing ones are downloaded first.
    fn models(self, s: &Settings) -> Vec<ModelId> {
        match self {
            Action::BlurBackground if s.blur_depth => vec![ModelId::BiRefNet, ModelId::Depth],
            _ => vec![self.model(s)],
        }
    }

    fn model(self, s: &Settings) -> ModelId {
        match self {
            Action::Select => ModelId::Sam,
            Action::Cutout | Action::ExportMask | Action::BlurBackground => ModelId::BiRefNet,
            Action::Upscale(_) => s.upscaler,
        }
    }
}

/// Mouse wheel over a slider: one `step` per wheel notch (trackpads accumulate), within
/// `min..=max`. Returns whether the value changed. Call with the slider's response.
fn wheel_adjust(ui: &egui::Ui, resp: &egui::Response, value: &mut f32, step: f32, min: f32, max: f32) -> bool {
    if !resp.hovered() {
        return false;
    }
    // In points; a wheel notch (one "line") counts as NOTCH points.
    const NOTCH: f32 = 40.0;
    let delta: f32 = ui.input(|i| {
        i.events
            .iter()
            .filter_map(|e| match e {
                // Ctrl/Cmd+wheel is zoom, not an adjustment.
                egui::Event::MouseWheel { unit, delta, modifiers, .. } if !modifiers.command => Some(match unit {
                    egui::MouseWheelUnit::Point => delta.x + delta.y,
                    egui::MouseWheelUnit::Line => (delta.x + delta.y) * NOTCH,
                    egui::MouseWheelUnit::Page => (delta.x + delta.y).signum() * NOTCH,
                }),
                _ => None,
            })
            .sum()
    });
    if delta == 0.0 {
        return false;
    }
    let id = resp.id.with("wheel_acc");
    let mut acc = ui.data(|d| d.get_temp::<f32>(id).unwrap_or(0.0)) + delta;
    let notches = (acc / NOTCH).trunc();
    acc -= notches * NOTCH;
    ui.data_mut(|d| d.insert_temp(id, acc));
    if notches == 0.0 {
        return false;
    }
    let before = *value;
    *value = ((*value / step).round() * step + notches * step).clamp(min, max);
    *value != before
}

/// `stem_suffix.ext`, or `stem_suffix-2.ext`, `-3`… if that already exists in `dir`, so
/// the save dialog doesn't start on an existing file (still possible to pick one).
fn free_file_name(dir: Option<&Path>, stem: &str, suffix: &str, ext: &str) -> String {
    let name = |n: u32| if n < 2 { format!("{stem}_{suffix}.{ext}") } else { format!("{stem}_{suffix}-{n}.{ext}") };
    let Some(dir) = dir else { return name(1) };
    (1..1000).map(name).find(|n| !dir.join(n).exists()).unwrap_or_else(|| name(1))
}

fn mask_color32(c: [u8; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExportFormat {
    Png,
    Jpeg,
    Webp,
    /// 16 bits per channel, for round trips with raw editors.
    Tiff,
}

impl ExportFormat {
    const ALL: [ExportFormat; 4] = [ExportFormat::Png, ExportFormat::Jpeg, ExportFormat::Webp, ExportFormat::Tiff];
    fn label(self) -> &'static str {
        match self {
            ExportFormat::Png => "PNG",
            ExportFormat::Jpeg => "JPEG",
            ExportFormat::Webp => "WebP (lossless)",
            ExportFormat::Tiff => "TIFF (16-bit)",
        }
    }
    fn ext(self) -> &'static str {
        match self {
            ExportFormat::Png => "png",
            ExportFormat::Jpeg => "jpg",
            ExportFormat::Webp => "webp",
            ExportFormat::Tiff => "tif",
        }
    }
    fn extensions(self) -> &'static [&'static str] {
        match self {
            ExportFormat::Png => &["png"],
            ExportFormat::Jpeg => &["jpg", "jpeg"],
            ExportFormat::Webp => &["webp"],
            ExportFormat::Tiff => &["tif", "tiff"],
        }
    }
    fn from_path(p: &Path) -> Option<Self> {
        match p.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "png" => Some(ExportFormat::Png),
            "jpg" | "jpeg" => Some(ExportFormat::Jpeg),
            "webp" => Some(ExportFormat::Webp),
            "tif" | "tiff" => Some(ExportFormat::Tiff),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ExportOptions {
    pub format: ExportFormat,
    /// JPEG quality, 1–100.
    pub jpeg_quality: u8,
    /// Output size relative to the image, 0.1–1.0.
    pub scale: f32,
    /// PNG/WebP/TIFF: keep the alpha channel. JPEG is always flattened onto `background`.
    pub keep_alpha: bool,
    /// Colour transparent areas are flattened onto (JPEG, or others without alpha).
    pub background: [u8; 3],
    /// Write the source's Exif data (date, camera, GPS…).
    pub keep_metadata: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self { format: ExportFormat::Png, jpeg_quality: 92, scale: 1.0, keep_alpha: true, background: [255, 255, 255], keep_metadata: true }
    }
}

// ---------------------------------------------------------------- background work

enum Job {
    Load(ModelId, Device),
    Inpaint { image: Arc<Photo>, mask: GrayImage, model: ModelId, generation: u64, device: Device },
    /// `image` is only sent when the worker hasn't embedded this `generation` yet.
    /// `busy`: this job set the busy indicator and must clear it.
    Select { image: Option<Arc<Photo>>, generation: u64, points: Vec<SamPoint>, busy: bool, device: Device },
    Matte { image: Arc<Photo>, generation: u64, purpose: MattePurpose, device: Device },
    Upscale { image: Arc<Photo>, model: ModelId, factor: u32, generation: u64, device: Device },
    /// Blur behind the subject; `matte` is reused when already known for this image.
    /// `matte`/`depth` are reused when already known for this image; `depth_opts` set
    /// = depth-aware blur (computes the depth map if not given).
    Blur {
        image: Arc<Photo>,
        matte: Option<GrayImage>,
        depth: Option<DepthMap>,
        depth_opts: Option<DepthOptions>,
        generation: u64,
        source_generation: u64,
        kind: BlurKind,
        strength: f32,
        grain: bool,
        replace: bool,
        device: Device,
    },
}

/// A blurred image plus what produced it, kept so other settings can re-render it.
struct BlurResult {
    image: Photo,
    inputs: BlurInputs,
    /// The model that ran last (subject or depth) and where.
    backend: Option<(ModelId, Backend)>,
    took: Duration,
}

/// The unblurred image and the analysis it needs (matte, optional depth).
#[derive(Clone)]
struct BlurInputs {
    source: Arc<Photo>,
    /// Version of `source`, so its matte/depth are reused once it is current again
    /// (e.g. after undoing the blur).
    source_generation: u64,
    matte: GrayImage,
    depth: Option<DepthMap>,
    /// Strength of the result, so the slider can match the image after undo/redo.
    strength: f32,
}

/// A file dialog and what to do with the file picked in it.
enum FileDialog {
    Open,
    Export,
    /// Save this mask.
    Mask(GrayImage),
}

/// A newer version and what's happening with it.
#[derive(Clone, Copy, PartialEq)]
enum UpdateState {
    Available,
    Downloading(f32),
    /// In place; used from the next start.
    Installed,
}

/// Something that would discard unsaved edits.
#[derive(Clone)]
enum Leave {
    Close,
    Open(PathBuf),
}

/// What a background-removal matte is for once it arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MattePurpose {
    /// Make the background transparent.
    Cutout,
    /// Write it out as a mask file for use in other editors.
    ExportMask,
}

type JobResult<T> = Result<T, String>;

enum Event {
    Loaded(ModelId, JobResult<Backend>),
    Inpainted { generation: u64, result: JobResult<(Photo, Backend, Duration)> },
    /// `None` mask: only the image was encoded (no points yet).
    Selected { generation: u64, points: usize, busy: bool, result: JobResult<(Option<GrayImage>, Backend)> },
    Matted { generation: u64, purpose: MattePurpose, result: JobResult<(GrayImage, Backend, Duration)> },
    Upscaled { generation: u64, result: JobResult<(Photo, Backend, Duration)> },
    /// The worker panicked; all job state must be reset.
    WorkerFailed(String),
    /// `manual`: the user asked, so report failure and "up to date" too.
    UpdateChecked { manual: bool, result: JobResult<Option<Update>> },
    UpdateProgress(f32),
    UpdateInstalled(JobResult<()>),
    /// The user closed a file dialog (`None` = cancelled).
    FilePicked(FileDialog, Option<PathBuf>),
    /// Result, the source it was made from and its matte (to re-blur at another strength).
    Blurred { generation: u64, replace: bool, result: JobResult<BlurResult> },
    /// Progress of a long job, 0..1.
    JobProgress(f32),
    Progress(ModelId, f32),
    Downloaded(ModelId, JobResult<()>),
}

fn spawn_worker(ctx: egui::Context, tx: Sender<Event>) -> (Sender<Job>, std::thread::JoinHandle<()>) {
    let (jtx, jrx) = channel::<Job>();
    let handle = std::thread::Builder::new()
        .name("mend-inference".into())
        .spawn(move || {
            let mut engine: Option<Engine> = None;
            for job in jrx {
                let t = Instant::now();
                let run = std::panic::AssertUnwindSafe(|| match job {
                    Job::Load(m, d) => Event::Loaded(m, with_engine(&mut engine, d, |e| e.load(m))),
                    Job::Inpaint { image, mask, model, generation, device } => Event::Inpainted {
                        generation,
                        result: with_engine(&mut engine, device, |e| e.inpaint(&image, &mask, model).map(|(img, b)| (img, b, t.elapsed()))),
                    },
                    Job::Select { image, generation, points, busy, device } => Event::Selected {
                        generation,
                        points: points.len(),
                        busy,
                        result: with_engine(&mut engine, device, |e| {
                            let b = match &image {
                                Some(img) => e.sam_embed(img, generation)?,
                                None => e.load(ModelId::Sam)?,
                            };
                            let mask = if points.is_empty() { None } else { Some(e.sam_mask(generation, &points)?) };
                            Ok((mask, b))
                        }),
                    },
                    Job::Matte { image, generation, purpose, device } => Event::Matted {
                        generation,
                        purpose,
                        result: with_engine(&mut engine, device, |e| e.matte(&image).map(|(m, b)| (m, b, t.elapsed()))),
                    },
                    Job::Upscale { image, model, factor, generation, device } => {
                        let (ptx, pctx) = (tx.clone(), ctx.clone());
                        let mut last = Instant::now();
                        let result = with_engine(&mut engine, device, |e| {
                            e.upscale(&image, model, factor, |p| {
                                if last.elapsed() > Duration::from_millis(100) {
                                    last = Instant::now();
                                    let _ = ptx.send(Event::JobProgress(p));
                                    pctx.request_repaint();
                                }
                            })
                            .map(|(img, b)| (img, b, t.elapsed()))
                        });
                        Event::Upscaled { generation, result }
                    }
                    Job::Blur { image, matte, depth, depth_opts, generation, source_generation, kind, strength, grain, replace, device } => Event::Blurred {
                        generation,
                        replace,
                        result: with_engine(&mut engine, device, |e| {
                            let mut backend = None;
                            let matte = match matte {
                                Some(m) => m,
                                None => {
                                    let (m, b) = e.matte(&image)?;
                                    backend = Some((ModelId::BiRefNet, b));
                                    m
                                }
                            };
                            let depth = match (depth, depth_opts) {
                                (Some(d), _) => Some(d),
                                (None, Some(_)) => {
                                    let (d, b) = e.depth(&image)?;
                                    backend = Some((ModelId::Depth, b));
                                    Some(d)
                                }
                                (None, None) => None,
                            };
                            let with_depth = depth.as_ref().zip(depth_opts.as_ref());
                            let out = crate::engine::blur_background(&image, &matte, with_depth, kind, strength, grain);
                            Ok(BlurResult { image: out, inputs: BlurInputs { source: image, source_generation, matte, depth, strength }, backend, took: t.elapsed() })
                        }),
                    },
                });
                let ev = match std::panic::catch_unwind(run) {
                    Ok(ev) => ev,
                    Err(p) => {
                        // Rebuild the engine next time; its state may be inconsistent.
                        engine = None;
                        let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                        Event::WorkerFailed(msg.unwrap_or_else(|| "unknown error".into()))
                    }
                };
                let _ = tx.send(ev);
                ctx.request_repaint();
            }
            // Channel closed (app exiting): `engine` drops here, before main returns.
        })
        .expect("spawn worker");
    (jtx, handle)
}

fn with_engine<T>(slot: &mut Option<Engine>, device: Device, f: impl FnOnce(&mut Engine) -> Result<T>) -> JobResult<T> {
    if slot.is_none() {
        *slot = Some(Engine::new(device).map_err(|e| format!("{e:#}"))?);
    }
    let e = slot.as_mut().unwrap();
    e.set_device(device);
    f(e).map_err(|e| format!("{e:#}"))
}

// ---------------------------------------------------------------- document

struct Doc {
    path: PathBuf,
    save_path: Option<PathBuf>,
    /// Shared with the undo history and running jobs; never modified in place.
    image: Arc<Photo>,
    original: Arc<Photo>,
    /// Bumped whenever `image` changes; keys cached SAM embeddings and mattes.
    generation: u64,
    /// Painted brush mask (255 = remove).
    mask: GrayImage,
    mask_empty: bool,
    /// Current click-selection (SAM) and the points that produced it.
    selection: Option<GrayImage>,
    points: Vec<SamPoint>,
    /// Most recent background-removal matte and the generation it belongs to.
    matte: Option<(u64, GrayImage)>,
    /// After a background blur: (generation of the blurred result, unblurred source, matte),
    /// so changing the strength re-renders from the source instead of compounding.
    blur_source: Option<(u64, BlurInputs)>,
    /// Display texture scale relative to image pixels (1.0 unless the image exceeds max_tex).
    tex_scale: f32,
    /// Largest texture side we upload: MAX_TEX or the GPU's limit if smaller.
    max_tex: u32,
    tex: TextureHandle,
    orig_tex: Option<TextureHandle>,
    mask_tex: TextureHandle,
    /// Earlier/later images with their versions, so caches keyed by version stay valid.
    undo: Vec<(Arc<Photo>, u64)>,
    redo: Vec<(Arc<Photo>, u64)>,
    /// Versions whose content is on disk: the opened file and the last export.
    opened_generation: u64,
    saved_generation: u64,
    /// The source's colour profile and metadata, written back on export.
    meta: Meta,
}

/// Image versions are unique across all opened images, so caches keyed by version
/// (SAM embeddings, mattes) can never be confused between two documents.
fn next_generation() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn tex_scale_for(w: u32, h: u32, max_side: u32) -> f32 {
    (max_side as f32 / w.max(h) as f32).min(1.0)
}

impl Doc {
    fn new(ctx: &egui::Context, path: PathBuf, image: Photo, meta: Meta) -> Self {
        let image = Arc::new(image);
        let (w, h) = image.dimensions();
        let generation = next_generation();
        let max_tex = (ctx.input(|i| i.max_texture_side) as u32).clamp(256, MAX_TEX);
        let tex_scale = tex_scale_for(w, h, max_tex);
        let tex = ctx.load_texture("image", to_color_image(&image, tex_scale), TextureOptions::LINEAR);
        let [tw, th] = tex.resolution();
        let mask_tex = ctx.load_texture("mask", ColorImage::filled([tw, th], Color32::TRANSPARENT), TextureOptions::LINEAR);
        Self {
            path,
            save_path: None,
            original: image.clone(),
            generation,
            mask: GrayImage::new(w, h),
            mask_empty: true,
            selection: None,
            points: Vec::new(),
            matte: None,
            blur_source: None,
            image,
            tex_scale,
            max_tex,
            tex,
            orig_tex: None,
            mask_tex,
            undo: Vec::new(),
            redo: Vec::new(),
            opened_generation: generation,
            saved_generation: generation,
            meta,
        }
    }

    fn size(&self) -> Vec2 {
        vec2(self.image.width() as f32, self.image.height() as f32)
    }

    /// Whether the current image has edits that aren't in any file.
    fn unsaved(&self) -> bool {
        self.generation != self.saved_generation && self.generation != self.opened_generation
    }

    fn has_mask(&self) -> bool {
        !self.mask_empty || self.selection.is_some()
    }

    /// Replaces the image (any size). Masks, selection and cached results are reset.
    fn set_image(&mut self, img: Photo) {
        self.set_image_as(Arc::new(img), next_generation());
    }

    /// Replaces the image and gives it version `generation` (restored on undo/redo).
    fn set_image_as(&mut self, img: Arc<Photo>, generation: u64) {
        // The mask always matches the image being replaced.
        let resized = img.dimensions() != self.mask.dimensions();
        self.image = img;
        self.generation = generation;
        self.points.clear();
        self.selection = None;
        let (w, h) = self.image.dimensions();
        if resized {
            self.tex_scale = tex_scale_for(w, h, self.max_tex);
            self.mask = GrayImage::new(w, h);
            self.orig_tex = None;
        } else {
            self.mask.fill(0);
        }
        self.mask_empty = true;
        self.tex.set(to_color_image(&self.image, self.tex_scale), TextureOptions::LINEAR);
        let [tw, th] = self.tex.resolution();
        self.mask_tex.set(ColorImage::filled([tw, th], Color32::TRANSPARENT), TextureOptions::LINEAR);
    }

    /// Applies an edit: the current image goes on the undo stack.
    fn commit(&mut self, img: Photo) {
        self.undo.push((std::mem::take(&mut self.image), self.generation));
        // Keep memory bounded: fewer steps for big images.
        let limit = (MAX_UNDO_BYTES / size_of_val(img.as_raw().as_slice()).max(1)).clamp(2, MAX_UNDO);
        while self.undo.len() > limit {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.set_image(img);
    }

    /// Replaces the image without a new undo step (re-rendering the last edit).
    fn replace(&mut self, img: Photo) {
        self.redo.clear();
        self.set_image(img);
    }

    fn undo(&mut self) -> bool {
        let Some((prev, g)) = self.undo.pop() else { return false };
        self.redo.push((std::mem::take(&mut self.image), self.generation));
        self.set_image_as(prev, g);
        true
    }

    fn redo(&mut self) -> bool {
        let Some((next, g)) = self.redo.pop() else { return false };
        self.undo.push((std::mem::take(&mut self.image), self.generation));
        self.set_image_as(next, g);
        true
    }

    /// Clears painted mask, selection and its points.
    fn clear_mask(&mut self) {
        if !self.has_mask() && self.points.is_empty() {
            return;
        }
        self.mask.fill(0);
        self.mask_empty = true;
        self.selection = None;
        self.points.clear();
        let [tw, th] = self.mask_tex.resolution();
        self.mask_tex.set(ColorImage::filled([tw, th], Color32::TRANSPARENT), TextureOptions::LINEAR);
    }

    fn masked_at(&self, x: u32, y: u32) -> bool {
        self.mask.get_pixel(x, y).0[0] > 127 || self.selection.as_ref().is_some_and(|s| s.get_pixel(x, y).0[0] > 127)
    }

    fn set_selection(&mut self, sel: Option<GrayImage>, color: Color32) {
        self.selection = sel;
        self.refresh_overlay(color);
    }

    /// Redraws the whole overlay (painted mask ∪ selection), e.g. after a colour change.
    fn refresh_overlay(&mut self, color: Color32) {
        let [tw, th] = self.mask_tex.resolution();
        if !self.has_mask() {
            self.mask_tex.set(ColorImage::filled([tw, th], Color32::TRANSPARENT), TextureOptions::LINEAR);
            return;
        }
        let (w, h) = self.mask.dimensions();
        let s = self.tex_scale;
        let mut pixels = Vec::with_capacity(tw * th);
        for ty in 0..th {
            let my = (((ty as f32 + 0.5) / s) as u32).min(h - 1);
            for tx in 0..tw {
                let mx = (((tx as f32 + 0.5) / s) as u32).min(w - 1);
                pixels.push(if self.masked_at(mx, my) { color } else { Color32::TRANSPARENT });
            }
        }
        self.mask_tex.set(ColorImage::new([tw, th], pixels), TextureOptions::LINEAR);
    }

    /// The mask handed to the inpainting model: painted strokes plus the selection,
    /// grown a little because SAM hugs edges and inpainting needs some margin.
    fn inpaint_mask(&self) -> GrayImage {
        let mut m = self.mask.clone();
        if let Some(sel) = &self.selection {
            let (w, h) = sel.dimensions();
            let grow = ((w.min(h) as f32 * 0.006).round() as u32).max(4);
            let sel = dilate(sel, grow);
            for (p, q) in m.pixels_mut().zip(sel.pixels()) {
                p.0[0] = p.0[0].max(q.0[0]);
            }
        }
        m
    }

    /// Paints a round dab into the mask and refreshes that part of the overlay texture.
    fn dab_line(&mut self, a: Pos2, b: Pos2, radius: f32, color: Color32) {
        let (w, h) = self.mask.dimensions();
        let steps = ((b - a).length() / (radius * 0.3).max(0.5)).ceil().max(1.0) as usize;
        let r2 = radius * radius;
        for s in 0..=steps {
            let c = a + (b - a) * (s as f32 / steps as f32);
            let x0 = (c.x - radius).floor().max(0.0) as u32;
            let y0 = (c.y - radius).floor().max(0.0) as u32;
            let x1 = ((c.x + radius).ceil() as i64).clamp(0, w as i64) as u32;
            let y1 = ((c.y + radius).ceil() as i64).clamp(0, h as i64) as u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let d = vec2(x as f32 + 0.5 - c.x, y as f32 + 0.5 - c.y);
                    if d.length_sq() <= r2 {
                        self.mask.put_pixel(x, y, Luma([255]));
                        self.mask_empty = false;
                    }
                }
            }
        }
        // Dirty rectangle of the whole segment, in texture pixels.
        let s = self.tex_scale;
        let [tw, th] = self.mask_tex.resolution();
        let lo = |v: f32| ((v - radius - 1.0) * s).floor().max(0.0) as usize;
        let tx0 = lo(a.x.min(b.x)).min(tw);
        let ty0 = lo(a.y.min(b.y)).min(th);
        let tx1 = ((((a.x.max(b.x)) + radius + 1.0) * s).ceil() as usize).min(tw);
        let ty1 = ((((a.y.max(b.y)) + radius + 1.0) * s).ceil() as usize).min(th);
        if tx1 <= tx0 || ty1 <= ty0 {
            return;
        }
        let mut pixels = Vec::with_capacity((tx1 - tx0) * (ty1 - ty0));
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let mx = (((tx as f32 + 0.5) / s) as u32).min(w - 1);
                let my = (((ty as f32 + 0.5) / s) as u32).min(h - 1);
                pixels.push(if self.masked_at(mx, my) { color } else { Color32::TRANSPARENT });
            }
        }
        self.mask_tex.set_partial([tx0, ty0], ColorImage::new([tx1 - tx0, ty1 - ty0], pixels), TextureOptions::LINEAR);
    }
}

/// Binary dilation by a square of radius `r` (two separable passes with prefix sums).
fn dilate(m: &GrayImage, r: u32) -> GrayImage {
    let (w, h) = m.dimensions();
    let r = r as i64;
    let pass = |src: &GrayImage, horizontal: bool| {
        let (outer, inner) = if horizontal { (h, w) } else { (w, h) };
        let mut out = GrayImage::new(w, h);
        let mut pre = vec![0u32; inner as usize + 1];
        for o in 0..outer {
            for i in 0..inner {
                let (x, y) = if horizontal { (i, o) } else { (o, i) };
                pre[i as usize + 1] = pre[i as usize] + (src.get_pixel(x, y).0[0] > 127) as u32;
            }
            for i in 0..inner as i64 {
                let a = (i - r).max(0) as usize;
                let b = ((i + r + 1).min(inner as i64)) as usize;
                if pre[b] > pre[a] {
                    let (x, y) = if horizontal { (i as u32, o) } else { (o, i as u32) };
                    out.put_pixel(x, y, Luma([255]));
                }
            }
        }
        out
    };
    pass(&pass(m, true), false)
}

fn to_color_image(img: &Photo, scale: f32) -> ColorImage {
    if scale < 1.0 {
        let w = ((img.width() as f32 * scale).round() as u32).max(1);
        let h = ((img.height() as f32 * scale).round() as u32).max(1);
        let small = image::imageops::resize(img, w, h, image::imageops::FilterType::Triangle);
        ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &to_8bit(small.as_raw()))
    } else {
        ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], &to_8bit(img.as_raw()))
    }
}

/// Rounds to 8 bits per channel; exact for values that came from 8 bits.
fn to_8bit(v: &[u16]) -> Vec<u8> {
    v.iter().map(|&v| ((v as u32 + 128) / 257) as u8).collect()
}

/// Writes `img` to `path`. The format comes from the extension (PNG if unknown);
/// quality, size and transparency from `opts`. `meta` comes from the source.
pub fn save_image(img: &Photo, path: &Path, opts: &ExportOptions, meta: &Meta) -> Result<()> {
    let format = ExportFormat::from_path(path).unwrap_or(ExportFormat::Png);
    // Encoded completely before the target is touched, so a failure can't damage it.
    imgio::write_atomic(path, &encode_image(img, format, opts, meta)?)
}

fn encode_image(img: &Photo, format: ExportFormat, opts: &ExportOptions, meta: &Meta) -> Result<Vec<u8>> {
    use image::{ExtendedColorType, ImageEncoder, codecs};
    let scale = opts.scale.clamp(0.01, 1.0);
    let scaled;
    let img = if scale < 1.0 {
        let w = ((img.width() as f32 * scale).round() as u32).max(1);
        let h = ((img.height() as f32 * scale).round() as u32).max(1);
        scaled = image::imageops::resize(img, w, h, image::imageops::FilterType::Lanczos3);
        &scaled
    } else {
        img
    };
    let (w, h) = img.dimensions();
    let max_side = match format {
        ExportFormat::Webp => 16383,
        ExportFormat::Jpeg => 65535,
        ExportFormat::Png | ExportFormat::Tiff => u32::MAX,
    };
    if w.max(h) > max_side {
        anyhow::bail!("{} images can be at most {max_side} px on a side (this one is {w}×{h}); use PNG or a smaller size", format.label());
    }
    let has_alpha = img.pixels().any(|p| p.0[3] < u16::MAX);
    let keep_alpha = has_alpha && opts.keep_alpha && format != ExportFormat::Jpeg;
    let rgb;
    let samples: &[u16] = if keep_alpha {
        img.as_raw()
    } else {
        rgb = flatten(img, opts.background);
        &rgb
    };
    let icc = meta.icc.as_deref();
    let exif = meta.exif.as_ref().filter(|_| opts.keep_metadata);
    if format == ExportFormat::Tiff {
        return encode_tiff(samples, w, h, keep_alpha, icc, exif);
    }
    let exif = exif.and_then(|e| e.to_block());
    let data = &to_8bit(samples);
    let color = if keep_alpha { ExtendedColorType::Rgba8 } else { ExtendedColorType::Rgb8 };
    fn write(mut enc: impl ImageEncoder, icc: Option<&[u8]>, exif: Option<Vec<u8>>, data: &[u8], (w, h): (u32, u32), color: ExtendedColorType) -> Result<()> {
        if let Some(icc) = icc
            && let Err(e) = enc.set_icc_profile(icc.to_vec())
        {
            log::warn!("colour profile not saved: {e}");
        }
        if let Some(exif) = exif
            && let Err(e) = enc.set_exif_metadata(exif)
        {
            log::warn!("metadata not saved: {e}");
        }
        Ok(enc.write_image(data, w, h, color)?)
    }
    let mut out = Vec::new();
    match format {
        ExportFormat::Jpeg => write(codecs::jpeg::JpegEncoder::new_with_quality(&mut out, opts.jpeg_quality.clamp(1, 100)), icc, exif, data, (w, h), color)?,
        ExportFormat::Webp => write(codecs::webp::WebPEncoder::new_lossless(&mut out), icc, exif, data, (w, h), color)?,
        ExportFormat::Png => write(codecs::png::PngEncoder::new(&mut out), icc, exif, data, (w, h), color)?,
        ExportFormat::Tiff => unreachable!("encoded above"),
    }
    Ok(out)
}

/// 16-bit TIFF, losslessly compressed the way darktable and others write theirs. (The
/// `image` crate's encoder can't compress or mark the fourth channel as alpha.)
fn encode_tiff(samples: &[u16], w: u32, h: u32, alpha: bool, icc: Option<&[u8]>, exif: Option<&Exif>) -> Result<Vec<u8>> {
    use tiff::Directory;
    use tiff::encoder::{Compression, DeflateLevel, DirectoryEncoder, Predictor, TiffEncoder, TiffKindStandard, colortype};
    use tiff::tags::{Tag, Type};
    type Out<'a> = std::io::Cursor<&'a mut Vec<u8>>;
    fn add(dir: &mut DirectoryEncoder<'_, Out<'_>, TiffKindStandard>, entries: &[exif::Entry]) -> Result<()> {
        for e in entries {
            let Some(ty) = Type::from_u16(e.ty) else { continue };
            // Every platform Mend runs on is little-endian, like the file and the entries.
            let value = dir.write_entry_bytes(ty, &e.data)?;
            let mut d = Directory::empty();
            d.extend([(Tag::from_u16_exhaustive(e.tag), value)]);
            dir.extend_from(&d);
        }
        Ok(())
    }
    fn write<C: colortype::ColorType<Inner = u16>>(
        out: &mut Vec<u8>,
        samples: &[u16],
        (w, h): (u32, u32),
        alpha: bool,
        icc: Option<&[u8]>,
        exif: Option<&Exif>,
    ) -> Result<()> {
        let mut enc = TiffEncoder::new(std::io::Cursor::new(out))?
            .with_compression(Compression::Deflate(DeflateLevel::Fast))
            .with_predictor(Predictor::Horizontal);
        let mut pointers = Vec::new();
        if let Some(x) = exif {
            for (tag, entries) in [(Tag::ExifDirectory, &x.exif), (Tag::GpsDirectory, &x.gps)] {
                if !entries.is_empty() {
                    let mut dir = enc.extra_directory()?;
                    add(&mut dir, entries)?;
                    pointers.push((tag, dir.finish_with_offsets()?.offset));
                }
            }
        }
        let mut img = enc.new_image::<C>(w, h)?;
        let dir = img.encoder();
        if alpha {
            // 2 = unassociated: colours aren't premultiplied.
            dir.write_tag(Tag::ExtraSamples, &[2u16][..])?;
        }
        if let Some(icc) = icc {
            dir.write_tag(Tag::IccProfile, icc)?;
        }
        if let Some(x) = exif {
            add(dir, &x.main)?;
        }
        for (tag, at) in pointers {
            dir.write_tag(tag, at)?;
        }
        Ok(img.write_data(samples)?)
    }
    let mut out = Vec::new();
    if alpha {
        write::<colortype::RGBA16>(&mut out, samples, (w, h), alpha, icc, exif)?;
    } else {
        write::<colortype::RGB16>(&mut out, samples, (w, h), alpha, icc, exif)?;
    }
    Ok(out)
}

/// Writes a mask as an 8-bit greyscale PNG.
pub fn save_mask(mask: &GrayImage, path: &Path) -> Result<()> {
    let mut out = std::io::Cursor::new(Vec::new());
    mask.write_to(&mut out, image::ImageFormat::Png)?;
    imgio::write_atomic(path, out.get_ref())
}

/// Multiplies the image's alpha by a matte (255 = keep).
pub fn apply_matte(img: &Photo, matte: &GrayImage) -> Photo {
    Photo::from_fn(img.width(), img.height(), |x, y| {
        let mut p = *img.get_pixel(x, y);
        p.0[3] = ((p.0[3] as u32 * matte.get_pixel(x, y).0[0] as u32 + 127) / 255) as u16;
        p
    })
}

/// Composites `img` over a solid background colour; returns RGB samples.
fn flatten(img: &Photo, bg: [u8; 3]) -> Vec<u16> {
    let bg = bg.map(|v| v as u64 * 257);
    let mut out = Vec::with_capacity(img.as_raw().len() / 4 * 3);
    for p in img.pixels() {
        let a = p.0[3] as u64;
        out.extend((0..3).map(|c| ((p.0[c] as u64 * a + bg[c] * (65535 - a) + 32767) / 65535) as u16));
    }
    out
}

// ---------------------------------------------------------------- app

struct View {
    zoom: f32,
    /// Screen offset of the image's top-left corner from the canvas' top-left.
    pan: Vec2,
    fit: bool,
    center: bool,
    /// Refit whenever the canvas changes size, until the user zooms or pans.
    auto_fit: bool,
    /// Canvas size the view was last laid out for.
    canvas: Vec2,
}

struct MendApp {
    s: Settings,
    doc: Option<Doc>,
    view: View,
    jobs: Sender<Job>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// Jobs that set the busy indicator and haven't reported back yet.
    busy_jobs: u32,
    events: Receiver<Event>,
    events_tx: Sender<Event>,
    busy: Option<String>,
    backend: Option<(ModelId, Backend)>,
    downloading: Option<(ModelId, f32)>,
    status: String,
    error: Option<String>,
    stroke_last: Option<Pos2>,
    compare: bool,
    space_down: bool,
    export_open: bool,
    mask_export_open: bool,
    models_open: bool,
    blur_open: bool,
    /// Blur settings changed and should be (re)applied when idle.
    blur_dirty: bool,
    /// Last mouse-wheel change to a blur slider; applied once the wheel is still.
    blur_wheel_at: Option<Instant>,
    /// Depth blur focus point, relative to the image (0..1); `None` = focus on the subject.
    blur_focus: Option<(f32, f32)>,
    /// The next click on the image sets `blur_focus`.
    picking_focus: bool,
    tool: Tool,
    /// Action waiting for its model download.
    pending: Option<Action>,
    /// Image generation the worker has SAM embeddings for.
    sam_generation: Option<u64>,
    select_in_flight: u32,
    /// An inpaint / matte / upscale job is running; its result applies to the open image.
    image_job: bool,
    checker: Option<TextureHandle>,
    ctx: egui::Context,
    /// Launcher's startup tokens, used once to take focus (see activate.rs).
    #[cfg(target_os = "linux")]
    launch_token: Option<crate::activate::Announcement>,
    frames: u64,
    update: Option<(Update, UpdateState)>,
    update_checking: bool,
    about_open: bool,
    /// Image given on the command line, opened in the first frame.
    initial: Option<PathBuf>,
    /// File dialog to show at the end of this frame, and whether one is showing.
    dialog_request: Option<FileDialog>,
    dialog_open: bool,
    /// Waiting for the user's decision about unsaved edits…
    leave: Option<Leave>,
    /// …or for the export they chose to do first.
    leave_after_save: Option<Leave>,
    allow_close: bool,
    title: String,
    canvas_rect: Rect,
    #[cfg(feature = "selftest")]
    selftest: Option<selftest::Script>,
}

impl MendApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let s: Settings = cc.storage.and_then(|st| eframe::get_value(st, eframe::APP_KEY)).unwrap_or_default();
        let (etx, erx) = channel();
        let (jobs, worker) = spawn_worker(cc.egui_ctx.clone(), etx.clone());
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let mut app = Self {
            s,
            doc: None,
            view: View { zoom: 1.0, pan: Vec2::ZERO, fit: true, center: false, auto_fit: true, canvas: Vec2::ZERO },
            jobs,
            worker: Some(worker),
            busy_jobs: 0,
            events: erx,
            events_tx: etx,
            busy: None,
            backend: None,
            downloading: None,
            status: String::new(),
            error: None,
            stroke_last: None,
            compare: false,
            space_down: false,
            export_open: false,
            mask_export_open: false,
            models_open: false,
            blur_open: false,
            blur_dirty: false,
            blur_wheel_at: None,
            blur_focus: None,
            picking_focus: false,
            tool: Tool::Brush,
            pending: None,
            sam_generation: None,
            select_in_flight: 0,
            image_job: false,
            checker: None,
            ctx: cc.egui_ctx.clone(),
            #[cfg(target_os = "linux")]
            launch_token: None,
            frames: 0,
            update: None,
            update_checking: false,
            about_open: false,
            initial: None,
            dialog_request: None,
            dialog_open: false,
            leave: None,
            leave_after_save: None,
            allow_close: false,
            title: String::new(),
            canvas_rect: Rect::NOTHING,
            #[cfg(feature = "selftest")]
            selftest: selftest::Script::from_env(),
        };
        app.warm_up();
        app
    }

    /// Shows the busy indicator for a job that will report back with `end_busy`.
    fn start_busy(&mut self, text: impl Into<String>) {
        self.busy = Some(text.into());
        self.busy_jobs += 1;
    }

    fn end_busy(&mut self) {
        self.busy_jobs = self.busy_jobs.saturating_sub(1);
        if self.busy_jobs == 0 {
            self.busy = None;
        }
    }

    /// Loads the selected model in the background so the first erase is quick.
    fn warm_up(&mut self) {
        if models::is_downloaded(self.s.model) && self.busy.is_none() {
            self.start_busy(format!("Loading {}…", self.s.model.info().name));
            let _ = self.jobs.send(Job::Load(self.s.model, self.s.device));
        }
    }

    fn open_dialog(&mut self) {
        self.dialog_request = Some(FileDialog::Open);
    }

    /// Shows a file dialog without blocking the window; `Event::FilePicked` follows.
    fn show_dialog(&mut self, frame: &eframe::Frame, kind: FileDialog) {
        let mut dlg = rfd::AsyncFileDialog::new().set_parent(frame);
        let doc_dir = self.doc.as_ref().and_then(|d| d.path.parent());
        let export_dir = self.doc.as_ref().and_then(|d| d.save_path.as_ref()).and_then(|p| p.parent()).or(doc_dir);
        let stem = self.doc.as_ref().and_then(|d| d.path.file_stem()).and_then(|s| s.to_str()).unwrap_or("image");
        let dir = match &kind {
            FileDialog::Open => {
                dlg = dlg.set_title("Open image").add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"]);
                self.s.last_dir.as_deref()
            }
            FileDialog::Export => {
                let f = self.s.export.format;
                dlg = dlg
                    .set_title("Export image")
                    .set_file_name(free_file_name(export_dir, stem, "mend", f.ext()))
                    .add_filter(f.label(), f.extensions());
                export_dir
            }
            FileDialog::Mask(_) => {
                dlg = dlg.set_title("Export mask").set_file_name(free_file_name(doc_dir, stem, "mask", "png")).add_filter("PNG", &["png"]);
                doc_dir
            }
        };
        if let Some(d) = dir {
            dlg = dlg.set_directory(d);
        }
        // macOS needs the dialog created on this thread; waiting can happen on another.
        let answer: std::pin::Pin<Box<dyn Future<Output = Option<rfd::FileHandle>> + Send>> =
            if matches!(kind, FileDialog::Open) { Box::pin(dlg.pick_file()) } else { Box::pin(dlg.save_file()) };
        self.dialog_open = true;
        let (tx, ctx) = (self.events_tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let picked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pollster::block_on(answer)));
            let _ = tx.send(Event::FilePicked(kind, picked.ok().flatten().map(|f| f.path().to_path_buf())));
            ctx.request_repaint();
        });
    }

    fn file_picked(&mut self, ctx: &egui::Context, kind: FileDialog, path: Option<PathBuf>) {
        self.dialog_open = false;
        let Some(p) = path else {
            // Cancelling the save also cancels what it was for (closing, opening).
            self.leave_after_save = None;
            match kind {
                FileDialog::Open => {}
                FileDialog::Export => self.status = "Export cancelled: no file was chosen".into(),
                FileDialog::Mask(_) => self.status = "Mask export cancelled: no file was chosen".into(),
            }
            return;
        };
        match kind {
            FileDialog::Open => self.open(ctx, &p),
            FileDialog::Export => {
                // A typed extension we can write wins over the selected format.
                let p = imgio::save_target(p, self.s.export.format.ext(), |p| ExportFormat::from_path(p).is_some());
                self.export_open = false;
                self.write_export(ctx, p);
            }
            FileDialog::Mask(mask) => {
                let p = imgio::save_target(p, "png", |p| ExportFormat::from_path(p) == Some(ExportFormat::Png));
                match save_mask(&mask, &p) {
                    Ok(()) => {
                        self.status = format!("Mask written to {}", p.display());
                        self.mask_export_open = false;
                    }
                    Err(e) => self.error = Some(format!("Couldn't write mask: {e:#}")),
                }
            }
        }
    }

    /// Whether leaving the current image would lose edits.
    fn has_unsaved(&self) -> bool {
        // Scripted runs close with edits on purpose, except the one testing this.
        #[cfg(feature = "selftest")]
        if self.selftest.is_some() && std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m != "unsaved") {
            return false;
        }
        self.doc.as_ref().is_some_and(Doc::unsaved)
    }

    /// Opens an image, asking first if the current one has unsaved edits.
    fn open(&mut self, ctx: &egui::Context, path: &Path) {
        // A running job's result would otherwise land on the newly opened image.
        if self.image_job || self.select_in_flight > 0 {
            self.error = Some("Wait for the current task to finish, then open the image again.".into());
        } else if self.has_unsaved() {
            self.leave = Some(Leave::Open(path.to_path_buf()));
        } else {
            self.open_now(ctx, path);
        }
    }

    fn open_now(&mut self, ctx: &egui::Context, path: &Path) {
        match imgio::load(path) {
            Ok(img) => {
                self.doc = Some(Doc::new(ctx, path.to_path_buf(), img.image, img.meta));
                self.blur_focus = None;
                self.picking_focus = false;
                self.view.fit = true;
                self.s.last_dir = path.parent().map(Path::to_path_buf);
                self.status = format!("Opened {}", path.display());
                self.error = None;
                self.sync_blur_strength();
            }
            Err(e) => self.error = Some(format!("Couldn't open {}: {e:#}", path.display())),
        }
    }

    fn leave_now(&mut self, ctx: &egui::Context, leave: Leave) {
        match leave {
            Leave::Close => {
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Leave::Open(p) => self.open_now(ctx, &p),
        }
    }

    /// Holds back closing the window while there are unsaved edits.
    fn guard_close(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close && self.has_unsaved() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if !self.dialog_open {
                self.leave = Some(Leave::Close);
            }
        }
    }

    fn unsaved_prompt(&mut self, ctx: &egui::Context) {
        let Some(leave) = self.leave.clone() else { return };
        let mut choice = None;
        let modal = egui::Modal::new(egui::Id::NULL.with("unsaved")).show(ctx, |ui| {
            ui.set_max_width(420.0);
            ui.heading("Unsaved edits");
            ui.label(match &leave {
                Leave::Close => "Save your edits before closing?".to_string(),
                Leave::Open(p) => {
                    format!("Save your edits before opening {}?", p.file_name().map(|n| n.to_string_lossy()).unwrap_or_default())
                }
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                for (label, c) in [("Save…", 0), ("Discard edits", 1), ("Cancel", 2)] {
                    if ui.button(label).clicked() {
                        choice = Some(c);
                    }
                }
            });
        });
        if choice.is_none() && modal.should_close() {
            choice = Some(2);
        }
        match choice {
            Some(0) => {
                self.leave_after_save = self.leave.take();
                self.dialog_request = Some(FileDialog::Export);
            }
            Some(1) => {
                self.leave = None;
                self.leave_now(ctx, leave);
            }
            Some(_) => self.leave = None,
            None => {}
        }
    }

    /// Save (Ctrl+S): straight to the file dialog with the current export settings,
    /// pre-filled with a name that doesn't exist yet, so nothing is overwritten unless the
    /// user picks an existing file (and confirms in the dialog).
    fn save(&mut self) {
        if self.doc.is_some() {
            self.export_pick_file();
        }
    }

    fn export_pick_file(&mut self) {
        if self.doc.is_some() {
            self.dialog_request = Some(FileDialog::Export);
        }
    }

    fn write_export(&mut self, ctx: &egui::Context, p: PathBuf) {
        let Some(doc) = &mut self.doc else { return };
        let leave = self.leave_after_save.take();
        match save_image(&doc.image, &p, &self.s.export, &doc.meta) {
            Ok(()) => {
                log::info!("exported {}", p.display());
                self.status = format!("Exported {}", p.display());
                doc.save_path = Some(p);
                doc.saved_generation = doc.generation;
                if let Some(l) = leave {
                    self.leave_now(ctx, l);
                }
            }
            Err(e) => self.error = Some(format!("Couldn't export: {e:#}")),
        }
    }

    fn export_window(&mut self, ctx: &egui::Context) {
        if !self.export_open {
            return;
        }
        let Some((w, h)) = self.doc.as_ref().map(|d| d.image.dimensions()) else {
            self.export_open = false;
            return;
        };
        let mut open = true;
        let mut go = false;
        egui::Window::new("Export")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                let e = &mut self.s.export;
                egui::Grid::new("export").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
                    ui.label("Format");
                    ui.horizontal(|ui| {
                        for f in ExportFormat::ALL {
                            ui.radio_value(&mut e.format, f, f.label());
                        }
                    });
                    ui.end_row();

                    if e.format == ExportFormat::Jpeg {
                        ui.label("Quality");
                        let mut q = e.jpeg_quality as f32;
                        let r = ui.add(egui::Slider::new(&mut q, 1.0..=100.0).fixed_decimals(0));
                        wheel_adjust(ui, &r, &mut q, 1.0, 1.0, 100.0);
                        e.jpeg_quality = q.round() as u8;
                        ui.end_row();
                    }

                    ui.label("Size");
                    ui.horizontal(|ui| {
                        let mut pct = (e.scale * 100.0).round();
                        let r = ui.add(egui::Slider::new(&mut pct, 10.0..=100.0).fixed_decimals(0).suffix(" %"));
                        wheel_adjust(ui, &r, &mut pct, 1.0, 10.0, 100.0);
                        e.scale = pct / 100.0;
                        let ow = ((w as f32 * e.scale).round() as u32).max(1);
                        let oh = ((h as f32 * e.scale).round() as u32).max(1);
                        ui.weak(format!("{ow} × {oh} px"));
                    });
                    ui.end_row();

                    ui.label("Transparency");
                    ui.horizontal(|ui| {
                        if e.format == ExportFormat::Jpeg {
                            ui.weak("JPEG has none; flattened onto");
                        } else {
                            ui.checkbox(&mut e.keep_alpha, "Keep");
                            if !e.keep_alpha {
                                ui.weak("flattened onto");
                            }
                        }
                        if e.format == ExportFormat::Jpeg || !e.keep_alpha {
                            ui.color_edit_button_srgb(&mut e.background);
                        }
                    });
                    ui.end_row();

                    ui.label("Metadata");
                    ui.checkbox(&mut e.keep_metadata, "Keep").on_hover_text("Date, camera, lens, exposure and GPS position");
                    ui.end_row();
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Export…").clicked() {
                        go = true;
                    }
                    if ui.button("Cancel").clicked() {
                        self.export_open = false;
                    }
                });
            });
        if !open {
            self.export_open = false;
        }
        if go {
            self.export_pick_file();
        }
    }

    fn run_inpaint(&mut self) {
        let Some(doc) = &self.doc else { return };
        if !doc.has_mask() || self.busy.is_some() {
            return;
        }
        if !models::is_downloaded(self.s.model) {
            self.error = Some(format!("{} isn't downloaded yet; use the Download button.", self.s.model.info().name));
            return;
        }
        let job = Job::Inpaint { image: doc.image.clone(), mask: doc.inpaint_mask(), model: self.s.model, generation: doc.generation, device: self.s.device };
        self.start_busy(format!("Removing with {}…", self.s.model.info().name));
        self.image_job = true;
        let _ = self.jobs.send(job);
    }

    /// Runs `action` now, or downloads its model first and runs it afterwards.
    fn request(&mut self, ctx: &egui::Context, action: Action) {
        if let Some(id) = action.models(&self.s).into_iter().find(|id| !models::is_downloaded(*id)) {
            match self.downloading {
                // Already downloading this model: run the latest request when it's done.
                Some((d, _)) if d == id => self.pending = Some(action),
                Some(_) => self.error = Some("Another model is downloading; try again when it finishes.".into()),
                None => {
                    self.pending = Some(action);
                    self.start_download(ctx, id);
                }
            }
            return;
        }
        if self.busy.is_some() {
            return;
        }
        let Some(doc) = &self.doc else { return };
        let device = self.s.device;
        let generation = doc.generation;
        let (job, busy_text): (Job, Option<String>) = match action {
            Action::Select => {
                if doc.points.is_empty() {
                    return;
                }
                // Only ship the image when the worker hasn't encoded this version yet.
                let image = (self.sam_generation != Some(generation)).then(|| doc.image.clone());
                let busy = image.is_some();
                self.select_in_flight += 1;
                (Job::Select { image, generation, points: doc.points.clone(), busy, device }, busy.then(|| "Analysing image…".into()))
            }
            Action::Cutout | Action::ExportMask => {
                let purpose = if action == Action::Cutout { MattePurpose::Cutout } else { MattePurpose::ExportMask };
                if purpose == MattePurpose::ExportMask && doc.matte.as_ref().is_some_and(|(g, _)| *g == generation) {
                    self.write_mask_dialog();
                    return;
                }
                self.image_job = true;
                (Job::Matte { image: doc.image.clone(), generation, purpose, device }, Some("Finding the subject…".into()))
            }
            Action::BlurBackground => {
                let strength = self.s.blur_strength;
                // E.g. a download finished after the slider went back to 0.
                if strength <= 0.0 {
                    return;
                }
                let kind = match self.s.blur_type {
                    BlurType::Gaussian => BlurKind::Gaussian,
                    BlurType::Lens => BlurKind::Lens,
                    BlurType::Motion => BlurKind::Motion { angle: self.s.blur_angle },
                    BlurType::Zoom => BlurKind::Zoom,
                };
                let (iw, ih) = doc.image.dimensions();
                let focus = self.blur_focus.map(|(u, v)| (u * iw as f32, v * ih as f32));
                let depth_opts = self.s.blur_depth.then_some(DepthOptions { focus, dof: self.s.blur_dof });
                let (job, text) = match &doc.blur_source {
                    // The current image is our blur result: re-blur its source.
                    Some((g, inp)) if *g == generation => (
                        Job::Blur {
                            image: inp.source.clone(),
                            matte: Some(inp.matte.clone()),
                            depth: inp.depth.clone(),
                            depth_opts,
                            generation,
                            source_generation: inp.source_generation,
                            kind,
                            strength,
                            grain: self.s.blur_grain,
                            replace: true,
                            device,
                        },
                        if depth_opts.is_some() && inp.depth.is_none() { "Estimating depth…" } else { "Blurring…" },
                    ),
                    _ => {
                        // This image's analysis, from an earlier blur of it or a background removal.
                        let earlier = doc.blur_source.as_ref().map(|(_, inp)| inp).filter(|inp| inp.source_generation == generation);
                        let matte = earlier
                            .map(|inp| inp.matte.clone())
                            .or_else(|| doc.matte.as_ref().filter(|(g, _)| *g == generation).map(|(_, m)| m.clone()));
                        let depth = earlier.and_then(|inp| inp.depth.clone());
                        let text = if matte.is_none() {
                            "Finding the subject…"
                        } else if depth_opts.is_some() && depth.is_none() {
                            "Estimating depth…"
                        } else {
                            "Blurring…"
                        };
                        (
                            Job::Blur {
                                image: doc.image.clone(),
                                matte,
                                depth,
                                depth_opts,
                                generation,
                                source_generation: generation,
                                kind,
                                strength,
                                grain: self.s.blur_grain,
                                replace: false,
                                device,
                            },
                            text,
                        )
                    }
                };
                self.image_job = true;
                (job, Some(text.into()))
            }
            Action::Upscale(factor) => {
                let (w, h) = doc.image.dimensions();
                // The model always produces 4× (2× is downsampled from it), so that's the peak.
                let peak = w as u64 * h as u64 * 16;
                if peak > MAX_UPSCALE_PIXELS {
                    self.error = Some(format!(
                        "This image is too large to upscale ({}×{} would need a {} megapixel intermediate). Downscale it first.",
                        w,
                        h,
                        peak / 1_000_000
                    ));
                    return;
                }
                self.image_job = true;
                (Job::Upscale { image: doc.image.clone(), model: self.s.upscaler, factor, generation, device }, Some(format!("Upscaling {factor}×…")))
            }
        };
        if let Some(t) = busy_text {
            self.start_busy(t);
        }
        let _ = self.jobs.send(job);
    }

    /// Runs the selection for clicks made while another task kept the app busy.
    fn resume_select(&mut self, ctx: &egui::Context) {
        if self.tool == Tool::Select && self.doc.as_ref().is_some_and(|d| !d.points.is_empty()) {
            self.request(ctx, Action::Select);
        }
    }

    fn start_download(&mut self, ctx: &egui::Context, id: ModelId) {
        if self.downloading.is_some() {
            return;
        }
        self.downloading = Some((id, 0.0));
        let tx = self.events_tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mut last = Instant::now();
            let r = models::download(id, |d, t| {
                if last.elapsed() > Duration::from_millis(100) {
                    last = Instant::now();
                    let _ = tx.send(Event::Progress(id, d as f32 / t.max(1) as f32));
                    ctx.request_repaint();
                }
            });
            let _ = tx.send(Event::Downloaded(id, r.map_err(|e| format!("{e:#}"))));
            ctx.request_repaint();
        });
    }

    fn undo(&mut self) {
        // A running edit would land on top of whatever undo restored.
        if self.image_job {
            return;
        }
        let color = mask_color32(self.s.mask_color);
        let Some(doc) = &mut self.doc else { return };
        if !doc.points.is_empty() && self.tool == Tool::Select {
            // In select mode, undo removes the last click.
            doc.points.pop();
            if doc.points.is_empty() {
                doc.set_selection(None, color);
            } else {
                let ctx = self.ctx.clone();
                self.request(&ctx, Action::Select);
            }
        } else if doc.has_mask() {
            doc.clear_mask();
        } else if doc.undo() {
            self.view.fit = true;
            self.sync_blur_strength();
        }
    }

    fn redo(&mut self) {
        if self.image_job {
            return;
        }
        if let Some(doc) = &mut self.doc
            && doc.redo()
        {
            self.view.fit = true;
            self.sync_blur_strength();
        }
    }

    fn commit_result(&mut self, img: Photo, note: String) {
        let Some(doc) = &mut self.doc else { return };
        let resized = img.dimensions() != doc.image.dimensions();
        doc.commit(img);
        self.status = note;
        if resized {
            self.view.fit = true;
        }
    }

    fn handle_events(&mut self, ctx: &egui::Context) {
        let color = mask_color32(self.s.mask_color);
        while let Ok(ev) = self.events.try_recv() {
            match ev {
                Event::Loaded(m, r) => {
                    self.end_busy();
                    match r {
                        Ok(b) => self.backend = Some((m, b)),
                        Err(e) => self.error = Some(e),
                    }
                    self.resume_select(ctx);
                }
                Event::Inpainted { generation, result } => {
                    self.end_busy();
                    self.image_job = false;
                    match result {
                        Ok(_) if self.doc.as_ref().is_none_or(|d| d.generation != generation) => {}
                        Ok((img, b, took)) => {
                            self.backend = Some((self.s.model, b));
                            self.commit_result(img, format!("Removed in {:.2}s on {}", took.as_secs_f32(), b.label()));
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Event::Selected { generation, points, busy, result } => {
                    self.select_in_flight = self.select_in_flight.saturating_sub(1);
                    if busy {
                        self.end_busy();
                    }
                    match result {
                        Ok((mask, b)) => {
                            self.sam_generation = Some(generation);
                            self.backend = Some((ModelId::Sam, b));
                            // Ignore stale answers (image changed or more clicks since).
                            if let Some(mask) = mask
                                && let Some(doc) = &mut self.doc
                                && doc.generation == generation
                                && doc.points.len() == points
                            {
                                doc.set_selection(Some(mask), color);
                                self.status = "Selected. Click to add, Shift+click to exclude, Enter to remove.".into();
                            }
                            // Clicks made while the image was still being analysed.
                            if self.select_in_flight == 0
                                && let Some(doc) = &self.doc
                                && doc.generation == generation
                                && !doc.points.is_empty()
                                && doc.points.len() != points
                            {
                                self.request(ctx, Action::Select);
                            }
                        }
                        Err(e) => {
                            // The worker no longer has this image's analysis (e.g. after a
                            // device change): forget ours and retry once with the image.
                            self.sam_generation = None;
                            let retry = e.contains(crate::engine::SAM_CACHE_MISS)
                                && self.select_in_flight == 0
                                && self.doc.as_ref().is_some_and(|d| d.generation == generation && !d.points.is_empty());
                            if retry {
                                self.request(ctx, Action::Select);
                            } else {
                                self.error = Some(e);
                            }
                        }
                    }
                }
                Event::Matted { generation, purpose, result } => {
                    self.end_busy();
                    self.image_job = false;
                    match result {
                        Ok((matte, b, took)) => {
                            self.backend = Some((ModelId::BiRefNet, b));
                            let Some(doc) = &mut self.doc else { continue };
                            if doc.generation != generation {
                                continue;
                            }
                            match purpose {
                                MattePurpose::Cutout => {
                                    let out = apply_matte(&doc.image, &matte);
                                    self.commit_result(out, format!("Background removed in {:.2}s on {}", took.as_secs_f32(), b.label()));
                                    // The new image's subject matte is the same one.
                                    if let Some(doc) = &mut self.doc {
                                        doc.matte = Some((doc.generation, matte));
                                    }
                                }
                                MattePurpose::ExportMask => {
                                    doc.matte = Some((generation, matte));
                                    self.write_mask_dialog();
                                    self.resume_select(ctx);
                                }
                            }
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Event::Upscaled { generation, result } => {
                    self.end_busy();
                    self.image_job = false;
                    match result {
                        Ok(_) if self.doc.as_ref().is_none_or(|d| d.generation != generation) => {}
                        Ok((img, b, took)) => {
                            self.backend = Some((self.s.upscaler, b));
                            let note = format!("Upscaled to {}×{} in {:.1}s on {}", img.width(), img.height(), took.as_secs_f32(), b.label());
                            self.commit_result(img, note);
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Event::Blurred { generation, replace, result } => {
                    self.end_busy();
                    self.image_job = false;
                    match result {
                        Ok(BlurResult { image: img, inputs, backend, took }) => {
                            if let Some(mb) = backend {
                                self.backend = Some(mb);
                            }
                            let Some(doc) = &mut self.doc else { continue };
                            if doc.generation != generation {
                                continue;
                            }
                            let note = format!("{} blur (strength {:.0}) in {:.2}s", self.s.blur_type.label(), self.s.blur_strength, took.as_secs_f32());
                            if replace {
                                doc.replace(img);
                                self.status = note;
                            } else {
                                self.commit_result(img, note);
                            }
                            if let Some(doc) = &mut self.doc {
                                doc.blur_source = Some((doc.generation, inputs));
                            }
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Event::UpdateChecked { manual, result } => {
                    self.update_checking = false;
                    match result {
                        Ok(Some(u)) => self.update = Some((u, UpdateState::Available)),
                        Ok(None) if manual => self.status = format!("Mend {} is up to date", update::current_version()),
                        Ok(None) => {}
                        Err(e) if manual => self.error = Some(format!("Couldn't check for updates: {e}")),
                        Err(e) => log::warn!("update check failed: {e}"),
                    }
                }
                Event::UpdateProgress(p) => {
                    if let Some((_, s)) = &mut self.update {
                        *s = UpdateState::Downloading(p);
                    }
                }
                Event::UpdateInstalled(result) => {
                    if let Some((u, s)) = &mut self.update {
                        match result {
                            Ok(()) => *s = UpdateState::Installed,
                            Err(e) => {
                                *s = UpdateState::Available;
                                self.error = Some(format!("Couldn't update: {e}\n\nYou can download it from {}", u.url));
                            }
                        }
                    }
                }
                Event::FilePicked(kind, path) => self.file_picked(ctx, kind, path),
                Event::WorkerFailed(msg) => {
                    self.busy = None;
                    self.busy_jobs = 0;
                    self.image_job = false;
                    self.select_in_flight = 0;
                    self.sam_generation = None;
                    self.error = Some(format!("Processing failed unexpectedly: {msg}"));
                }
                Event::JobProgress(p) => {
                    if let Some(b) = &mut self.busy {
                        let base = b.split(" (").next().unwrap_or("").to_string();
                        *b = format!("{base} ({:.0}%)", p * 100.0);
                    }
                }
                Event::Progress(id, p) => self.downloading = Some((id, p)),
                Event::Downloaded(id, r) => {
                    self.downloading = None;
                    match r {
                        Ok(()) => {
                            self.status = format!("{} downloaded", id.info().name);
                            if let Some(a) = self.pending.take() {
                                if a.models(&self.s).contains(&id) {
                                    // Runs, or downloads the next missing model first.
                                    self.request(ctx, a);
                                }
                            } else if id == self.s.model {
                                self.warm_up();
                            }
                        }
                        Err(e) => {
                            self.pending = None;
                            self.error = Some(format!("Download failed: {e}"));
                        }
                    }
                }
            }
            ctx.request_repaint();
        }
    }

    // ------------------------------------------------------------ mask export

    fn write_mask_dialog(&mut self) {
        let Some(doc) = &self.doc else { return };
        let o = &self.s.mask_export;
        let mask = match o.source {
            MaskSource::Subject => match &doc.matte {
                Some((g, m)) if *g == doc.generation => m.clone(),
                _ => return,
            },
            MaskSource::Selection => {
                if !doc.has_mask() {
                    self.error = Some("Nothing is selected or painted yet.".into());
                    return;
                }
                let (w, h) = doc.mask.dimensions();
                GrayImage::from_fn(w, h, |x, y| Luma([if doc.masked_at(x, y) { 255 } else { 0 }]))
            }
        };
        let mut mask = if o.invert { GrayImage::from_fn(mask.width(), mask.height(), |x, y| Luma([255 - mask.get_pixel(x, y).0[0]])) } else { mask };
        mask = match o.rotate {
            90 => image::imageops::rotate90(&mask),
            180 => image::imageops::rotate180(&mask),
            270 => image::imageops::rotate270(&mask),
            _ => mask,
        };
        self.dialog_request = Some(FileDialog::Mask(mask));
    }

    fn mask_export_window(&mut self, ctx: &egui::Context) {
        if !self.mask_export_open {
            return;
        }
        let mut open = true;
        let mut go = false;
        egui::Window::new("Export mask")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(460.0);
                let o = &mut self.s.mask_export;
                egui::Grid::new("maskexp").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
                    ui.label("Mask");
                    ui.vertical(|ui| {
                        ui.radio_value(&mut o.source, MaskSource::Subject, "Subject (background removal, soft edges)");
                        ui.radio_value(&mut o.source, MaskSource::Selection, "Current selection and brush strokes");
                    });
                    ui.end_row();
                    ui.label("Rotate");
                    ui.horizontal(|ui| {
                        for r in [0u16, 90, 180, 270] {
                            ui.radio_value(&mut o.rotate, r, format!("{r}°"));
                        }
                    });
                    ui.end_row();
                    ui.label("Invert");
                    ui.checkbox(&mut o.invert, "White = background");
                    ui.end_row();
                });
                ui.add_space(6.0);
                ui.weak(
                    "Greyscale PNG at image size, white = masked. Use it as a layer or selection mask in GIMP, \
                     Krita, Photoshop or Affinity. For darktable, load it with the \"external raster mask\" module; \
                     it expects the raw file's sensor orientation, so rotate here if the photo was rotated.",
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Export…").clicked() {
                        go = true;
                    }
                    if ui.button("Cancel").clicked() {
                        self.mask_export_open = false;
                    }
                });
            });
        if !open {
            self.mask_export_open = false;
        }
        if go {
            match self.s.mask_export.source {
                MaskSource::Subject => self.request(ctx, Action::ExportMask),
                MaskSource::Selection => self.write_mask_dialog(),
            }
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let cmd = Modifiers::COMMAND;
        // egui matches Shift loosely, so check the Shift variants first.
        let (save_as, save, redo, undo, open, run, esc, bigger, smaller, fit, one) = ctx.input_mut(|i| {
            let save_as = i.consume_key(cmd | Modifiers::SHIFT, Key::S) || i.consume_key(cmd | Modifiers::SHIFT, Key::E);
            let save = i.consume_key(cmd, Key::S);
            let redo = i.consume_key(cmd | Modifiers::SHIFT, Key::Z) || i.consume_key(cmd, Key::Y);
            let undo = i.consume_key(cmd, Key::Z);
            (
                save_as,
                save,
                redo,
                undo,
                i.consume_key(cmd, Key::O),
                i.consume_key(Modifiers::NONE, Key::Enter),
                i.consume_key(Modifiers::NONE, Key::Escape),
                i.consume_key(Modifiers::NONE, Key::CloseBracket),
                i.consume_key(Modifiers::NONE, Key::OpenBracket),
                i.consume_key(Modifiers::NONE, Key::Num0),
                i.consume_key(Modifiers::NONE, Key::Num1),
            )
        });
        let (brush_key, select_key) = ctx.input_mut(|i| (i.consume_key(Modifiers::NONE, Key::B), i.consume_key(Modifiers::NONE, Key::S)));
        if brush_key {
            self.tool = Tool::Brush;
        }
        if select_key {
            self.set_tool(ctx, Tool::Select);
        }
        if save_as && self.doc.is_some() {
            self.export_open = true;
        } else if save {
            self.save();
        }
        if redo {
            self.redo();
        } else if undo {
            self.undo();
        }
        if open {
            self.open_dialog();
        }
        if run {
            self.run_inpaint();
        }
        if esc && let Some(d) = &mut self.doc {
            d.clear_mask();
        }
        if bigger {
            self.s.brush = (self.s.brush * 1.2).min(400.0);
        }
        if smaller {
            self.s.brush = (self.s.brush / 1.2).max(4.0);
        }
        if fit {
            self.view.fit = true;
        }
        if one && self.doc.is_some() {
            // 100%: one image pixel per physical screen pixel.
            self.view.zoom = 1.0 / ctx.pixels_per_point();
            self.view.fit = false;
            self.view.auto_fit = false;
            self.view.center = true;
        }
        self.compare = ctx.input(|i| i.key_down(Key::C)) && !ctx.egui_wants_keyboard_input();
        // Space is the pan modifier. Swallow its key events before any widget runs, or the
        // last-clicked toolbar control (which keeps focus) would be "clicked" by it.
        self.space_down = self.doc.is_some()
            && !ctx.egui_wants_keyboard_input()
            && ctx.input_mut(|i| {
                i.events.retain(|e| !matches!(e, egui::Event::Key { key: Key::Space, .. }));
                i.key_down(Key::Space)
            });
    }
}

impl Drop for MendApp {
    /// Stop the inference worker and wait for it, so ONNX Runtime and the GPU device are
    /// torn down before the process exits (racing them with exit() can crash).
    fn drop(&mut self) {
        crate::engine::CANCEL.store(true, std::sync::atomic::Ordering::Relaxed);
        let (closed, _) = channel();
        drop(std::mem::replace(&mut self.jobs, closed));
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl eframe::App for MendApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        #[cfg(feature = "selftest")]
        if self.selftest.is_some() {
            return;
        }
        eframe::set_value(storage, eframe::APP_KEY, &self.s);
    }

    #[cfg(feature = "selftest")]
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        selftest::step(self, ctx, raw);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.frames += 1;
        // Complete the launcher's startup notification so the window manager gives us
        // focus: startup id on the window before it is first shown, then an activation
        // request once it is.
        #[cfg(target_os = "linux")]
        if let Some(ann) = &self.launch_token {
            if self.frames == 1
                && let Err(e) = crate::activate::mark(&*frame, ann)
            {
                log::warn!("couldn't set the startup id: {e:#}");
            }
            if self.frames >= 3 {
                // Too late (slow start) means the user may be doing something else by now.
                if ann.is_recent()
                    && let Err(e) = crate::activate::activate(&*frame, ann)
                {
                    log::warn!("couldn't request focus: {e:#}");
                }
                self.launch_token = None;
            } else {
                ctx.request_repaint();
            }
        }
        if self.frames == 1 && self.s.check_updates && !self.scripted() {
            self.check_updates(false);
        }
        if let Some(p) = self.initial.take() {
            self.open(&ctx, &p);
        }
        self.handle_events(&ctx);
        self.guard_close(&ctx);
        // A file dialog or the unsaved-edits question has to be answered first.
        let blocked = self.dialog_open || self.leave.is_some();
        if !blocked && let Some(p) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
            self.open(&ctx, &p);
        }
        if !blocked {
            self.shortcuts(&ctx);
        }
        self.update_title(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| self.toolbar(ui));
            ui.add_space(2.0);
        });
        self.update_bar(ui);
        egui::Panel::bottom("status").show(ui, |ui| self.statusbar(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_gray(24)))
            .show(ui, |ui| {
                if self.doc.is_some() {
                    self.canvas(ui);
                } else {
                    self.welcome(ui);
                }
            });
        self.export_window(&ctx);
        self.mask_export_window(&ctx);
        self.models_window(&ctx);
        self.blur_window(&ctx);
        self.error_window(&ctx);
        self.about_window(&ctx);
        self.unsaved_prompt(&ctx);
        if self.dialog_open {
            egui::Modal::new(egui::Id::NULL.with("file_dialog")).show(&ctx, |ui| ui.label("Choose a file in the dialog…"));
        } else if let Some(d) = self.dialog_request.take() {
            self.show_dialog(frame, d);
        }
        if self.busy.is_some() || self.downloading.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }
}

impl MendApp {
    /// Driven by the self-test, which shouldn't depend on the network.
    fn scripted(&self) -> bool {
        #[cfg(feature = "selftest")]
        return self.selftest.is_some();
        #[cfg(not(feature = "selftest"))]
        false
    }

    fn check_updates(&mut self, manual: bool) {
        // Don't forget about an update that is being or has been installed.
        if self.update_checking || self.update.as_ref().is_some_and(|(_, s)| *s != UpdateState::Available) {
            return;
        }
        self.update_checking = true;
        let (tx, ctx) = (self.events_tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(Event::UpdateChecked { manual, result: update::check().map_err(|e| format!("{e:#}")) });
            ctx.request_repaint();
        });
    }

    fn install_update(&mut self) {
        let Some((u, state @ UpdateState::Available)) = &mut self.update else { return };
        *state = UpdateState::Downloading(0.0);
        let (u, tx, ctx) = (u.clone(), self.events_tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let mut last = Instant::now();
            let r = u.install(|done, total| {
                if last.elapsed() > Duration::from_millis(100) {
                    last = Instant::now();
                    let _ = tx.send(Event::UpdateProgress(done as f32 / total.max(1) as f32));
                    ctx.request_repaint();
                }
            });
            let _ = tx.send(Event::UpdateInstalled(r.map_err(|e| format!("{e:#}"))));
            ctx.request_repaint();
        });
    }

    /// A line under the toolbar when there is a newer version.
    fn update_bar(&mut self, ui: &mut egui::Ui) {
        let Some((u, state)) = self.update.clone() else { return };
        egui::Panel::top("update").show(ui, |ui| {
            ui.horizontal(|ui| match state {
                UpdateState::Available => {
                    ui.label(egui::RichText::new(format!("Mend {} is available.", u.version)).strong());
                    if u.installable() {
                        if ui.button("Update").on_hover_text("Download it and replace this AppImage").clicked() {
                            self.install_update();
                        }
                        ui.hyperlink_to("What's new", &u.url);
                    } else {
                        ui.hyperlink_to("Download", &u.url);
                    }
                    if ui.button("Later").clicked() {
                        self.update = None;
                    }
                }
                UpdateState::Downloading(p) => {
                    ui.label(format!("Downloading Mend {}…", u.version));
                    ui.add(egui::ProgressBar::new(p).desired_width(160.0).show_percentage());
                }
                UpdateState::Installed => {
                    ui.label(format!("Mend {} is installed. It starts the next time you open Mend.", u.version));
                }
            });
        });
    }

    fn about_window(&mut self, ctx: &egui::Context) {
        let mut open = self.about_open;
        egui::Window::new("About Mend").open(&mut open).collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, Vec2::ZERO).show(ctx, |ui| {
            ui.label(format!("Version {}", update::current_version()));
            ui.hyperlink("https://github.com/0xZaphod/mend");
            ui.add_space(8.0);
            ui.checkbox(&mut self.s.check_updates, "Check for updates when Mend starts").on_hover_text("Asks GitHub for the latest release");
            if ui.add_enabled(!self.update_checking, egui::Button::new("Check now")).clicked() {
                self.check_updates(true);
            }
        });
        self.about_open = open;
    }

    fn update_title(&mut self, ctx: &egui::Context) {
        let title = match &self.doc {
            Some(d) => {
                let name = d.path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
                format!("{}{name} — Mend", if d.unsaved() { "• " } else { "" })
            }
            None => "Mend".into(),
        };
        if self.title != title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    fn set_tool(&mut self, ctx: &egui::Context, tool: Tool) {
        self.tool = tool;
        if tool != Tool::Select {
            return;
        }
        if !models::is_downloaded(ModelId::Sam) {
            self.start_download(ctx, ModelId::Sam);
            return;
        }
        // Encode the image now so the first click is instant.
        if let Some(doc) = &self.doc
            && self.sam_generation != Some(doc.generation)
            && self.busy.is_none()
        {
            let job = Job::Select { image: Some(doc.image.clone()), generation: doc.generation, points: Vec::new(), busy: true, device: self.s.device };
            self.start_busy("Analysing image…");
            self.select_in_flight += 1;
            let _ = self.jobs.send(job);
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let has_doc = self.doc.is_some();
        if ui.button("Open").on_hover_text("Open image (Ctrl+O)").clicked() {
            self.open_dialog();
        }
        if ui.add_enabled(has_doc, egui::Button::new("Save…")).on_hover_text("Save as a new file with the current export settings (Ctrl+S)").clicked() {
            self.save();
        }
        if ui.add_enabled(has_doc, egui::Button::new("Export…")).on_hover_text("Choose format, quality and size (Ctrl+Shift+E)").clicked() {
            self.export_open = true;
        }
        ui.separator();
        let can_undo = self.doc.as_ref().is_some_and(|d| !d.undo.is_empty() || d.has_mask());
        let can_redo = self.doc.as_ref().is_some_and(|d| !d.redo.is_empty());
        if ui.add_enabled(can_undo, egui::Button::new("Undo")).on_hover_text("Undo (Ctrl+Z)").clicked() {
            self.undo();
        }
        if ui.add_enabled(can_redo, egui::Button::new("Redo")).on_hover_text("Redo (Ctrl+Shift+Z)").clicked() {
            self.redo();
        }
        ui.separator();

        let mut tool = self.tool;
        ui.selectable_value(&mut tool, Tool::Brush, "Brush").on_hover_text("Paint over what should go (B)");
        let sam_note = if models::is_downloaded(ModelId::Sam) {
            String::new()
        } else {
            format!("\nDownloads {} ({:.0} MB) on first use", ModelId::Sam.info().name, ModelId::Sam.info().download_size() as f32 / 1e6)
        };
        ui.selectable_value(&mut tool, Tool::Select, "Select")
            .on_hover_text(format!("Click an object to select it, Shift+click to exclude an area (S){sam_note}"));
        if tool != self.tool {
            self.set_tool(&ctx, tool);
        }
        if self.tool == Tool::Brush {
            let r = ui
                .add(egui::Slider::new(&mut self.s.brush, 4.0..=400.0).logarithmic(true).fixed_decimals(0).suffix(" px"))
                .on_hover_text("Brush size (mouse wheel, [ and ])");
            wheel_adjust(ui, &r, &mut self.s.brush, 1.0, 4.0, 400.0);
            #[cfg(feature = "selftest")]
            ui.data_mut(|d| d.insert_temp(egui::Id::NULL.with("brush_rect"), r.rect));
        }
        let prev_color = self.s.mask_color;
        ui.color_edit_button_srgba_unmultiplied(&mut self.s.mask_color).on_hover_text("Mask colour and opacity");
        if self.s.mask_color != prev_color
            && let Some(d) = &mut self.doc
        {
            d.refresh_overlay(mask_color32(self.s.mask_color));
        }
        if self.tool == Tool::Brush {
            ui.checkbox(&mut self.s.auto_run, "Auto").on_hover_text("Remove as soon as you release the mouse");
        }
        ui.separator();

        let prev_model = self.s.model;
        egui::ComboBox::from_id_salt("model").selected_text(self.s.model.info().name).show_ui(ui, |ui| {
            for m in ModelId::of_kind(Kind::Inpaint) {
                let mark = if models::is_downloaded(m.id) { "" } else { "  (not downloaded)" };
                ui.selectable_value(&mut self.s.model, m.id, format!("{}{mark}", m.name)).on_hover_text(m.blurb);
            }
        })
        .response
        .on_hover_text("Inpainting model");
        if self.s.model != prev_model {
            self.backend = None;
            self.warm_up();
        }
        self.download_widget(ui, self.s.model);
        let can_run = self.busy.is_none() && self.doc.as_ref().is_some_and(|d| d.has_mask());
        if ui.add_enabled(can_run, egui::Button::new("Remove")).on_hover_text("Fill in the masked area (Enter)").clicked() {
            self.run_inpaint();
        }
        ui.separator();

        let dl = |id: ModelId| {
            if models::is_downloaded(id) { String::new() } else { format!("  (downloads {:.0} MB)", id.info().download_size() as f32 / 1e6) }
        };
        ui.add_enabled_ui(has_doc && self.busy.is_none(), |ui| {
            ui.menu_button("Background", |ui| {
                if ui.button(format!("Remove{}", dl(ModelId::BiRefNet))).on_hover_text("Make everything but the subject transparent").clicked() {
                    self.request(&ctx, Action::Cutout);
                    ui.close();
                }
                if ui.button(format!("Blur…{}", dl(ModelId::BiRefNet))).on_hover_text("Blur everything but the subject").clicked() {
                    self.open_blur();
                    ui.close();
                }
                ui.separator();
                if ui.button("Export mask…").on_hover_text("Save the subject or selection as a greyscale mask for other editors").clicked() {
                    self.mask_export_open = true;
                    ui.close();
                }
            });
            ui.menu_button("Upscale", |ui| {
                let up = self.s.upscaler;
                if ui.button(format!("2×{}", dl(up))).clicked() {
                    self.request(&ctx, Action::Upscale(2));
                    ui.close();
                }
                if ui.button(format!("4×{}", dl(up))).clicked() {
                    self.request(&ctx, Action::Upscale(4));
                    ui.close();
                }
                ui.separator();
                for m in ModelId::of_kind(Kind::Upscale) {
                    ui.radio_value(&mut self.s.upscaler, m.id, if m.id == ModelId::EsrganFast { "Fast" } else { "Sharper" }).on_hover_text(m.blurb);
                }
            });
        });

        ui.separator();
        if ui.button("Models…").on_hover_text("Choose, download or delete models").clicked() {
            self.models_open = !self.models_open;
        }
        if ui.button("About").on_hover_text("Version and updates").clicked() {
            self.about_open = !self.about_open;
        }
        let prev = self.s.device;
        egui::ComboBox::from_id_salt("device").selected_text(format!("Device: {}", self.s.device.label())).show_ui(ui, |ui| {
            ui.selectable_value(&mut self.s.device, Device::Auto, "Auto").on_hover_text("GPU if available, else CPU");
            ui.selectable_value(&mut self.s.device, Device::Gpu, "GPU").on_hover_text("WebGPU: AMD, NVIDIA, Intel and Apple GPUs");
            ui.selectable_value(&mut self.s.device, Device::Cpu, "CPU");
        });
        if self.s.device != prev {
            self.backend = None;
            self.sam_generation = None;
            self.warm_up();
        }
    }

    fn open_blur(&mut self) {
        self.blur_open = true;
        self.blur_dirty = false;
        self.sync_blur_strength();
    }

    /// Makes the strength slider match the image: the strength of its blur, or 0 if the
    /// current image isn't a blur result (moving the slider then applies one).
    fn sync_blur_strength(&mut self) {
        self.s.blur_strength = self
            .doc
            .as_ref()
            .and_then(|d| d.blur_source.as_ref().filter(|(g, _)| *g == d.generation))
            .map_or(0.0, |(_, inputs)| inputs.strength);
    }

    fn blur_window(&mut self, ctx: &egui::Context) {
        if !self.blur_open {
            return;
        }
        let applied = self.doc.as_ref().is_some_and(|d| d.blur_source.as_ref().is_some_and(|(g, _)| *g == d.generation));
        let mut open = true;
        egui::Window::new("Blur background")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::RIGHT_TOP, vec2(-16.0, 56.0))
            .show(ctx, |ui| {
                let before = self.s.blur_type;
                ui.horizontal(|ui| {
                    for t in BlurType::ALL {
                        ui.selectable_value(&mut self.s.blur_type, t, t.label()).on_hover_text(t.hint());
                    }
                });
                let mut changed = self.s.blur_type != before;
                let release = |r: &egui::Response| r.drag_stopped() || (r.changed() && !r.dragged());
                let mut wheeled = false;
                let r = ui.add(egui::Slider::new(&mut self.s.blur_strength, 0.0..=100.0).fixed_decimals(0).text("Strength"));
                changed |= release(&r);
                wheeled |= wheel_adjust(ui, &r, &mut self.s.blur_strength, 1.0, 0.0, 100.0);
                #[cfg(feature = "selftest")]
                ui.data_mut(|d| d.insert_temp(egui::Id::NULL.with("strength_rect"), r.rect));
                if self.s.blur_type == BlurType::Motion {
                    let r = ui.add(egui::Slider::new(&mut self.s.blur_angle, -90.0..=90.0).fixed_decimals(0).suffix("°").text("Angle"));
                    changed |= release(&r);
                    wheeled |= wheel_adjust(ui, &r, &mut self.s.blur_angle, 1.0, -90.0, 90.0);
                }
                changed |= ui
                    .checkbox(&mut self.s.blur_grain, "Match grain")
                    .on_hover_text("Add noise like the photo's own to blurred areas, which otherwise look too clean")
                    .changed();
                ui.separator();
                let note = if models::is_downloaded(ModelId::Depth) {
                    String::new()
                } else {
                    format!(" (downloads {:.0} MB)", ModelId::Depth.info().download_size() as f32 / 1e6)
                };
                changed |= ui
                    .checkbox(&mut self.s.blur_depth, format!("Depth-aware{note}"))
                    .on_hover_text("Blur grows with distance from the focus, in front and behind, like a real lens")
                    .changed();
                if self.s.blur_depth {
                    let r = ui
                        .add(egui::Slider::new(&mut self.s.blur_dof, 0.0..=100.0).fixed_decimals(0).text("Depth of field"))
                        .on_hover_text("How much depth around the focus stays sharp");
                    changed |= release(&r);
                    wheeled |= wheel_adjust(ui, &r, &mut self.s.blur_dof, 1.0, 0.0, 100.0);
                    ui.horizontal(|ui| {
                        ui.label("Focus:");
                        if ui.selectable_label(self.blur_focus.is_none() && !self.picking_focus, "Subject").clicked() && self.blur_focus.is_some() {
                            self.blur_focus = None;
                            changed = true;
                        }
                        let label = if self.picking_focus { "Click the image…" } else { "Pick point" };
                        if ui.selectable_label(self.blur_focus.is_some() || self.picking_focus, label).on_hover_text("Click where the image should be sharp").clicked() {
                            self.picking_focus = !self.picking_focus;
                        }
                    });
                }
                if changed {
                    self.blur_dirty = true;
                }
                // Wheel adjustments apply once the wheel has been still for a moment.
                if wheeled {
                    self.blur_wheel_at = Some(Instant::now());
                }
                ui.weak("Keeps the subject sharp and blurs the rest; applies when you\nrelease the slider (or stop scrolling on it). Strength scales with image size.");
                if applied {
                    ui.weak("Set strength to 0 (or Ctrl+Z) to undo the blur.");
                }
            });
        if !open {
            self.blur_open = false;
            self.picking_focus = false;
        }
        if let Some(t) = self.blur_wheel_at {
            if t.elapsed() >= Duration::from_millis(300) {
                self.blur_wheel_at = None;
                self.blur_dirty = true;
            } else {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
        }
        // Apply once idle, so a change made while a blur is rendering isn't lost.
        if self.blur_dirty && self.busy.is_none() {
            self.blur_dirty = false;
            if self.s.blur_strength > 0.0 {
                self.request(ctx, Action::BlurBackground);
            } else if applied
                && let Some(doc) = &mut self.doc
            {
                // Back to 0: return to the unblurred image.
                doc.undo();
                self.status = "Blur removed".into();
            }
        }
        if self.blur_dirty {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    /// Every model grouped by what it does: which one is used, download state, licence.
    fn models_table(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        for kind in Kind::ALL {
            ui.add_space(6.0);
            ui.label(egui::RichText::new(kind.label()).strong());
            for m in ModelId::of_kind(kind) {
                ui.horizontal(|ui| {
                    let chosen = match kind {
                        Kind::Inpaint => Some(&mut self.s.model),
                        Kind::Upscale => Some(&mut self.s.upscaler),
                        _ => None,
                    };
                    match chosen {
                        Some(sel) => {
                            let before = *sel;
                            ui.radio_value(sel, m.id, egui::RichText::new(m.name).strong());
                            if kind == Kind::Inpaint && *sel != before {
                                self.backend = None;
                                self.warm_up();
                            }
                        }
                        None => {
                            ui.add_space(ui.spacing().icon_width + ui.spacing().icon_spacing);
                            ui.label(egui::RichText::new(m.name).strong());
                        }
                    }
                    ui.weak(format!("{} · {}", m.blurb, m.licence));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if models::is_downloaded(m.id) {
                            let in_use = self.busy.is_some() || self.downloading.is_some();
                            if ui.add_enabled(!in_use, egui::Button::new("Delete")).on_hover_text("Free the disk space; it downloads again when needed").clicked() {
                                match models::delete(m.id) {
                                    Ok(()) => {
                                        self.status = format!("Deleted {}", m.name);
                                        if m.id == ModelId::Sam {
                                            self.sam_generation = None;
                                        }
                                    }
                                    Err(e) => self.error = Some(format!("{e:#}")),
                                }
                            }
                            ui.label("Ready");
                        } else {
                            match self.downloading {
                                Some((d, p)) if d == m.id => {
                                    ui.add(egui::ProgressBar::new(p).desired_width(120.0).show_percentage());
                                }
                                _ => {
                                    let mb = m.download_size() as f32 / 1e6;
                                    if ui.add_enabled(self.downloading.is_none(), egui::Button::new(format!("Download {mb:.0} MB"))).clicked() {
                                        self.start_download(&ctx, m.id);
                                    }
                                }
                            }
                        }
                    });
                });
            }
        }
    }

    fn models_window(&mut self, ctx: &egui::Context) {
        if !self.models_open {
            return;
        }
        let mut open = true;
        egui::Window::new("Models")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(640.0)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_min_width(640.0);
                ui.weak(format!("Stored in {}", models::models_dir().display()));
                self.models_table(ui);
            });
        if !open {
            self.models_open = false;
        }
    }

    fn download_widget(&mut self, ui: &mut egui::Ui, id: ModelId) {
        match self.downloading {
            Some((d, p)) if d == id => {
                ui.add(egui::ProgressBar::new(p).desired_width(140.0).show_percentage().text(format!("{} {:.0}%", id.info().name, p * 100.0)));
            }
            _ if !models::is_downloaded(id) => {
                let mb = id.info().download_size() as f32 / 1e6;
                if ui
                    .add_enabled(self.downloading.is_none(), egui::Button::new(format!("Download ({mb:.0} MB)")))
                    .clicked()
                {
                    self.start_download(&ui.ctx().clone(), id);
                }
            }
            _ => {}
        }
    }

    fn statusbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(b) = &self.busy {
                ui.spinner();
                ui.label(b);
            } else {
                ui.label(&self.status);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some((m, b)) = self.backend {
                    ui.label(format!("{} on {}", m.info().name, b.label()));
                    ui.separator();
                }
                if let Some(d) = &self.doc {
                    ui.label(format!("{}×{}  {:.0}%", d.image.width(), d.image.height(), self.view.zoom * ui.ctx().pixels_per_point() * 100.0));
                    ui.separator();
                }
                ui.weak(match self.tool {
                    Tool::Brush => "Scroll: brush size · Ctrl+scroll: zoom · Space+drag: pan · Hold C: compare",
                    Tool::Select => "Click: select · Shift+click: exclude · Enter: remove · Esc: clear · Ctrl+scroll: zoom",
                });
            });
        });
    }

    fn error_window(&mut self, ctx: &egui::Context) {
        let Some(err) = self.error.clone() else { return };
        let mut close = false;
        egui::Window::new("Something went wrong")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(480.0);
                ui.label(err);
                ui.add_space(6.0);
                if ui.button("OK").clicked() {
                    close = true;
                }
            });
        if close {
            self.error = None;
        }
    }

    fn welcome(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.25).max(20.0));
            ui.heading(egui::RichText::new("Mend").size(36.0).strong());
            ui.label("Paint over anything you want gone. AI fills in the background.");
            ui.add_space(16.0);
            if ui.add(egui::Button::new(egui::RichText::new("Open image…").size(18.0)).min_size(vec2(200.0, 40.0))).clicked() {
                self.open_dialog();
            }
            ui.add_space(6.0);
            ui.weak(if hovering { "Drop to open" } else { "…or drop an image onto the window" });
            ui.add_space(24.0);
            ui.weak("Models download once, the first time a feature needs them.");
            if ui.button("Models…").clicked() {
                self.models_open = true;
            }
        });
    }

    fn canvas(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        self.canvas_rect = rect;
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let Some(doc) = &mut self.doc else { return };
        let size = doc.size();
        let v = &mut self.view;
        // Window resized: refit if the user hasn't zoomed/panned, otherwise keep the point
        // at the centre of the canvas at the centre.
        if v.canvas != rect.size() {
            if v.auto_fit {
                v.fit = true;
            } else if v.canvas != Vec2::ZERO {
                v.pan += (rect.size() - v.canvas) / 2.0;
            }
            v.canvas = rect.size();
        }
        if v.fit {
            v.zoom = (rect.width() / size.x).min(rect.height() / size.y).min(1.0) * 0.96;
            v.fit = false;
            v.center = true;
            v.auto_fit = true;
        }
        if v.center {
            v.pan = (rect.size() - size * v.zoom) / 2.0;
            v.center = false;
        }

        if resp.hovered() {
            // egui reports Ctrl/Cmd+wheel and trackpad pinch as `zoom_delta`, and a plain
            // wheel as scroll; Shift+wheel arrives as horizontal scroll, so sum both axes.
            let (scroll, zoom, hover) = ui.input(|i| (i.smooth_scroll_delta.y + i.smooth_scroll_delta.x, i.zoom_delta(), i.pointer.hover_pos()));
            // Wheel: brush size.
            if scroll != 0.0 {
                self.s.brush = (self.s.brush * (scroll * 0.002).exp()).clamp(4.0, 400.0);
            }
            // Ctrl+wheel / pinch: zoom around the pointer.
            if let Some(h) = hover
                && (zoom - 1.0).abs() > 1e-4
            {
                let p = h - rect.min;
                let img_pt = (p - v.pan) / v.zoom;
                v.zoom = (v.zoom * zoom).clamp(0.01, 40.0);
                v.auto_fit = false;
                v.pan = p - img_pt * v.zoom;
            }
        }
        // Pan: Space + left drag, or right / middle drag.
        let space = self.space_down;
        let panning = resp.dragged_by(PointerButton::Middle)
            || resp.dragged_by(PointerButton::Secondary)
            || (space && resp.dragged_by(PointerButton::Primary));
        if panning {
            v.pan += resp.drag_delta();
            if resp.drag_delta() != Vec2::ZERO {
                v.auto_fit = false;
            }
        }

        let img_rect = Rect::from_min_size(rect.min + v.pan, size * v.zoom);
        let painter = ui.painter_at(rect);
        let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        let tex = if self.compare {
            doc.orig_tex
                .get_or_insert_with(|| ui.ctx().load_texture("original", to_color_image(&doc.original, doc.tex_scale), TextureOptions::LINEAR))
                .id()
        } else {
            doc.tex.id()
        };
        // Checkerboard behind transparent areas (8px squares on screen).
        let checker = self.checker.get_or_insert_with(|| {
            let (a, b) = (Color32::from_gray(70), Color32::from_gray(100));
            ui.ctx().load_texture("checker", ColorImage::new([2, 2], vec![a, b, b, a]), TextureOptions::NEAREST_REPEAT)
        });
        painter.image(checker.id(), img_rect, Rect::from_min_max(pos2(0.0, 0.0), (img_rect.size() / 16.0).to_pos2()), Color32::WHITE);
        painter.image(tex, img_rect, uv, Color32::WHITE);
        if !self.compare {
            painter.image(doc.mask_tex.id(), img_rect, uv, Color32::WHITE);
        } else {
            painter.text(rect.left_top() + vec2(12.0, 12.0), Align2::LEFT_TOP, "Original", egui::FontId::proportional(16.0), Color32::WHITE);
        }

        // Paint the mask.
        let mut stroke_done = false;
        let painting = self.tool == Tool::Brush
            && !self.picking_focus
            && self.busy.is_none()
            && !self.export_open
            && !space
            && !self.compare
            && resp.is_pointer_button_down_on()
            && ui.input(|i| i.pointer.primary_down() && !i.pointer.secondary_down() && !i.pointer.middle_down());
        if painting {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                let ip = ((pos - img_rect.min) / v.zoom).to_pos2();
                let last = self.stroke_last.unwrap_or(ip);
                doc.dab_line(last, ip, self.s.brush / 2.0 / v.zoom, mask_color32(self.s.mask_color));
                self.stroke_last = Some(ip);
            }
        } else if self.stroke_last.take().is_some() {
            stroke_done = true;
        }

        // Picking the blur focus takes priority over the current tool.
        let mut focus_picked = false;
        if self.picking_focus && !space && resp.clicked_by(PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let ip = ((pos - img_rect.min) / v.zoom).to_pos2();
            if ip.x >= 0.0 && ip.y >= 0.0 && ip.x < size.x && ip.y < size.y {
                // Stored relative to the image size, so it survives upscaling.
                self.blur_focus = Some((ip.x / size.x, ip.y / size.y));
                self.picking_focus = false;
                self.blur_dirty = true;
                focus_picked = true;
            }
        }
        if self.blur_open
            && self.s.blur_depth
            && let Some((fx, fy)) = self.blur_focus
        {
            let c = img_rect.min + vec2(fx * size.x, fy * size.y) * v.zoom;
            painter.circle_stroke(c, 10.0, Stroke::new(3.0, Color32::from_black_alpha(160)));
            painter.circle_stroke(c, 10.0, Stroke::new(1.5, Color32::from_rgb(255, 210, 60)));
            painter.line_segment([c - vec2(16.0, 0.0), c + vec2(16.0, 0.0)], Stroke::new(1.5, Color32::from_rgb(255, 210, 60)));
            painter.line_segment([c - vec2(0.0, 16.0), c + vec2(0.0, 16.0)], Stroke::new(1.5, Color32::from_rgb(255, 210, 60)));
        }

        // Select tool: a click adds a point (Shift = exclude).
        let mut select_now = false;
        if self.tool == Tool::Select && !focus_picked && !space && !self.compare && resp.clicked_by(PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let ip = ((pos - img_rect.min) / v.zoom).to_pos2();
            if ip.x >= 0.0 && ip.y >= 0.0 && ip.x < size.x && ip.y < size.y {
                let include = !ui.input(|i| i.modifiers.shift);
                doc.points.push(SamPoint { x: ip.x, y: ip.y, include });
                select_now = true;
            }
        }
        if !self.compare {
            for p in &doc.points {
                let c = img_rect.min + vec2(p.x, p.y) * v.zoom;
                let fill = if p.include { Color32::from_rgb(60, 200, 90) } else { Color32::from_rgb(230, 70, 60) };
                painter.circle(c, 6.0, fill, Stroke::new(2.0, Color32::WHITE));
            }
        }

        // Cursor.
        if (self.tool == Tool::Select || self.picking_focus) && resp.hovered() && !space && !panning {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        } else if let Some(h) = resp.hover_pos()
            && !space
            && self.tool == Tool::Brush
        {
            let r = self.s.brush / 2.0;
            painter.circle_stroke(h, r, Stroke::new(3.0, Color32::from_black_alpha(160)));
            painter.circle_stroke(h, r, Stroke::new(1.5, Color32::WHITE));
            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        } else if panning {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        } else if space && resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }

        if ui.input(|i| !i.raw.hovered_files.is_empty()) {
            painter.rect_filled(rect, 0.0, Color32::from_black_alpha(140));
            painter.rect_stroke(rect.shrink(12.0), 12.0, Stroke::new(3.0, Color32::from_gray(200)), egui::StrokeKind::Inside);
            painter.text(rect.center(), Align2::CENTER_CENTER, "Drop to open", egui::FontId::proportional(28.0), Color32::WHITE);
        }
        if let Some(b) = &self.busy {
            painter.rect_filled(img_rect.intersect(rect), 0.0, Color32::from_black_alpha(90));
            let c = rect.center();
            painter.text(c, Align2::CENTER_CENTER, b, egui::FontId::proportional(20.0), Color32::WHITE);
        }

        if stroke_done && self.s.auto_run {
            self.run_inpaint();
        }
        if select_now {
            let ctx = ui.ctx().clone();
            self.request(&ctx, Action::Select);
        }
    }
}

/// Scripted end-to-end check (cargo feature `selftest`, env `MEND_SELFTEST=<out dir>`):
/// paints a stroke through synthetic pointer events, waits for the model, and saves
/// screenshots of the app's own framebuffer.
#[cfg(feature = "selftest")]
mod selftest {
    use super::*;
    use egui::{Event, ViewportCommand};

    pub struct Script {
        out: PathBuf,
        frame: u32,
        stage: u32,
        /// Image-space points of the stroke.
        points: Vec<Pos2>,
        /// `MEND_SELFTEST_MODE=nav`: check wheel / Ctrl+wheel / Space+drag instead.
        nav: bool,
        snap: (f32, f32, Vec2),
    }

    impl Script {
        pub fn from_env() -> Option<Self> {
            let out = PathBuf::from(std::env::var_os("MEND_SELFTEST")?);
            let pts = std::env::var("MEND_SELFTEST_STROKE").unwrap_or_else(|_| "860,420;1060,420;1060,580;860,580;960,500".into());
            let points = pts
                .split(';')
                .filter_map(|p| p.split_once(','))
                .map(|(x, y)| pos2(x.parse().unwrap(), y.parse().unwrap()))
                .collect();
            let nav = std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "nav");
            Some(Self { out, frame: 0, stage: 0, points, nav, snap: (0.0, 0.0, Vec2::ZERO) })
        }
    }

    fn shot(ctx: &egui::Context, path: PathBuf) {
        ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
            let [w, h] = img.resolution();
            let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
            if let Some(i) = image::RgbaImage::from_raw(w as u32, h as u32, rgba) {
                let _ = i.save(&path);
                eprintln!("selftest: wrote {}", path.display());
            }
        })));
    }

    pub fn step(app: &mut MendApp, ctx: &egui::Context, raw: &mut egui::RawInput) {
        if app.selftest.as_ref().is_some_and(|s| s.nav) {
            return step_nav(app, ctx, raw);
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "tools") {
            return step_tools(app, ctx, raw);
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "depth") {
            return step_depth(app, ctx, raw);
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "focus") {
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            if sc.frame == 90 {
                eprintln!("selftest: focused {:?}", ctx.input(|i| i.viewport().focused));
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            return;
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "update") {
            // Against the real releases; MEND_SELFTEST_VERSION sets the version we claim.
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            let (frame, stage, out) = (sc.frame, sc.stage, sc.out.clone());
            let state = app.update.as_ref().map(|(_, s)| *s);
            let done = match stage {
                0 if frame > 20 => {
                    app.about_open = true;
                    app.check_updates(true);
                    true
                }
                1 if !app.update_checking && frame > 30 => {
                    eprintln!(
                        "selftest: checked: offers {:?}, installable {}, status '{}', error {:?}",
                        app.update.as_ref().map(|(u, _)| u.version.clone()),
                        app.update.as_ref().is_some_and(|(u, _)| u.installable()),
                        app.status,
                        app.error
                    );
                    shot(ctx, out.join("v1-available.png"));
                    true
                }
                2 if frame > 10 => {
                    app.about_open = false;
                    if app.update.as_ref().is_some_and(|(u, _)| u.installable()) {
                        app.install_update();
                    }
                    true
                }
                3 if !matches!(state, Some(UpdateState::Downloading(_))) && frame > 20 => {
                    eprintln!("selftest: installed {}, error {:?}", state == Some(UpdateState::Installed), app.error);
                    shot(ctx, out.join("v2-installed.png"));
                    true
                }
                4 if frame > 10 => {
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                    true
                }
                _ => false,
            };
            if done {
                let sc = app.selftest.as_mut().unwrap();
                sc.stage += 1;
                sc.frame = 0;
            }
            return;
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "dialog") {
            // The window must keep running while a file dialog is open (it closes with us).
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            match sc.frame {
                30 => app.dialog_request = Some(FileDialog::Export),
                40 => shot(ctx, sc.out.join("dialog.png")),
                150 => {
                    eprintln!("selftest: dialog still open {}, window kept painting, status '{}'", app.dialog_open, app.status);
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                _ => {}
            }
            return;
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "unsaved") {
            return step_unsaved(app, ctx);
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "blurflow") {
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            let idle = app.busy.is_none() && !app.blur_dirty && app.blur_wheel_at.is_none() && app.downloading.is_none();
            let ready = idle && app.doc.is_some() && sc.frame > 30;
            let stage = sc.stage;
            let undo = app.doc.as_ref().map_or(0, |d| d.undo.len());
            let applied = app.doc.as_ref().is_some_and(|d| d.blur_source.as_ref().is_some_and(|(g, _)| *g == d.generation));
            let say = |app: &MendApp, label: &str| {
                eprintln!("selftest: {label}: strength {}, undo {undo}, applied {applied}, status '{}'", app.s.blur_strength, app.status)
            };
            let mut next = true;
            match stage {
                0 if ready => {
                    app.open_blur();
                    app.s.blur_strength = 40.0;
                    app.blur_dirty = true;
                }
                1 if ready => {
                    say(app, "applied 40");
                    app.blur_open = false;
                    app.open_blur();
                    say(app, "reopened");
                    app.s.blur_grain = !app.s.blur_grain;
                    app.blur_dirty = true;
                }
                2 if ready => {
                    say(app, "grain toggled");
                    app.s.blur_strength = 0.0;
                    app.blur_dirty = true;
                }
                3 if ready => {
                    say(app, "strength 0");
                    app.s.blur_strength = 30.0;
                    app.blur_dirty = true;
                }
                4 if ready => {
                    say(app, "strength 30 again");
                    app.undo();
                    let undone = app.s.blur_strength;
                    app.redo();
                    eprintln!("selftest: slider after undo {undone}, after redo {}", app.s.blur_strength);
                    app.s.blur_strength = 35.0;
                    app.blur_dirty = true;
                }
                5 if ready => say(app, "undo+redo then 35"),
                6 if ready => ctx.send_viewport_cmd(ViewportCommand::Close),
                _ => next = false,
            }
            if next {
                let sc = app.selftest.as_mut().unwrap();
                sc.stage += 1;
                sc.frame = 0;
            }
            return;
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "wheel") {
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            let rect = |k: &str| ctx.data(|d| d.get_temp::<Rect>(egui::Id::NULL.with(k)));
            let notch = |raw: &mut egui::RawInput, n: f32| {
                raw.events.push(Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Line,
                    delta: vec2(0.0, n),
                    phase: egui::TouchPhase::Move,
                    source: egui::MouseWheelSource::Unknown,
                    modifiers: Modifiers::NONE,
                })
            };
            let f = sc.frame;
            let idle = app.busy.is_none() && !app.blur_dirty && app.blur_wheel_at.is_none();
            match f {
                30 => app.open_blur(),
                40 => {
                    if let Some(r) = rect("strength_rect") {
                        raw.events.push(Event::PointerMoved(r.center()));
                    }
                }
                41..=43 => notch(raw, 1.0),
                45 => eprintln!("selftest: after 3 notches: strength {} (pending apply {})", app.s.blur_strength, app.blur_wheel_at.is_some()),
                46..=3000 if idle && app.doc.as_ref().is_some_and(|d| !d.undo.is_empty()) && sc.stage == 0 => {
                    sc.stage = 1;
                    eprintln!("selftest: applied: undo {}, status '{}'", app.doc.as_ref().unwrap().undo.len(), app.status);
                    app.blur_open = false;
                    sc.frame = 5000;
                }
                5010 => {
                    let before = app.s.brush;
                    app.selftest.as_mut().unwrap().snap.0 = before;
                    if let Some(r) = rect("brush_rect") {
                        raw.events.push(Event::PointerMoved(r.center()));
                    }
                }
                5011..=5012 => notch(raw, 1.0),
                5015 => eprintln!("selftest: brush {} -> {}", app.selftest.as_ref().unwrap().snap.0, app.s.brush),
                5020 => ctx.send_viewport_cmd(ViewportCommand::Close),
                3001 => {
                    eprintln!("selftest: blur never applied: strength {}, busy {:?}, error {:?}", app.s.blur_strength, app.busy, app.error);
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                _ => {}
            }
            return;
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "resize") {
            // Fit, resize the window, check the image still fits and is centred; then zoom,
            // resize again, check the centre point stays put.
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            let report = |app: &MendApp, label: &str| {
                let d = app.doc.as_ref().unwrap();
                let r = app.canvas_rect;
                let img = Rect::from_min_size(r.min + app.view.pan, d.size() * app.view.zoom);
                eprintln!(
                    "selftest: {label}: canvas {:.0}x{:.0}, image {:.0}x{:.0} at ({:.0},{:.0}), centre offset ({:.1},{:.1}), auto_fit {}",
                    r.width(), r.height(), img.width(), img.height(), img.min.x - r.min.x, img.min.y - r.min.y,
                    img.center().x - r.center().x, img.center().y - r.center().y, app.view.auto_fit
                );
            };
            match sc.frame {
                10 => ctx.send_viewport_cmd(ViewportCommand::Maximized(false)),
                30 => report(app, "start"),
                31 => ctx.send_viewport_cmd(ViewportCommand::InnerSize(vec2(900.0, 600.0))),
                60 => report(app, "smaller"),
                61 => ctx.send_viewport_cmd(ViewportCommand::InnerSize(vec2(1500.0, 1000.0))),
                90 => report(app, "larger"),
                91 => {
                    let p = app.canvas_rect.center();
                    raw.events.push(Event::PointerMoved(p));
                    raw.events.push(Event::Zoom(1.5));
                }
                100 => report(app, "zoomed"),
                101 => ctx.send_viewport_cmd(ViewportCommand::InnerSize(vec2(1100.0, 800.0))),
                130 => report(app, "zoomed+resized"),
                140 => ctx.send_viewport_cmd(ViewportCommand::Close),
                _ => {}
            }
            return;
        }
        if std::env::var("MEND_SELFTEST_MODE").is_ok_and(|m| m == "models") {
            let sc = app.selftest.as_mut().unwrap();
            sc.frame += 1;
            ctx.request_repaint();
            match sc.frame {
                20 => app.models_open = true,
                60 => shot(ctx, sc.out.join("m1-models.png")),
                70 => ctx.send_viewport_cmd(ViewportCommand::Close),
                _ => {}
            }
            return;
        }
        let Some(sc) = app.selftest.as_mut() else { return };
        sc.frame += 1;
        ctx.request_repaint();
        let to_screen = |p: Pos2, v: &View, r: Rect| r.min + v.pan + p.to_vec2() * v.zoom;
        let (v, r) = (&app.view, app.canvas_rect);
        let ready = app.busy.is_none() && app.doc.is_some() && r.is_positive();
        match sc.stage {
            0 if ready && sc.frame > 30 => {
                shot(ctx, sc.out.join("1-open.png"));
                if let Ok(c) = std::env::var("MEND_SELFTEST_COLOR") {
                    let v: Vec<u8> = c.split(',').filter_map(|x| x.parse().ok()).collect();
                    if let [r, g, b, a] = v[..] {
                        app.s.mask_color = [r, g, b, a];
                    }
                }
                app.s.brush = 60.0;
                app.s.auto_run = true;
                sc.stage = 1;
                sc.frame = 0;
            }
            1 if sc.frame > 5 => {
                let p = to_screen(sc.points[0], v, r);
                raw.events.push(Event::PointerMoved(p));
                raw.events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
                sc.stage = 2;
                sc.frame = 0;
            }
            2 => {
                // Walk the polyline, ~6 frames per segment.
                let seg = (sc.frame / 6) as usize;
                if seg + 1 < sc.points.len() {
                    let t = (sc.frame % 6) as f32 / 6.0;
                    let a = sc.points[seg];
                    let b = sc.points[seg + 1];
                    raw.events.push(Event::PointerMoved(to_screen(a + (b - a) * t, v, r)));
                } else {
                    shot(ctx, sc.out.join("2-mask.png"));
                    sc.stage = 3;
                    sc.frame = 0;
                }
            }
            3 if sc.frame > 3 => {
                let p = to_screen(*sc.points.last().unwrap(), v, r);
                raw.events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
                // Move the pointer off the image so the brush cursor isn't in the shot.
                raw.events.push(Event::PointerGone);
                sc.stage = 4;
                sc.frame = 0;
            }
            4 if sc.frame > 3 && app.busy.is_none() => {
                if let Some(e) = &app.error {
                    eprintln!("selftest: error: {e}");
                }
                if let Some(d) = &app.doc {
                    let _ = d.image.save(sc.out.join("3-result-image.png"));
                    eprintln!("selftest: undo depth {} status '{}'", d.undo.len(), app.status);
                }
                shot(ctx, sc.out.join("3-done.png"));
                sc.stage = 5;
                sc.frame = 0;
            }
            5 if sc.frame > 3 && std::env::var_os("MEND_SELFTEST_EXPORT").is_some() && !app.export_open => {
                app.export_open = true;
                app.s.export.format = ExportFormat::Tiff;
                sc.frame = 0;
            }
            5 if sc.frame > 30 && app.export_open => {
                shot(ctx, sc.out.join("4-export.png"));
                sc.stage = 6;
                sc.frame = 0;
            }
            5 if sc.frame > 10 && std::env::var_os("MEND_SELFTEST_EXPORT").is_none() => ctx.send_viewport_cmd(ViewportCommand::Close),
            6 if sc.frame > 5 => ctx.send_viewport_cmd(ViewportCommand::Close),
            _ => {}
        }
    }

    fn wheel(raw: &mut egui::RawInput, dy: f32, modifiers: Modifiers) {
        raw.events.push(Event::ModifiersChanged(modifiers));
        raw.events.push(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers,
        });
    }

    fn space(raw: &mut egui::RawInput, pressed: bool) {
        raw.events.push(Event::Key { key: Key::Space, physical_key: Some(Key::Space), pressed, repeat: false, modifiers: Modifiers::NONE });
    }

    /// Closing or opening another image with unsaved edits must ask first.
    fn step_unsaved(app: &mut MendApp, ctx: &egui::Context) {
        let sc = app.selftest.as_mut().unwrap();
        sc.frame += 1;
        ctx.request_repaint();
        if sc.frame < 40 || app.busy.is_some() || app.doc.is_none() {
            return;
        }
        sc.frame = 0;
        sc.stage += 1;
        let (stage, out) = (sc.stage, sc.out.clone());
        let edit = |app: &mut MendApp| {
            let d = app.doc.as_mut().unwrap();
            let mut img = (*d.image).clone();
            image::imageops::invert(&mut img);
            d.commit(img);
        };
        let say = |app: &MendApp, label: &str| {
            let d = app.doc.as_ref().unwrap();
            let asks = match &app.leave {
                None => "no".to_string(),
                Some(Leave::Close) => "close".into(),
                Some(Leave::Open(_)) => "open".into(),
            };
            eprintln!("selftest: {label}: asks {asks}, unsaved {}, undo {}, status '{}'", d.unsaved(), d.undo.len(), app.status);
        };
        let other = out.join("other.png");
        match stage {
            1 => {
                eprintln!("selftest: texture {:?} for image {:?}", app.doc.as_ref().unwrap().tex.resolution(), app.doc.as_ref().unwrap().image.dimensions());
                edit(app);
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            2 => {
                say(app, "close with edits");
                shot(ctx, out.join("u1-prompt.png"));
            }
            3 => {
                app.leave = None;
                app.undo();
                say(app, "undone");
                app.redo();
                app.open(ctx, &other);
            }
            4 => {
                say(app, "open with edits");
                let l = app.leave.take().unwrap();
                app.leave_now(ctx, l);
                say(app, "discarded");
                edit(app);
                app.leave_after_save = Some(Leave::Close);
                app.write_export(ctx, out.join("saved.png"));
                say(app, "saved, closing");
            }
            _ => {
                eprintln!("selftest: FAILED to close after saving");
                std::process::exit(1);
            }
        }
    }

    /// Depth-aware lens blur focused on the subject, then on a clicked point.
    fn step_depth(app: &mut MendApp, ctx: &egui::Context, raw: &mut egui::RawInput) {
        let sc = app.selftest.as_mut().unwrap();
        sc.frame += 1;
        let (frame, stage, out) = (sc.frame, sc.stage, sc.out.clone());
        ctx.request_repaint();
        let idle = app.busy.is_none() && !app.blur_dirty && app.downloading.is_none();
        let next = |app: &mut MendApp| {
            let sc = app.selftest.as_mut().unwrap();
            sc.stage += 1;
            sc.frame = 0;
        };
        let info = |app: &MendApp, label: &str| {
            let d = app.doc.as_ref().unwrap();
            eprintln!("selftest: {label}: undo {}, focus {:?}, status '{}', error {:?}", d.undo.len(), app.blur_focus, app.status, app.error);
        };
        match stage {
            0 if idle && app.doc.is_some() && app.canvas_rect.is_positive() && frame > 30 => {
                app.open_blur();
                app.s.blur_type = BlurType::Lens;
                app.s.blur_depth = true;
                app.s.blur_dof = 25.0;
                app.s.blur_strength = 25.0;
                app.blur_dirty = true;
                next(app);
            }
            1 if idle && frame > 10 => {
                info(app, "depth, focus on subject");
                shot(ctx, out.join("d1-subject.png"));
                if let Some(d) = &app.doc {
                    let _ = d.image.save(out.join("d1-image.png"));
                }
                next(app);
            }
            2 if frame > 5 => {
                // Pick focus by clicking the trees at the top right.
                app.picking_focus = true;
                let d = app.doc.as_ref().unwrap();
                let p = app.canvas_rect.min + app.view.pan + vec2(d.image.width() as f32 * 0.85, d.image.height() as f32 * 0.12) * app.view.zoom;
                raw.events.push(Event::PointerMoved(p));
                raw.events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
                raw.events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
                next(app);
            }
            3 if idle && frame > 10 => {
                raw.events.push(Event::PointerGone);
                info(app, "depth, focus on trees");
                shot(ctx, out.join("d2-trees.png"));
                next(app);
            }
            4 if frame > 10 => ctx.send_viewport_cmd(ViewportCommand::Close),
            _ => {}
        }
    }

    /// Cutout → undo → select (click) → remove (Enter) → upscale 2×, with screenshots.
    fn step_tools(app: &mut MendApp, ctx: &egui::Context, raw: &mut egui::RawInput) {
        let sc = app.selftest.as_mut().unwrap();
        sc.frame += 1;
        let (frame, stage, out) = (sc.frame, sc.stage, sc.out.clone());
        ctx.request_repaint();
        let idle = app.busy.is_none() && app.select_in_flight == 0 && app.downloading.is_none();
        let ready = idle && app.doc.is_some() && app.canvas_rect.is_positive();
        let next = |app: &mut MendApp| {
            let sc = app.selftest.as_mut().unwrap();
            sc.stage += 1;
            sc.frame = 0;
        };
        let info = |app: &MendApp, label: &str| {
            let d = app.doc.as_ref().unwrap();
            let transparent = d.image.pixels().filter(|p| p.0[3] < 32768).count();
            eprintln!(
                "selftest: {label}: {}x{}, undo {}, transparent px {transparent}, selection px {}, status '{}', error {:?}",
                d.image.width(),
                d.image.height(),
                d.undo.len(),
                d.selection.as_ref().map_or(0, |s| s.pixels().filter(|p| p.0[0] > 127).count()),
                app.status,
                app.error
            );
        };
        match stage {
            0 if ready && frame > 30 => {
                app.request(ctx, Action::Cutout);
                next(app);
            }
            1 if idle && frame > 5 => {
                info(app, "cutout");
                shot(ctx, out.join("t1-cutout.png"));
                next(app);
            }
            2 if frame > 10 => {
                app.undo();
                app.set_tool(ctx, Tool::Select);
                next(app);
            }
            3 if idle && frame > 5 && app.sam_generation.is_some() => {
                // Click the disc centre.
                let d = app.doc.as_ref().unwrap();
                let p = app.canvas_rect.min + app.view.pan + vec2(d.image.width() as f32 * 0.6, 500.0) * app.view.zoom;
                raw.events.push(Event::PointerMoved(p));
                raw.events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
                raw.events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
                next(app);
            }
            4 if idle && frame > 10 => {
                info(app, "select");
                shot(ctx, out.join("t2-selected.png"));
                next(app);
            }
            5 if frame > 5 => {
                raw.events.push(Event::Key { key: Key::Enter, physical_key: Some(Key::Enter), pressed: true, repeat: false, modifiers: Modifiers::NONE });
                next(app);
            }
            6 if idle && frame > 10 => {
                raw.events.push(Event::PointerGone);
                info(app, "removed");
                shot(ctx, out.join("t3-removed.png"));
                next(app);
            }
            7 if frame > 5 => {
                app.request(ctx, Action::Upscale(2));
                next(app);
            }
            8 if idle && frame > 10 => {
                info(app, "upscaled");
                shot(ctx, out.join("t4-upscaled.png"));
                // Back to the original scene (disc on bricks) for the blur.
                app.undo();
                app.undo();
                next(app);
            }
            9 if idle && frame > 5 => {
                // Through the blur window: opening resets to 0, moving the slider applies.
                app.open_blur();
                app.s.blur_type = BlurType::Lens;
                app.s.blur_strength = 40.0;
                app.blur_dirty = true;
                next(app);
            }
            10 if idle && !app.blur_dirty && frame > 10 => {
                info(app, "lens blur");
                shot(ctx, out.join("t5-lens.png"));
                // Changing the type re-renders from the source (replace, no new undo step).
                app.s.blur_type = BlurType::Motion;
                app.s.blur_angle = 20.0;
                app.blur_dirty = true;
                next(app);
            }
            11 if idle && !app.blur_dirty && frame > 10 => {
                info(app, "motion blur");
                shot(ctx, out.join("t6-motion.png"));
                app.s.blur_strength = 0.0;
                app.blur_dirty = true;
                next(app);
            }
            12 if idle && !app.blur_dirty && frame > 5 => {
                info(app, "strength 0");
                next(app);
            }
            13 if frame > 10 => ctx.send_viewport_cmd(ViewportCommand::Close),
            _ => {}
        }
    }

    fn step_nav(app: &mut MendApp, ctx: &egui::Context, raw: &mut egui::RawInput) {
        let ready = app.busy.is_none() && app.doc.is_some() && app.canvas_rect.is_positive();
        let c = app.canvas_rect.center();
        let state = (app.s.brush, app.view.zoom, app.view.pan);
        let mask_empty = app.doc.as_ref().is_none_or(|d| d.mask_empty);
        let auto = app.s.auto_run;
        let sc = app.selftest.as_mut().unwrap();
        sc.frame += 1;
        ctx.request_repaint();
        let report = |label: &str, before: (f32, f32, Vec2)| {
            eprintln!(
                "selftest: {label}: brush {:.1} -> {:.1}, zoom {:.3} -> {:.3}, pan ({:.0},{:.0}) -> ({:.0},{:.0})",
                before.0, state.0, before.1, state.1, before.2.x, before.2.y, state.2.x, state.2.y
            );
        };
        match sc.stage {
            0 if ready && sc.frame > 30 => {
                raw.events.push(Event::PointerMoved(c));
                sc.snap = state;
                wheel(raw, 3.0, Modifiers::NONE);
                sc.stage = 1;
                sc.frame = 0;
            }
            1 if sc.frame > 40 => {
                report("wheel", sc.snap);
                sc.snap = state;
                wheel(raw, 3.0, Modifiers::CTRL);
                sc.stage = 2;
                sc.frame = 0;
            }
            2 if sc.frame > 40 => {
                raw.events.push(Event::ModifiersChanged(Modifiers::NONE));
                report("ctrl+wheel", sc.snap);
                sc.snap = state;
                space(raw, true);
                sc.stage = 3;
                sc.frame = 0;
            }
            3 if sc.frame == 3 => {
                raw.events.push(Event::PointerButton { pos: c, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
            }
            3 if (4..=24).contains(&sc.frame) => {
                // 20 steps of (5, 3) => (100, 60) total.
                raw.events.push(Event::PointerMoved(c + vec2(5.0, 3.0) * (sc.frame - 4) as f32));
            }
            3 if sc.frame == 26 => {
                raw.events.push(Event::PointerButton { pos: c + vec2(100.0, 60.0), button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
                space(raw, false);
            }
            3 if sc.frame > 32 => {
                report("space+drag", sc.snap);
                eprintln!("selftest: mask empty after space+drag: {mask_empty}; auto-run unchanged: {auto}");
                sc.stage = 4;
                sc.frame = 0;
            }
            4 if sc.frame > 3 => ctx.send_viewport_cmd(ViewportCommand::Close),
            _ => {}
        }
    }
}

#[cfg(test)]
mod export_tests {
    use super::*;

    #[test]
    fn failed_export_keeps_the_existing_file() {
        let p = tmp("precious.webp");
        std::fs::write(&p, b"precious").unwrap();
        let wide = Photo::new(16_400, 2);
        assert!(save_image(&wide, &p, &ExportOptions::default(), &Meta::default()).is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b"precious");
    }

    #[test]
    fn profile_orientation_and_wrong_extension() {
        let mut icc = vec![0u8; 200];
        icc[16..20].copy_from_slice(b"RGB ");
        let meta = Meta { icc: Some(icc.clone()), exif: Some(crate::exif::tests::sample()) };
        for f in ExportFormat::ALL {
            let p = tmp(&format!("icc.{}", f.ext()));
            save_image(&sample(), &p, &ExportOptions::default(), &meta).unwrap();
            let back = imgio::load(&p).unwrap().meta;
            assert_eq!(back.icc.as_deref(), Some(icc.as_slice()), "{f:?}");
            assert_eq!(back.exif.map(|mut e| {
                // TIFF always states a resolution.
                e.main.retain(|e| ![282, 283, 296].contains(&e.tag));
                e
            }), meta.exif, "{f:?}");
            // Switched off, nothing personal is written.
            save_image(&sample(), &p, &ExportOptions { keep_metadata: false, ..Default::default() }, &meta).unwrap();
            let bytes = std::fs::read(&p).unwrap();
            assert!(!bytes.windows(4).any(|w| w == b"SONY"), "{f:?}");
            save_image(&sample(), &p, &ExportOptions::default(), &meta).unwrap();
        }
        // A PNG called .jpg opens all the same.
        std::fs::copy(tmp("icc.png"), tmp("really-png.jpg")).unwrap();
        assert_eq!(imgio::load(&tmp("really-png.jpg")).unwrap().image, sample());

        // JPEG with an EXIF block saying "rotate 90° clockwise" (orientation 6).
        let img = Photo::from_fn(60, 40, |x, _| image::Rgba(if x < 30 { [64_000, 0, 0, 65535] } else { [0, 0, 64_000, 65535] }));
        let p = tmp("sideways.jpg");
        save_image(&img, &p, &ExportOptions::default(), &Meta::default()).unwrap();
        let jpg = std::fs::read(&p).unwrap();
        let mut exif = b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        exif.extend([0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0]);
        let mut tagged = jpg[..2].to_vec();
        tagged.extend([0xFF, 0xE1]);
        tagged.extend((exif.len() as u16 + 2).to_be_bytes());
        tagged.extend(exif);
        tagged.extend(&jpg[2..]);
        std::fs::write(&p, tagged).unwrap();
        let up = imgio::load(&p).unwrap().image;
        assert_eq!(up.dimensions(), (40, 60));
        // What was on the left is now at the top.
        assert!(up.get_pixel(20, 5).0[0] > 50_000 && up.get_pixel(20, 55).0[2] > 50_000);
    }

    #[test]
    fn free_file_name_skips_existing() {
        let d = std::env::temp_dir().join(format!("mend-name-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(free_file_name(Some(&d), "IMG", "mend", "jpg"), "IMG_mend.jpg");
        std::fs::write(d.join("IMG_mend.jpg"), b"x").unwrap();
        assert_eq!(free_file_name(Some(&d), "IMG", "mend", "jpg"), "IMG_mend-2.jpg");
        std::fs::write(d.join("IMG_mend-2.jpg"), b"x").unwrap();
        assert_eq!(free_file_name(Some(&d), "IMG", "mend", "jpg"), "IMG_mend-3.jpg");
        // A different format doesn't collide.
        assert_eq!(free_file_name(Some(&d), "IMG", "mend", "png"), "IMG_mend.png");
    }

    fn sample() -> Photo {
        Photo::from_fn(200, 100, |x, y| image::Rgba([x % 256, y * 2, (x * y) % 256, if x < 20 { 0 } else { 255 }].map(|v| v as u16 * 257)))
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mend-export-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn every_format_round_trips_with_scale() {
        for f in ExportFormat::ALL {
            let p = tmp(&format!("out.{}", f.ext()));
            let opts = ExportOptions { format: f, scale: 0.5, ..Default::default() };
            save_image(&sample(), &p, &opts, &Meta::default()).unwrap();
            let back = image::open(&p).unwrap();
            assert_eq!((back.width(), back.height()), (100, 50), "{f:?}");
            // PNG/WebP keep alpha by default; JPEG can't.
            assert_eq!(back.color().has_alpha(), f != ExportFormat::Jpeg, "{f:?}");
        }
    }

    #[test]
    fn tiff_round_trip_is_exact_at_16_bits() {
        // Values 8 bits can't hold, with and without transparency, over several strips.
        for alpha in [false, true] {
            let img = Photo::from_fn(700, 500, |x, y| {
                let a = if alpha { (x * 93) as u16 } else { u16::MAX };
                image::Rgba([(x * 91 + 1) as u16, (y * 131 + 7) as u16, (x * y) as u16, a])
            });
            let p = tmp("deep.tif");
            save_image(&img, &p, &ExportOptions::default(), &Meta::default()).unwrap();
            let (back, _) = imgio::decode(&p).unwrap();
            assert_eq!(back.color(), if alpha { image::ColorType::Rgba16 } else { image::ColorType::Rgb16 });
            assert!(back.into_rgba16() == img, "alpha {alpha}");
        }
    }

    #[test]
    fn jpeg_quality_changes_size_and_alpha_is_flattened() {
        let (lo, hi) = (tmp("lo.jpg"), tmp("hi.jpg"));
        let mut opts = ExportOptions { jpeg_quality: 20, background: [0, 255, 0], ..Default::default() };
        save_image(&sample(), &lo, &opts, &Meta::default()).unwrap();
        opts.jpeg_quality = 98;
        save_image(&sample(), &hi, &opts, &Meta::default()).unwrap();
        assert!(std::fs::metadata(&lo).unwrap().len() < std::fs::metadata(&hi).unwrap().len());
        // Fully transparent strip becomes the (green) background.
        let p = image::open(&hi).unwrap().to_rgb8().get_pixel(5, 50).0;
        assert!(p[1] > 230 && p[0] < 30 && p[2] < 30, "{p:?}");
    }

    #[test]
    fn png_without_alpha_option_is_rgb() {
        let p = tmp("flat.png");
        save_image(&sample(), &p, &ExportOptions { keep_alpha: false, ..Default::default() }, &Meta::default()).unwrap();
        let img = image::open(&p).unwrap();
        assert!(!img.color().has_alpha());
        assert_eq!(img.to_rgb8().get_pixel(5, 5).0, [255, 255, 255]);
    }
}
