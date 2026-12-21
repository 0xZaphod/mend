# Mend

Remove unwanted objects from photos: paint over them and an inpainting model fills in the background.

- **Models:** LaMa and MI-GAN (inpainting), SAM 2.1 tiny (click-to-select), BiRefNet lite (background removal), Depth Anything V2 small (depth-aware blur), Real-ESRGAN (4× upscaling). Each downloads on first use to `~/.local/share/mend/models` (or `MEND_MODELS_DIR`).
- **Hardware:** ONNX Runtime with the WebGPU provider: Vulkan on Linux, D3D12 on Windows, Metal on macOS. Works on AMD, NVIDIA, Intel and Apple GPUs with no CUDA/ROCm install; falls back to CPU.

## Use

Open or drop an image, paint over what should go (or press `S` and click an object; Shift+click excludes, Enter removes), release the mouse. Scroll changes the brush size, Ctrl+scroll zooms, Space+drag (or right/middle-drag) pans, hold `C` to compare with the original, `Ctrl+Z` undoes. The mouse wheel over any slider fine-tunes it one step per notch. On Linux, Mend runs through XWayland so images can be dragged in; `MEND_WAYLAND=1` uses native Wayland instead (no drag and drop). The colour swatch next to the brush sets the overlay colour and opacity. Export… (`Ctrl+Shift+E`) picks PNG, JPEG (quality) or lossless WebP, output size and transparency handling; Save… (`Ctrl+S`) saves a new file with those settings and never overwrites silently.

**Models…** (toolbar) lists every model by feature: choose the inpainting model and upscaler, download or delete models. The **Background** menu removes or blurs the background (Gaussian, lens, motion or zoom; depth-aware by default, so blur grows with distance from the focus like a real lens; rendered in linear light with highlight reconstruction and matching grain; applies as you move the sliders) and exports a greyscale mask PNG for darktable's *external raster mask* module. **Upscale** enlarges 2× or 4×.

Headless: `mend inpaint | segment | remove-bg | blur-bg | upscale | download`; see `mend --help`.

## Build

```sh
cargo run --release
./scripts/build-appimage.sh                # dist/Mend-<ver>-x86_64.AppImage
cargo packager --release --formats deb     # or dmg (macOS), nsis (Windows)
```

`.github/workflows/release.yml` builds all three platforms; tagging `v*` attaches them to a release. The Linux build needs glibc ≥ 2.38 (Ubuntu 24.04+); macOS builds are Apple Silicon only.
