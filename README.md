# Mend

Remove unwanted objects from photos: paint over them and an inpainting model fills in the background. A native Rust desktop app in the spirit of IOPaint's erase tool.

- **Models:** LaMa (best quality) and MI-GAN (fast). Downloaded on first use to `~/.local/share/mend/models` (or `MEND_MODELS_DIR`).
- **Hardware:** ONNX Runtime with the WebGPU provider: Vulkan on Linux, D3D12 on Windows, Metal on macOS. Works on AMD, NVIDIA, Intel and Apple GPUs with no CUDA/ROCm install; falls back to CPU.

## Use

Open or drop an image, paint over what should go, release the mouse. Scroll changes the brush size, Ctrl+scroll zooms, Space+drag (or right/middle-drag) pans, hold `C` to compare with the original, `Ctrl+Z` undoes. The colour swatch next to the brush sets the overlay colour and opacity. Export… (`Ctrl+Shift+E`) picks PNG, JPEG (quality) or lossless WebP, output size and transparency handling; `Ctrl+S` re-exports to the same file.

Headless: `mend inpaint photo.jpg mask.png out.png [--model lama|migan] [--device auto|gpu|cpu]`

## Build

```sh
cargo run --release
./scripts/build-appimage.sh                # dist/Mend-<ver>-x86_64.AppImage
cargo packager --release --formats deb     # or dmg (macOS), nsis (Windows)
```

`.github/workflows/release.yml` builds all three platforms; tagging `v*` attaches them to a release. The Linux build needs glibc ≥ 2.38 (Ubuntu 24.04+); macOS builds are Apple Silicon only.
