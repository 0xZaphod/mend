# Mend

A desktop photo retoucher built on local AI models: remove objects, select subjects, remove or blur the background, and upscale. Runs on AMD, NVIDIA, Intel and Apple GPUs without CUDA or ROCm (ONNX Runtime with WebGPU: Vulkan, D3D12 or Metal), and falls back to the CPU.

## Features

- **Remove objects:** paint over them, or click them with the Select tool; LaMa or MI-GAN fills in the background.
- **Background:** remove it (transparent PNG/WebP), or blur it with a Gaussian, lens (bokeh), motion or zoom blur. The blur is depth-aware: it grows with distance from the focus, in front and behind, like a real lens.
- **Upscale** 2× or 4× with Real-ESRGAN.
- **Export mask…:** the subject or selection as a greyscale PNG, for use as a layer mask in other editors or as darktable's *external raster mask*.
- **16-bit throughout:** a 16-bit TIFF from a raw editor can be exported as one again, with its colour profile, metadata and every untouched pixel unchanged.

Models download on first use to `~/.local/share/mend/models` (`MEND_MODELS_DIR` overrides). **Models…** in the toolbar lists, downloads and deletes them.

## Install

Release builds (Linux AppImage and `.deb`, Windows installer, macOS `.dmg`) are attached to [Releases](https://github.com/0xZaphod/mend/releases). The Linux build needs glibc 2.38 or newer (Ubuntu 24.04+); macOS builds are for Apple Silicon.

Mend asks GitHub for a newer version at startup (**About** turns this off). The AppImage can then update itself with one click; the other packages link to the download.

## Use

| Action | How |
|---|---|
| Open | Open…, or drop an image onto the window |
| Paint a mask | Brush (`B`); remove on release, or Enter |
| Select an object | Select (`S`), click; Shift+click excludes |
| Brush size | Mouse wheel over the image, or `[` `]` |
| Zoom / pan | Ctrl+wheel / Space+drag or right-drag |
| Compare with original | Hold `C` |
| Undo / redo | Ctrl+Z / Ctrl+Shift+Z |
| Save / export settings | Ctrl+S (new file, never overwrites silently) / Ctrl+Shift+E |

The mouse wheel over any slider adjusts it one step per notch. On Linux, Mend runs through XWayland so drag and drop works; set `MEND_WAYLAND=1` for native Wayland (no drag and drop).

## Command line

```sh
mend inpaint photo.jpg mask.png out.png [--model lama|migan]
mend segment photo.jpg mask.png X,Y [-X,Y ...]
mend remove-bg photo.jpg out.png [--mask subject.png]
mend blur-bg photo.jpg out.png [--type lens|gaussian|motion|zoom] [--strength N] [--depth]
mend upscale photo.jpg out.png [--scale 2|4] [--model fast|quality]
```

All commands accept `--device auto|gpu|cpu`; `mend --help` lists every option.

## Models

| Feature | Model | Download | Licence |
|---|---|---|---|
| Object removal | LaMa / MI-GAN | 208 / 28 MB | Apache-2.0 / MIT |
| Click to select | SAM 2.1 tiny | 149 MB | Apache-2.0 |
| Background removal | BiRefNet lite | 115 MB | MIT |
| Depth-aware blur | Depth Anything V2 small | 50 MB | Apache-2.0 |
| Upscaling | Real-ESRGAN general / x4plus | 5 / 62 MB | BSD-3-Clause |

## Build

```sh
cargo run --release
./scripts/build-appimage.sh                 # dist/Mend-<version>-x86_64.AppImage
cargo packager --release --formats deb      # or dmg (macOS), nsis (Windows)
```

CI (`.github/workflows/release.yml`) builds all three platforms on every push; pushing a `v*` tag attaches the packages to a release.
