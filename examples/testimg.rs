//! Writes a synthetic test scene (brick wall + red disc) and a mask for the disc.
use image::{GrayImage, Luma, Rgba, RgbaImage};
fn main() {
    let out = std::path::PathBuf::from(std::env::args().nth(1).expect("out dir"));
    let (w, h) = (std::env::args().nth(2).map_or(1600, |v| v.parse().unwrap()), 1000u32);
    let mut img = RgbaImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels_mut() {
        let row = y / 40;
        let off = if row % 2 == 0 { 0 } else { 45 };
        let mortar = y % 40 < 5 || (x + off) % 90 < 5;
        let n = ((x * 7919 + y * 104729) % 23) as u8;
        *p = if mortar { Rgba([200 + n, 195 + n, 185 + n, 255]) } else { Rgba([150 + n, 80 + n / 2, 60, 255]) };
    }
    let mut mask = GrayImage::new(w, h);
    let (cx, cy, r) = (w as f32 * 0.6, 500.0f32, 110.0f32);
    for y in 0..h {
        for x in 0..w {
            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            if d < r { img.put_pixel(x, y, Rgba([20, 40, 230, 255])); }
            if d < r + 8.0 { mask.put_pixel(x, y, Luma([255])); }
        }
    }
    img.save(out.join("scene.png")).unwrap();
    mask.save(out.join("mask.png")).unwrap();
}
