//! Fused ML image preprocessing (letterbox NCHW for YOLO, CLIP-normalised CHW for CCIP).

use crate::resize::resize_bilinear;

/// Resize RGB `pixels` (`h x w x 3`) inside `imgsz x imgsz` padded with `pad_value`,
/// returning `(nchw_f32_flat, scale, pad_x, pad_y)` with shape `(1, 3, imgsz, imgsz)`.
pub fn letterbox_nchw(
    pixels: &[u8],
    h: usize,
    w: usize,
    imgsz: usize,
    pad_value: u8,
) -> (Vec<f32>, f64, usize, usize) {
    let scale = (imgsz as f64 / w as f64).min(imgsz as f64 / h as f64);
    let nw = ((w as f64 * scale).round_ties_even() as usize).max(1);
    let nh = ((h as f64 * scale).round_ties_even() as usize).max(1);
    let pad_x = (imgsz - nw) / 2;
    let pad_y = (imgsz - nh) / 2;
    let resized = resize_bilinear(pixels, h, w, nh, nw);

    let plane = imgsz.checked_mul(imgsz).expect("plane size overflow");
    let total = plane.checked_mul(3).expect("tensor size overflow");
    let fill = f32::from(pad_value) / 255.0;
    let mut out = vec![fill; total];
    let inv255 = 1.0f32 / 255.0;
    for y in 0..nh {
        let dst_row = (pad_y + y) * imgsz + pad_x;
        let src_row = &resized[y * nw * 3..(y + 1) * nw * 3];
        for (x, px) in src_row.chunks_exact(3).enumerate() {
            let idx = dst_row + x;
            out[idx] = f32::from(px[0]) * inv255;
            out[plane + idx] = f32::from(px[1]) * inv255;
            out[2 * plane + idx] = f32::from(px[2]) * inv255;
        }
    }
    (out, scale, pad_x, pad_y)
}

/// Resize RGB `pixels` (`h x w x 3`) to `size x size` and convert HWC uint8 -> CHW float32
/// normalised by `(px / 255.0 - mean) / std`.
pub fn ccip_preprocess(
    pixels: &[u8],
    h: usize,
    w: usize,
    size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let resized = resize_bilinear(pixels, h, w, size, size);
    let plane = size.checked_mul(size).expect("plane size overflow");
    let total = plane.checked_mul(3).expect("tensor size overflow");
    let mut out = vec![0.0f32; total];
    let inv255 = 1.0f32 / 255.0;
    let inv_std = [1.0f32 / std[0], 1.0f32 / std[1], 1.0f32 / std[2]];
    for (idx, px) in resized.chunks_exact(3).enumerate() {
        out[idx] = (f32::from(px[0]) * inv255 - mean[0]) * inv_std[0];
        out[plane + idx] = (f32::from(px[1]) * inv255 - mean[1]) * inv_std[1];
        out[2 * plane + idx] = (f32::from(px[2]) * inv255 - mean[2]) * inv_std[2];
    }
    out
}
