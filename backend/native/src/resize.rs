//! Pillow's `Image.resize(..., BILINEAR)` for 8-bit RGB, bit for bit.
//!
//! The duplicate thresholds were calibrated on Pillow's output, so this follows
//! `libImaging/Resample.c` exactly: a triangle filter whose support grows with the
//! downscale factor, coefficients in 22-bit fixed point, a horizontal pass into an 8-bit
//! intermediate image and then a vertical pass.

const PRECISION_BITS: u32 = 32 - 8 - 2;

struct Coeffs {
    ksize: usize,
    /// (first source index, number of taps) per output position
    bounds: Vec<(usize, usize)>,
    /// `ksize` fixed-point weights per output position
    weights: Vec<i32>,
}

fn triangle(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

fn coeffs(in_size: usize, out_size: usize) -> Coeffs {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filterscale; // the bilinear filter's own support is 1.0
    let ksize = support.ceil() as usize * 2 + 1;
    let total_weights = out_size.checked_mul(ksize).expect("filter buffer overflow");
    let ss = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0i32; total_weights];
    let mut taps = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        // C casts truncate toward zero, and so does `as i64`
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let count = xmax - xmin;
        let mut total = 0.0;
        for (x, tap) in taps.iter_mut().enumerate().take(count) {
            let w = triangle((x as f64 + xmin as f64 - center + 0.5) * ss);
            *tap = w;
            total += w;
        }
        let row = &mut weights[xx * ksize..xx * ksize + count];
        for (out, tap) in row.iter_mut().zip(&taps) {
            let w = if total != 0.0 { tap / total } else { *tap };
            *out = (0.5 + w * f64::from(1u32 << PRECISION_BITS)) as i32;
        }
        bounds.push((xmin, count));
    }
    Coeffs {
        ksize,
        bounds,
        weights,
    }
}

#[inline]
fn clip8(value: i32) -> u8 {
    (value >> PRECISION_BITS).clamp(0, 255) as u8
}

fn horizontal(src: &[u8], h: usize, w: usize, out_w: usize) -> Vec<u8> {
    let k = coeffs(w, out_w);
    let out_stride = out_w.checked_mul(3).expect("stride overflow");
    let out_len = h.checked_mul(out_stride).expect("image buffer overflow");
    let mut out = vec![0u8; out_len];
    for (src_row, out_row) in src
        .chunks_exact(w * 3)
        .zip(out.chunks_exact_mut(out_stride))
    {
        for (xx, px) in out_row.chunks_exact_mut(3).enumerate() {
            let (xmin, count) = k.bounds[xx];
            let weights = &k.weights[xx * k.ksize..xx * k.ksize + count];
            let mut acc = [1i32 << (PRECISION_BITS - 1); 3];
            for (pixel, &wt) in src_row[xmin * 3..(xmin + count) * 3]
                .chunks_exact(3)
                .zip(weights)
            {
                acc[0] += i32::from(pixel[0]) * wt;
                acc[1] += i32::from(pixel[1]) * wt;
                acc[2] += i32::from(pixel[2]) * wt;
            }
            px[0] = clip8(acc[0]);
            px[1] = clip8(acc[1]);
            px[2] = clip8(acc[2]);
        }
    }
    out
}

fn vertical(src: &[u8], h: usize, w: usize, out_h: usize) -> Vec<u8> {
    let k = coeffs(h, out_h);
    let stride = w.checked_mul(3).expect("stride overflow");
    let out_len = out_h.checked_mul(stride).expect("image buffer overflow");
    let mut out = vec![0u8; out_len];
    let mut acc = vec![0i32; stride];
    for (yy, out_row) in out.chunks_exact_mut(stride).enumerate() {
        let (ymin, count) = k.bounds[yy];
        let weights = &k.weights[yy * k.ksize..yy * k.ksize + count];
        acc.fill(1i32 << (PRECISION_BITS - 1));
        for (src_row, &wt) in src[ymin * stride..(ymin + count) * stride]
            .chunks_exact(stride)
            .zip(weights)
        {
            for (a, &v) in acc.iter_mut().zip(src_row) {
                *a += i32::from(v) * wt;
            }
        }
        for (o, &a) in out_row.iter_mut().zip(&acc) {
            *o = clip8(a);
        }
    }
    out
}

/// Resize packed RGB (`h * w * 3` bytes) to `out_h` x `out_w`.
pub fn resize_bilinear(src: &[u8], h: usize, w: usize, out_h: usize, out_w: usize) -> Vec<u8> {
    debug_assert_eq!(src.len(), h * w * 3);
    match (w != out_w, h != out_h) {
        (false, false) => src.to_vec(),
        (true, false) => horizontal(src, h, w, out_w),
        (false, true) => vertical(src, h, w, out_h),
        (true, true) => vertical(&horizontal(src, h, w, out_w), h, out_w, out_h),
    }
}
