//! Near-duplicate detection: pHash candidate grouping and thumbnail verification.
//!
//! Same results as the pure-Python versions in `app/pipeline/dedup.py`, which stay as the
//! reference and the fallback.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::resize::resize_bilinear;

/// Union-find where the root of a set is always its smallest member.
pub struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    pub fn find(&mut self, mut i: u32) -> u32 {
        while self.parent[i as usize] != i {
            let grand = self.parent[self.parent[i as usize] as usize];
            self.parent[i as usize] = grand;
            i = grand;
        }
        i
    }

    pub fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra.max(rb) as usize] = ra.min(rb);
        }
    }
}

/// Group ids whose 64-bit hashes differ in at most `max_distance` bits.
///
/// Multi-index hashing: with `max_distance + 1` bands, two hashes within the distance share
/// at least one identical band, so only hashes in the same (band, value) bucket are compared.
/// Buckets larger than `max_bucket` (thousands of blank images) are skipped.
///
/// Returns the groups flattened: `members`, and the start of each group in `offsets` (one
/// more entry than there are groups). Groups come in order of their first member's
/// position in the input; members are sorted by id.
pub fn near_duplicate_groups(
    ids: &[i64],
    hashes: &[u64],
    max_distance: u32,
    max_bucket: usize,
) -> (Vec<i64>, Vec<i64>) {
    let n = ids.len();
    let mut uf = UnionFind::new(n);
    let bands = (max_distance + 1).max(1);
    let width = 64 / bands;
    let mut keyed: Vec<(u64, u32)> = Vec::with_capacity(n);
    for band in 0..bands {
        let shift = band * width;
        let bits = if band == bands - 1 { 64 - shift } else { width };
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        keyed.clear();
        keyed.extend(
            hashes
                .iter()
                .enumerate()
                .map(|(i, &h)| ((h >> shift) & mask, i as u32)),
        );
        keyed.sort_unstable();
        for bucket in keyed.chunk_by(|a, b| a.0 == b.0) {
            if bucket.len() < 2 || bucket.len() > max_bucket {
                continue;
            }
            for (pos, &(_, a)) in bucket.iter().enumerate() {
                let ha = hashes[a as usize];
                for &(_, b) in &bucket[pos + 1..] {
                    if (ha ^ hashes[b as usize]).count_ones() <= max_distance {
                        uf.union(a, b);
                    }
                }
            }
        }
    }

    let mut rooted: Vec<(u32, i64)> = (0..n as u32)
        .map(|i| (uf.find(i), ids[i as usize]))
        .collect();
    rooted.sort_unstable();
    let mut members = Vec::new();
    let mut offsets = vec![0i64];
    for group in rooted.chunk_by(|a, b| a.0 == b.0) {
        if group.len() > 1 {
            members.extend(group.iter().map(|&(_, id)| id));
            offsets.push(members.len() as i64);
        }
    }
    (members, offsets)
}

/// One decoded thumbnail: packed 8-bit RGB.
pub struct Thumb<'a> {
    pub pixels: Cow<'a, [u8]>,
    pub height: usize,
    pub width: usize,
}

#[inline]
fn sad(a: &[u8], b: &[u8]) -> u64 {
    // u32 holds a whole 256 px row (765 * 256 * 3) with room to spare
    let sum: u32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum();
    u64::from(sum)
}

/// (mean difference, worst `region` x `region` block) of two same-sized RGB images, on the
/// 0-255 scale. Blocks that reach past the edge are padded by repeating the edge pixels,
/// like `np.pad(mode="edge")`.
pub fn region_diff(a: &[u8], b: &[u8], h: usize, w: usize, region: usize) -> (f64, f64) {
    let stride = w.checked_mul(3).expect("stride overflow");
    let blocks_x = w.div_ceil(region);
    let blocks_y = h.div_ceil(region);
    let mut total = 0u64;
    let mut worst = 0u64;
    let mut sums = vec![0u64; blocks_x];
    for by in 0..blocks_y {
        sums.fill(0);
        for yy in by * region..(by + 1) * region {
            let y = yy.min(h - 1);
            let row_a = &a[y * stride..(y + 1) * stride];
            let row_b = &b[y * stride..(y + 1) * stride];
            let edge = sad(&row_a[stride - 3..], &row_b[stride - 3..]);
            for (bx, sum) in sums.iter_mut().enumerate() {
                let x0 = bx * region;
                let x1 = (x0 + region).min(w);
                let inside = sad(&row_a[x0 * 3..x1 * 3], &row_b[x0 * 3..x1 * 3]);
                *sum += inside + edge * (x0 + region - x1) as u64;
                if yy < h {
                    total += inside;
                }
            }
        }
        worst = worst.max(sums.iter().copied().max().unwrap_or(0));
    }
    let denom = 3.0 * (h as f64) * (w as f64);
    let block_denom = 3.0 * (region as f64) * (region as f64);
    (total as f64 / denom, worst as f64 / block_denom)
}

/// `region_diff` of two thumbnails; `b` is resized to `a`'s size first when they differ.
pub fn thumb_diff(a: &Thumb, b: &Thumb, region: usize) -> (f64, f64) {
    if (a.height, a.width) == (b.height, b.width) {
        return region_diff(&a.pixels, &b.pixels, a.height, a.width, region);
    }
    let resized = resize_bilinear(&b.pixels, b.height, b.width, a.height, a.width);
    region_diff(&a.pixels, &resized, a.height, a.width, region)
}

/// Every pair (a < b) of thumbnails with the same label whose hashes are within
/// `max_distance` bits, in row-major order.
pub fn close_pairs(hashes: &[u64], labels: &[i64], max_distance: u32) -> Vec<(u32, u32)> {
    let mut by_label: HashMap<i64, Vec<u32>> = HashMap::new();
    for (idx, &label) in labels.iter().enumerate() {
        by_label.entry(label).or_default().push(idx as u32);
    }
    let mut pairs = Vec::new();
    for indices in by_label.values() {
        if indices.len() < 2 {
            continue;
        }
        for (pos, &a) in indices.iter().enumerate() {
            let ha = hashes[a as usize];
            for &b in &indices[pos + 1..] {
                if (ha ^ hashes[b as usize]).count_ones() <= max_distance {
                    pairs.push((a, b));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Split a chain into groups where *every* pair is present in `(same_a, same_b)`.
pub fn complete_linkage(members: &[i64], same_a: &[i64], same_b: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let mut ordered = members.to_vec();
    ordered.sort_unstable();
    let pair_set: HashSet<(i64, i64)> = same_a
        .iter()
        .zip(same_b)
        .map(|(&a, &b)| (a.min(b), a.max(b)))
        .collect();

    let mut flat = Vec::new();
    let mut offsets = vec![0i64];
    let mut taken = vec![false; ordered.len()];
    for start in 0..ordered.len() {
        if taken[start] {
            continue;
        }
        taken[start] = true;
        let mut group = vec![ordered[start]];
        for idx in (start + 1)..ordered.len() {
            if taken[idx] {
                continue;
            }
            let cand = ordered[idx];
            if group
                .iter()
                .all(|&m| pair_set.contains(&(cand.min(m), cand.max(m))))
            {
                taken[idx] = true;
                group.push(cand);
            }
        }
        if group.len() > 1 {
            flat.extend_from_slice(&group);
            offsets.push(flat.len() as i64);
        }
    }
    (flat, offsets)
}

/// Visual diff heatmap: `b` dimmed to grayscale with `block x block` diffs from `a` in red.
pub fn diff_heatmap(a: &Thumb, b: &Thumb, block: usize) -> Vec<u8> {
    let h = b.height;
    let w = b.width;
    let stride = w * 3;
    let a_pixels: Cow<'_, [u8]> = if (a.height, a.width) == (h, w) {
        Cow::Borrowed(&a.pixels)
    } else {
        Cow::Owned(resize_bilinear(&a.pixels, a.height, a.width, h, w))
    };

    let blocks_x = w.div_ceil(block);
    let blocks_y = h.div_ceil(block);
    let block_area = (block * block * 3) as f64;
    let mut heat_blocks = vec![0.0f64; blocks_y * blocks_x];
    heat_blocks
        .par_chunks_mut(blocks_x)
        .enumerate()
        .for_each(|(by, out_row)| {
            let mut sums = vec![0u64; blocks_x];
            for yy in by * block..(by + 1) * block {
                let y = yy.min(h - 1);
                let row_a = &a_pixels[y * stride..(y + 1) * stride];
                let row_b = &b.pixels[y * stride..(y + 1) * stride];
                let edge = sad(&row_a[stride - 3..], &row_b[stride - 3..]);
                for (bx, sum) in sums.iter_mut().enumerate() {
                    let x0 = bx * block;
                    let x1 = (x0 + block).min(w);
                    let inside = sad(&row_a[x0 * 3..x1 * 3], &row_b[x0 * 3..x1 * 3]);
                    *sum += inside + edge * (x0 + block - x1) as u64;
                }
            }
            for (dst, &sum) in out_row.iter_mut().zip(&sums) {
                *dst = sum as f64 / block_area;
            }
        });

    let mut out = vec![0u8; h * stride];
    out.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, out_row)| {
            let b_row = &b.pixels[y * stride..(y + 1) * stride];
            let block_row = &heat_blocks[(y / block) * blocks_x..(y / block + 1) * blocks_x];
            for (x, (px, pb)) in out_row
                .chunks_exact_mut(3)
                .zip(b_row.chunks_exact(3))
                .enumerate()
            {
                let heat = block_row[x / block];
                let mask = ((heat - 6.0) / 30.0).clamp(0.0, 1.0);
                let gray = (f64::from(pb[0]) + f64::from(pb[1]) + f64::from(pb[2])) / 3.0 * 0.55;
                let inv = 1.0 - mask;
                px[0] = (gray * inv + 255.0 * mask).clamp(0.0, 255.0) as u8;
                px[1] = (gray * inv + 40.0 * mask).clamp(0.0, 255.0) as u8;
                px[2] = (gray * inv + 60.0 * mask).clamp(0.0, 255.0) as u8;
            }
        });
    out
}

/// `thumb_diff` for every pair, on all cores of the current rayon pool.
pub fn diff_pairs(thumbs: &[Thumb], pairs: &[(u32, u32)], region: usize) -> Vec<(f64, f64)> {
    pairs
        .par_iter()
        .map(|&(a, b)| thumb_diff(&thumbs[a as usize], &thumbs[b as usize], region))
        .collect()
}
