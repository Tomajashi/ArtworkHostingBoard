//! Near-duplicate detection: pHash candidate grouping and thumbnail verification.
//!
//! Same results as the pure-Python versions in `app/pipeline/dedup.py`, which stay as the
//! reference and the fallback.

use std::borrow::Cow;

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
    let stride = w * 3;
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
    (
        total as f64 / (3 * h * w) as f64,
        worst as f64 / (3 * region * region) as f64,
    )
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
    let mut pairs = Vec::new();
    for a in 0..hashes.len() {
        for b in a + 1..hashes.len() {
            if labels[a] == labels[b] && (hashes[a] ^ hashes[b]).count_ones() <= max_distance {
                pairs.push((a as u32, b as u32));
            }
        }
    }
    pairs
}

/// `thumb_diff` for every pair, on all cores of the current rayon pool.
pub fn diff_pairs(thumbs: &[Thumb], pairs: &[(u32, u32)], region: usize) -> Vec<(f64, f64)> {
    pairs
        .par_iter()
        .map(|&(a, b)| thumb_diff(&thumbs[a as usize], &thumbs[b as usize], region))
        .collect()
}
