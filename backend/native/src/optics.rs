//! OPTICS on a precomputed distance matrix with xi cluster extraction.
//!
//! A port of scikit-learn 1.5's `OPTICS(metric="precomputed", cluster_method="xi")`
//! (`sklearn/cluster/_optics.py`, BSD-3-Clause) that returns the same labels: the same
//! rounding of reachabilities, the same tie-breaking and the same extraction rules.
//! scikit-learn runs the ordering loop in Python, one numpy call per point.

use rayon::prelude::*;

pub trait DistValue: Copy + Sync {
    fn as_f64(self) -> f64;
}

impl DistValue for f64 {
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self
    }
}

impl DistValue for f32 {
    #[inline(always)]
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}

/// In-place symmetrize + clip `>= 0` + zero diagonal on a row-major `n x n` `f32` matrix.
///
/// Preserves `NaN` (matching NumPy `np.clip`) so downstream validation catches corrupt
/// embeddings instead of silently collapsing them to `0.0`. Tiled for cache locality.
pub fn symmetrize_distance_f32(dist: &mut [f32], n: usize) {
    const TILE: usize = 64;
    for bi in (0..n).step_by(TILE) {
        let i_end = (bi + TILE).min(n);
        for i in bi..i_end {
            dist[i * n + i] = 0.0;
            for j in (i + 1)..i_end {
                let a = dist[i * n + j];
                let b = dist[j * n + i];
                let avg = (a + b) * 0.5;
                let v = if avg < 0.0 { 0.0 } else { avg };
                dist[i * n + j] = v;
                dist[j * n + i] = v;
            }
        }
        for bj in ((bi + TILE)..n).step_by(TILE) {
            let j_end = (bj + TILE).min(n);
            for i in bi..i_end {
                for j in bj..j_end {
                    let a = dist[i * n + j];
                    let b = dist[j * n + i];
                    let avg = (a + b) * 0.5;
                    let v = if avg < 0.0 { 0.0 } else { avg };
                    dist[i * n + j] = v;
                    dist[j * n + i] = v;
                }
            }
        }
    }
}

/// `np.around(value, decimals=15)`.
#[inline]
fn round15(value: f64) -> f64 {
    (value * 1e15).round_ties_even() / 1e15
}

struct Graph {
    ordering: Vec<usize>,
    reachability: Vec<f64>,
    predecessor: Vec<i64>,
}

fn optics_graph<T: DistValue>(dist: &[T], n: usize, min_samples: usize, max_eps: f64) -> Graph {
    // core distance: distance to the min_samples-th nearest point, the point itself included
    let core: Vec<f64> = dist
        .par_chunks_exact(n)
        .map(|row| {
            let mut sorted: Vec<f64> = row.iter().map(|v| v.as_f64()).collect();
            let (_, kth, _) = sorted.select_nth_unstable_by(min_samples - 1, f64::total_cmp);
            let kth = *kth;
            round15(if kth > max_eps { f64::INFINITY } else { kth })
        })
        .collect();

    let mut reachability = vec![f64::INFINITY; n];
    let mut predecessor = vec![-1i64; n];
    let mut processed = vec![false; n];
    let mut ordering = Vec::with_capacity(n);
    for _ in 0..n {
        // the unprocessed point with the smallest reachability; the first one on ties
        let mut point = usize::MAX;
        let mut best = f64::INFINITY;
        for i in 0..n {
            if !processed[i] && (point == usize::MAX || reachability[i] < best) {
                point = i;
                best = reachability[i];
            }
        }
        processed[point] = true;
        ordering.push(point);
        let core_distance = core[point];
        if core_distance.is_infinite() {
            continue;
        }
        let row = &dist[point * n..(point + 1) * n];
        for j in 0..n {
            let d = row[j].as_f64();
            if processed[j] || d > max_eps {
                continue;
            }
            let reach = round15(d.max(core_distance));
            if reach < reachability[j] {
                reachability[j] = reach;
                predecessor[j] = point as i64;
            }
        }
    }
    Graph {
        ordering,
        reachability,
        predecessor,
    }
}

/// A steep downward area (section 4.3.2 of the OPTICS paper).
struct SteepDown {
    start: usize,
    end: usize,
    mib: f64,
}

fn extend_region(steep: &[bool], xward: &[bool], start: usize, min_samples: usize) -> usize {
    let mut non_xward = 0;
    let mut end = start;
    for index in start..steep.len() {
        if steep[index] {
            non_xward = 0;
            end = index;
        } else if !xward[index] {
            // neither steep nor going the other way: tolerated up to min_samples times
            non_xward += 1;
            if non_xward > min_samples {
                break;
            }
        } else {
            return end;
        }
    }
    end
}

fn filter_sdas(sdas: &mut Vec<SteepDown>, mib: f64, xi_complement: f64, plot: &[f64]) {
    if mib.is_infinite() {
        sdas.clear();
        return;
    }
    sdas.retain(|sda| mib <= plot[sda.start] * xi_complement);
    for sda in sdas.iter_mut() {
        sda.mib = sda.mib.max(mib);
    }
}

fn correct_predecessor(
    plot: &[f64],
    predecessor_plot: &[i64],
    ordering: &[usize],
    start: usize,
    mut end: usize,
) -> Option<(usize, usize)> {
    while start < end {
        if plot[start] > plot[end] {
            return Some((start, end));
        }
        let wanted = predecessor_plot[end];
        if ordering[start..end].iter().any(|&p| p as i64 == wanted) {
            return Some((start, end));
        }
        end -= 1;
    }
    None
}

/// Clusters as inclusive (start, end) positions in the ordering.
fn xi_clusters(
    graph: &Graph,
    xi: f64,
    min_samples: usize,
    min_cluster_size: usize,
) -> Vec<(usize, usize)> {
    let n = graph.ordering.len();
    let mut plot: Vec<f64> = graph
        .ordering
        .iter()
        .map(|&p| graph.reachability[p])
        .collect();
    plot.push(f64::INFINITY);
    let predecessor_plot: Vec<i64> = graph
        .ordering
        .iter()
        .map(|&p| graph.predecessor[p])
        .collect();

    let xi_complement = 1.0 - xi;
    let mut steep_upward = vec![false; n];
    let mut steep_downward = vec![false; n];
    let mut downward = vec![false; n];
    let mut upward = vec![false; n];
    for i in 0..n {
        let ratio = plot[i] / plot[i + 1]; // NaN (inf / inf) compares false everywhere
        steep_upward[i] = ratio <= xi_complement;
        steep_downward[i] = ratio >= 1.0 / xi_complement;
        downward[i] = ratio > 1.0;
        upward[i] = ratio < 1.0;
    }

    let mut sdas: Vec<SteepDown> = Vec::new();
    let mut clusters = Vec::new();
    let mut index = 0;
    let mut mib = 0.0f64; // maximum in between
    for steep_index in 0..n {
        if !(steep_upward[steep_index] || steep_downward[steep_index]) || steep_index < index {
            continue;
        }
        let between = plot[index..=steep_index]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        mib = mib.max(between);
        filter_sdas(&mut sdas, mib, xi_complement, &plot);

        if steep_downward[steep_index] {
            let end = extend_region(&steep_downward, &upward, steep_index, min_samples);
            sdas.push(SteepDown {
                start: steep_index,
                end,
                mib: 0.0,
            });
            index = end + 1;
            mib = plot[index];
            continue;
        }

        let u_start = steep_index;
        let u_end = extend_region(&steep_upward, &downward, u_start, min_samples);
        index = u_end + 1;
        mib = plot[index];
        let mut found = Vec::new();
        for sda in &sdas {
            let mut c_start = sda.start;
            let mut c_end = u_end;
            if plot[c_end + 1] * xi_complement < sda.mib {
                continue;
            }
            let d_max = plot[sda.start];
            if d_max * xi_complement >= plot[c_end + 1] {
                while plot[c_start + 1] > plot[c_end + 1] && c_start < sda.end {
                    c_start += 1;
                }
            } else if plot[c_end + 1] * xi_complement >= d_max {
                while c_end > u_start && plot[c_end - 1] > d_max {
                    c_end -= 1;
                }
            }
            let Some((c_start, c_end)) =
                correct_predecessor(&plot, &predecessor_plot, &graph.ordering, c_start, c_end)
            else {
                continue;
            };
            if c_end - c_start + 1 < min_cluster_size || c_start > sda.end || c_end < u_start {
                continue;
            }
            found.push((c_start, c_end));
        }
        found.reverse();
        clusters.extend(found);
    }
    clusters
}

/// Cluster labels (-1 = noise) for the points of a row-major `n` x `n` distance matrix.
pub fn optics_labels<T: DistValue>(
    dist: &[T],
    n: usize,
    min_samples: usize,
    max_eps: f64,
    min_cluster_size: usize,
    xi: f64,
) -> Vec<i64> {
    let graph = optics_graph(dist, n, min_samples, max_eps);
    let clusters = xi_clusters(&graph, xi, min_samples, min_cluster_size);
    // clusters come smallest first; a larger one that contains a labelled one is skipped
    let mut by_position = vec![-1i64; n];
    let mut label = 0;
    for (start, end) in clusters {
        if by_position[start..=end].iter().all(|&l| l == -1) {
            by_position[start..=end].fill(label);
            label += 1;
        }
    }
    let mut labels = vec![-1i64; n];
    for (position, &point) in graph.ordering.iter().enumerate() {
        labels[point] = by_position[position];
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetrize_preserves_nan_and_matches_tiled() {
        let n = 131;
        let mut mat = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                mat[i * n + j] = ((i * 17 + j * 31) % 100) as f32 / 100.0 - 0.1;
            }
        }
        mat[3 * n + 70] = f32::NAN;
        let mut naive = mat.clone();
        for i in 0..n {
            naive[i * n + i] = 0.0;
            for j in (i + 1)..n {
                let avg = (naive[i * n + j] + naive[j * n + i]) * 0.5;
                let v = if avg < 0.0 { 0.0 } else { avg };
                naive[i * n + j] = v;
                naive[j * n + i] = v;
            }
        }
        symmetrize_distance_f32(&mut mat, n);
        assert!(mat[3 * n + 70].is_nan());
        assert!(mat[70 * n + 3].is_nan());
        for (a, b) in mat.iter().zip(naive.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert_eq!(a, b);
            }
        }
    }
}
