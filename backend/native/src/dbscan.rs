//! Precomputed-distance DBSCAN matching `sklearn.cluster.DBSCAN(metric="precomputed")`.

use rayon::prelude::*;

use crate::optics::DistValue;

/// Cluster labels (-1 = noise) for an `n` x `n` row-major distance matrix.
pub fn dbscan_labels<T: DistValue>(dist: &[T], n: usize, eps: f64, min_samples: usize) -> Vec<i64> {
    if n == 0 {
        return Vec::new();
    }
    let neighbors: Vec<Vec<usize>> = dist
        .par_chunks_exact(n)
        .map(|row| {
            row.iter()
                .enumerate()
                .filter_map(|(j, v)| (v.as_f64() <= eps).then_some(j))
                .collect()
        })
        .collect();
    let is_core: Vec<bool> = neighbors
        .iter()
        .map(|list| list.len() >= min_samples)
        .collect();

    let mut labels = vec![-1i64; n];
    let mut label_num = 0i64;
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if labels[start] != -1 || !is_core[start] {
            continue;
        }
        let mut i = start;
        loop {
            if labels[i] == -1 {
                labels[i] = label_num;
                if is_core[i] {
                    for &neigh in &neighbors[i] {
                        if labels[neigh] == -1 {
                            stack.push(neigh);
                        }
                    }
                }
            }
            match stack.pop() {
                Some(next) => i = next,
                None => break,
            }
        }
        label_num += 1;
    }
    labels
}
