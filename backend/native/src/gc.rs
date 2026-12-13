//! Parallel shard directory walker for cache garbage collection (`app/pipeline/gc.py`).
//!
//! Mirrors Python `_sweep_thumbs`, `_sweep_crops`, `_sweep_cache`, and `_prune_empty_subdirs`
//! while executing across shard directories on `rayon` without Python regex/Path allocation or
//! boxed `set[int]` overhead.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rayon::prelude::*;

#[derive(Default)]
pub struct GcSweepStats {
    pub thumbs_removed: u64,
    pub previews_evicted: u64,
    pub crops_removed: u64,
    pub temp_removed: u64,
    pub empty_dirs_removed: u64,
    pub bytes_freed: u64,
    pub thumbs_bytes: u64,
    pub crops_bytes: u64,
    pub cache_bytes: u64,
}

#[inline]
fn is_stale_temp(name: &str, mtime_secs: f64, now_ts: f64, temp_max_age_secs: f64) -> bool {
    if name == "session.key" || name == "worker.heartbeat" {
        return false;
    }
    if !(name.ends_with(".tmp") || name.ends_with(".part")) {
        return false;
    }
    (now_ts - mtime_secs) >= temp_max_age_secs
}

#[inline]
fn parse_id_size(name: &str) -> Option<(i64, i64)> {
    let stem = name.strip_suffix(".jpg")?;
    let (a, b) = stem.split_once('_')?;
    if a.is_empty()
        || b.is_empty()
        || !a.bytes().all(|c| c.is_ascii_digit())
        || !b.bytes().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    Some((a.parse().ok()?, b.parse().ok()?))
}

#[inline]
fn parse_crop_id_size(name: &str) -> Option<(i64, i64, i64)> {
    let stem = name.strip_suffix(".jpg")?;
    let mut parts = stem.split('_');
    let a = parts.next()?;
    let b = parts.next()?;
    let c = parts.next()?;
    if parts.next().is_some()
        || a.is_empty()
        || b.is_empty()
        || c.is_empty()
        || !a.bytes().all(|ch| ch.is_ascii_digit())
        || !b.bytes().all(|ch| ch.is_ascii_digit())
        || !c.bytes().all(|ch| ch.is_ascii_digit())
    {
        return None;
    }
    Some((a.parse().ok()?, b.parse().ok()?, c.parse().ok()?))
}

#[inline]
fn mtime_secs(meta: &fs::Metadata) -> f64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs_f64())
}

#[inline]
fn remove_file(path: &Path, dry_run: bool, removed_paths: &mut HashSet<PathBuf>) -> bool {
    if dry_run {
        removed_paths.insert(path.to_path_buf());
        return true;
    }
    fs::remove_file(path).is_ok()
}

fn ensure_sorted(ids: &[i64]) -> Cow<'_, [i64]> {
    if ids.windows(2).all(|w| w[0] <= w[1]) {
        Cow::Borrowed(ids)
    } else {
        let mut owned = ids.to_vec();
        owned.sort_unstable();
        Cow::Owned(owned)
    }
}

fn collect_files(root: &Path) -> (Vec<PathBuf>, Vec<(PathBuf, fs::Metadata)>) {
    let mut direct_files = Vec::new();
    let mut subdirs = Vec::new();
    let Ok(entries) = fs::read_dir(root) else {
        return (subdirs, direct_files);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            subdirs.push(path);
        } else if meta.is_file() {
            direct_files.push((path, meta));
        }
    }
    (subdirs, direct_files)
}

fn walk_subtree(dir: &Path, out: &mut Vec<(PathBuf, fs::Metadata)>) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                out.push((path, meta));
            }
        }
    }
}

fn prune_empty_subtree(dir: &Path, dry_run: bool, removed_paths: &HashSet<PathBuf>) -> u64 {
    // Iterative post-order traversal avoids stack overflow on deeply nested directories.
    let mut stack: Vec<(PathBuf, bool)> = vec![(dir.to_path_buf(), false)];
    let mut removed_dirs: HashSet<PathBuf> = HashSet::new();
    let mut removed_count = 0u64;

    while let Some((cur, visited)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        if !visited {
            stack.push((cur.clone(), true));
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.file_type().is_symlink() && meta.is_dir() {
                    stack.push((path, false));
                }
            }
            continue;
        }
        let mut has_remaining = false;
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.file_type().is_symlink() && meta.is_dir() {
                if !removed_dirs.contains(&path) {
                    has_remaining = true;
                    break;
                }
            } else if !dry_run || !removed_paths.contains(&path) {
                has_remaining = true;
                break;
            }
        }
        if !has_remaining && (dry_run || fs::remove_dir(&cur).is_ok()) {
            if dry_run {
                removed_dirs.insert(cur);
            }
            removed_count += 1;
        }
    }
    removed_count
}

fn prune_empty_subdirs(root: &Path, dry_run: bool, removed_paths: &HashSet<PathBuf>) -> u64 {
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    let subdirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            fs::symlink_metadata(p)
                .map(|m| !m.file_type().is_symlink() && m.is_dir())
                .unwrap_or(false)
        })
        .collect();
    subdirs
        .par_iter()
        .map(|dir| prune_empty_subtree(dir, dry_run, removed_paths))
        .sum()
}

struct ThumbChunkResult {
    thumbs_removed: u64,
    temp_removed: u64,
    bytes_freed: u64,
    thumbs_bytes: u64,
    previews: Vec<(f64, u64, PathBuf)>,
    removed_paths: HashSet<PathBuf>,
}

#[allow(clippy::too_many_arguments)]
fn sweep_thumb_files(
    files: Vec<(PathBuf, fs::Metadata)>,
    all_image_ids: &[i64],
    trashed_only_ids: &[i64],
    prune_missing_ids: &[i64],
    thumb_size: i64,
    preview_size: i64,
    track_previews: bool,
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
) -> ThumbChunkResult {
    let mut res = ThumbChunkResult {
        thumbs_removed: 0,
        temp_removed: 0,
        bytes_freed: 0,
        thumbs_bytes: 0,
        previews: Vec::new(),
        removed_paths: HashSet::new(),
    };
    for (path, meta) in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let mtime = mtime_secs(&meta);
        let size_bytes = meta.len();
        if is_stale_temp(name, mtime, now_ts, temp_max_age_secs) {
            if remove_file(&path, dry_run, &mut res.removed_paths) {
                res.temp_removed += 1;
                res.bytes_freed += size_bytes;
            }
            continue;
        }
        let Some((image_id, size)) = parse_id_size(name) else {
            continue;
        };
        let is_live = all_image_ids.binary_search(&image_id).is_ok();
        let is_pruned_missing = prune_missing_ids.binary_search(&image_id).is_ok();
        let valid_size = size == thumb_size || size == preview_size;
        let is_trashed_non_grid =
            size != thumb_size && trashed_only_ids.binary_search(&image_id).is_ok();
        if !is_live || is_pruned_missing || !valid_size || is_trashed_non_grid {
            if remove_file(&path, dry_run, &mut res.removed_paths) {
                res.thumbs_removed += 1;
                res.bytes_freed += size_bytes;
            }
            continue;
        }
        res.thumbs_bytes += size_bytes;
        if track_previews && size == preview_size {
            res.previews.push((mtime, size_bytes, path));
        }
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn sweep_thumbs(
    root: &Path,
    stats: &mut GcSweepStats,
    all_image_ids: &[i64],
    trashed_only_ids: &[i64],
    prune_missing_ids: &[i64],
    thumb_size: i64,
    preview_size: i64,
    preview_cache_max_mb: i64,
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
) {
    if !root.is_dir() {
        return;
    }
    let track_previews = preview_cache_max_mb > 0 && preview_size != thumb_size;
    let (subdirs, direct_files) = collect_files(root);
    let mut results: Vec<ThumbChunkResult> = subdirs
        .par_iter()
        .map(|dir| {
            let mut files = Vec::new();
            walk_subtree(dir, &mut files);
            sweep_thumb_files(
                files,
                all_image_ids,
                trashed_only_ids,
                prune_missing_ids,
                thumb_size,
                preview_size,
                track_previews,
                temp_max_age_secs,
                now_ts,
                dry_run,
            )
        })
        .collect();
    if !direct_files.is_empty() {
        results.push(sweep_thumb_files(
            direct_files,
            all_image_ids,
            trashed_only_ids,
            prune_missing_ids,
            thumb_size,
            preview_size,
            track_previews,
            temp_max_age_secs,
            now_ts,
            dry_run,
        ));
    }

    let mut preview_candidates = Vec::new();
    let mut removed_paths = HashSet::new();
    for chunk in results {
        stats.thumbs_removed += chunk.thumbs_removed;
        stats.temp_removed += chunk.temp_removed;
        stats.bytes_freed += chunk.bytes_freed;
        stats.thumbs_bytes += chunk.thumbs_bytes;
        preview_candidates.extend(chunk.previews);
        removed_paths.extend(chunk.removed_paths);
    }

    if track_previews && !preview_candidates.is_empty() {
        let limit_bytes = (preview_cache_max_mb as u64) * 1024 * 1024;
        let mut total_preview: u64 = preview_candidates.iter().map(|(_, sz, _)| *sz).sum();
        if total_preview > limit_bytes {
            preview_candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
            for (_mtime, sz, path) in preview_candidates {
                if total_preview <= limit_bytes {
                    break;
                }
                if remove_file(&path, dry_run, &mut removed_paths) {
                    total_preview -= sz;
                    stats.thumbs_bytes = stats.thumbs_bytes.saturating_sub(sz);
                    stats.previews_evicted += 1;
                    stats.bytes_freed += sz;
                }
            }
        }
    }

    stats.empty_dirs_removed += prune_empty_subdirs(root, dry_run, &removed_paths);
}

struct CropChunkResult {
    crops_removed: u64,
    temp_removed: u64,
    bytes_freed: u64,
    crops_bytes: u64,
    removed_paths: HashSet<PathBuf>,
}

fn sweep_crop_files(
    files: Vec<(PathBuf, fs::Metadata)>,
    live_detection_ids: &[i64],
    allowed_crop_sizes: &[i64],
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
) -> CropChunkResult {
    let mut res = CropChunkResult {
        crops_removed: 0,
        temp_removed: 0,
        bytes_freed: 0,
        crops_bytes: 0,
        removed_paths: HashSet::new(),
    };
    for (path, meta) in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let mtime = mtime_secs(&meta);
        let size_bytes = meta.len();
        if is_stale_temp(name, mtime, now_ts, temp_max_age_secs) {
            if remove_file(&path, dry_run, &mut res.removed_paths) {
                res.temp_removed += 1;
                res.bytes_freed += size_bytes;
            }
            continue;
        }
        if let Some((_image_id, detection_id, size)) = parse_crop_id_size(name) {
            if live_detection_ids.binary_search(&detection_id).is_err()
                || allowed_crop_sizes.binary_search(&size).is_err()
            {
                if remove_file(&path, dry_run, &mut res.removed_paths) {
                    res.crops_removed += 1;
                    res.bytes_freed += size_bytes;
                }
                continue;
            }
            res.crops_bytes += size_bytes;
            continue;
        }
        if parse_id_size(name).is_some() {
            if remove_file(&path, dry_run, &mut res.removed_paths) {
                res.crops_removed += 1;
                res.bytes_freed += size_bytes;
            }
            continue;
        }
    }
    res
}

fn sweep_crops(
    root: &Path,
    stats: &mut GcSweepStats,
    live_detection_ids: &[i64],
    allowed_crop_sizes: &[i64],
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
) {
    if !root.is_dir() {
        return;
    }
    let (subdirs, direct_files) = collect_files(root);
    let mut results: Vec<CropChunkResult> = subdirs
        .par_iter()
        .map(|dir| {
            let mut files = Vec::new();
            walk_subtree(dir, &mut files);
            sweep_crop_files(
                files,
                live_detection_ids,
                allowed_crop_sizes,
                temp_max_age_secs,
                now_ts,
                dry_run,
            )
        })
        .collect();
    if !direct_files.is_empty() {
        results.push(sweep_crop_files(
            direct_files,
            live_detection_ids,
            allowed_crop_sizes,
            temp_max_age_secs,
            now_ts,
            dry_run,
        ));
    }

    let mut removed_paths = HashSet::new();
    for chunk in results {
        stats.crops_removed += chunk.crops_removed;
        stats.temp_removed += chunk.temp_removed;
        stats.bytes_freed += chunk.bytes_freed;
        stats.crops_bytes += chunk.crops_bytes;
        removed_paths.extend(chunk.removed_paths);
    }
    stats.empty_dirs_removed += prune_empty_subdirs(root, dry_run, &removed_paths);
}

fn sweep_cache(
    root: &Path,
    stats: &mut GcSweepStats,
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
) {
    if !root.is_dir() {
        return;
    }
    let mut files = Vec::new();
    walk_subtree(root, &mut files);
    let mut removed_paths = HashSet::new();
    for (path, meta) in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let mtime = mtime_secs(&meta);
        let size_bytes = meta.len();
        if is_stale_temp(name, mtime, now_ts, temp_max_age_secs) {
            if remove_file(&path, dry_run, &mut removed_paths) {
                stats.temp_removed += 1;
                stats.bytes_freed += size_bytes;
            }
            continue;
        }
        stats.cache_bytes += size_bytes;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gc_sweep(
    thumb_dir: &str,
    crop_dir: &str,
    cache_dir: &str,
    all_image_ids: &[i64],
    trashed_only_ids: &[i64],
    prune_missing_ids: &[i64],
    live_detection_ids: &[i64],
    allowed_crop_sizes: &[i64],
    thumb_size: i64,
    preview_size: i64,
    preview_cache_max_mb: i64,
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
) -> GcSweepStats {
    let all_image_ids = ensure_sorted(all_image_ids);
    let trashed_only_ids = ensure_sorted(trashed_only_ids);
    let prune_missing_ids = ensure_sorted(prune_missing_ids);
    let live_detection_ids = ensure_sorted(live_detection_ids);
    let allowed_crop_sizes = ensure_sorted(allowed_crop_sizes);
    let mut stats = GcSweepStats::default();
    sweep_thumbs(
        Path::new(thumb_dir),
        &mut stats,
        &all_image_ids,
        &trashed_only_ids,
        &prune_missing_ids,
        thumb_size,
        preview_size,
        preview_cache_max_mb,
        temp_max_age_secs,
        now_ts,
        dry_run,
    );
    sweep_crops(
        Path::new(crop_dir),
        &mut stats,
        &live_detection_ids,
        &allowed_crop_sizes,
        temp_max_age_secs,
        now_ts,
        dry_run,
    );
    sweep_cache(
        Path::new(cache_dir),
        &mut stats,
        temp_max_age_secs,
        now_ts,
        dry_run,
    );
    stats
}
