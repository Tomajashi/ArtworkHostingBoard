//! `board_native`: the artwork board's CPU-bound loops in Rust.
//!
//! Only work that Python itself was the bottleneck for lives here. Model inference (ONNX
//! Runtime), image decoding (Pillow, libvips) and hashing (OpenSSL) were native already.
//! Every function releases the GIL and has a pure-Python twin in `app/` that produces the
//! same result and is used when this module is not installed (see `app/native.py`).

use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};

use numpy::ndarray::{Array3, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

mod dbscan;
mod dedup;
mod gc;
mod optics;
mod preprocess;
mod resize;

use dedup::Thumb;

type Ints<'py> = Bound<'py, PyArray1<i64>>;
type Floats<'py> = Bound<'py, PyArray1<f64>>;

type PoolSlot = Option<(usize, Arc<rayon::ThreadPool>)>;
static POOL: OnceLock<Mutex<PoolSlot>> = OnceLock::new();

/// Run `work` on `threads` rayon threads (0 = the shared pool, one thread per core).
fn in_pool<R: Send>(threads: usize, work: impl FnOnce() -> R + Send) -> PyResult<R> {
    if threads == 0 {
        return Ok(work());
    }
    let slot = POOL.get_or_init(|| Mutex::new(None));
    let pool = {
        let mut guard = slot
            .lock()
            .map_err(|exc| PyRuntimeError::new_err(exc.to_string()))?;
        match &*guard {
            Some((n, existing)) if *n == threads => Arc::clone(existing),
            _ => {
                let built = Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .map_err(|exc| PyRuntimeError::new_err(exc.to_string()))?,
                );
                *guard = Some((threads, Arc::clone(&built)));
                built
            }
        }
    };
    Ok(pool.install(work))
}

fn thumb<'a>(array: &'a PyReadonlyArray3<'_, u8>) -> PyResult<Thumb<'a>> {
    let shape = array.shape();
    if shape[2] != 3 || shape[0] == 0 || shape[1] == 0 {
        return Err(PyValueError::new_err(format!(
            "expected a non-empty (height, width, 3) uint8 array, got {shape:?}"
        )));
    }
    let pixels = match array.as_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(array.as_array().iter().copied().collect()),
    };
    Ok(Thumb {
        pixels,
        height: shape[0],
        width: shape[1],
    })
}

fn borrow_1d<'a, T: numpy::Element + Copy>(arr: &'a PyReadonlyArray1<'_, T>) -> Cow<'a, [T]> {
    match arr.as_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn check_region(region: usize) -> PyResult<()> {
    if region == 0 {
        return Err(PyValueError::new_err("region must be at least 1"));
    }
    if region
        .checked_mul(region)
        .and_then(|v| v.checked_mul(3))
        .is_none()
    {
        return Err(PyValueError::new_err("region size overflows"));
    }
    Ok(())
}

/// near_duplicate_groups(ids, hashes, max_distance, max_bucket=5000) -> (members, offsets)
///
/// Groups of ids whose 64-bit hashes are within `max_distance` bits, flattened: group `i`
/// is `members[offsets[i]:offsets[i + 1]]`.
#[pyfunction]
#[pyo3(signature = (ids, hashes, max_distance, max_bucket=5000))]
fn near_duplicate_groups<'py>(
    py: Python<'py>,
    ids: PyReadonlyArray1<'py, i64>,
    hashes: PyReadonlyArray1<'py, u64>,
    max_distance: u32,
    max_bucket: usize,
) -> PyResult<(Ints<'py>, Ints<'py>)> {
    let ids = borrow_1d(&ids);
    let hashes = borrow_1d(&hashes);
    if ids.len() != hashes.len() {
        return Err(PyValueError::new_err("ids and hashes differ in length"));
    }
    if max_distance > 63 {
        return Err(PyValueError::new_err("max_distance must be below 64"));
    }
    if ids.len() > u32::MAX as usize {
        return Err(PyValueError::new_err("too many hashes"));
    }
    let (members, offsets) =
        py.allow_threads(|| dedup::near_duplicate_groups(&ids, &hashes, max_distance, max_bucket));
    Ok((members.into_pyarray(py), offsets.into_pyarray(py)))
}

/// verify_pairs(thumbs, hashes, labels, max_distance, region=16, threads=0)
///     -> (a, b, mean, worst)
///
/// Compares every pair of thumbnails that share a label and whose hashes are within
/// `max_distance` bits. `a`/`b` index into `thumbs` (a < b, row-major order); `mean` and
/// `worst` are the mean difference and the worst `region` px block on the 0-255 scale.
#[pyfunction]
#[pyo3(signature = (thumbs, hashes, labels, max_distance, region=16, threads=0))]
fn verify_pairs<'py>(
    py: Python<'py>,
    thumbs: Vec<PyReadonlyArray3<'py, u8>>,
    hashes: PyReadonlyArray1<'py, u64>,
    labels: PyReadonlyArray1<'py, i64>,
    max_distance: u32,
    region: usize,
    threads: usize,
) -> PyResult<(Ints<'py>, Ints<'py>, Floats<'py>, Floats<'py>)> {
    check_region(region)?;
    let hashes = borrow_1d(&hashes);
    let labels = borrow_1d(&labels);
    if hashes.len() != thumbs.len() || labels.len() != thumbs.len() {
        return Err(PyValueError::new_err(
            "thumbs, hashes and labels differ in length",
        ));
    }
    let decoded = thumbs.iter().map(thumb).collect::<PyResult<Vec<_>>>()?;
    let (pairs, stats) = py.allow_threads(|| {
        let pairs = dedup::close_pairs(&hashes, &labels, max_distance);
        let stats = in_pool(threads, || dedup::diff_pairs(&decoded, &pairs, region));
        (pairs, stats)
    });
    let stats = stats?;
    let a: Vec<i64> = pairs.iter().map(|p| i64::from(p.0)).collect();
    let b: Vec<i64> = pairs.iter().map(|p| i64::from(p.1)).collect();
    let mean: Vec<f64> = stats.iter().map(|s| s.0).collect();
    let worst: Vec<f64> = stats.iter().map(|s| s.1).collect();
    Ok((
        a.into_pyarray(py),
        b.into_pyarray(py),
        mean.into_pyarray(py),
        worst.into_pyarray(py),
    ))
}

/// region_diff(a, b, region=16) -> (mean, worst)
///
/// One pair of RGB thumbnails; `b` is resized to `a`'s size first when they differ.
#[pyfunction]
#[pyo3(signature = (a, b, region=16))]
fn region_diff(
    py: Python<'_>,
    a: PyReadonlyArray3<'_, u8>,
    b: PyReadonlyArray3<'_, u8>,
    region: usize,
) -> PyResult<(f64, f64)> {
    check_region(region)?;
    let (a, b) = (thumb(&a)?, thumb(&b)?);
    Ok(py.allow_threads(|| dedup::thumb_diff(&a, &b, region)))
}

/// complete_linkage(members, same_a, same_b) -> (flat_members, offsets)
#[pyfunction]
fn complete_linkage<'py>(
    py: Python<'py>,
    members: PyReadonlyArray1<'py, i64>,
    same_a: PyReadonlyArray1<'py, i64>,
    same_b: PyReadonlyArray1<'py, i64>,
) -> PyResult<(Ints<'py>, Ints<'py>)> {
    let members = borrow_1d(&members);
    let same_a = borrow_1d(&same_a);
    let same_b = borrow_1d(&same_b);
    if same_a.len() != same_b.len() {
        return Err(PyValueError::new_err("same_a and same_b differ in length"));
    }
    let (flat, offsets) = py.allow_threads(|| dedup::complete_linkage(&members, &same_a, &same_b));
    Ok((flat.into_pyarray(py), offsets.into_pyarray(py)))
}

/// diff_heatmap(a, b, block=8) -> RGB uint8 array
#[pyfunction]
#[pyo3(signature = (a, b, block=8, threads=0))]
fn diff_heatmap<'py>(
    py: Python<'py>,
    a: PyReadonlyArray3<'py, u8>,
    b: PyReadonlyArray3<'py, u8>,
    block: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    check_region(block)?;
    let (a, b) = (thumb(&a)?, thumb(&b)?);
    let out = py.allow_threads(|| in_pool(threads, || dedup::diff_heatmap(&a, &b, block)))?;
    let arr = Array3::from_shape_vec((b.height, b.width, 3), out)
        .map_err(|exc| PyRuntimeError::new_err(exc.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// resize_bilinear(image, height, width) -> image
///
/// `PIL.Image.resize((width, height), BILINEAR)` for an RGB uint8 array, bit for bit.
#[pyfunction]
fn resize_bilinear<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    height: usize,
    width: usize,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    if height == 0 || width == 0 {
        return Err(PyValueError::new_err("height and width must be positive"));
    }
    if height
        .checked_mul(width)
        .and_then(|v| v.checked_mul(3))
        .is_none()
    {
        return Err(PyValueError::new_err("output image size overflows"));
    }
    let src = thumb(&image)?;
    let out = py.allow_threads(|| {
        resize::resize_bilinear(&src.pixels, src.height, src.width, height, width)
    });
    let out = Array3::from_shape_vec((height, width, 3), out)
        .map_err(|exc| PyRuntimeError::new_err(exc.to_string()))?;
    Ok(out.into_pyarray(py))
}

fn validate_distance_matrix<'a, T: optics::DistValue + numpy::Element>(
    py: Python<'_>,
    dist: &'a PyReadonlyArray2<'_, T>,
    min_samples: usize,
    min_cluster_size: usize,
) -> PyResult<(usize, Cow<'a, [T]>)> {
    let shape = dist.shape();
    let n = shape[0];
    if n == 0 || shape[1] != n {
        return Err(PyValueError::new_err(format!(
            "expected a square distance matrix, got {shape:?}"
        )));
    }
    if min_samples < 1 || min_samples > n {
        return Err(PyValueError::new_err(format!(
            "min_samples must be between 1 and the number of samples ({n}), got {min_samples}"
        )));
    }
    if min_cluster_size < 1 || min_cluster_size > n {
        return Err(PyValueError::new_err(format!(
            "min_cluster_size must be between 1 and the number of samples ({n}), \
             got {min_cluster_size}"
        )));
    }
    let matrix: Cow<[T]> = match dist.as_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(dist.as_array().iter().copied().collect()),
    };
    let has_bad = py.allow_threads(|| {
        matrix.par_iter().any(|v| {
            let d = v.as_f64();
            !d.is_finite() || d < 0.0
        })
    });
    if has_bad {
        return Err(PyValueError::new_err(
            "distances must be finite and non-negative",
        ));
    }
    Ok((n, matrix))
}

/// optics(dist, min_samples, max_eps, min_cluster_size, xi=0.05, threads=0) -> labels
///
/// scikit-learn's `OPTICS(metric="precomputed", cluster_method="xi").fit_predict(dist)`.
#[pyfunction]
#[pyo3(name = "optics", signature = (dist, min_samples, max_eps, min_cluster_size, xi=0.05, threads=0))]
fn optics_py<'py>(
    py: Python<'py>,
    dist: PyReadonlyArray2<'py, f64>,
    min_samples: usize,
    max_eps: f64,
    min_cluster_size: usize,
    xi: f64,
    threads: usize,
) -> PyResult<Ints<'py>> {
    if min_samples < 2 || min_cluster_size < 2 {
        return Err(PyValueError::new_err(
            "min_samples and min_cluster_size must be at least 2",
        ));
    }
    if !(xi > 0.0 && xi < 1.0) || max_eps.is_nan() || max_eps < 0.0 {
        return Err(PyValueError::new_err(
            "xi must be strictly within (0, 1) and max_eps non-negative",
        ));
    }
    let (n, matrix) = validate_distance_matrix(py, &dist, min_samples, min_cluster_size)?;
    let labels = py.allow_threads(|| {
        in_pool(threads, || {
            optics::optics_labels(&matrix, n, min_samples, max_eps, min_cluster_size, xi)
        })
    })?;
    Ok(labels.into_pyarray(py))
}

/// optics_f32(dist, min_samples, max_eps, min_cluster_size, xi=0.05, threads=0) -> labels
#[pyfunction]
#[pyo3(signature = (dist, min_samples, max_eps, min_cluster_size, xi=0.05, threads=0))]
fn optics_f32<'py>(
    py: Python<'py>,
    dist: PyReadonlyArray2<'py, f32>,
    min_samples: usize,
    max_eps: f64,
    min_cluster_size: usize,
    xi: f64,
    threads: usize,
) -> PyResult<Ints<'py>> {
    if min_samples < 2 || min_cluster_size < 2 {
        return Err(PyValueError::new_err(
            "min_samples and min_cluster_size must be at least 2",
        ));
    }
    if !(xi > 0.0 && xi < 1.0) || max_eps.is_nan() || max_eps < 0.0 {
        return Err(PyValueError::new_err(
            "xi must be strictly within (0, 1) and max_eps non-negative",
        ));
    }
    let (n, matrix) = validate_distance_matrix(py, &dist, min_samples, min_cluster_size)?;
    let labels = py.allow_threads(|| {
        in_pool(threads, || {
            optics::optics_labels(&matrix, n, min_samples, max_eps, min_cluster_size, xi)
        })
    })?;
    Ok(labels.into_pyarray(py))
}

/// dbscan_f32(dist, eps, min_samples, threads=0) -> labels
#[pyfunction]
#[pyo3(signature = (dist, eps, min_samples, threads=0))]
fn dbscan_f32<'py>(
    py: Python<'py>,
    dist: PyReadonlyArray2<'py, f32>,
    eps: f64,
    min_samples: usize,
    threads: usize,
) -> PyResult<Ints<'py>> {
    if eps.is_nan() || eps < 0.0 {
        return Err(PyValueError::new_err("eps must be non-negative"));
    }
    let (n, matrix) = validate_distance_matrix(py, &dist, min_samples, 1)?;
    let labels = py.allow_threads(|| {
        in_pool(threads, || {
            dbscan::dbscan_labels(&matrix, n, eps, min_samples)
        })
    })?;
    Ok(labels.into_pyarray(py))
}

/// dbscan_f64(dist, eps, min_samples, threads=0) -> labels
#[pyfunction]
#[pyo3(signature = (dist, eps, min_samples, threads=0))]
fn dbscan_f64<'py>(
    py: Python<'py>,
    dist: PyReadonlyArray2<'py, f64>,
    eps: f64,
    min_samples: usize,
    threads: usize,
) -> PyResult<Ints<'py>> {
    if eps.is_nan() || eps < 0.0 {
        return Err(PyValueError::new_err("eps must be non-negative"));
    }
    let (n, matrix) = validate_distance_matrix(py, &dist, min_samples, 1)?;
    let labels = py.allow_threads(|| {
        in_pool(threads, || {
            dbscan::dbscan_labels(&matrix, n, eps, min_samples)
        })
    })?;
    Ok(labels.into_pyarray(py))
}

/// symmetrize_distance_f32(dist): in-place `(d + d.T) * 0.5`, clip >= 0, zero diagonal.
#[pyfunction]
fn symmetrize_distance_f32(py: Python<'_>, mut dist: PyReadwriteArray2<'_, f32>) -> PyResult<()> {
    let shape = dist.shape().to_vec();
    let n = shape[0];
    if n == 0 || shape[1] != n {
        return Err(PyValueError::new_err(format!(
            "expected a non-empty square matrix, got {shape:?}"
        )));
    }
    let slice = dist
        .as_slice_mut()
        .map_err(|exc| PyValueError::new_err(format!("matrix must be contiguous: {exc}")))?;
    py.allow_threads(|| optics::symmetrize_distance_f32(slice, n));
    Ok(())
}

/// letterbox_nchw(image, imgsz, pad_value=114) -> (tensor, scale, pad_x, pad_y)
#[pyfunction]
#[pyo3(signature = (image, imgsz, pad_value=114))]
fn letterbox_nchw<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    imgsz: usize,
    pad_value: u8,
) -> PyResult<(Bound<'py, PyArray4<f32>>, f64, usize, usize)> {
    if imgsz == 0 {
        return Err(PyValueError::new_err("imgsz must be positive"));
    }
    if imgsz
        .checked_mul(imgsz)
        .and_then(|v| v.checked_mul(3))
        .is_none()
    {
        return Err(PyValueError::new_err("imgsz tensor size overflows"));
    }
    let src = thumb(&image)?;
    let (data, scale, pad_x, pad_y) = py.allow_threads(|| {
        preprocess::letterbox_nchw(&src.pixels, src.height, src.width, imgsz, pad_value)
    });
    let tensor = Array4::from_shape_vec((1, 3, imgsz, imgsz), data)
        .map_err(|exc| PyRuntimeError::new_err(exc.to_string()))?;
    Ok((tensor.into_pyarray(py), scale, pad_x, pad_y))
}

/// ccip_preprocess(image, size, mean, std) -> CHW float32 array (3, size, size)
#[pyfunction]
fn ccip_preprocess<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
    size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if size == 0 {
        return Err(PyValueError::new_err("size must be positive"));
    }
    if size
        .checked_mul(size)
        .and_then(|v| v.checked_mul(3))
        .is_none()
    {
        return Err(PyValueError::new_err("size tensor size overflows"));
    }
    if mean.iter().any(|v| !v.is_finite()) || std.iter().any(|&v| !v.is_finite() || v == 0.0) {
        return Err(PyValueError::new_err(
            "mean and std must be finite and std must be non-zero",
        ));
    }
    let src = thumb(&image)?;
    let data = py.allow_threads(|| {
        preprocess::ccip_preprocess(&src.pixels, src.height, src.width, size, mean, std)
    });
    let tensor = Array3::from_shape_vec((3, size, size), data)
        .map_err(|exc| PyRuntimeError::new_err(exc.to_string()))?;
    Ok(tensor.into_pyarray(py))
}

type GcCounts = (u64, u64, u64, u64, u64, u64, u64, u64, u64);

/// gc_sweep(...) -> (thumbs_removed, previews_evicted, crops_removed, temp_removed,
///                   empty_dirs_removed, bytes_freed, thumbs_bytes, crops_bytes, cache_bytes)
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    thumb_dir,
    crop_dir,
    cache_dir,
    all_image_ids,
    trashed_only_ids,
    prune_missing_ids,
    live_detection_ids,
    allowed_crop_sizes,
    thumb_size,
    preview_size,
    preview_cache_max_mb,
    temp_max_age_secs,
    now_ts,
    dry_run=false,
    threads=0,
))]
fn gc_sweep(
    py: Python<'_>,
    thumb_dir: &str,
    crop_dir: &str,
    cache_dir: &str,
    all_image_ids: PyReadonlyArray1<'_, i64>,
    trashed_only_ids: PyReadonlyArray1<'_, i64>,
    prune_missing_ids: PyReadonlyArray1<'_, i64>,
    live_detection_ids: PyReadonlyArray1<'_, i64>,
    allowed_crop_sizes: PyReadonlyArray1<'_, i64>,
    thumb_size: i64,
    preview_size: i64,
    preview_cache_max_mb: i64,
    temp_max_age_secs: f64,
    now_ts: f64,
    dry_run: bool,
    threads: usize,
) -> PyResult<GcCounts> {
    let all_ids = borrow_1d(&all_image_ids);
    let trashed_ids = borrow_1d(&trashed_only_ids);
    let missing_ids = borrow_1d(&prune_missing_ids);
    let det_ids = borrow_1d(&live_detection_ids);
    let crop_sizes = borrow_1d(&allowed_crop_sizes);
    let res = py.allow_threads(|| {
        in_pool(threads, || {
            gc::gc_sweep(
                thumb_dir,
                crop_dir,
                cache_dir,
                &all_ids,
                &trashed_ids,
                &missing_ids,
                &det_ids,
                &crop_sizes,
                thumb_size,
                preview_size,
                preview_cache_max_mb,
                temp_max_age_secs,
                now_ts,
                dry_run,
            )
        })
    })?;
    Ok((
        res.thumbs_removed,
        res.previews_evicted,
        res.crops_removed,
        res.temp_removed,
        res.empty_dirs_removed,
        res.bytes_freed,
        res.thumbs_bytes,
        res.crops_bytes,
        res.cache_bytes,
    ))
}

#[pyclass(frozen)]
struct NativeMatch {
    groups: Vec<Option<String>>,
}

#[pymethods]
impl NativeMatch {
    #[pyo3(signature = (idx=0))]
    fn group(&self, idx: usize) -> PyResult<Option<String>> {
        self.groups
            .get(idx)
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("no such group"))
    }
}

/// Linear-time regex compiled with the Rust `regex` crate (immune to ReDoS).
#[pyclass(frozen)]
struct NativeRegex {
    rx: regex::Regex,
}

#[pymethods]
impl NativeRegex {
    #[new]
    fn new(pattern: &str) -> PyResult<Self> {
        let rx = regex::RegexBuilder::new(pattern)
            .size_limit(1 << 20)
            .dfa_size_limit(1 << 20)
            .build()
            .map_err(|exc| PyValueError::new_err(exc.to_string()))?;
        Ok(Self { rx })
    }

    fn search(&self, py: Python<'_>, text: &str) -> Option<NativeMatch> {
        py.allow_threads(|| {
            let caps = self.rx.captures(text)?;
            let groups = (0..caps.len())
                .map(|i| caps.get(i).map(|m| m.as_str().to_owned()))
                .collect();
            Some(NativeMatch { groups })
        })
    }
}

#[pymodule]
fn board_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_class::<NativeRegex>()?;
    module.add_class::<NativeMatch>()?;
    module.add_function(wrap_pyfunction!(near_duplicate_groups, module)?)?;
    module.add_function(wrap_pyfunction!(verify_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(region_diff, module)?)?;
    module.add_function(wrap_pyfunction!(complete_linkage, module)?)?;
    module.add_function(wrap_pyfunction!(diff_heatmap, module)?)?;
    module.add_function(wrap_pyfunction!(resize_bilinear, module)?)?;
    module.add_function(wrap_pyfunction!(optics_py, module)?)?;
    module.add_function(wrap_pyfunction!(optics_f32, module)?)?;
    module.add_function(wrap_pyfunction!(dbscan_f32, module)?)?;
    module.add_function(wrap_pyfunction!(dbscan_f64, module)?)?;
    module.add_function(wrap_pyfunction!(symmetrize_distance_f32, module)?)?;
    module.add_function(wrap_pyfunction!(letterbox_nchw, module)?)?;
    module.add_function(wrap_pyfunction!(ccip_preprocess, module)?)?;
    module.add_function(wrap_pyfunction!(gc_sweep, module)?)?;
    Ok(())
}
