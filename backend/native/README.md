# board_native

The artwork board's CPU-bound loops in Rust, as a Python extension module (PyO3, abi3).
`app/native.py` is the only place that imports it, and every function has a pure-Python
twin that gives the same result, so the app also runs without it.

| Function | Stands in for | Why |
| --- | --- | --- |
| `near_duplicate_groups` | `pipeline/dedup.py` (numpy + a Python union-find) | one pass per pHash band, no per-pair Python |
| `verify_pairs`, `region_diff` | `region_diff_arrays`: numpy on two 256 px thumbnails, ~1 ms a pair on one core | every pair of a batch on all cores |
| `resize_bilinear` | Pillow's `resize(BILINEAR)`, bit for bit | thumbnails of different sizes are compared without leaving Rust |
| `optics` | scikit-learn's `OPTICS(metric="precomputed")`, same labels | scikit-learn walks the points in a Python loop |

Model inference (ONNX Runtime), decoding and thumbnails (Pillow, libvips, FFmpeg) and
hashing (OpenSSL) were native code already and are not touched.

## Build

The Docker image builds and installs the wheel in its `native` stage. By hand, with
[rustup](https://rustup.rs) installed (the compiler version comes from `rust-toolchain.toml`):

```bash
pip install maturin==1.7.8
maturin develop --release -m backend/native/Cargo.toml   # into the active virtualenv
```

`board worker` logs `native=board_native <version>` at start-up when it is in use.
`NATIVE_ACCEL=false` switches back to the Python versions.

## Check

```bash
cd backend/native && cargo fmt --check && cargo clippy --release --locked -- -D warnings
cd backend && pytest tests/test_native.py   # Rust against Pillow, numpy and scikit-learn
```
