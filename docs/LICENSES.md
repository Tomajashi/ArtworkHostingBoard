# Model and dependency license notes

This project does not redistribute model weights. They are downloaded at first use from
Hugging Face (`ALLOW_MODEL_DOWNLOAD=true`) or provided by the operator under `/models`.
Licences below are what the upstream model cards / package metadata declared when checked
(October 2026); re-check before redistributing anything.

| Component | Source | Declared licence | Notes |
| --- | --- | --- | --- |
| WD14 v3 taggers (`wd-eva02-large-tagger-v3`, `wd-swinv2-tagger-v3`) | SmilingWolf on Hugging Face | Apache-2.0 | Attribution applies. |
| WD 1.4 MOAT tagger v2 | SmilingWolf | Apache-2.0 | Optional, lower quality. |
| CCIP (`ccip-caformer-*`) | `deepghs/ccip_onnx`, trained by 7eu7d7 | OpenRAIL | OpenRAIL carries **use-based restrictions**; read the model card. |
| Anime person detector (`person_detect_v1.x`) | `deepghs/anime_person_detection` | MIT (model card) | Trained with Ultralytics YOLOv8, whose code is AGPL-3.0. This app only runs the ONNX export with its own decoder; it does not ship Ultralytics code. |
| dghs-imgutils | PyPI `dghs-imgutils` | MIT | *Optional* backend (`pip install .[imgutils]`); not installed in the Docker image. |
| ONNX Runtime (CPU / GPU / OpenVINO) | Microsoft | MIT | GPU builds pull NVIDIA CUDA/cuDNN wheels under NVIDIA's licence. |
| pgvector | pgvector | PostgreSQL licence | Database image `pgvector/pgvector`. |
| Pillow / pillow-heif / pyvips / libvips | — | HPND / BSD-3 / MIT / LGPL-2.1 | Decoding and thumbnails. |
| scikit-learn / SciPy / NumPy | — | BSD-3-Clause | Clustering and numerics. `backend/native/src/optics.rs` is a port of scikit-learn's OPTICS. |
| PyO3 / rust-numpy / rayon | crates.io | MIT or Apache-2.0 / BSD-2-Clause / MIT or Apache-2.0 | Compiled into the `board_native` wheel. |
| FastAPI / SQLAlchemy / Alembic | — | MIT | API and persistence. |
| React / TanStack Query & Virtual | — | MIT | Frontend. |

The table is an implementation note, not legal advice.
