# Model and dependency license notes

This project does not redistribute model weights. Model files are downloaded at runtime or
provided by the operator under `/models`; verify the license terms for the exact checkpoint
and intended use before enabling downloads.

| Component | Source / declared license | Notes |
| --- | --- | --- |
| WD14 v3 tagger | SmilingWolf model cards, Apache-2.0 | Attribution and upstream terms apply. |
| CCIP ONNX models | deepghs/ccip_onnx, OpenRAIL-family terms | Review the model card and use restrictions for the selected checkpoint. |
| Anime person detector | deepghs/anime_person_detection; upstream declares AGPL-3.0 for the YOLOv8-derived model | Confirm obligations for your deployment and any redistribution. |
| ONNX Runtime | MIT | GPU runtime is an optional image build. |
| Pillow / Pillow-HEIF | HPND / Apache-2.0 | Used for decoding and thumbnailing. |
| scikit-learn / SciPy | BSD-3-Clause / BSD-3-Clause | Used by clustering and numerical routines. |

The table is an implementation note, not legal advice. Check upstream license files/model
cards before using or redistributing weights, especially detector weights.
