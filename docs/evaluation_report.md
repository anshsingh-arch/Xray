# XRay Intelligence — Evaluation Report & Known Limitations

> **Honest Reporting Statement:** This report documents only behaviors, checks, and measurements directly executed and observed in this workspace. Neither fine-tuning nor clinical benchmark evaluation on CheXpert, VinDr-CXR, or MIMIC-CXR has been executed here because no authorized clinical dataset is present in `ml/datasets/raw/`. Accordingly, **no clinical AUROC, AUPRC, sensitivity, specificity, or calibration scores are claimed for clinical patient populations.**

---

## 1. Environment & Execution Hardware Observed

| Component | Observed Value |
| --- | --- |
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`, 64-bit) |
| Python Virtual Environment | `D:\Xray\.venv\Scripts\python.exe` (CPython `3.13.0`) |
| GPU / Accelerator | `Intel(R) Iris(R) Xe Graphics` (no NVIDIA CUDA GPU; CPU execution) |
| PyTorch & TorchVision | `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu` |
| TorchXRayVision | `1.5.7` (`densenet121-res224-all`, cached in `ml/checkpoints/`) |
| Report Extraction & OCR | `PyMuPDF 2.2` (`pymupdf`), `RapidOCR 3.10.0` + `onnxruntime 1.32.0` |
| Backend & DB Drivers | `FastAPI 0.165.0`, `SQLAlchemy 2.1.9`, `psycopg 3.3.9` |
| Frontend Runtime | Portable Node.js `v22.23.5` (`D:\Xray\.tools\node`), React 18, TypeScript 5, Tailwind CSS v4, Vite 6 |

---

## 2. Verified Capabilities & Measured Test Scope

### 2.1 Chest X-Ray Imaging Pipeline (`tests/test_imaging_pipeline.py`)
- **Supported formats verified:** PNG, JPEG, and DICOM (`.dcm`) single-frame pixel decoding.
- **DICOM pixel math verified:** `RescaleSlope`, `RescaleIntercept`, `WindowCenter`/`WindowWidth`, and `PhotometricInterpretation == "MONOCHROME1"` inversion (verified against equivalent `MONOCHROME2` arrays within `1e-3`).
- **Scope & quality gating verified:**
  - Rejects empty files, malformed images, unsupported extensions (`.pdf` sent to image loader), CT modality DICOMs, and non-chest `BodyPartExamined` (`KNEE`) DICOMs.
  - Triggers `inconclusive_abstained` on flat low-contrast arrays, low-resolution (`64x64`) images, and `ViewPosition == "LATERAL"` DICOMs without emitting misleading pathology predictions.
- **Real pretrained model execution verified:** Loaded `densenet121-res224-all` (~28.4 MB weights) in `eval()` mode under `torch.no_grad()` and verified finite `[0, 1]` scores across all **18 documented labels** (`Atelectasis`, `Consolidation`, `Infiltration`, `Pneumothorax`, `Edema`, `Emphysema`, `Fibrosis`, `Effusion`, `Pneumonia`, `Pleural_Thickening`, `Cardiomegaly`, `Nodule`, `Mass`, `Hernia`, `Lung Lesion`, `Fracture`, `Lung Opacity`, `Enlarged Cardiomediastinum`).
  - *Note:* Synthetic arrays were used solely for structural tensor/pipeline verification and do not constitute clinical validation.

### 2.2 Radiology Report Extraction & NLP Pipeline (`tests/test_report_pipeline.py`)
- **Digital PDFs (`PyMuPDF`):** Verified section detection (`Clinical History`, `Findings`, `Impression`), present vs. negated vs. uncertain classification, verbatim `source_sentence` preservation, and explicit follow-up recommendation extraction.
- **Contrastive clause negation:** Verified NegEx-style scoping on mixed clauses (e.g., `"No pleural effusion or pneumothorax, but moderate pulmonary edema is present"`).
- **Real OCR (`RapidOCR` PP-OCRv4 ONNX):** Verified end-to-end OCR text recovery on both PNG report images and scanned image-only PDFs rendered at 220 DPI.
- **OCR failure handling:** Verified blank/unreadable images fail the reliability gate (`reliability_status == "unreliable_ocr"`) and return zero fabricated findings or recommendations.

### 2.3 FastAPI Backend & De-Identified History (`tests/test_api.py`)
- Verified `GET /api/health`, `POST /api/analyze/xray`, `POST /api/analyze/report`, and `GET /api/history` via FastAPI `TestClient`.
- Verified `400` on corrupted images, `422` on out-of-scope CT DICOMs, and confirmed persisted history rows contain SHA-256 content hashes and de-identified summaries with zero uploaded filenames or report prose.

### 2.4 ML Training & Evaluation Pipeline (`tests/test_ml_pipeline.py`)
- Verified manifest validation, patient-level `GroupShuffleSplit` with zero patient overlap across train/val/test, class imbalance `pos_weight` computation, and metric computation (`AUROC`, `AUPRC`, `sensitivity`, `specificity`, `precision`, `F1`, `Brier score`, `ECE`) on synthetic binary label/probability arrays.
- **Unverified on real data:** Full multi-epoch training on CheXpert, VinDr-CXR, or MIMIC-CXR has not been run due to absence of local authorized datasets.

### 2.5 Frontend Build & Upload Flow (`frontend/src/__tests__/UploadFlow.test.tsx`)
- Verified TypeScript strict compilation (`tsc -b`) + Vite production bundle (`vite build`).
- Verified React upload workflows for both X-Ray (`PNG`) and Report (`PDF`) forms using Vitest + Testing Library with mocked `fetch` responses.

---

## 3. Known Limitations & Clinical Safety Constraints

1. **Uncalibrated Model Outputs:** TorchXRayVision `op_norm` scores normalize raw sigmoid outputs around each label's operating threshold (`0.50`). They are **not** calibrated clinical probabilities and must never be treated as diagnostic certainty.
2. **Restricted Anatomical & Projection Scope:** Designed only for adult frontal (`PA`/`AP`) chest radiographs. Non-DICOM PNG/JPEG uploads lack DICOM `ViewPosition`/`Modality`/`PatientAge` headers, so out-of-scope PNG/JPEG uploads (e.g., lateral views or non-chest images) cannot be automatically filtered by metadata.
3. **No Localization Proof:** No Grad-CAM heatmaps are presented as diagnostic proof.
4. **Deterministic Report NLP Limits:** Rule/regex + NegEx clause scoping handles common chest radiology phrasing cleanly, but rare abbreviations, complex multi-sentence coreference, or heavily distorted scans can still produce misses or require human verification.
5. **Local PostgreSQL Service:** In the workspace environment inspection, `pg_isready` reported `:5432 - no response`. Until a local PostgreSQL database is started and initialized (see `README.md`), `/api/health` reports PostgreSQL disconnected and `/api/history` gracefully returns an empty de-identified list.
6. **CPU Execution Latency:** Without an NVIDIA CUDA GPU, DenseNet121 inference and RapidOCR run on CPU.
