# MultiBone AI — Phase 1 Existing Project Audit

**Audit Date:** 2026-12-05  
**Repository Root:** `D:\Xray`  
**Git Baseline:** Clean `main` branch synced with `origin/main` (working chest X-ray + report NLP + FastAPI + React + Streamlit prototype preserved untouched).

---

## 1. Existing Frontend Frameworks
1. **React + TypeScript + Tailwind CSS (`frontend/`)**
   - Stack: React `18.3.1`, TypeScript `5.6.3`, Tailwind CSS `4.0.0`, Vite `6.4.6`, Lucide icons, Vitest `2.1.9`.
   - Runtime: Project-local portable Node.js `v22.23.5` at `D:\Xray\.tools\node` (excluded from Git).
   - Pages: `HomePage.tsx`, `UploadXrayPage.tsx`, `UploadReportPage.tsx`, `ResultsPage.tsx`, `HistoryPage.tsx`.
   - Components: `DropzoneCard.tsx`, `XRayViewer.tsx`, `ReportTextViewer.tsx`, `DisclaimerBanner.tsx`.
2. **Streamlit Deployment (`streamlit_app.py` + `.streamlit/config.toml`)**
   - Standalone Streamlit `1.68.0` UI directly calling the Python imaging and report NLP pipelines.
   - Verified with `tests/test_streamlit_app.py` (`AppTest`, passing).

---

## 2. Existing Backend Architecture (`backend/app/`)
- Framework: **FastAPI `0.165.0`** + **Uvicorn `0.55.0`** (`backend/app/main.py`).
- Modular layout:
  - `backend/app/api/routes.py` — API routing, bounded upload streaming, ephemeral `TemporaryDirectory`, threadpool execution.
  - `backend/app/core/` — `config.py` (Pydantic settings), `exceptions.py`, `logging.py` (PHI-free operational logging).
  - `backend/app/services/imaging/` — Protected chest X-ray pipeline (`loader.py`, `quality.py`, `inference.py`, `pipeline.py`).
  - `backend/app/services/report_analysis/` — Independent radiology report pipeline (`extractor.py`, `nlp.py`, `pipeline.py`).
  - `backend/app/models/`, `backend/app/schemas/`, `backend/app/database/`.

---

## 3. Existing Chest Model Architecture
- **Model:** TorchXRayVision `DenseNet` (`xrv.models.DenseNet(weights="densenet121-res224-all")`), 1-channel `224×224` DenseNet-121.
- **Output Labels (`18` canonical `model.pathologies`):**
  `Atelectasis`, `Consolidation`, `Infiltration`, `Pneumothorax`, `Edema`, `Emphysema`, `Fibrosis`, `Effusion`, `Pneumonia`, `Pleural_Thickening`, `Cardiomegaly`, `Nodule`, `Mass`, `Hernia`, `Lung Lesion`, `Fracture`, `Lung Opacity`, `Enlarged Cardiomediastinum`.
- **Output Mapping:** Built-in `torch.sigmoid` followed by `op_norm(out, self.op_threshs)` centered at `0.50` (uncalibrated scores).

---

## 4. Existing Pretrained Weights
- Location: `D:\Xray\ml\checkpoints\nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt` (`27.07 MB`).
- Excluded from Git via `.gitignore` (`ml/checkpoints/*.pt`).

---

## 5. Existing Image Preprocessing (`backend/app/services/imaging/`)
- `loader.py`: Validates `.dcm`, `.png`, `.jpg`, `.jpeg`; checks DICOM `Modality`, `BodyPartExamined`, `ViewPosition`, `PatientAge`; applies `RescaleSlope`/`RescaleIntercept`, `WindowCenter`/`WindowWidth` (or min-max scaling), and `MONOCHROME1` inversion (`255.0 - arr`).
- `quality.py`: Checks resolution (`>=128px` hard, `>=224px` recommended), aspect ratio (`0.5–2.0`), dynamic range, std intensity, clipping ratios, and Laplacian variance sharpness.
- `inference.py`: Chest-specific `xrv.datasets.normalize(..., maxval=255.0, reshape=True)` (`[-1024, 1024]`), `XRayCenterCrop()`, `XRayResizer(224)`.
- **Protection Policy:** This chest-specific preprocessing remains untouched; new skeletal models will use separate task-specific preprocessing in `backend/app/services/multibone/preprocessing.py`.

---

## 6. Existing Inference Functions
- `backend.app.services.imaging.inference.ChestXRayModelService.predict()`
- `backend.app.services.imaging.pipeline.analyze_xray_bytes()`
- `backend.app.services.report_analysis.pipeline.analyze_report_bytes()`

---

## 7. Existing APIs
- `GET /api/health`
- `POST /api/analyze/xray`
- `POST /api/analyze/report`
- `GET /api/history`

All existing endpoints and response contracts will remain backward-compatible.

---

## 8. Existing Database
- **SQLAlchemy `2.1.9`** + **psycopg `3.3.9`** targeting PostgreSQL (`DATABASE_URL`).
- Table: `analysis_records` storing strictly de-identified UUID, UTC timestamp, pipeline, input format, SHA-256 hash, overall status, model/method, latency, and JSON summary (no PHI, no filenames, no images, no raw report text).
- Local PostgreSQL 18.6 CLI is installed, though `:5432` was not running during inspection; the backend handles disconnection gracefully.

---

## 9. Existing Python Dependencies (`D:\Xray\.venv`)
- Python `3.13.0` (isolated `.venv`)
- Key installed libraries: `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `torchxrayvision==1.5.7`, `pydicom==3.0.2`, `opencv-python-headless==5.1.0.95`, `pillow==13.0.0`, `scikit-image==0.26.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `pymupdf==2.2`, `rapidocr==3.10.0`, `onnxruntime==1.32.0`, `fastapi==0.165.0`, `sqlalchemy==2.1.9`, `psycopg==3.3.9`, `streamlit==1.68.0`, `pytest==9.2.0`.
- **New dependency note for MultiBone AI:** `monai` (optional for medical transforms; check Python 3.13 wheel availability before installing) and `torchvision.models.detection` (already installed for Faster R-CNN fracture detection).

---

## 10. Current Hardware & Compute Availability
| Resource | Observed Value |
| --- | --- |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`, 64-bit) |
| System RAM | `15.68 GB` total (`4.27 GB` available during audit) |
| GPU / VRAM | `Intel(R) Iris(R) Xe Graphics` (integrated, shared RAM; **no dedicated NVIDIA VRAM**) |
| CUDA Availability | `False` (`torch==2.15.0+cpu`) |
| Free Disk (`D:\`) | `383.64 GB` free |

**Compute Impact:** Local CPU execution is suitable for single-image inference, unit/integration testing, and small smoke runs. Full multi-epoch training on large datasets (e.g., MURA ~40.5k images, GRAZPEDWRI-DX ~20.3k images) should be executed on a **cloud GPU** (e.g., T4/L4/A10G) using the reproducible `ml/multibone/` training scripts, then loading the resulting validated checkpoints locally.
