# XRay Intelligence — AI-Powered Chest X-Ray & Radiology Report Analysis

> **Research & Educational Prototype Disclaimer**
> XRay Intelligence is a research and educational prototype. It does **not** provide clinical-grade accuracy, autonomous diagnosis, or medical advice. Outputs from pretrained models are uncalibrated neural network scores and must never substitute for interpretation by a qualified radiologist.

---

## System Overview

XRay Intelligence implements two independent AI pipelines alongside an offline training/evaluation framework:

1. **Chest X-Ray Image Analysis (`backend/app/services/imaging/`)**
   - Restricted to **adult frontal chest radiographs (`PA`/`AP`)** in DICOM (`.dcm`), PNG, or JPEG formats.
   - Handles DICOM `RescaleSlope`/`RescaleIntercept`, `WindowCenter`/`WindowWidth`, and `MONOCHROME1` inversion.
   - Performs automated image quality diagnostics (resolution, aspect ratio, contrast/dynamic range, pixel clipping, sharpness) and triggers `inconclusive_abstained` on failed quality or out-of-scope DICOM headers (`CT`/`MR`/lateral/pediatric).
   - Runs pretrained **TorchXRayVision `densenet121-res224-all`** across its **18 documented labels** (`Atelectasis`, `Consolidation`, `Infiltration`, `Pneumothorax`, `Edema`, `Emphysema`, `Fibrosis`, `Effusion`, `Pneumonia`, `Pleural_Thickening`, `Cardiomegaly`, `Nodule`, `Mass`, `Hernia`, `Lung Lesion`, `Fracture`, `Lung Opacity`, `Enlarged Cardiomediastinum`).

2. **Radiology Report Analysis (`backend/app/services/report_analysis/`)**
   - Extracts digital PDF text via **PyMuPDF (`pymupdf`)**.
   - Applies **RapidOCR** (PaddleOCR PP-OCRv4 ONNX models) to scanned PDFs and JPG/PNG report photos.
   - Enforces an OCR reliability gate (`ocr_min_mean_confidence`, `ocr_min_char_count`, alphanumeric ratio) and halts extraction if unreadable.
   - Detects sections (`Clinical History`, `Comparison`, `Technique`, `Findings`, `Impression`, `Recommendations`), classifies medical terms (`present`, `absent_negated`, `uncertain`) with NegEx-style clause scoping, preserves exact verbatim `source_sentence` references, extracts explicit follow-up recommendations, and builds a grounded plain-language summary.

3. **Offline ML Training & Evaluation (`ml/`)**
   - Supports authorized local copies of **CheXpert / CheXpert Plus**, **VinDr-CXR**, and **MIMIC-CXR**.
   - Patient-level `GroupShuffleSplit` (zero patient leakage), class imbalance `pos_weight`, masked `BCEWithLogitsLoss`, checkpointing, JSONL logs, and evaluation (`AUROC`, `AUPRC`, `Sensitivity`, `Specificity`, `Precision`, `F1`, `Brier Score`, `ECE`).

4. **FastAPI Backend (`backend/app/`) & PostgreSQL History**
   - `GET /api/health`, `POST /api/analyze/xray`, `POST /api/analyze/report`, `GET /api/history`.
   - Processes uploads ephemerally via temporary directories and stores only de-identified metadata + SHA-256 hashes (no PHI, no filenames, no raw report text, no retained images).

5. **React + TypeScript + Tailwind CSS Dashboard (`frontend/`)**
   - Home dashboard, X-Ray upload & viewport, Report upload & interactive source-sentence text viewer, Limitations/Uncertainty panels, and De-identified History view.

---

## Windows PowerShell Setup

### 1. Python Virtual Environment & Dependencies

```powershell
cd D:\Xray
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch CPU build (use CUDA index if you have an NVIDIA GPU)
uv pip install --python .\.venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

Copy the environment template and inspect your environment:

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe scripts\inspect_env.py
```

### 2. PostgreSQL Database (Optional for De-Identified History)

Ensure PostgreSQL 18 is running on `localhost:5432`, create the database, and verify `DATABASE_URL` in `.env`:

```powershell
createdb -U postgres xray_intelligence
```

If PostgreSQL is not running, the backend still operates normally for image/report analysis and reports `"connected": false` in `/api/health`.

### 3. Run the FastAPI Backend

```powershell
cd D:\Xray
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

API docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run the React Frontend

If Node.js is installed globally, use `npm`; otherwise use the project-local portable Node.js in `D:\Xray\.tools\node`:

```powershell
$env:PATH = "D:\Xray\.tools\node;$env:PATH"
cd D:\Xray\frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173` in your browser (Vite proxies `/api` requests to `http://127.0.0.1:8000`).

### 5. Run with Streamlit (Local or Streamlit Community Cloud)

Run the standalone Streamlit workbench locally:

```powershell
cd D:\Xray
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

For **Streamlit Community Cloud**, connect this repository with:
- **Main file path:** `streamlit_app.py`
- **Dependencies:** root `requirements.txt` (includes `streamlit>=1.41.0` and `torchxrayvision>=1.5.7`)
- **Config:** `.streamlit/config.toml`

---

## CLI & Offline Training Usage

For **Cloud GPU training (Google Colab T4/L4 or Kaggle GPU)** of MultiBone AI models (**FracAtlas**, **MURA**, **GRAZPEDWRI-DX**, and the **Anatomy Classifier**), open [notebooks/multibone_cloud_gpu_training.ipynb](notebooks/multibone_cloud_gpu_training.ipynb), export `multibone_checkpoints.zip`, and extract it into `D:\Xray\ml\checkpoints\`.

Run single-image inference from PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_xray_inference.py path\to\chest_frontal.dcm
```

Run offline training/evaluation on an authorized local dataset (e.g., CheXpert):

```powershell
.\.venv\Scripts\python.exe -m ml.training.train `
  --dataset chexpert `
  --manifest-csv D:\datasets\CheXpert-v1.0-small\train.csv `
  --images-root D:\datasets `
  --output-dir ml\checkpoints\chexpert_run `
  --epochs 5
```

---

## Running Automated Tests

Backend, real model inference, OCR/PDF NLP, FastAPI API, and ML training unit tests:

```powershell
cd D:\Xray
.\.venv\Scripts\python.exe -m pytest -v
```

Frontend TypeScript build and upload flow tests:

```powershell
$env:PATH = "D:\Xray\.tools\node;$env:PATH"
cd D:\Xray\frontend
npm.cmd run build
npm.cmd test
```

See [docs/architecture.md](docs/architecture.md) and [docs/evaluation_report.md](docs/evaluation_report.md) for architecture details, verified checks, and clinical/technical limitations.
