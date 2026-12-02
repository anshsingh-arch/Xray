# XRay Intelligence — System Architecture

## 1. Scope and Clinical Safety Boundaries

**Research and Educational Prototype Only.**
- **Supported image scope:** Adult frontal chest radiographs (`PA` / `AP` projection) in DICOM (`.dcm`), PNG, or JPEG formats. Lateral radiographs, non-chest anatomy, CT, MRI, and pediatric studies are out of scope and must be flagged or rejected where detectable.
- **No autonomous diagnosis:** Model outputs are uncalibrated neural network scores (`[0, 1]` via model output mapping), **not** clinically calibrated probabilities and **not** confirmed diagnoses.
- **No fabricated findings:** Imaging findings come exclusively from the pretrained TorchXRayVision `densenet121-res224-all` checkpoint outputs (`model.pathologies`). Report findings come exclusively from deterministic PDF/OCR extraction and rule/NLP-based negation/uncertainty parsing anchored to exact source sentences.
- **No PHI retention:** Uploaded images and reports are processed in ephemeral temporary directories and deleted immediately after inference. PostgreSQL stores only de-identified technical metadata and summary records.

---

## 2. Modular Architecture

```text
xray-intelligence/
├── backend/app/
│   ├── api/                      # FastAPI route handlers (health, xray, report, history)
│   ├── core/                     # Settings, logging (PHI-redacted), exception types
│   ├── services/
│   │   ├── imaging/              # DICOM/image loading, quality checks, XRV inference
│   │   └── report_analysis/      # PyMuPDF text extraction, OCR, sectioning, medical NLP
│   ├── models/                   # SQLAlchemy ORM models (de-identified records)
│   ├── schemas/                  # Pydantic v2 request/response contracts
│   └── database/                 # Engine, session lifecycle, migrations
├── ml/
│   ├── datasets/                 # Dataset loaders & validation (CheXpert, VinDr-CXR, MIMIC-CXR)
│   ├── preprocessing/            # Patient-level splitting, transforms, quality checks
│   ├── training/                 # Multi-label BCE/ASL training loop, imbalance handling
│   ├── evaluation/               # AUROC, AUPRC, sensitivity, specificity, calibration (ECE/Brier)
│   └── checkpoints/              # External weights directory (excluded from git)
├── frontend/                     # React + TypeScript + Tailwind CSS medical dashboard
├── tests/                        # Unit and integration tests (real model inference + API + UI)
└── docs/                         # Architecture, evaluation report, limitations
```

---

## 3. Pipeline 1: Chest X-Ray Image Analysis

1. **Ingestion & Validation (`backend/app/services/imaging/loader.py`)**
   - Validates extension, magic bytes/headers, and maximum upload size.
   - **DICOM handling (`pydicom`):**
     - Validates `Modality` (`DX`/`CR` expected; rejects CT/MR/US/etc. when present).
     - Inspects `BodyPartExamined` / `ViewPosition` when present to warn/abstain on non-chest or lateral projections.
     - Applies `RescaleSlope` and `RescaleIntercept` when present.
     - Handles `PhotometricInterpretation == "MONOCHROME1"` by inverting pixel intensity so air is dark and dense tissue is bright, matching `MONOCHROME2`.
     - Applies DICOM `WindowCenter` / `WindowWidth` (or robust percentile normalization when absent) before mapping to TorchXRayVision's `[-1024, 1024]` input range.
   - **PNG/JPEG handling:** Converts RGB/RGBA to single-channel grayscale luminance and normalizes with `xrv.datasets.normalize(img, maxval=255)`.
2. **Image Quality Assessment (`backend/app/services/imaging/quality.py`)**
   - Checks minimum resolution, aspect ratio, blank/near-constant variance, severe clipping/saturation, excessive noise/blur, and out-of-distribution exposure.
   - Returns structured quality warnings and triggers `inconclusive / abstained` status when quality checks fail critically.
3. **Preprocessing & Inference (`backend/app/services/imaging/inference.py`)**
   - Applies documented TorchXRayVision transforms: `XRayCenterCrop()` followed by `XRayResizer(224)`.
   - Runs `xrv.models.DenseNet(weights="densenet121-res224-all")` in `eval()` mode under `torch.no_grad()`.
   - Maps outputs strictly using `model.pathologies` (18 documented labels: `Atelectasis`, `Consolidation`, `Infiltration`, `Pneumothorax`, `Edema`, `Emphysema`, `Fibrosis`, `Effusion`, `Pneumonia`, `Pleural_Thickening`, `Cardiomegaly`, `Nodule`, `Mass`, `Hernia`, `Lung Lesion`, `Fracture`, `Lung Opacity`, `Enlarged Cardiomediastinum`).
   - Applies transparent, configurable uncertainty/abstention thresholds (e.g., borderline mid-range outputs or failed image quality produce explicit inconclusive/uncertain flags).

---

## 4. Pipeline 2: Radiology Report Analysis (Independent Pipeline)

1. **Document Ingestion (`PyMuPDF` + `RapidOCR` / PP-OCRv4)**
   - **Digital PDFs:** Extracted directly via `fitz` (`PyMuPDF`).
   - **Scanned PDFs / Report Photos (JPG/PNG):** Rendered/loaded as high-DPI images, preprocessed (grayscale, contrast normalization), and processed via OCR (`RapidOCR` using PaddleOCR PP-OCRv4 ONNX models).
   - **OCR Reliability Gate:** Measures average token confidence, character count, and printable character ratio. If below threshold, flags `unreliable_ocr` and refuses to fabricate extracted findings.
2. **Section Extraction**
   - Regex and structural heading detection for `Clinical History / Indication`, `Comparison`, `Technique`, `Findings`, and `Impression`.
3. **Medical Term, Negation & Uncertainty Extraction**
   - Sentence segmentation preserving exact verbatim source sentences (`source_sentence`, character offsets, and section name).
   - NegEx / `negspacy` + curated radiology uncertainty & negation cues (`no evidence of`, `ruled out`, `without`, `possible`, `cannot exclude`, `equivocal`, `likely`, `suspicious for`) classifying each mention as `present`, `absent_negated`, or `uncertain`.
4. **Recommendations & Plain-Language Summary**
   - Extracts follow-up recommendations only when explicitly present in the report text (e.g., `recommend follow-up CT`, `correlate clinically`, `repeat radiograph`).
   - Generates a deterministic, template-grounded plain-language summary strictly bound to extracted terms and their polarity—never inventing findings or altering the radiologist's impression.

---

## 5. Offline Model Training & Evaluation (`ml/`)

- Separate offline pipeline supporting **CheXpert / CheXpert Plus**, **VinDr-CXR**, and **MIMIC-CXR** (authorized local paths only).
- Patient-level `GroupShuffleSplit` / `StratifiedGroupKFold` to prevent patient leakage across train/val/test.
- Class-weighted `BCEWithLogitsLoss` (`pos_weight`) and uncertainty-label masking (`-1` in CheXpert).
- Evaluation suite computing per-label and macro **AUROC**, **AUPRC**, **Sensitivity**, **Specificity**, **Precision**, **F1**, **Brier Score**, and **Expected Calibration Error (ECE)**.

---

## 6. Database & Privacy Design

PostgreSQL stores **only** de-identified analysis records (`analysis_runs` table):
- UUID primary key, timestamp, pipeline type (`xray_image` | `radiology_report`), input format (`DICOM` | `PNG` | `JPEG` | `PDF_TEXT` | `PDF_SCANNED` | `IMAGE_REPORT`), model/pipeline version, quality/OCR status, structured non-PHI JSON result summary, and SHA-256 hash of file bytes (never raw filenames with patient names, never DICOM patient tags, never raw text containing PHI).
