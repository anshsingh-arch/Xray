"""Generator and validator for notebooks/multibone_cloud_gpu_training.ipynb."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List


def md(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(src: str) -> Dict[str, Any]:
    py_lines = [line for line in src.strip().splitlines() if not line.lstrip().startswith(("!", "%"))]
    ast.parse("\n".join(py_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip().splitlines()],
    }


def build_notebook() -> Dict[str, Any]:
    cells: List[Dict[str, Any]] = [
        md(
            """# MultiBone AI — Cloud GPU Training & Evaluation Notebook (Colab T4/L4 & Kaggle GPU)

> **Research & Educational Prototype Only:** Models trained here are for research evaluation only. Never present AI predictions as confirmed medical diagnoses.

### What This Notebook Does
1. Verifies your Cloud GPU (`CUDA`, VRAM) and installs training dependencies.
2. Clones/loads your `XRay` repository (`feature/multibone-ai`) so training uses the exact `ml/multibone/` modules and checkpoint format expected by `backend/app/services/multibone/`.
3. **Model B (FracAtlas, CC BY 4.0, ~350–450 MB):** Downloads directly from the official Figshare API (`22363012`), trains Faster R-CNN ResNet50-FPN-v2, evaluates `IoU` / `Precision` / `Recall` / `F1` / `AP@0.50`, and exports `exports/fracatlas/best_model.pt` + `evaluation_report.json`.
4. **Model A (MURA, Stanford AIMI DUA, ~3.2 GB):** Mounts your DUA-approved `MURA-v1.1.zip`, enforces patient-level splitting & study-level view aggregation, trains `DenseNet121` or `EfficientNet-B0`, and exports `exports/mura/best_model.pt` + `evaluation_report.json`.
5. **Model C (GRAZPEDWRI-DX, CC BY 4.0, ~10–12 GB):** Guarded download or mounted pediatric wrist archive (`patient_id` splitting, strictly isolated from adult wrist models), exporting `exports/grazpedwri/best_model.pt` + `evaluation_report.json`.
6. **Anatomy Classifier:** Builds a multi-region manifest from available datasets and trains `exports/anatomy_classifier/best_model.pt` + `evaluation_report.json`.
7. Packages all exports into `multibone_checkpoints.zip` ready to extract directly into `D:\\Xray\\ml\\checkpoints\\`."""
        ),
        md("## 1. Environment & GPU Verification"),
        code(
            """import json
import platform
import shutil
import sys
import zipfile
from pathlib import Path

import torch

IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = Path("/kaggle/working").exists()

print("Platform:", platform.platform())
print("In Colab:", IN_COLAB, "| In Kaggle:", IN_KAGGLE)
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
else:
    print("WARNING: No CUDA GPU detected! Enable T4/L4 GPU in Runtime -> Change runtime type.")"""
        ),
        code(
            """if IN_COLAB:
    from google.colab import drive

    drive.mount("/content/drive")
    WORK_ROOT = Path("/content/multibone_work")
elif IN_KAGGLE:
    WORK_ROOT = Path("/kaggle/working/multibone_work")
else:
    WORK_ROOT = Path("./multibone_work").resolve()

WORK_ROOT.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR = WORK_ROOT / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
print("WORK_ROOT:", WORK_ROOT)
print("EXPORTS_DIR:", EXPORTS_DIR)"""
        ),
        md("## 2. Load Repository & Install Dependencies"),
        code(
            """import subprocess

REPO_URL = "https://github.com/anshsingh-arch/Xray.git"
REPO_BRANCH = "feature/multibone-ai"
REPO_DIR = WORK_ROOT / "Xray"

if not REPO_DIR.exists():
    print(f"Cloning {REPO_URL} (branch {REPO_BRANCH}) into {REPO_DIR}...")
    subprocess.run(
        ["git", "clone", "-b", REPO_BRANCH, REPO_URL, str(REPO_DIR)],
        check=True,
    )
else:
    print("Repository ready at:", REPO_DIR)
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
print("Verified ml/multibone exists:", (REPO_DIR / "ml" / "multibone").is_dir())"""
        ),
        code(
            """# PyTorch & TorchVision are preinstalled on Colab/Kaggle GPU runtimes.
!pip install -q scikit-learn pandas pillow pydicom tqdm requests torchxrayvision"""
        ),
        md(
            """## 3. Model B — FracAtlas Fracture Detection & Localization (CC BY 4.0)
Fetches the official FracAtlas archive from Figshare (`article 22363012`), extracts it, locates COCO annotations & images, trains Faster R-CNN ResNet50-FPN-v2, and writes `exports/fracatlas/best_model.pt` + `evaluation_report.json`."""
        ),
        code(
            """import requests

DOWNLOAD_FRACATLAS = True
FRACATLAS_DIR = WORK_ROOT / "datasets" / "fracatlas"
FRACATLAS_DIR.mkdir(parents=True, exist_ok=True)

if DOWNLOAD_FRACATLAS:
    meta = requests.get("https://api.figshare.com/v2/articles/22363012", timeout=30).json()
    files = meta.get("files", [])
    print(f"Found {len(files)} file(s) in FracAtlas Figshare article 22363012:")
    for item in files:
        fname = item["name"]
        size_mb = round(item["size"] / (1024 * 1024), 2)
        target = FRACATLAS_DIR / fname
        print(f"  - {fname} ({size_mb} MB)")
        if not target.exists():
            with requests.get(item["download_url"], stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with target.open("wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        out_f.write(chunk)
        if target.suffix.lower() == ".zip":
            extract_dir = FRACATLAS_DIR / target.stem
            if not extract_dir.exists():
                with zipfile.ZipFile(target, "r") as zf:
                    zf.extractall(extract_dir)
    print("FracAtlas extracted under:", FRACATLAS_DIR)"""
        ),
        code(
            """coco_candidates = list(FRACATLAS_DIR.rglob("*COCO*.json")) + list(FRACATLAS_DIR.rglob("*coco*.json"))
print("Detected COCO JSON candidates:", [str(p) for p in coco_candidates])

FRAC_COCO_JSON = (
    coco_candidates[0]
    if coco_candidates
    else FRACATLAS_DIR / "FracAtlas" / "Annotations" / "COCO JSON" / "COCO_fracture_masks.json"
)
img_dirs = [p for p in FRACATLAS_DIR.rglob("images") if p.is_dir()]
FRAC_IMAGES_DIR = img_dirs[0] if img_dirs else FRACATLAS_DIR / "FracAtlas" / "images"

print("Using COCO JSON:", FRAC_COCO_JSON)
print("Using images dir:", FRAC_IMAGES_DIR)

RUN_FRACATLAS_TRAINING = True
if RUN_FRACATLAS_TRAINING:
    assert FRAC_COCO_JSON.exists(), f"Missing FracAtlas COCO JSON at {FRAC_COCO_JSON}"
    assert FRAC_IMAGES_DIR.exists(), f"Missing FracAtlas images dir at {FRAC_IMAGES_DIR}"
    from ml.multibone.fracatlas import train_fracatlas

    frac_report = train_fracatlas(
        coco_json=FRAC_COCO_JSON,
        images_dir=FRAC_IMAGES_DIR,
        output_dir=EXPORTS_DIR / "fracatlas",
        epochs=10,
        batch_size=4,
        lr=1e-4,
    )
    print(json.dumps(frac_report, indent=2))
    assert (EXPORTS_DIR / "fracatlas" / "best_model.pt").is_file(), "Checkpoint was not saved!"
else:
    print("FracAtlas training disabled.")"""
        ),
        md(
            """## 4. Model A — MURA Upper-Extremity Abnormality (Stanford AIMI DUA)
Place your authorized `MURA-v1.1.zip` in Google Drive (e.g. `/content/drive/MyDrive/datasets/MURA-v1.1.zip`) or Kaggle Input before enabling `RUN_MURA_TRAINING = True`.
> **Clinical note:** MURA labels are binary study-level `normal` vs `abnormal` — never interpret every abnormal study as a fracture."""
        ),
        code(
            """MURA_ZIP_PATH = Path("/content/drive/MyDrive/datasets/MURA-v1.1.zip")
MURA_DIR = WORK_ROOT / "datasets" / "mura"
RUN_MURA_TRAINING = False  # Set True after mounting your DUA-approved MURA-v1.1.zip

if RUN_MURA_TRAINING:
    if MURA_ZIP_PATH.exists() and not (MURA_DIR / "MURA-v1.1").exists():
        MURA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(MURA_ZIP_PATH, "r") as zf:
            zf.extractall(MURA_DIR)

    mura_train_csv = MURA_DIR / "MURA-v1.1" / "train_image_paths.csv"
    if mura_train_csv.exists():
        from ml.multibone.mura import train_mura

        mura_report = train_mura(
            train_csv=mura_train_csv,
            dataset_root=MURA_DIR,
            output_dir=EXPORTS_DIR / "mura",
            backbone="densenet121",  # or "efficientnet_b0"
            epochs=8,
            batch_size=32,
            lr=1e-4,
        )
        print(json.dumps(mura_report, indent=2))
    else:
        print("MURA train_image_paths.csv not found at:", mura_train_csv)
else:
    print("Set RUN_MURA_TRAINING = True once your authorized MURA-v1.1.zip is mounted.")"""
        ),
        md(
            """## 5. Model C — GRAZPEDWRI-DX Pediatric Wrist Trauma (CC BY 4.0, ~10–12 GB)
Strictly isolated pediatric wrist model (`patient_id` patient-level split). Guarded by `DOWNLOAD_GRAZPEDWRI = False` due to the ~10–12 GB archive size."""
        ),
        code(
            """DOWNLOAD_GRAZPEDWRI = False
GRAZ_DIR = WORK_ROOT / "datasets" / "grazpedwri"

if DOWNLOAD_GRAZPEDWRI:
    GRAZ_DIR.mkdir(parents=True, exist_ok=True)
    meta = requests.get("https://api.figshare.com/v2/articles/14825193", timeout=30).json()
    for item in meta.get("files", []):
        size_mb = round(item["size"] / (1024 * 1024), 1)
        print(f"  - {item['name']} ({size_mb} MB)")
        target = GRAZ_DIR / item["name"]
        if not target.exists():
            with requests.get(item["download_url"], stream=True, timeout=300) as resp:
                resp.raise_for_status()
                with target.open("wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        out_f.write(chunk)
    print("GRAZPEDWRI-DX downloaded to:", GRAZ_DIR)
else:
    print("GRAZPEDWRI-DX download skipped (set DOWNLOAD_GRAZPEDWRI = True to download from Figshare 14825193).")"""
        ),
        md(
            """## 6. Anatomy Classifier (Multi-Region Manifest)
When MURA (and optionally Chest/FracAtlas) datasets are extracted, build a combined `anatomy_manifest.csv` with columns `patient_id,image_path,region` and train the anatomy classifier into `exports/anatomy_classifier/`."""
        ),
        code(
            """RUN_ANATOMY_TRAINING = False  # Set True once at least 2 anatomical regions are available
ANATOMY_MANIFEST_CSV = WORK_ROOT / "anatomy_manifest.csv"

if RUN_ANATOMY_TRAINING and ANATOMY_MANIFEST_CSV.exists():
    from ml.multibone.anatomy_classifier_train import train_anatomy_classifier

    anat_report = train_anatomy_classifier(
        manifest_csv=ANATOMY_MANIFEST_CSV,
        output_dir=EXPORTS_DIR / "anatomy_classifier",
        epochs=6,
        batch_size=32,
        lr=1e-4,
    )
    print(json.dumps(anat_report, indent=2))
else:
    print("Set RUN_ANATOMY_TRAINING = True once anatomy_manifest.csv is prepared.")"""
        ),
        md(
            """## 7. Export Checkpoints for `D:\\Xray\\ml\\checkpoints\\`
Packages `exports/<model>/best_model.pt` and `exports/<model>/evaluation_report.json` into `multibone_checkpoints.zip`.

On your Windows machine, extract into `D:\\Xray\\ml\\checkpoints\\`:
```powershell
Expand-Archive -Path "$env:USERPROFILE\\Downloads\\multibone_checkpoints.zip" -DestinationPath "D:\\Xray\\ml\\checkpoints" -Force
```
Then refresh `GET /api/models` or the **Models** page — every exported checkpoint will automatically switch to `active_trained`."""
        ),
        code(
            """exported_ckpts = list(EXPORTS_DIR.rglob("best_model.pt"))
print("Exported checkpoints found:", [str(p) for p in exported_ckpts])
assert exported_ckpts, "No trained best_model.pt found in EXPORTS_DIR! Check training cells above."

archive_base = (Path("/kaggle/working") if IN_KAGGLE else WORK_ROOT) / "multibone_checkpoints"
zip_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=str(EXPORTS_DIR)))
print("Created checkpoint bundle:", zip_path, f"({round(zip_path.stat().st_size / 1024**2, 2)} MB)")

if IN_COLAB:
    from google.colab import files

    files.download(str(zip_path))
else:
    print("Download multibone_checkpoints.zip from Kaggle Output (/kaggle/working/multibone_checkpoints.zip).")"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    out_path = Path(__file__).resolve().parents[1] / "notebooks" / "multibone_cloud_gpu_training.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    print(f"Generated and verified {out_path} ({len(parsed['cells'])} cells, all Python syntax valid).")


if __name__ == "__main__":
    main()
