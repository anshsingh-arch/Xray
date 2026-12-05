# Model Evaluation Report — Model A (MURA Upper-Extremity Abnormality)

- **Model ID:** `mura_upper_extremity_abnormality`
- **Architecture:** DenseNet-121 / EfficientNet-B0 binary study classifier (`ml/multibone/mura.py`)
- **Dataset:** MURA (Stanford AIMI — ~40,561 images / ~14,863 studies; non-commercial Research Use Agreement)
- **Supported Anatomy:** Shoulder, Humerus, Elbow, Forearm, Wrist, Hand, Finger (adult)
- **Status:** `awaiting_training_checkpoint` (`ml/checkpoints/mura/best_model.pt` not yet trained)

## Internal Testing vs. External Validation
- **Software / Plumbing Verification (Executed):** Verified MURA path parsing, patient-level split, multi-view study aggregation (`AUROC`, `AUPRC`, `Sensitivity`, `Specificity`, `Precision`, `F1`, `Cohen's Kappa`, `Confusion Matrix`, `Brier`, `ECE`), and real PyTorch `DenseNet121` inference plumbing in `tests/test_multibone.py`.
- **Internal MURA Validation Set:** **Not yet run** (awaiting Stanford AIMI DUA approval, ~3.2 GB dataset download, and GPU training).
- **External Clinical Validation:** **Not yet run.**

## Clinical Safety Reminder
- MURA provides study-level `normal` vs `abnormal` labels only; **never interpret an abnormal prediction as a confirmed fracture.**
