# Model Evaluation Report — Model B (FracAtlas Fracture Detection & Localization)

- **Model ID:** `fracatlas_fracture_detector`
- **Architecture:** Faster R-CNN ResNet50-FPN-v2 (`ml/multibone/fracatlas.py`)
- **Dataset:** FracAtlas (4,083 images, 717 fractured / 922 fracture boxes, **CC BY 4.0**)
- **Supported Anatomy:** Hand, Wrist, Leg, Hip, Shoulder (fracture localization)
- **Status:** `awaiting_training_checkpoint` (`ml/checkpoints/fracatlas/best_model.pt` not yet trained)

## Internal Testing vs. External Validation
- **Software / Plumbing Verification (Executed):** Verified COCO bounding-box loader, IoU calculation, and `Precision` / `Recall` / `F1` / `AP@0.50` localization metrics including negative (zero-fracture) cases in `tests/test_multibone.py`.
- **Internal FracAtlas Test Set:** **Not yet run** (awaiting user approval to download ~350–450 MB archive and run GPU training).
- **External Clinical Validation:** **Not yet run.**

## Known Dataset Limitation
- FracAtlas stripped patient IDs during anonymization; perceptual near-duplicate clustering is recommended before reporting final clinical generalization metrics.
