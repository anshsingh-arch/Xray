# Model Evaluation Report — Model C (GRAZPEDWRI-DX Pediatric Wrist Trauma)

- **Model ID:** `grazpedwri_pediatric_wrist`
- **Architecture:** Faster R-CNN ResNet50-FPN-v2, 9 pediatric wrist classes (`ml/multibone/grazpedwri.py`)
- **Dataset:** GRAZPEDWRI-DX (20,327 images / 10,643 studies / 6,091 pediatric patients, **CC BY 4.0**, DOI: `10.1038/s41597-022-01328-3`)
- **Supported Anatomy:** Pediatric wrist only (strictly isolated from adult models)
- **Status:** `awaiting_training_checkpoint` (`ml/checkpoints/grazpedwri/best_model.pt` not yet trained)

## Internal Testing vs. External Validation
- **Software / Plumbing Verification (Executed):** Verified pediatric wrist routing isolation (`patient_age_group="pediatric"` -> `grazpedwri_pediatric_wrist`) and manifest/patient-split module in `tests/test_multibone.py`.
- **Internal GRAZPEDWRI-DX Test Set:** **Not yet run** (awaiting user approval to download ~10–12 GB archive and run GPU training).
- **External Clinical Validation:** **Not yet run.**
