# Model Evaluation Report — Chest X-Ray (TorchXRayVision DenseNet121)

- **Model ID:** `torchxrayvision_densenet121_chest`
- **Architecture:** DenseNet-121 (1-channel, 224×224)
- **Weights:** `densenet121-res224-all` (`ml/checkpoints/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt`, 27.07 MB)
- **Supported Anatomy:** Adult frontal chest radiographs (`PA`/`AP`) only
- **Status:** `active_pretrained`

## Internal Testing vs. External Validation
- **Software / Integration Verification (Executed):** Verified DICOM (`MONOCHROME1` inversion, rescale slope/intercept, windowing), PNG/JPEG loading, quality failure & lateral-view abstention, and real 18-label forward pass in `tests/test_imaging_pipeline.py` and `tests/test_api.py`.
- **Internal Clinical Benchmark (Not Executed Here):** No local authorized CheXpert/MIMIC-CXR/VinDr-CXR test split has been evaluated in this workspace.
- **External Clinical Validation (Not Executed):** Required prior to any clinical use.

## Calibration & Limitations
- TorchXRayVision `op_norm` scores are centered around operating threshold `0.50` and are **uncalibrated**; they must not be presented as clinical probabilities or diagnoses.
