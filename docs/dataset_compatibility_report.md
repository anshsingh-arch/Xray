# MultiBone AI — Dataset Research & Compatibility Report

> **Download Policy:** No external datasets have been downloaded automatically. Obtain required Data Use Agreements (DUAs) and explicit user approval before downloading large archives into `ml/datasets/raw/`.

---

## 1. Core Musculoskeletal Datasets (Phases 2–4)

| Dataset | Official Source | License & Commercial Restrictions | Studies & Images | Anatomical Coverage | Labels & Annotation Quality | Patient-Level IDs | Download Requirements |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **MURA (Stanford)** | [Stanford ML Group / AIMI](https://stanfordmlgroup.github.io/competitions/mura/) (Redivis / AIMI portal) | **Stanford AIMI Research Use Agreement** — Non-commercial academic/research use only; commercial use requires separate license. | ~14,863–14,982 studies / ~40,561 images | Upper extremities: `Elbow`, `Finger`, `Forearm`, `Hand`, `Humerus`, `Shoulder`, `Wrist` | Binary study-level `normal` vs `abnormal` labeled by Stanford radiologists. **Does NOT provide universal fracture-specific labels** (abnormal includes hardware, arthritis, lesions, fractures). | **Yes** (`patientXXXXX` + `studyN` directory hierarchy). Enables strict patient-level splitting and study-level view aggregation. | Free registration + DUA sign-off on Stanford AIMI / Redivis (~3.2 GB zip). |
| **FracAtlas** | [Figshare / arXiv:2306.01925](https://arxiv.org/abs/2306.01925) | **CC BY 4.0** — Permits research & commercial use with attribution. | 4,083 images (717 fractured with 922 fracture instances; 3,366 non-fractured) | Mixed musculoskeletal: `Hand`, `Leg`, `Hip`, `Shoulder` | Global fracture/non-fracture labels + **bounding boxes & polygon segmentation masks** (COCO JSON, YOLO, Pascal VOC, VGG) annotated by radiologists/orthopedists. | **No** — Direct patient IDs were stripped during anonymization. **Limitation:** Split leakage across repeat views of the same patient cannot be completely guaranteed without perceptual near-duplicate clustering. | Direct Figshare download (~350–450 MB). |
| **GRAZPEDWRI-DX** | [Scientific Data (DOI: 10.1038/s41597-022-01328-3)](https://doi.org/10.1038/s41597-022-01328-3) / Figshare `10.6084/m9.figshare.14825193` | **CC BY 4.0** — Permits research & commercial use with attribution. | 10,643 studies / 20,327 images across **6,091 pediatric patients** | **Pediatric wrist** (PA and lateral trauma radiographs) | 74,459 image tags and 67,771 labeled objects (bounding boxes/polygons for fracture, periosteal reaction, bone anomaly, foreign body, metal, cast, soft tissue) by pediatric radiologists. | **Yes** (`patient_id` & `study_id` in `dataset.csv`). Must remain a **separate pediatric model**; do not merge with adult wrist models. | Direct Figshare multi-part archive download (~10–12 GB). |

---

## 2. Additional Skeletal Datasets Researched (Phases 6–7)

| Region | Candidate Dataset | Official Source | License & Commercial Restrictions | Studies / Images | Labels & Annotations | Patient-Level IDs | Compatibility Assessment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Knee** | **Osteoarthritis Initiative (OAI)** (+ Mendeley KL-grading derived subsets) | [NIH NIMH Data Archive (NDA)](https://nda.nih.gov/oai/) | Controlled NIH DUA (research use). Derived Mendeley subset carries CC BY 4.0 (verify upstream OAI terms before commercial use). | Thousands of bilateral knee radiographs (Mendeley subset ~8,260–9,786 knee patches) | Kellgren-Lawrence (KL) osteoarthritis severity grades (0–4); **not** acute knee fracture detection. | **Yes** (subject IDs in OAI). | Suitable for **knee osteoarthritis grading** only; separate trauma dataset needed for knee fracture detection. |
| **Hip, Knee, Ankle, Foot** | **LERA (Stanford Lower Extremity Radiographs)** | [Stanford AIMI](https://aimi.stanford.edu/datasets/lera-lower-extremity-radiographs) | **Stanford Dataset Research Use Agreement** — Non-commercial research only. | ~1,299–2,000 images from **182 patients** | Binary study-level `normal` vs `abnormal` across foot, knee, ankle, and hip. | **Yes** (182 patient cohorts). | Compatible for **lower-extremity abnormality screening** research, but small patient count (182) limits standalone clinical generalization. |
| **Spine (Cervical / Thoracic / Lumbar)** | **VinDr-SpineXR** | [PhysioNet](https://physionet.org/content/vindr-spinexr/) | **PhysioNet Restricted Health Data License 1.5.0** — Non-commercial scientific research only; no redistribution. | **5,000 studies / 10,466 DICOM images** (8,389 train / 2,077 test) | Image-level labels + bounding boxes for 13 spinal lesion types (vertebral collapse, spondylolisthesis, disc space narrowing, osteophytes, etc.) by experienced radiologists. | Study-level IDs provided; unique patient count not explicitly published. | High-quality research benchmark for spine abnormality & localization once PhysioNet DUA is approved. |
| **Skull & Facial Bones** | *No single standardized large public plain-radiograph fracture benchmark* | Institutional/small open repos (e.g., Mendeley/Kaggle subsets) | Varies (often CC BY / unclear provenance) | Small, heterogeneous collections | Limited multi-center radiologist validation because **head CT** has largely replaced plain skull X-rays for acute cranial trauma. | Frequently absent. | **Not ready for validated modeling.** Skull & facial bones must remain `unsupported` / `research_only` until an authorized, radiologist-validated dataset is secured. |

---

## 3. Safety & Integration Constraints
1. **No label mixing:** MURA binary abnormality labels (`normal`/`abnormal`) must never be equated to FracAtlas binary `fracture` labels.
2. **Pediatric separation:** GRAZPEDWRI-DX models must be isolated from adult wrist models due to open physes (growth plates) and pediatric fracture patterns (e.g., torus/buckle fractures).
3. **Patient-level splits:** Enforced strictly on MURA, GRAZPEDWRI-DX, LERA, and OAI. For FracAtlas (lacking patient IDs), near-duplicate perceptual hashing (`phash`/image similarity grouping) is recommended before train/val/test splitting to mitigate leakage.
4. **Honest status reporting:** Until a dataset is downloaded, trained, and independently evaluated, its corresponding model in the Central Model Registry remains `awaiting_training_checkpoint` or `research_not_trained` and refuses to emit fake predictions.
