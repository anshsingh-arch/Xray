"""Streamlit application entrypoint for XRay Intelligence.

Supports both local execution (`streamlit run streamlit_app.py`) and
Streamlit Community Cloud deployment using the real TorchXRayVision
and PyMuPDF/RapidOCR/NegEx backend pipelines.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from backend.app.core.exceptions import (
    InvalidInputFileError,
    OutOfScopeImageError,
    ReportExtractionError,
)
from backend.app.services.imaging.inference import ChestXRayModelService, get_xray_model_service
from backend.app.services.imaging.loader import load_radiograph_bytes
from backend.app.services.imaging.pipeline import analyze_xray_bytes
from backend.app.services.multibone.anatomy_classifier import classify_anatomy_bytes
from backend.app.services.multibone.registry import get_model_registry
from backend.app.services.multibone.router import route_and_analyze_xray
from backend.app.services.report_analysis.pipeline import analyze_report_bytes


st.set_page_config(
    page_title="XRay Intelligence — Chest Radiograph & Report Workbench",
    page_icon="🫁",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading TorchXRayVision DenseNet121 (densenet121-res224-all)...")
def load_cached_xray_service() -> ChestXRayModelService:
    """Cache pretrained TorchXRayVision model across Streamlit reruns."""
    service = get_xray_model_service()
    service.get_model()
    return service


def _init_session_state() -> None:
    if "session_history" not in st.session_state:
        st.session_state["session_history"] = []


def _append_session_history(
    *,
    analysis_id: str,
    pipeline: str,
    input_format: str,
    status: str,
    sha256_prefix: str,
    latency_ms: float,
) -> None:
    history: List[Dict[str, object]] = st.session_state["session_history"]
    history.insert(
        0,
        {
            "analysis_id": analysis_id,
            "pipeline": pipeline,
            "format": input_format,
            "status": status,
            "sha256_prefix": sha256_prefix,
            "latency_ms": latency_ms,
        },
    )
    st.session_state["session_history"] = history[:25]


def _render_disclaimer() -> None:
    st.warning(
        "**Research & Educational Prototype Only:** Chest X-ray analysis is restricted to "
        "adult frontal chest radiographs (`PA`/`AP`). Model scores are uncalibrated neural network "
        "outputs—not clinically calibrated probabilities and not confirmed diagnoses. "
        "Uploaded files are processed ephemerally in memory and are not stored.",
        icon="⚠️",
    )


def _render_xray_tab() -> None:
    st.subheader("Pipeline A: Chest X-Ray Image Analysis (Adult PA/AP Frontal Only)")
    st.caption(
        "Model: `TorchXRayVision densenet121-res224-all` · Formats: `.dcm` (DICOM), `.png`, `.jpg`/`.jpeg`"
    )

    uploaded = st.file_uploader(
        "Upload an adult frontal chest X-ray image",
        type=["dcm", "png", "jpg", "jpeg"],
        key="xray_uploader",
    )

    if uploaded is None:
        st.info("Upload a DICOM, PNG, or JPEG frontal chest radiograph to run quality checks and inference.")
        return

    raw_bytes = uploaded.getvalue()
    sha_prefix = hashlib.sha256(raw_bytes).hexdigest()[:12]

    if st.button("Run Chest X-Ray Analysis", type="primary", key="run_xray_btn"):
        try:
            service = load_cached_xray_service()
            loaded = load_radiograph_bytes(raw_bytes, uploaded.name)
            result = analyze_xray_bytes(
                data=raw_bytes,
                filename=uploaded.name,
                model_service=service,
            )
        except OutOfScopeImageError as exc:
            st.error(f"Out-of-Scope Image Rejected: {exc}")
            return
        except InvalidInputFileError as exc:
            st.error(f"Invalid Image File: {exc}")
            return

        _append_session_history(
            analysis_id=result.analysis_id,
            pipeline="xray_image",
            input_format=result.input_format,
            status=result.overall_status,
            sha256_prefix=sha_prefix,
            latency_ms=result.processing_time_ms,
        )

        col_left, col_right = st.columns([5, 7], gap="large")

        with col_left:
            st.markdown("#### Normalized Radiograph Preview")
            preview_u8 = np.clip(loaded.gray_0_255, 0.0, 255.0).astype(np.uint8)
            st.image(
                preview_u8,
                caption=f"Format: {result.input_format} ({result.quality.width}×{result.quality.height})",
                use_container_width=True,
                clamp=True,
            )

            st.markdown("#### Image Quality Diagnostics")
            q = result.quality
            st.metric("Quality Gate", q.status.upper(), delta=f"Sharpness {q.sharpness_score:.1f}")
            st.json(
                {
                    "width": q.width,
                    "height": q.height,
                    "aspect_ratio": q.aspect_ratio,
                    "dynamic_range": q.dynamic_range,
                    "clipped_low_ratio": q.clipped_low_ratio,
                    "clipped_high_ratio": q.clipped_high_ratio,
                    "warnings": q.warnings,
                    "issues": q.issues,
                }
            )

            if result.dicom_metadata is not None:
                st.markdown("#### De-Identified DICOM Metadata")
                st.json(result.dicom_metadata.model_dump())

        with col_right:
            if result.overall_status == "inconclusive_abstained":
                st.error(
                    "**Inconclusive / Model Abstained:** "
                    + " | ".join(result.abstention_reasons)
                )
            else:
                st.success(
                    f"Inference completed in {result.processing_time_ms:.1f} ms "
                    f"({len(result.findings)} supported labels)."
                )

                df = pd.DataFrame(
                    [
                        {
                            "Pathology": f.label,
                            "Score (op_norm)": f.score,
                            "Signal Band": f.status,
                        }
                        for f in result.findings
                    ]
                )
                st.markdown("#### TorchXRayVision Pathology Scores (Operating Threshold = 0.50)")
                st.bar_chart(df.set_index("Pathology")["Score (op_norm)"], horizontal=True)
                st.dataframe(df, use_container_width=True, hide_index=True)

            with st.expander("Model Limitations & Uncertainty Warnings", expanded=True):
                for lim in result.limitations:
                    st.markdown(f"- {lim}")


def _render_report_tab() -> None:
    st.subheader("Pipeline B: Radiology Report Analysis (PDF & Image OCR)")
    st.caption(
        "Engines: `PyMuPDF` (digital PDFs) + `RapidOCR` PP-OCRv4 ONNX (scanned PDFs & photos) + NegEx NLP"
    )

    uploaded = st.file_uploader(
        "Upload a radiology report (PDF, PNG, or JPEG)",
        type=["pdf", "png", "jpg", "jpeg"],
        key="report_uploader",
    )

    if uploaded is None:
        st.info("Upload a digital PDF, scanned PDF, or photograph of a radiology report.")
        return

    raw_bytes = uploaded.getvalue()
    sha_prefix = hashlib.sha256(raw_bytes).hexdigest()[:12]

    if st.button("Run Radiology Report Analysis", type="primary", key="run_report_btn"):
        try:
            result = analyze_report_bytes(data=raw_bytes, filename=uploaded.name)
        except InvalidInputFileError as exc:
            st.error(f"Invalid Report File: {exc}")
            return
        except ReportExtractionError as exc:
            st.error(f"Report Extraction Failed: {exc}")
            return

        _append_session_history(
            analysis_id=result.analysis_id,
            pipeline="radiology_report",
            input_format=result.input_format,
            status=result.reliability_status,
            sha256_prefix=sha_prefix,
            latency_ms=result.processing_time_ms,
        )

        if result.reliability_status == "unreliable_ocr":
            st.error(result.reliability_message or "OCR could not interpret this document reliably.")
        else:
            st.success(
                f"Extraction method: `{result.extraction_method}` · {result.processing_time_ms:.1f} ms"
            )

        col_left, col_right = st.columns([5, 7], gap="large")

        with col_left:
            st.markdown("#### Extracted Report Text")
            st.text_area(
                "Source Text",
                value=result.extracted_text or "(No readable text extracted)",
                height=360,
                disabled=True,
                label_visibility="collapsed",
            )
            st.markdown("#### Extraction & OCR Metrics")
            st.json(result.ocr_metrics.model_dump())

        with col_right:
            st.markdown("#### Plain-Language Summary")
            st.info(result.plain_language_summary)

            st.markdown(f"#### Extracted Findings & Negation ({len(result.extracted_findings)})")
            if not result.extracted_findings:
                st.write("No structured findings extracted.")
            else:
                findings_df = pd.DataFrame(
                    [
                        {
                            "Term": f.term,
                            "Status": f.status,
                            "Cue": f.polarity_cue or "—",
                            "Section": f.section,
                            "Verbatim Source Sentence": f.source_sentence,
                        }
                        for f in result.extracted_findings
                    ]
                )
                st.dataframe(findings_df, use_container_width=True, hide_index=True)

            if result.recommendations:
                st.markdown("#### Explicit Follow-Up Recommendations in Report")
                for rec in result.recommendations:
                    st.markdown(f"- **[{rec.section}]** {rec.source_sentence}")

            if result.sections:
                with st.expander("Detected Report Sections"):
                    for sec in result.sections:
                        st.markdown(f"**{sec.name}**")
                        st.text(sec.text)

            with st.expander("Report Extraction Limitations"):
                for lim in result.limitations:
                    st.markdown(f"- {lim}")


def _render_multibone_tab() -> None:
    st.subheader("MultiBone AI — Anatomy Classification, Model Routing & Registry")
    st.caption(
        "Automatically classifies anatomy via DICOM headers / trained vision model, requests manual "
        "region confirmation when uncertain, and routes strictly to a validated specialist model."
    )

    registry = get_model_registry()
    reg_df = pd.DataFrame(
        [
            {
                "Model ID": m.model_id,
                "Status": m.status,
                "Checkpoint": "Present" if m.checkpoint_present else "Missing",
                "Regions": ", ".join(m.supported_anatomy),
                "Population": m.patient_population,
                "Dataset": m.training_dataset,
            }
            for m in registry
        ]
    )
    with st.expander("Central Model Registry (Live Checkpoint Status)", expanded=True):
        st.dataframe(reg_df, use_container_width=True, hide_index=True)

    uploaded = st.file_uploader(
        "Upload any radiograph for MultiBone anatomy classification & routing",
        type=["dcm", "png", "jpg", "jpeg"],
        key="multibone_uploader",
    )
    col_a, col_b = st.columns(2)
    with col_a:
        manual_region = st.selectbox(
            "Anatomical Region (leave 'auto' for automatic classification)",
            options=[
                "auto",
                "chest",
                "shoulder",
                "humerus",
                "elbow",
                "forearm",
                "wrist",
                "hand",
                "finger",
                "hip",
                "femur",
                "knee",
                "leg",
                "ankle",
                "foot",
                "spine",
                "skull",
            ],
            key="mb_region_select",
        )
    with col_b:
        age_group = st.radio(
            "Patient Population (isolates pediatric wrist from adult models)",
            options=["adult", "pediatric"],
            horizontal=True,
            key="mb_age_group",
        )

    if uploaded is not None and st.button("Classify & Route X-Ray", type="primary", key="mb_route_btn"):
        raw = uploaded.getvalue()
        try:
            anat = classify_anatomy_bytes(raw, uploaded.name)
            st.markdown("#### Automatic Anatomy Classification")
            st.json(anat.model_dump())

            chosen_region = None if manual_region == "auto" else manual_region
            routed = route_and_analyze_xray(
                data=raw,
                filename=uploaded.name,
                manual_region=chosen_region,  # type: ignore[arg-type]
                patient_age_group=age_group,  # type: ignore[arg-type]
            )
            st.markdown("#### Routed Model Result")
            if routed.status in {"manual_region_required", "model_not_trained_yet", "unsupported_region"}:
                st.warning(f"Status: `{routed.status}` — " + " | ".join(routed.processing_errors))
            elif routed.status == "inconclusive_abstained":
                st.error("Inconclusive / Abstained: " + " | ".join(routed.processing_errors))
            else:
                st.success(f"Routed to `{routed.selected_model}` ({routed.processing_time_ms:.1f} ms)")
            st.json(routed.model_dump())
        except (InvalidInputFileError, OutOfScopeImageError) as exc:
            st.error(str(exc))


def _render_history_and_info_tab() -> None:
    st.subheader("Session Analysis Log (De-Identified)")
    st.caption(
        "Displays only SHA-256 content prefixes, pipeline type, format, status, and latency for this session."
    )
    history = st.session_state.get("session_history", [])
    if not history:
        st.info("No analyses run in this session yet.")
    else:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)

    st.markdown("#### Deployment Notes")
    st.markdown(
        "- **Local run:** `.\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py`\n"
        "- **Streamlit Community Cloud:** Point the app entrypoint to `streamlit_app.py` with Python 3.11/3.12/3.13 and root `requirements.txt`."
    )


def main() -> None:
    _init_session_state()
    st.title("XRay Intelligence")
    st.caption("Chest Radiograph & Radiology Report Research Workbench (Streamlit Deployment)")
    _render_disclaimer()

    tab_xray, tab_multibone, tab_report, tab_history = st.tabs(
        [
            "🩻 Chest X-Ray Analysis",
            "🦴 MultiBone Router & Registry",
            "📄 Radiology Report Analysis",
            "🛡️ Session History & Info",
        ]
    )

    with tab_xray:
        _render_xray_tab()
    with tab_multibone:
        _render_multibone_tab()
    with tab_report:
        _render_report_tab()
    with tab_history:
        _render_history_and_info_tab()


if __name__ == "__main__":
    main()
