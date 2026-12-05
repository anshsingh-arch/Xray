export interface ImageQualityReport {
  is_acceptable: boolean;
  status: 'pass' | 'warning' | 'fail';
  width: number;
  height: number;
  aspect_ratio: number;
  dynamic_range: number;
  mean_intensity: number;
  std_intensity: number;
  clipped_low_ratio: number;
  clipped_high_ratio: number;
  sharpness_score: number;
  issues: string[];
  warnings: string[];
}

export interface DicomMetadataSummary {
  modality: string | null;
  photometric_interpretation: string | null;
  view_position: string | null;
  body_part_examined: string | null;
  monochrome1_inverted: boolean;
  rescale_applied: boolean;
  window_applied: boolean;
  rows: number | null;
  columns: number | null;
}

export interface PathologyFinding {
  label: string;
  score: number;
  status: 'elevated_signal' | 'borderline_uncertain' | 'low_signal';
  interpretation_note: string;
}

export interface XRayAnalysisResponse {
  analysis_id: string;
  pipeline: 'xray_image';
  input_format: 'DICOM' | 'PNG' | 'JPEG';
  model_name: string;
  model_checkpoint_cache: string;
  supported_scope: string;
  overall_status: 'completed' | 'inconclusive_abstained';
  abstention_reasons: string[];
  quality: ImageQualityReport;
  dicom_metadata: DicomMetadataSummary | null;
  findings: PathologyFinding[];
  possible_findings: string[];
  limitations: string[];
  disclaimer: string;
  processing_time_ms: number;
}

export interface OcrReliabilityMetrics {
  ocr_used: boolean;
  reliable: boolean;
  page_count: number;
  mean_confidence: number | null;
  min_confidence: number | null;
  extracted_char_count: number;
  alphanumeric_ratio: number;
  warnings: string[];
}

export interface ReportSection {
  name: string;
  text: string;
}

export interface ExtractedReportFinding {
  term: string;
  matched_phrase: string;
  status: 'present' | 'absent_negated' | 'uncertain';
  polarity_cue: string | null;
  section: string;
  source_sentence: string;
}

export interface ExtractedRecommendation {
  recommendation_text: string;
  section: string;
  source_sentence: string;
}

export interface RadiologyReportAnalysisResponse {
  analysis_id: string;
  pipeline: 'radiology_report';
  input_format: 'PDF_TEXT' | 'PDF_SCANNED' | 'IMAGE_REPORT';
  extraction_method: 'pymupdf_digital_text' | 'rapidocr_scanned_pdf' | 'rapidocr_image';
  reliability_status: 'reliable' | 'unreliable_ocr';
  reliability_message: string | null;
  ocr_metrics: OcrReliabilityMetrics;
  sections: ReportSection[];
  extracted_findings: ExtractedReportFinding[];
  recommendations: ExtractedRecommendation[];
  plain_language_summary: string;
  extracted_text: string;
  limitations: string[];
  disclaimer: string;
  processing_time_ms: number;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  environment: string;
  imaging_model: string;
  imaging_device: string;
  ocr_engine: string;
  database: {
    connected: boolean;
    dialect?: string;
    error?: string;
  };
}

export interface HistoryRecordItem {
  id: string;
  created_at: string;
  pipeline: 'xray_image' | 'radiology_report' | string;
  input_format: string;
  content_sha256: string;
  overall_status: string;
  model_or_method: string;
  processing_time_ms: number;
  summary_payload: Record<string, unknown>;
}

export interface HistoryResponse {
  count: number;
  records: HistoryRecordItem[];
  database_connected: boolean;
  note?: string | null;
}

export type ActiveResult =
  | { kind: 'xray'; data: XRayAnalysisResponse; previewUrl?: string; fileName: string }
  | { kind: 'report'; data: RadiologyReportAnalysisResponse; previewUrl?: string; fileName: string }
  | { kind: 'multibone'; data: MultiBoneAnalysisResponse; previewUrl?: string; fileName: string };

export interface ModelRegistryEntry {
  model_id: string;
  model_name: string;
  model_version: string;
  architecture: string;
  training_dataset: string;
  supported_anatomy: string[];
  supported_task: string;
  patient_population: 'adult' | 'pediatric' | 'general_research';
  supported_input_formats: string[];
  preprocessing_requirements: string;
  checkpoint_location: string;
  checkpoint_present: boolean;
  status:
    | 'active_pretrained'
    | 'active_trained'
    | 'awaiting_training_checkpoint'
    | 'research_not_trained'
    | 'unsupported_no_validated_dataset';
  output_labels: string[];
  evaluation_results: Record<string, unknown> | null;
  license_info: string;
  limitations: string[];
}

export interface ModelRegistryResponse {
  total_models: number;
  active_models: number;
  models: ModelRegistryEntry[];
}

export interface AnatomyClassificationResponse {
  upload_id: string;
  detected_region: string;
  confidence: number | null;
  classification_method: string;
  requires_manual_selection: boolean;
  uncertainty_status: string;
  candidate_regions: string[];
  dicom_hints: Record<string, string | null>;
  warnings: string[];
  processing_time_ms: number;
}

export interface FractureDetectionBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  label: string;
}

export interface MultiBoneAnalysisResponse {
  upload_id: string;
  detected_region: string;
  region_source: string;
  selected_model: string | null;
  selected_model_id: string | null;
  model_version: string | null;
  supported_task: string | null;
  status:
    | 'completed'
    | 'inconclusive_abstained'
    | 'manual_region_required'
    | 'model_not_trained_yet'
    | 'unsupported_region';
  predicted_findings: Array<Record<string, unknown>>;
  raw_model_scores: Record<string, number>;
  calibrated_probabilities: Record<string, number> | null;
  detection_boxes: FractureDetectionBox[];
  image_quality_status: string;
  uncertainty_status: string;
  processing_errors: string[];
  human_review_status: string;
  limitations: string[];
  disclaimer: string;
  processing_time_ms: number;
}
