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
  | { kind: 'report'; data: RadiologyReportAnalysisResponse; previewUrl?: string; fileName: string };
