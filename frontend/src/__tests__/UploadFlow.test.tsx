import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import App from '../App';

describe('XRay Intelligence Frontend Upload Flow', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    if (!URL.createObjectURL) {
      URL.createObjectURL = vi.fn(() => 'blob:mock-preview');
    }
    if (!URL.revokeObjectURL) {
      URL.revokeObjectURL = vi.fn();
    }
  });

  it('navigates to Upload X-Ray, uploads a PNG, and displays inference results', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            app_name: 'XRay Intelligence',
            environment: 'development',
            imaging_model: 'densenet121-res224-all',
            imaging_device: 'cpu',
            ocr_engine: 'rapidocr',
            database: { connected: false, error: 'OperationalError' },
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/analyze/xray')) {
        return new Response(
          JSON.stringify({
            analysis_id: 'xray-123',
            pipeline: 'xray_image',
            input_format: 'PNG',
            model_name: 'densenet121-res224-all',
            model_checkpoint_cache: './ml/checkpoints',
            supported_scope: 'Adult frontal chest radiographs (PA/AP) only.',
            overall_status: 'completed',
            abstention_reasons: [],
            quality: {
              is_acceptable: true,
              status: 'pass',
              width: 256,
              height: 256,
              aspect_ratio: 1,
              dynamic_range: 180,
              mean_intensity: 120,
              std_intensity: 40,
              clipped_low_ratio: 0,
              clipped_high_ratio: 0,
              sharpness_score: 50,
              issues: [],
              warnings: [],
            },
            dicom_metadata: null,
            findings: [
              {
                label: 'Cardiomegaly',
                score: 0.68,
                status: 'elevated_signal',
                interpretation_note: 'Above operating threshold',
              },
            ],
            possible_findings: ['Cardiomegaly (score=0.680, elevated_signal)'],
            limitations: ['Uncalibrated scores only.'],
            disclaimer: 'Research prototype only.',
            processing_time_ms: 145.2,
          }),
          { status: 200 }
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    const xrayNav = screen.getByRole('button', { name: /Upload X-Ray/i });
    fireEvent.click(xrayNav);

    const fileInput = screen.getByTestId('file-upload-input') as HTMLInputElement;
    const sampleFile = new File(['png-bytes'], 'frontal.png', { type: 'image/png' });
    fireEvent.change(fileInput, { target: { files: [sampleFile] } });

    const submitBtn = screen.getByRole('button', { name: /Run Chest X-Ray Analysis/i });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(screen.getByText(/Chest X-Ray Analysis Results/i)).toBeInTheDocument();
    });
    expect(screen.getByText('Cardiomegaly')).toBeInTheDocument();
    expect(screen.getByText('0.680')).toBeInTheDocument();
  });

  it('navigates to Upload Report, uploads a PDF, and displays source-linked findings', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            app_name: 'XRay Intelligence',
            environment: 'development',
            imaging_model: 'densenet121-res224-all',
            imaging_device: 'cpu',
            ocr_engine: 'rapidocr',
            database: { connected: false },
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/analyze/report')) {
        return new Response(
          JSON.stringify({
            analysis_id: 'rep-456',
            pipeline: 'radiology_report',
            input_format: 'PDF_TEXT',
            extraction_method: 'pymupdf_digital_text',
            reliability_status: 'reliable',
            reliability_message: null,
            ocr_metrics: {
              ocr_used: false,
              reliable: true,
              page_count: 1,
              mean_confidence: null,
              min_confidence: null,
              extracted_char_count: 120,
              alphanumeric_ratio: 0.85,
              warnings: [],
            },
            sections: [{ name: 'Findings', text: 'No pneumothorax is seen.' }],
            extracted_findings: [
              {
                term: 'Pneumothorax',
                matched_phrase: 'pneumothorax',
                status: 'absent_negated',
                polarity_cue: 'no',
                section: 'Findings',
                source_sentence: 'No pneumothorax is seen.',
              },
            ],
            recommendations: [],
            plain_language_summary: 'Findings explicitly described as absent or ruled out: Pneumothorax.',
            extracted_text: 'FINDINGS:\nNo pneumothorax is seen.',
            limitations: ['Rule-based NLP.'],
            disclaimer: 'Research prototype only.',
            processing_time_ms: 12.4,
          }),
          { status: 200 }
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    fireEvent.click(screen.getByRole('button', { name: /Upload Report/i }));

    const fileInput = screen.getByTestId('file-upload-input') as HTMLInputElement;
    const pdfFile = new File(['%PDF-1.4'], 'report.pdf', { type: 'application/pdf' });
    fireEvent.change(fileInput, { target: { files: [pdfFile] } });

    fireEvent.click(screen.getByRole('button', { name: /Run Radiology Report Analysis/i }));

    await waitFor(() => {
      expect(screen.getByText(/Radiology Report Analysis Results/i)).toBeInTheDocument();
    });
    expect(screen.getByText('Pneumothorax')).toBeInTheDocument();
    expect(screen.getByText(/Negated \/ Absent/i)).toBeInTheDocument();
  });

  it('opens the Models Registry page and displays live model availability without fake metrics', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            app_name: 'XRay Intelligence',
            environment: 'development',
            imaging_model: 'densenet121-res224-all',
            imaging_device: 'cpu',
            ocr_engine: 'rapidocr',
            database: { connected: false },
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/models')) {
        return new Response(
          JSON.stringify({
            total_models: 2,
            active_models: 1,
            models: [
              {
                model_id: 'torchxrayvision_densenet121_chest',
                model_name: 'TorchXRayVision DenseNet121 (densenet121-res224-all)',
                model_version: '1.5.7',
                architecture: 'DenseNet-121',
                training_dataset: 'Pooled CXR',
                supported_anatomy: ['chest'],
                supported_task: 'Chest scoring',
                patient_population: 'adult',
                supported_input_formats: ['DICOM', 'PNG', 'JPEG'],
                preprocessing_requirements: 'XRV',
                checkpoint_location: 'ml/checkpoints/chest.pt',
                checkpoint_present: true,
                status: 'active_pretrained',
                output_labels: ['Cardiomegaly'],
                evaluation_results: null,
                license_info: 'Apache-2.0',
                limitations: ['Adult frontal only.'],
              },
              {
                model_id: 'mura_upper_extremity_abnormality',
                model_name: 'Model A — MURA Upper-Extremity Abnormality Classifier',
                model_version: '0.1.0',
                architecture: 'DenseNet-121',
                training_dataset: 'MURA',
                supported_anatomy: ['wrist', 'elbow'],
                supported_task: 'Upper-extremity normal vs abnormal',
                patient_population: 'adult',
                supported_input_formats: ['DICOM', 'PNG', 'JPEG'],
                preprocessing_requirements: 'ImageNet',
                checkpoint_location: 'ml/checkpoints/mura/best_model.pt',
                checkpoint_present: false,
                status: 'awaiting_training_checkpoint',
                output_labels: ['normal', 'abnormal'],
                evaluation_results: null,
                license_info: 'Stanford AIMI',
                limitations: ['Awaiting trained checkpoint.'],
              },
            ],
          }),
          { status: 200 }
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    vi.stubGlobal('fetch', fetchMock);
    render(<App />);

    fireEvent.click(screen.getByRole('button', { name: /Models/i }));

    await waitFor(() => {
      expect(screen.getByText(/MultiBone AI Model Registry/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Active \(Pretrained\)/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Awaiting Trained Checkpoint/i).length).toBeGreaterThanOrEqual(1);
  });
});
