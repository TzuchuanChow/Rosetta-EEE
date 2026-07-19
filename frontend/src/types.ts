export type CEFRLevel = 'A1' | 'A2' | 'B1' | 'B2' | 'C1' | 'C2';

export interface Sentence {
  id: string;
  text: string;
  clean_text: string | null;
  start_ms: number;
  end_ms: number;
  duration_ms: number | null;
  index: number;
  language: string;
  source_file_id: string;
  metadata_json: string | null;
  cefr_level: CEFRLevel | null;
  created_at: string;
}

export interface SourceFile {
  id: string;
  filename: string;
  file_path: string;
  media_type: string;
  title: string | null;
  language: string;
  episode_number: number | null;
  season_number: number | null;
  uploaded_at: string;
  sentence_count: number;
}

export interface Annotation {
  id: string;
  sentence_id: string;
  label: boolean;
  backend_used: string | null;
  backend_score: number | null;
  annotated_at: string;
  batch_id: string | null;
  notes: string | null;
}

export interface ScoredSentence {
  sentence_id: string;
  text: string;
  score: number;
  explanation: string | null;
}

export interface BackendInfo {
  name: string;
  description: string;
  min_annotations: number;
  is_ready: boolean;
}

export interface BackendStatus {
  name: string;
  is_ready: boolean;
  needs_retraining: boolean;
  annotation_count_since_init: number;
}

export interface AnnotationStats {
  total_annotated: number;
  total_positive: number;
  total_negative: number;
  by_source: Record<string, { total: number; positive: number; negative: number }>;
  recent_batches: BatchSummary[];
}

export interface BatchSummary {
  batch_id: string;
  backend_name: string;
  created_at: string;
  annotation_count: number;
  precision_at_k: number | null;
}

export interface ActiveLearningBatch {
  batch_id: string;
  backend_name: string;
  candidates: ScoredSentence[];
  created_at: string;
}

export interface BackendComparison {
  sentence_id: string;
  text: string;
  scores: Record<string, number | null>;
  user_label: boolean | null;
}

export interface TranslationResult {
  sentence_id: string;
  original_text: string;
  original_audio_path: string | null;
  translations: Record<string, { text: string; audio_path: string | null }>;
}

export interface AudioClip {
  sentence_id: string;
  audio_path: string;
  duration_ms: number;
}

export interface ExportFile {
  filename: string;
  format: string;
  size_bytes: number;
  created_at: string;
  download_url: string;
}

export interface ParseStats {
  total_events: number;
  filtered_count: number;
  merged_count: number;
  source_format: string;
}

// Pipeline types
export interface PipelineConfig {
  name: string;
  recall_backend: string | null;
  rank_backend: string;
  explain_backend: string | null;
  recall_k: number;
}

export interface PipelineResult {
  pipeline_name: string;
  sentences: ScoredSentence[];
  metadata: {
    latency_ms: number;
    api_cost_usd: number;
    recall_count: number;
    stages_used: string[];
  };
}

export interface MatrixResult {
  pipeline_name: string;
  precision_at_5: number;
  precision_at_10: number;
  precision_at_20: number;
  ndcg: number;
  avg_latency_ms: number;
  api_cost_usd: number;
  recall_at_10: number;
}

// Screenshot type
export interface Screenshot {
  id: string;
  sentence_id: string;
  file_path: string;
  timestamp_ms: number;
  frame_type: 'start' | 'midpoint' | 'end';
  source_video_path: string | null;
  width: number | null;
  height: number | null;
  created_at: string;
}

// YouTube import result
export interface YouTubeImportResult {
  title: string;
  video_path: string | null;
  subtitle_files: {
    language: string;
    path: string;
    format: string;
    is_auto_generated: boolean;
  }[];
  metadata: {
    duration: number;
    upload_date: string;
    channel: string;
  };
}

// Context summary
export interface ContextSummary {
  sentence_id: string;
  text: string;
  summary: string;
  context_before: string[];
  context_after: string[];
  error?: string;
}

// Learning progress types
export type LearningStatus = 'new' | 'learning' | 'reviewing' | 'mastered';

export interface LearningRecord {
  record_id: string;
  sentence_id: string;
  status: LearningStatus;
  repetitions: number;
  ease_factor: number;
  interval_days: number;
  next_review: string | null;
  last_reviewed: string | null;
  review_count: number;
  correct_count: number;
  incorrect_count: number;
  notes: string | null;
}

export interface ProgressStats {
  total: number;
  by_status: Record<LearningStatus, number>;
  due_count: number;
  due_today: number;
  mastered: number;
  average_ease_factor: number;
}

export interface DueItem {
  record_id: string;
  sentence_id: string;
  text: string;
  status: LearningStatus;
  repetitions: number;
  ease_factor: number;
  interval_days: number;
  next_review: string | null;
  last_reviewed: string | null;
}

// Vocabulary types
export interface VocabItem {
  id: string;
  sentence_id: string;
  word: string;
  lemma: string | null;
  pos: string | null;
  definition: string | null;
  cefr_level: CEFRLevel | null;
  is_phrase: boolean;
  source: string | null;
  created_at: string;
}

// Variant types
export type VariantType = 'synonym' | 'simpler' | 'formal' | 'scenario';

export interface SentenceVariant {
  type: VariantType;
  text: string;
}

// Grammar types
export interface GrammarPoint {
  id: string;
  sentence_id: string;
  pattern_name: string;
  description: string;
  example: string | null;
  cefr_level: CEFRLevel | null;
  category: string | null;
  source: string | null;
  created_at: string;
}

export interface GrammarGroup {
  pattern_name: string;
  count: number;
  description: string;
  category: string | null;
  cefr_level: CEFRLevel | null;
}

// Evaluation types
export interface MetricsEntry {
  version: number;
  backend_name: string;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
  annotation_count: number;
  created_at: string;
}
