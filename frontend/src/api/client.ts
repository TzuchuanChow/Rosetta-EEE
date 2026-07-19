import type {
  SourceFile, ScoredSentence, BackendInfo, BackendStatus, AnnotationStats,
  ActiveLearningBatch, BackendComparison, AudioClip, TranslationResult, ExportFile,
  PipelineConfig, PipelineResult, MatrixResult, Screenshot, CEFRLevel,
  LearningRecord, ProgressStats, DueItem, VocabItem, SentenceVariant,
  GrammarPoint, GrammarGroup,
} from '../types';

const BASE_URL = '/api';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  });
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(error.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// Upload endpoints
export const uploadApi = {
  list: () => request<SourceFile[]>('/upload/'),
  upload: async (file: File, metadata: Record<string, string>) => {
    const formData = new FormData();
    formData.append('file', file);
    Object.entries(metadata).forEach(([k, v]) => formData.append(k, v));
    const res = await fetch(`${BASE_URL}/upload/`, { method: 'POST', body: formData });
    if (!res.ok) throw new Error((await res.json().catch(() => ({ detail: res.statusText }))).detail);
    return res.json();
  },
  get: (id: string) => request<SourceFile>(`/upload/${id}`),
  getSentences: (id: string, offset = 0, limit = 50, annotatedOnly = false) =>
    request<any>(`/upload/${id}/sentences?offset=${offset}&limit=${limit}&annotated_only=${annotatedOnly}`),
  delete: (id: string) => request<{ message: string }>(`/upload/${id}`, { method: 'DELETE' }),
};

// Annotation endpoints
export const annotationApi = {
  submit: (annotations: { sentence_id: string; label: boolean; batch_id?: string }[]) =>
    request<{ saved_count: number; total_annotations: number }>('/annotations/', {
      method: 'POST',
      body: JSON.stringify({ annotations }),
    }),
  list: (params?: { source_id?: string; limit?: number; offset?: number }) => {
    const search = new URLSearchParams();
    if (params?.source_id) search.set('source_id', params.source_id);
    if (params?.limit) search.set('limit', String(params.limit));
    if (params?.offset) search.set('offset', String(params.offset));
    return request<any>(`/annotations/?${search}`);
  },
  stats: () => request<AnnotationStats>('/annotations/stats'),
  startActiveLearning: (body: { source_id?: string; backend_name?: string; batch_size?: number }) =>
    request<ActiveLearningBatch>('/annotations/active-learning/start', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  submitActiveLearning: (batchId: string, results: { sentence_id: string; label: boolean }[]) =>
    request<any>(`/annotations/active-learning/submit`, {
      method: 'POST',
      body: JSON.stringify({ batch_id: batchId, results }),
    }),
  compare: (body: { source_id?: string; backends: string[]; batch_size: number }) =>
    request<{ results: BackendComparison[] }>('/annotations/active-learning/compare', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
};

// Backend endpoints
export const backendApi = {
  list: () => request<{ backends: BackendInfo[] }>('/backends/'),
  initialize: (name: string) =>
    request<{ status: string; annotation_count: number }>(`/backends/${name}/initialize`, { method: 'POST' }),
  status: (name: string) => request<BackendStatus>(`/backends/${name}/status`),
  score: (name: string, sentenceIds: string[], nToScore?: number) =>
    request<{ results: ScoredSentence[] }>(`/backends/${name}/score`, {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, n_to_score: nToScore }),
    }),
  compare: (sentenceIds: string[], backends: string[]) =>
    request<any>('/backends/compare', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, backends }),
    }),
};

// Audio endpoints
export const audioApi = {
  extract: (sentenceIds: string[], sourceAudioPath?: string) =>
    request<{ clips: AudioClip[] }>('/audio/extract', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, source_audio_path: sourceAudioPath }),
    }),
  stitch: (sentenceIds: string[], outputName?: string) =>
    request<{ output_path: string; total_duration_ms: number; clip_count: number }>('/audio/stitch', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, output_name: outputName }),
    }),
  getAudioUrl: (sentenceId: string) => `${BASE_URL}/audio/${sentenceId}`,
  translateAndSpeak: (sentenceIds: string[], targetLanguages: string[]) =>
    request<{ results: TranslationResult[] }>('/audio/translate-and-speak', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, target_languages: targetLanguages }),
    }),
};

// Export endpoints
export const exportApi = {
  export: (body: { sentence_ids?: string[]; formats: string[]; target_languages?: string[]; deck_name?: string }) =>
    request<{ exports: Record<string, string> }>('/export/', { method: 'POST', body: JSON.stringify(body) }),
  getDownloadUrl: (filename: string) => `${BASE_URL}/export/download/${filename}`,
  history: () => request<{ exports: ExportFile[] }>('/export/history'),
  preview: (params?: { source_id?: string; min_score?: number }) => {
    const search = new URLSearchParams();
    if (params?.source_id) search.set('source_id', params.source_id);
    if (params?.min_score) search.set('min_score', String(params.min_score));
    return request<any>(`/export/preview/?${search}`);
  },
};

// YouTube import endpoints
export const youtubeApi = {
  importFromUrl: (url: string, languages?: string[], downloadVideo?: boolean) =>
    request<{ title: string; video_path: string | null; subtitle_files: any[]; metadata: any }>(
      '/upload/youtube',
      {
        method: 'POST',
        body: JSON.stringify({ url, languages, download_video: downloadVideo }),
      }
    ),
};

// Pipeline endpoints
export const pipelineApi = {
  list: () => request<{ pipelines: PipelineConfig[] }>('/pipelines/'),
  create: (config: PipelineConfig) =>
    request<PipelineConfig>('/pipelines/', { method: 'POST', body: JSON.stringify(config) }),
  delete: (name: string) =>
    request<{ message: string }>(`/pipelines/${name}`, { method: 'DELETE' }),
  run: (name: string, sentenceIds: string[], nResults?: number) =>
    request<PipelineResult>(`/pipelines/${name}/run`, {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, n_results: nResults }),
    }),
  compare: (pipelineNames: string[], sentenceIds: string[]) =>
    request<Record<string, PipelineResult>>('/pipelines/compare', {
      method: 'POST',
      body: JSON.stringify({ pipeline_names: pipelineNames, sentence_ids: sentenceIds }),
    }),
  matrix: (sentenceIds: string[]) =>
    request<{ results: MatrixResult[] }>('/pipelines/matrix', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds }),
    }),
};

// Screenshot endpoints
export const screenshotApi = {
  extract: (sentenceIds: string[], videoPath: string, mode: string = 'midpoint') =>
    request<{ screenshots: Screenshot[] }>('/media/screenshots', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, video_path: videoPath, mode }),
    }),
  getUrl: (screenshotId: string) => `${BASE_URL}/media/screenshots/${screenshotId}`,
  list: (sentenceId: string) =>
    request<{ screenshots: Screenshot[] }>(`/media/screenshots?sentence_id=${sentenceId}`),
};

// Context summary endpoints
export const contextSummaryApi = {
  summarize: (sentenceIds: string[], nBefore = 3, nAfter = 3) =>
    request<{ summaries: any[]; total: number }>('/media/summarize', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds, n_before: nBefore, n_after: nAfter }),
    }),
  get: (sentenceId: string) =>
    request<any>(`/media/summarize/${sentenceId}`),
};

// Sentence endpoints
export const sentenceApi = {
  get: (sentenceId: string) =>
    request<any>(`/sentences/${sentenceId}`),
  grade: (sentenceId: string) =>
    request<{ sentence_id: string; text: string; cefr_level: CEFRLevel; graded_at: string }>(
      `/sentences/${sentenceId}/grade`, { method: 'POST' }
    ),
  batchGrade: (sentenceIds: string[]) =>
    request<{ results: { sentence_id: string; text: string; cefr_level: CEFRLevel }[]; graded_count: number }>(
      '/sentences/batch-grade', { method: 'POST', body: JSON.stringify({ sentence_ids: sentenceIds }) }
    ),
  variants: (sentenceId: string) =>
    request<{ sentence_id: string; original: string; variants: SentenceVariant[] }>(
      `/sentences/${sentenceId}/variants`, { method: 'POST' }
    ),
  batchVariants: (sentenceIds: string[]) =>
    request<{ results: Record<string, SentenceVariant[]> }>(
      '/sentences/batch-variants', { method: 'POST', body: JSON.stringify({ sentence_ids: sentenceIds }) }
    ),
};

// Progress / SRS endpoints
export const progressApi = {
  record: (sentenceId: string, quality: number, notes?: string) =>
    request<LearningRecord & { created: boolean }>('/progress/record', {
      method: 'POST',
      body: JSON.stringify({ sentence_id: sentenceId, quality, notes }),
    }),
  stats: () => request<ProgressStats>('/progress/stats'),
  due: (limit = 50) => request<{ items: DueItem[]; total: number }>(`/progress/due?limit=${limit}`),
  get: (sentenceId: string) => request<any>(`/progress/${sentenceId}`),
  start: (sentenceIds: string[]) =>
    request<{ created_count: number }>('/progress/start', {
      method: 'POST',
      body: JSON.stringify({ sentence_ids: sentenceIds }),
    }),
};

// Vocabulary endpoints
export const vocabApi = {
  extract: (sentenceId: string, definitionLang = 'zh', minCefr = 'A1') =>
    request<{ sentence_id: string; words: VocabItem[]; count: number }>('/vocab/extract', {
      method: 'POST',
      body: JSON.stringify({ sentence_id: sentenceId, definition_lang: definitionLang, min_cefr: minCefr }),
    }),
  batchExtract: (sentenceIds: string[], definitionLang = 'zh') =>
    request<{ results: Record<string, VocabItem[]>; total_words: number; sentences_processed: number }>(
      '/vocab/batch-extract', {
        method: 'POST',
        body: JSON.stringify({ sentence_ids: sentenceIds, definition_lang: definitionLang }),
      }
    ),
  list: (params?: { limit?: number; offset?: number; cefr_level?: string; pos?: string; sentence_id?: string }) => {
    const search = new URLSearchParams();
    if (params?.limit) search.set('limit', String(params.limit));
    if (params?.offset) search.set('offset', String(params.offset));
    if (params?.cefr_level) search.set('cefr_level', params.cefr_level);
    if (params?.pos) search.set('pos', params.pos);
    if (params?.sentence_id) search.set('sentence_id', params.sentence_id);
    return request<{ items: VocabItem[]; total: number; limit: number; offset: number }>(`/vocab/?${search}`);
  },
  get: (vocabId: string) => request<VocabItem>(`/vocab/${vocabId}`),
  delete: (sentenceId: string) =>
    request<{ deleted: number; sentence_id: string }>(`/vocab/${sentenceId}`, { method: 'DELETE' }),
};

// Grammar endpoints
export const grammarApi = {
  annotate: (sentenceId: string) =>
    request<{ sentence_id: string; text: string; patterns: GrammarPoint[]; count: number }>(
      `/grammar/${sentenceId}/annotate`, { method: 'POST' }
    ),
  batchAnnotate: (sentenceIds: string[]) =>
    request<{ results: Record<string, GrammarPoint[]>; total_patterns: number; sentences_processed: number }>(
      '/grammar/batch-annotate', { method: 'POST', body: JSON.stringify({ sentence_ids: sentenceIds }) }
    ),
  list: (params?: { limit?: number; offset?: number; category?: string; cefr_level?: string; sentence_id?: string }) => {
    const search = new URLSearchParams();
    if (params?.limit) search.set('limit', String(params.limit));
    if (params?.offset) search.set('offset', String(params.offset));
    if (params?.category) search.set('category', params.category);
    if (params?.cefr_level) search.set('cefr_level', params.cefr_level);
    if (params?.sentence_id) search.set('sentence_id', params.sentence_id);
    return request<{ items: GrammarPoint[]; total: number; limit: number; offset: number }>(`/grammar/?${search}`);
  },
  groups: () => request<GrammarGroup[]>('/grammar/groups'),
  get: (grammarId: string) => request<GrammarPoint>(`/grammar/${grammarId}`),
  delete: (sentenceId: string) =>
    request<{ deleted: number; sentence_id: string }>(`/grammar/${sentenceId}`, { method: 'DELETE' }),
};

// Evaluation endpoints
export const evaluationApi = {
  run: (backendName = 'fewshot_llm') =>
    request<{ backend_name: string; version: number; train_size: number; test_size: number; metrics: Record<string, number>; batch_id: string }>(
      `/evaluation/run?backend_name=${backendName}`
    ),
  metrics: (limit = 50) =>
    request<{ items: MetricsEntry[]; total: number }>(`/evaluation/metrics?limit=${limit}`),
};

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
