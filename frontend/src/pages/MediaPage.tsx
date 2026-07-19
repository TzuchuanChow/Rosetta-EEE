import { useState, useCallback } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { audioApi, screenshotApi, uploadApi, exportApi } from '../api/client';
import type { AudioClip, TranslationResult, Screenshot } from '../types';

// ---- Tab types ----
type Tab = 'audio-extraction' | 'screenshots' | 'cross-language';

// ---- Tab state ----
type TabState = 'idle' | 'loading' | 'processing' | 'done' | 'error';

// ---- Screenshot mode ----
type ScreenshotMode = 'midpoint' | 'start_mid_end';

// ---- Supported languages ----
const TARGET_LANGUAGES = [
  { code: 'fr', label: 'French' },
  { code: 'es', label: 'Spanish' },
  { code: 'de', label: 'German' },
  { code: 'ja', label: 'Japanese' },
  { code: 'zh', label: 'Chinese' },
  { code: 'it', label: 'Italian' },
  { code: 'pt', label: 'Portuguese' },
  { code: 'ko', label: 'Korean' },
] as const;

// ---- Inline SVG icons ----
const Spinner = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={`animate-spin ${className}`} fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
  </svg>
);

const PlayIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="currentColor" viewBox="0 0 20 20">
    <path fillRule="evenodd"
      d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z"
      clipRule="evenodd" />
  </svg>
);

const DownloadIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
  </svg>
);

const CheckIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
  </svg>
);

const ImageIcon = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
  </svg>
);

const GridIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M4 6a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2H6a2 2 0 01-2-2V6zm10 0a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2h-2a2 2 0 01-2-2V6zM4 16a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2H6a2 2 0 01-2-2v-2zm10 0a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2h-2a2 2 0 01-2-2v-2z" />
  </svg>
);

const XIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="currentColor" viewBox="0 0 20 20">
    <path fillRule="evenodd"
      d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
      clipRule="evenodd" />
  </svg>
);

// ---- Helper: format time ----
function formatTimestamp(ms: number): string {
  const totalSeconds = ms / 1000;
  const m = Math.floor(totalSeconds / 60);
  const s = Math.floor(totalSeconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

// ---- Helper: fetch positively annotated sentences ----
async function fetchPositiveSentences(sourceId: string) {
  const res = await fetch(`/api/annotations/?source_id=${sourceId}&limit=500`);
  if (!res.ok) throw new Error('Failed to fetch annotations');
  const data = await res.json();
  const positiveAnnotations = (data.annotations || []).filter(
    (a: any) => a.label === true
  );
  if (positiveAnnotations.length === 0) return [];

  const sentenceRes = await fetch(
    `/api/upload/${sourceId}/sentences?offset=0&limit=1000&annotated_only=true`
  );
  if (!sentenceRes.ok) throw new Error('Failed to fetch sentences');
  const sentenceData = await sentenceRes.json();
  const sentences = sentenceData.sentences || [];

  return sentences
    .filter((s: any) =>
      positiveAnnotations.some((a: any) => a.sentence_id === s.id)
    )
    .map((s: any) => ({
      id: s.id,
      text: s.text,
      index: s.index,
      start_ms: s.start_ms,
      end_ms: s.end_ms,
    }));
}

// ============================================================
// Tab 1: Audio Extraction
// ============================================================
function AudioExtractionTab() {
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [selectedSentenceIds, setSelectedSentenceIds] = useState<Set<string>>(new Set());
  const [extractedClips, setExtractedClips] = useState<AudioClip[]>([]);
  const [stitchedPath, setStitchedPath] = useState<string | null>(null);
  const [tabState, setTabState] = useState<TabState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [sourceAudioPath, setSourceAudioPath] = useState<string>('');

  const { data: files, isLoading: filesLoading } = useQuery({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const { data: positiveSentences, isLoading: sentencesLoading } = useQuery({
    queryKey: ['media-audio-positive-sentences', selectedSourceId],
    queryFn: () => fetchPositiveSentences(selectedSourceId),
    enabled: !!selectedSourceId,
  });

  const extractMutation = useMutation({
    mutationFn: () =>
      audioApi.extract(
        Array.from(selectedSentenceIds),
        sourceAudioPath || undefined
      ),
    onMutate: () => {
      setTabState('processing');
      setErrorMessage(null);
    },
    onSuccess: (data: { clips: AudioClip[] }) => {
      setExtractedClips(data.clips);
      setTabState('done');
    },
    onError: (err: Error) => {
      setErrorMessage(err.message);
      setTabState('error');
    },
  });

  const stitchMutation = useMutation({
    mutationFn: () => audioApi.stitch(Array.from(selectedSentenceIds)),
    onMutate: () => {
      setTabState('processing');
      setErrorMessage(null);
    },
    onSuccess: (data: { output_path: string; total_duration_ms: number; clip_count: number }) => {
      setStitchedPath(data.output_path);
      setTabState('done');
    },
    onError: (err: Error) => {
      setErrorMessage(err.message);
      setTabState('error');
    },
  });

  const toggleSentence = useCallback((id: string) => {
    setSelectedSentenceIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    setTabState('idle');
  }, []);

  const selectAll = useCallback(() => {
    if (!positiveSentences) return;
    setSelectedSentenceIds(new Set(positiveSentences.map((s: any) => s.id)));
  }, [positiveSentences]);

  const clearSelection = useCallback(() => {
    setSelectedSentenceIds(new Set());
    setExtractedClips([]);
    setStitchedPath(null);
    setTabState('idle');
  }, []);

  const handleSourceChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    setSelectedSourceId(e.target.value);
    setSelectedSentenceIds(new Set());
    setExtractedClips([]);
    setStitchedPath(null);
    setTabState('idle');
    setErrorMessage(null);
  };

  const hasSentences = positiveSentences && positiveSentences.length > 0;
  const selectionCount = selectedSentenceIds.size;
  const hasExtractedClips = extractedClips.length > 0;

  return (
    <div className="space-y-6">
      {/* Source file selector */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="audio-ext-source" className="block text-sm font-medium text-gray-700 mb-1.5">
              Source File
            </label>
            {filesLoading ? (
              <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                <Spinner className="w-4 h-4" />
                Loading files...
              </div>
            ) : (
              <select
                id="audio-ext-source"
                value={selectedSourceId}
                onChange={handleSourceChange}
                className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                           bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                           outline-none transition-shadow"
              >
                <option value="">Select a source file...</option>
                {files?.map(f => (
                  <option key={f.id} value={f.id}>
                    {f.title ?? f.filename} ({f.sentence_count} sentences)
                  </option>
                ))}
              </select>
            )}
          </div>
          <div>
            <label htmlFor="source-audio-path" className="block text-sm font-medium text-gray-700 mb-1.5">
              Video / Audio File Path
            </label>
            <input
              id="source-audio-path"
              type="text"
              value={sourceAudioPath}
              onChange={e => setSourceAudioPath(e.target.value)}
              placeholder="/path/to/video.mkv (leave empty for default)"
              className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                         bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                         outline-none transition-shadow"
            />
            <p className="mt-1.5 text-xs text-gray-400">
              Optional: path to the video or audio file for extraction.
            </p>
          </div>
        </div>
      </div>

      {/* Sentence selection */}
      {selectedSourceId && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-gray-900">
              Positively Annotated Sentences
            </h3>
            {hasSentences && (
              <div className="flex items-center gap-2">
                <button
                  onClick={selectAll}
                  className="px-3 py-1 text-xs font-medium text-blue-600 bg-blue-50 rounded-md
                             hover:bg-blue-100 transition-colors"
                >
                  Select All
                </button>
                <button
                  onClick={clearSelection}
                  className="px-3 py-1 text-xs font-medium text-gray-500 bg-gray-100 rounded-md
                             hover:bg-gray-200 transition-colors"
                >
                  Clear
                </button>
              </div>
            )}
          </div>

          {sentencesLoading ? (
            <div className="flex items-center gap-2 text-sm text-gray-400 py-8 justify-center">
              <Spinner className="w-4 h-4" />
              Loading sentences...
            </div>
          ) : !hasSentences ? (
            <p className="text-sm text-gray-400 py-8 text-center">
              No positively annotated sentences found for this source file.
            </p>
          ) : (
            <div className="max-h-80 overflow-y-auto space-y-1 pr-1">
              {positiveSentences!.map((s: any) => (
                <label
                  key={s.id}
                  className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                    selectedSentenceIds.has(s.id)
                      ? 'border-blue-300 bg-blue-50'
                      : 'border-gray-100 hover:border-gray-200 bg-white'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selectedSentenceIds.has(s.id)}
                    onChange={() => toggleSentence(s.id)}
                    className="mt-0.5 h-4 w-4 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                  />
                  <div className="flex-1 min-w-0">
                    <span className="text-xs font-mono text-gray-400 mr-2">#{s.index}</span>
                    <span className="text-sm text-gray-700 leading-snug">{s.text}</span>
                  </div>
                </label>
              ))}
            </div>
          )}

          {hasSentences && (
            <p className="mt-3 text-xs text-gray-500">
              {selectionCount} of {positiveSentences?.length ?? 0} sentences selected
            </p>
          )}
        </div>
      )}

      {/* Action buttons */}
      {hasSentences && selectionCount > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => extractMutation.mutate()}
              disabled={extractMutation.isPending || stitchMutation.isPending}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white
                         bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50
                         disabled:cursor-not-allowed transition-colors"
            >
              {extractMutation.isPending ? (
                <>
                  <Spinner className="w-4 h-4" />
                  Extracting...
                </>
              ) : (
                <>
                  <PlayIcon className="w-4 h-4" />
                  Extract Audio Clips
                </>
              )}
            </button>

            {hasExtractedClips && (
              <button
                onClick={() => stitchMutation.mutate()}
                disabled={extractMutation.isPending || stitchMutation.isPending}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white
                           bg-emerald-600 rounded-lg hover:bg-emerald-700 disabled:opacity-50
                           disabled:cursor-not-allowed transition-colors"
              >
                {stitchMutation.isPending ? (
                  <>
                    <Spinner className="w-4 h-4" />
                    Stitching...
                  </>
                ) : (
                  'Stitch into Compilation'
                )}
              </button>
            )}
          </div>

          {/* Progress indicator */}
          {tabState === 'processing' && (
            <div className="mt-4">
              <div className="w-full h-2 bg-gray-100 rounded-full overflow-hidden">
                <div className="h-full bg-blue-500 rounded-full animate-pulse w-3/4" />
              </div>
              <p className="mt-2 text-xs text-gray-500">
                {extractMutation.isPending
                  ? 'Extracting audio clips...'
                  : 'Stitching audio clips...'}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Error state */}
      {tabState === 'error' && errorMessage && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-4 flex items-start gap-3">
          <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd" />
          </svg>
          <div className="flex-1">
            <p className="text-sm font-medium text-red-800">Error</p>
            <p className="text-sm text-red-600 mt-0.5">{errorMessage}</p>
          </div>
          <button
            onClick={() => { setErrorMessage(null); setTabState('idle'); }}
            className="text-red-400 hover:text-red-600 flex-shrink-0"
          >
            <XIcon className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Extracted clips */}
      {hasExtractedClips && tabState !== 'processing' && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <h3 className="text-sm font-semibold text-gray-900 mb-4">
            Extracted Clips ({extractedClips.length})
          </h3>
          <div className="space-y-3">
            {extractedClips.map(clip => {
              const sentence = positiveSentences?.find((s: any) => s.id === clip.sentence_id);
              return (
                <div
                  key={clip.sentence_id}
                  className="flex items-center gap-3 p-3 rounded-lg border border-gray-100 bg-gray-50"
                >
                  <div className="flex-1 min-w-0">
                    <p className="text-xs text-gray-500 mb-1">
                      #{sentence?.index ?? '?'} &middot; {clip.duration_ms}ms
                    </p>
                    <p className="text-sm text-gray-700 truncate">
                      {sentence?.text ?? clip.sentence_id}
                    </p>
                  </div>
                  <audio
                    controls
                    src={audioApi.getAudioUrl(clip.sentence_id)}
                    className="h-8 w-48 flex-shrink-0"
                    preload="metadata"
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Stitched audio */}
      {stitchedPath && (
        <div className="bg-emerald-50 rounded-xl border border-emerald-200 shadow-sm p-6">
          <div className="flex items-center gap-3 mb-3">
            <CheckIcon className="w-5 h-5 text-emerald-600" />
            <h3 className="text-sm font-semibold text-emerald-900">Compilation Ready</h3>
          </div>
          <audio
            controls
            src={`/api/export/download/${stitchedPath}`}
            className="w-full mb-3"
            preload="metadata"
          />
          <a
            href={`/api/export/download/${stitchedPath}`}
            download
            className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-emerald-700
                       bg-emerald-100 rounded-lg hover:bg-emerald-200 transition-colors"
          >
            <DownloadIcon className="w-4 h-4" />
            Download Compilation
          </a>
        </div>
      )}
    </div>
  );
}

// ============================================================
// Tab 2: Screenshots
// ============================================================
function ScreenshotsTab() {
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [videoPath, setVideoPath] = useState<string>('');
  const [selectedSentenceIds, setSelectedSentenceIds] = useState<Set<string>>(new Set());
  const [mode, setMode] = useState<ScreenshotMode>('midpoint');
  const [screenshots, setScreenshots] = useState<Screenshot[]>([]);
  const [tabState, setTabState] = useState<TabState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [enlargedScreenshot, setEnlargedScreenshot] = useState<Screenshot | null>(null);
  const [contactSheetSentences, setContactSheetSentences] = useState<Set<string>>(new Set());

  const { data: files, isLoading: filesLoading } = useQuery({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const { data: positiveSentences, isLoading: sentencesLoading } = useQuery({
    queryKey: ['media-screenshot-positive-sentences', selectedSourceId],
    queryFn: () => fetchPositiveSentences(selectedSourceId),
    enabled: !!selectedSourceId,
  });

  const extractScreenshotsMutation = useMutation({
    mutationFn: () =>
      screenshotApi.extract(
        Array.from(selectedSentenceIds),
        videoPath,
        mode
      ),
    onMutate: () => {
      setTabState('processing');
      setErrorMessage(null);
    },
    onSuccess: (data: { screenshots: Screenshot[] }) => {
      setScreenshots(data.screenshots);
      setTabState('done');
    },
    onError: (err: Error) => {
      setErrorMessage(err.message);
      setTabState('error');
    },
  });

  const toggleSentence = useCallback((id: string) => {
    setSelectedSentenceIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    setTabState('idle');
  }, []);

  const toggleContactSheetSentence = useCallback((id: string) => {
    setContactSheetSentences(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const selectAll = useCallback(() => {
    if (!positiveSentences) return;
    setSelectedSentenceIds(new Set(positiveSentences.map((s: any) => s.id)));
  }, [positiveSentences]);

  const clearSelection = useCallback(() => {
    setSelectedSentenceIds(new Set());
    setScreenshots([]);
    setTabState('idle');
  }, []);

  const handleSourceChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    setSelectedSourceId(e.target.value);
    setSelectedSentenceIds(new Set());
    setScreenshots([]);
    setTabState('idle');
    setErrorMessage(null);
  };

  const hasSentences = positiveSentences && positiveSentences.length > 0;
  const selectionCount = selectedSentenceIds.size;
  const hasScreenshots = screenshots.length > 0;

  // Group screenshots by sentence_id
  const screenshotsBySentence: Record<string, Screenshot[]> = {};
  screenshots.forEach(ss => {
    if (!screenshotsBySentence[ss.sentence_id]) {
      screenshotsBySentence[ss.sentence_id] = [];
    }
    screenshotsBySentence[ss.sentence_id].push(ss);
  });

  return (
    <div className="space-y-6">
      {/* Source file + video path */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="screenshot-source" className="block text-sm font-medium text-gray-700 mb-1.5">
              Source File
            </label>
            {filesLoading ? (
              <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                <Spinner className="w-4 h-4" />
                Loading files...
              </div>
            ) : (
              <select
                id="screenshot-source"
                value={selectedSourceId}
                onChange={handleSourceChange}
                className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                           bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                           outline-none transition-shadow"
              >
                <option value="">Select a source file...</option>
                {files?.map(f => (
                  <option key={f.id} value={f.id}>
                    {f.title ?? f.filename} ({f.sentence_count} sentences)
                  </option>
                ))}
              </select>
            )}
          </div>
          <div>
            <label htmlFor="screenshot-video-path" className="block text-sm font-medium text-gray-700 mb-1.5">
              Video File Path
            </label>
            <input
              id="screenshot-video-path"
              type="text"
              value={videoPath}
              onChange={e => setVideoPath(e.target.value)}
              placeholder="/path/to/video.mkv"
              className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                         bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                         outline-none transition-shadow"
            />
          </div>
        </div>

        {/* Mode selector */}
        <div className="mt-4">
          <span className="block text-sm font-medium text-gray-700 mb-2">
            Screenshot Mode
          </span>
          <div className="flex gap-2">
            <button
              onClick={() => setMode('midpoint')}
              className={`px-4 py-2 text-sm font-medium rounded-lg border transition-colors ${
                mode === 'midpoint'
                  ? 'border-blue-300 bg-blue-50 text-blue-700'
                  : 'border-gray-200 bg-white text-gray-600 hover:border-gray-300'
              }`}
            >
              Midpoint
            </button>
            <button
              onClick={() => setMode('start_mid_end')}
              className={`px-4 py-2 text-sm font-medium rounded-lg border transition-colors ${
                mode === 'start_mid_end'
                  ? 'border-blue-300 bg-blue-50 text-blue-700'
                  : 'border-gray-200 bg-white text-gray-600 hover:border-gray-300'
              }`}
            >
              Start + Mid + End
            </button>
          </div>
        </div>
      </div>

      {/* Sentence selection */}
      {selectedSourceId && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-gray-900">
              Sentences with Timestamps
            </h3>
            {hasSentences && (
              <div className="flex items-center gap-2">
                <button
                  onClick={selectAll}
                  className="px-3 py-1 text-xs font-medium text-blue-600 bg-blue-50 rounded-md
                             hover:bg-blue-100 transition-colors"
                >
                  Select All
                </button>
                <button
                  onClick={clearSelection}
                  className="px-3 py-1 text-xs font-medium text-gray-500 bg-gray-100 rounded-md
                             hover:bg-gray-200 transition-colors"
                >
                  Clear
                </button>
              </div>
            )}
          </div>

          {sentencesLoading ? (
            <div className="flex items-center gap-2 text-sm text-gray-400 py-8 justify-center">
              <Spinner className="w-4 h-4" />
              Loading sentences...
            </div>
          ) : !hasSentences ? (
            <p className="text-sm text-gray-400 py-8 text-center">
              No positively annotated sentences found for this source file.
            </p>
          ) : (
            <div className="max-h-80 overflow-y-auto space-y-1 pr-1">
              {positiveSentences!.map((s: any) => (
                <label
                  key={s.id}
                  className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                    selectedSentenceIds.has(s.id)
                      ? 'border-blue-300 bg-blue-50'
                      : 'border-gray-100 hover:border-gray-200 bg-white'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selectedSentenceIds.has(s.id)}
                    onChange={() => toggleSentence(s.id)}
                    className="mt-0.5 h-4 w-4 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                  />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-0.5">
                      <span className="text-xs font-mono text-gray-400">#{s.index}</span>
                      {s.start_ms != null && s.end_ms != null && (
                        <span className="text-xs text-gray-400 tabular-nums">
                          {formatTimestamp(s.start_ms)} &ndash; {formatTimestamp(s.end_ms)}
                        </span>
                      )}
                    </div>
                    <span className="text-sm text-gray-700 leading-snug">{s.text}</span>
                  </div>
                </label>
              ))}
            </div>
          )}

          {hasSentences && (
            <p className="mt-3 text-xs text-gray-500">
              {selectionCount} of {positiveSentences?.length ?? 0} sentences selected
            </p>
          )}
        </div>
      )}

      {/* Extract button */}
      {hasSentences && selectionCount > 0 && videoPath && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <button
            onClick={() => extractScreenshotsMutation.mutate()}
            disabled={extractScreenshotsMutation.isPending}
            className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white
                       bg-violet-600 rounded-lg hover:bg-violet-700 disabled:opacity-50
                       disabled:cursor-not-allowed transition-colors"
          >
            {extractScreenshotsMutation.isPending ? (
              <>
                <Spinner className="w-4 h-4" />
                Extracting Screenshots...
              </>
            ) : (
              <>
                <ImageIcon className="w-4 h-4" />
                Extract Screenshots
              </>
            )}
          </button>

          {/* Progress indicator */}
          {tabState === 'processing' && (
            <div className="mt-4">
              <div className="w-full h-2 bg-gray-100 rounded-full overflow-hidden">
                <div className="h-full bg-violet-500 rounded-full animate-pulse w-3/4" />
              </div>
              <p className="mt-2 text-xs text-gray-500">
                Extracting screenshots for {selectionCount} sentences...
              </p>
            </div>
          )}
        </div>
      )}

      {/* Error */}
      {tabState === 'error' && errorMessage && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-4 flex items-start gap-3">
          <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd" />
          </svg>
          <div className="flex-1">
            <p className="text-sm font-medium text-red-800">Error</p>
            <p className="text-sm text-red-600 mt-0.5">{errorMessage}</p>
          </div>
          <button
            onClick={() => { setErrorMessage(null); setTabState('idle'); }}
            className="text-red-400 hover:text-red-600 flex-shrink-0"
          >
            <XIcon className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Screenshots grid */}
      {hasScreenshots && tabState !== 'processing' && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-gray-900">
              Extracted Screenshots ({screenshots.length})
            </h3>
            {Object.keys(screenshotsBySentence).length > 0 && (
              <button
                onClick={() => {
                  // Export contact sheet: open download URLs for selected sentences
                  const selectedIds = contactSheetSentences.size > 0
                    ? Array.from(contactSheetSentences)
                    : Object.keys(screenshotsBySentence);
                  selectedIds.forEach(sid => {
                    const ss = screenshotsBySentence[sid];
                    if (ss && ss.length > 0) {
                      window.open(screenshotApi.getUrl(ss[0].id), '_blank');
                    }
                  });
                }}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-violet-700
                           bg-violet-100 rounded-lg hover:bg-violet-200 transition-colors"
              >
                <GridIcon className="w-4 h-4" />
                Create Contact Sheet
              </button>
            )}
          </div>

          {/* Sentence groups with screenshots */}
          <div className="space-y-6">
            {Object.entries(screenshotsBySentence).map(([sentenceId, ssList]) => {
              const sentence = positiveSentences?.find((s: any) => s.id === sentenceId);
              return (
                <div key={sentenceId}>
                  <div className="flex items-center gap-2 mb-3">
                    <input
                      type="checkbox"
                      checked={contactSheetSentences.has(sentenceId)}
                      onChange={() => toggleContactSheetSentence(sentenceId)}
                      className="h-3.5 w-3.5 text-violet-600 rounded border-gray-300 focus:ring-violet-500"
                    />
                    <span className="text-xs font-mono text-gray-400">#{sentence?.index ?? '?'}</span>
                    <span className="text-sm text-gray-700 leading-snug truncate flex-1">
                      {sentence?.text ?? sentenceId}
                    </span>
                    <span className="text-xs text-gray-400">
                      {ssList.length} frame{ssList.length > 1 ? 's' : ''}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                    {ssList.map(ss => (
                      <button
                        key={ss.id}
                        onClick={() => setEnlargedScreenshot(ss)}
                        className="relative group rounded-lg overflow-hidden border border-gray-200
                                   hover:border-violet-300 hover:shadow-md transition-all bg-gray-100"
                      >
                        <img
                          src={screenshotApi.getUrl(ss.id)}
                          alt={`Frame at ${formatTimestamp(ss.timestamp_ms)}`}
                          className="w-full aspect-video object-cover"
                          loading="lazy"
                        />
                        <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/60 to-transparent p-2">
                          <span className="text-[10px] text-white font-mono tabular-nums">
                            {ss.frame_type === 'start' ? 'Start' : ss.frame_type === 'end' ? 'End' : 'Mid'}
                            {' '}&middot;{' '}
                            {formatTimestamp(ss.timestamp_ms)}
                          </span>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Enlarged screenshot modal */}
      {enlargedScreenshot && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-8"
          onClick={() => setEnlargedScreenshot(null)}
        >
          <div
            className="relative max-w-4xl max-h-[90vh] rounded-xl overflow-hidden shadow-2xl"
            onClick={e => e.stopPropagation()}
          >
            <img
              src={screenshotApi.getUrl(enlargedScreenshot.id)}
              alt={`Screenshot ${enlargedScreenshot.frame_type}`}
              className="max-w-full max-h-[85vh] object-contain"
            />
            <div className="absolute bottom-0 left-0 right-0 bg-black/70 p-4 flex items-center justify-between">
              <div>
                <span className="text-sm text-white font-medium capitalize">
                  {enlargedScreenshot.frame_type} frame
                </span>
                <span className="text-xs text-gray-300 ml-3 font-mono tabular-nums">
                  {formatTimestamp(enlargedScreenshot.timestamp_ms)}
                </span>
                {enlargedScreenshot.width && enlargedScreenshot.height && (
                  <span className="text-xs text-gray-400 ml-3">
                    {enlargedScreenshot.width}x{enlargedScreenshot.height}
                  </span>
                )}
              </div>
              <button
                onClick={() => setEnlargedScreenshot(null)}
                className="p-1.5 rounded-lg bg-white/10 hover:bg-white/20 text-white transition-colors"
              >
                <XIcon className="w-5 h-5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================
// Tab 3: Cross-Language
// ============================================================
function CrossLanguageTab() {
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [selectedSentenceIds, setSelectedSentenceIds] = useState<Set<string>>(new Set());
  const [selectedLanguages, setSelectedLanguages] = useState<Set<string>>(new Set(['fr', 'es']));
  const [results, setResults] = useState<TranslationResult[]>([]);
  const [tabState, setTabState] = useState<TabState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const { data: files, isLoading: filesLoading } = useQuery({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const { data: positiveSentences, isLoading: sentencesLoading } = useQuery({
    queryKey: ['media-crosslang-positive-sentences', selectedSourceId],
    queryFn: () => fetchPositiveSentences(selectedSourceId),
    enabled: !!selectedSourceId,
  });

  const translateMutation = useMutation({
    mutationFn: () =>
      audioApi.translateAndSpeak(
        Array.from(selectedSentenceIds),
        Array.from(selectedLanguages)
      ),
    onMutate: () => {
      setTabState('processing');
      setErrorMessage(null);
    },
    onSuccess: (data: { results: TranslationResult[] }) => {
      setResults(data.results);
      setTabState('done');
    },
    onError: (err: Error) => {
      setErrorMessage(err.message);
      setTabState('error');
    },
  });

  const toggleSentence = useCallback((id: string) => {
    setSelectedSentenceIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    setTabState('idle');
  }, []);

  const toggleLanguage = useCallback((code: string) => {
    setSelectedLanguages(prev => {
      const next = new Set(prev);
      if (next.has(code)) {
        if (next.size > 1) next.delete(code);
      } else {
        next.add(code);
      }
      return next;
    });
  }, []);

  const selectAllSentences = useCallback(() => {
    if (!positiveSentences) return;
    setSelectedSentenceIds(new Set(positiveSentences.map((s: any) => s.id)));
  }, [positiveSentences]);

  const clearSelection = useCallback(() => {
    setSelectedSentenceIds(new Set());
    setResults([]);
    setTabState('idle');
  }, []);

  const handleSourceChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    setSelectedSourceId(e.target.value);
    setSelectedSentenceIds(new Set());
    setResults([]);
    setTabState('idle');
    setErrorMessage(null);
  };

  const handleExportLearningCards = useCallback(() => {
    if (results.length === 0) return;
    exportApi
      .export({
        sentence_ids: results.map(r => r.sentence_id),
        formats: ['audio'],
        target_languages: Array.from(selectedLanguages),
        deck_name: 'Learning Cards',
      })
      .then((data: { exports: Record<string, string> }) => {
        Object.values(data.exports).forEach(url => {
          window.open(url, '_blank');
        });
      })
      .catch(() => {
        // Fallback: download via direct link
        const params = new URLSearchParams();
        params.set('sentence_ids', results.map(r => r.sentence_id).join(','));
        params.set('target_languages', Array.from(selectedLanguages).join(','));
        params.set('formats', 'audio');
        window.open(`/api/export/?${params.toString()}`, '_blank');
      });
  }, [results, selectedLanguages]);

  const hasSentences = positiveSentences && positiveSentences.length > 0;
  const selectionCount = selectedSentenceIds.size;
  const langCount = selectedLanguages.size;

  const getLangLabel = (code: string) =>
    TARGET_LANGUAGES.find(l => l.code === code)?.label ?? code;

  return (
    <div className="space-y-6">
      {/* Source file selector */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <label htmlFor="crosslang-source" className="block text-sm font-medium text-gray-700 mb-1.5">
          Source File
        </label>
        {filesLoading ? (
          <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
            <Spinner className="w-4 h-4" />
            Loading files...
          </div>
        ) : (
          <select
            id="crosslang-source"
            value={selectedSourceId}
            onChange={handleSourceChange}
            className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                       bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                       outline-none transition-shadow"
          >
            <option value="">Select a source file...</option>
            {files?.map(f => (
              <option key={f.id} value={f.id}>
                {f.title ?? f.filename} ({f.sentence_count} sentences)
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Sentence selection */}
      {selectedSourceId && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-gray-900">
              Select Positively Annotated Sentences
            </h3>
            {hasSentences && (
              <div className="flex items-center gap-2">
                <button
                  onClick={selectAllSentences}
                  className="px-3 py-1 text-xs font-medium text-blue-600 bg-blue-50 rounded-md
                             hover:bg-blue-100 transition-colors"
                >
                  Select All
                </button>
                <button
                  onClick={clearSelection}
                  className="px-3 py-1 text-xs font-medium text-gray-500 bg-gray-100 rounded-md
                             hover:bg-gray-200 transition-colors"
                >
                  Clear
                </button>
              </div>
            )}
          </div>

          {sentencesLoading ? (
            <div className="flex items-center gap-2 text-sm text-gray-400 py-8 justify-center">
              <Spinner className="w-4 h-4" />
              Loading sentences...
            </div>
          ) : !hasSentences ? (
            <p className="text-sm text-gray-400 py-8 text-center">
              No positively annotated sentences found for this source file.
            </p>
          ) : (
            <div className="max-h-64 overflow-y-auto space-y-1 pr-1">
              {positiveSentences!.map((s: any) => (
                <label
                  key={s.id}
                  className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                    selectedSentenceIds.has(s.id)
                      ? 'border-blue-300 bg-blue-50'
                      : 'border-gray-100 hover:border-gray-200 bg-white'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selectedSentenceIds.has(s.id)}
                    onChange={() => toggleSentence(s.id)}
                    className="mt-0.5 h-4 w-4 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                  />
                  <div className="flex-1 min-w-0">
                    <span className="text-xs font-mono text-gray-400 mr-2">#{s.index}</span>
                    <span className="text-sm text-gray-700 leading-snug">{s.text}</span>
                  </div>
                </label>
              ))}
            </div>
          )}

          {hasSentences && (
            <p className="mt-3 text-xs text-gray-500">
              {selectionCount} of {positiveSentences?.length ?? 0} sentences selected
            </p>
          )}
        </div>
      )}

      {/* Language selection */}
      {hasSentences && selectionCount > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <h3 className="text-sm font-semibold text-gray-900 mb-3">
            Target Languages
          </h3>
          <div className="flex flex-wrap gap-2">
            {TARGET_LANGUAGES.map(({ code, label }) => {
              const isSelected = selectedLanguages.has(code);
              return (
                <button
                  key={code}
                  onClick={() => toggleLanguage(code)}
                  className={`px-3.5 py-2 text-sm font-medium rounded-lg border transition-colors ${
                    isSelected
                      ? 'border-indigo-300 bg-indigo-50 text-indigo-700'
                      : 'border-gray-200 bg-white text-gray-600 hover:border-gray-300 hover:bg-gray-50'
                  }`}
                >
                  {label}
                  {isSelected && <CheckIcon className="w-3.5 h-3.5 inline ml-1.5 text-indigo-500" />}
                </button>
              );
            })}
          </div>
          <p className="mt-2 text-xs text-gray-400">
            {langCount} language{langCount !== 1 ? 's' : ''} selected
          </p>
        </div>
      )}

      {/* Translate button */}
      {hasSentences && selectionCount > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <button
            onClick={() => translateMutation.mutate()}
            disabled={translateMutation.isPending}
            className="inline-flex items-center gap-2 px-6 py-3 text-sm font-semibold text-white
                       bg-indigo-600 rounded-lg hover:bg-indigo-700 disabled:opacity-50
                       disabled:cursor-not-allowed transition-colors"
          >
            {translateMutation.isPending ? (
              <>
                <Spinner className="w-4 h-4" />
                Translating...
              </>
            ) : (
              <>
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M3 5h12M9 3v2m1.048 9.5A18.022 18.022 0 016.412 9m6.088 9h7M11 21l5-10 5 10M12.751 5C11.783 10.77 8.07 15.61 3 18.129" />
                </svg>
                Translate &amp; Generate Audio
              </>
            )}
          </button>

          {/* Progress indicator */}
          {tabState === 'processing' && (
            <div className="mt-4">
              <div className="w-full h-2 bg-gray-100 rounded-full overflow-hidden">
                <div className="h-full bg-indigo-500 rounded-full animate-pulse w-3/4" />
              </div>
              <p className="mt-2 text-xs text-gray-500">
                Translating and generating speech for {selectionCount} sentences in {langCount} languages...
              </p>
            </div>
          )}
        </div>
      )}

      {/* Error */}
      {tabState === 'error' && errorMessage && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-4 flex items-start gap-3">
          <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd" />
          </svg>
          <div className="flex-1">
            <p className="text-sm font-medium text-red-800">Error</p>
            <p className="text-sm text-red-600 mt-0.5">{errorMessage}</p>
          </div>
          <button
            onClick={() => { setErrorMessage(null); setTabState('idle'); }}
            className="text-red-400 hover:text-red-600 flex-shrink-0"
          >
            <XIcon className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Results: Learning cards */}
      {tabState === 'done' && results.length > 0 && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-gray-900">
              Learning Cards ({results.length} sentences)
            </h3>
            <button
              onClick={handleExportLearningCards}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-indigo-700
                         bg-indigo-100 rounded-lg hover:bg-indigo-200 transition-colors"
            >
              <DownloadIcon className="w-4 h-4" />
              Export Learning Cards
            </button>
          </div>

          {results.map(result => (
            <div
              key={result.sentence_id}
              className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden"
            >
              {/* Original English */}
              <div className="p-5 border-b border-gray-100 bg-gray-50">
                <div className="flex items-center gap-2 mb-2">
                  <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider bg-blue-100 text-blue-700">
                    Original
                  </span>
                </div>
                <p className="text-sm font-medium text-gray-900 mb-2">{result.original_text}</p>
                {result.original_audio_path ? (
                  <div>
                    <p className="text-xs text-gray-400 mb-1">Original audio from video:</p>
                    <audio
                      controls
                      src={`/api/${result.original_audio_path}`}
                      className="h-7 w-full max-w-sm"
                      preload="metadata"
                    />
                  </div>
                ) : (
                  <div className="flex items-center gap-2 mt-1 text-xs text-amber-600 bg-amber-50 rounded-lg p-2.5">
                    <svg className="w-4 h-4 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
                      <path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                    </svg>
                    <span>
                      Original audio not extracted yet.{' '}
                      <span className="font-medium">
                        Extract audio first
                      </span>
                      {' '}in the Audio Extraction tab.
                    </span>
                  </div>
                )}
              </div>

              {/* Translations per language */}
              <div className="divide-y divide-gray-50">
                {Object.entries(result.translations).map(([langCode, t]) => (
                  <div key={langCode} className="p-4 flex flex-col sm:flex-row sm:items-center gap-3">
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider bg-indigo-100 text-indigo-700 flex-shrink-0 self-start">
                      {getLangLabel(langCode)}
                    </span>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm text-gray-700">{t.text}</p>
                    </div>
                    {t.audio_path && (
                      <audio
                        controls
                        src={`/api/${t.audio_path}`}
                        className="h-7 w-full max-w-xs flex-shrink-0"
                        preload="metadata"
                      />
                    )}
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Idle state */}
      {!selectedSourceId && tabState === 'idle' && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 text-center">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-indigo-50 flex items-center justify-center">
            <svg className="w-8 h-8 text-indigo-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M3 5h12M9 3v2m1.048 9.5A18.022 18.022 0 016.412 9m6.088 9h7M11 21l5-10 5 10M12.751 5C11.783 10.77 8.07 15.61 3 18.129" />
            </svg>
          </div>
          <h3 className="text-sm font-semibold text-gray-900 mb-1">
            Cross-Language Translation
          </h3>
          <p className="text-xs text-gray-500 max-w-sm mx-auto">
            Select a source file, choose positively annotated sentences,
            pick target languages, and generate translations with TTS audio.
          </p>
        </div>
      )}
    </div>
  );
}

// ============================================================
// Main MediaPage
// ============================================================
export default function MediaPage() {
  const [activeTab, setActiveTab] = useState<Tab>('audio-extraction');

  const tabs: { key: Tab; label: string }[] = [
    { key: 'audio-extraction', label: 'Audio Extraction' },
    { key: 'screenshots', label: 'Screenshots' },
    { key: 'cross-language', label: 'Cross-Language' },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Media</h2>
        <p className="mt-1 text-sm text-gray-500">
          Manage audio extraction, screenshots, and cross-language learning features.
        </p>
      </div>

      {/* Tab bar */}
      <div className="flex border-b border-gray-200">
        {tabs.map(({ key, label }) => (
          <button
            key={key}
            onClick={() => setActiveTab(key)}
            className={`px-6 py-3 text-sm font-semibold transition-colors border-b-2 -mb-px ${
              activeTab === key
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      {activeTab === 'audio-extraction' && <AudioExtractionTab />}
      {activeTab === 'screenshots' && <ScreenshotsTab />}
      {activeTab === 'cross-language' && <CrossLanguageTab />}
    </div>
  );
}
