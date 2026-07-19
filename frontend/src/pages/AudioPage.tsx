import { useState, useCallback } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { audioApi, uploadApi } from '../api/client';
import type { AudioClip, TranslationResult } from '../types';

// ---- Tab type ----
type Tab = 'extraction' | 'cross-language';

// ---- Tab state ----
type TabState = 'idle' | 'loading' | 'processing' | 'done' | 'error';

// ---- Supported languages ----
const TARGET_LANGUAGES = [
  { code: 'fr', label: 'French' },
  { code: 'es', label: 'Spanish' },
  { code: 'de', label: 'German' },
  { code: 'ja', label: 'Japanese' },
  { code: 'zh', label: 'Chinese' },
] as const;

// ---- Inline SVG icons ----
const Spinner = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={`animate-spin ${className}`} fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
  </svg>
);

const CheckIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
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

// ---- Audio Extraction Tab ----
function AudioExtractionTab() {
  // Local state
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [selectedSentenceIds, setSelectedSentenceIds] = useState<Set<string>>(new Set());
  const [extractedClips, setExtractedClips] = useState<AudioClip[]>([]);
  const [stitchedPath, setStitchedPath] = useState<string | null>(null);
  const [tabState, setTabState] = useState<TabState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [sourceAudioPath, setSourceAudioPath] = useState<string>('');

  // Queries
  const { data: files, isLoading: filesLoading } = useQuery({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const { data: positiveSentences, isLoading: sentencesLoading } = useQuery({
    queryKey: ['audio-positive-sentences', selectedSourceId],
    queryFn: async () => {
      if (!selectedSourceId) return [];
      const res = await fetch(`/api/annotations/?source_id=${selectedSourceId}&limit=500`);
      if (!res.ok) throw new Error('Failed to fetch annotations');
      const data = await res.json();
      // Filter to positive annotations and fetch sentence texts
      const positiveAnnotations = (data.annotations || []).filter((a: any) => a.label === true);
      if (positiveAnnotations.length === 0) return [];

      // Fetch full sentences for these annotations
      const sentenceRes = await fetch(
        `/api/upload/${selectedSourceId}/sentences?offset=0&limit=1000&annotated_only=true`
      );
      if (!sentenceRes.ok) throw new Error('Failed to fetch sentences');
      const sentenceData = await sentenceRes.json();
      const sentences = sentenceData.sentences || [];

      return sentences
        .filter((s: any) => positiveAnnotations.some((a: any) => a.sentence_id === s.id))
        .map((s: any) => ({
          id: s.id,
          text: s.text,
          index: s.index,
        }));
    },
    enabled: !!selectedSourceId,
  });

  // Mutations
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

  // Handlers
  const toggleSentence = useCallback((id: string) => {
    setSelectedSentenceIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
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

  const handleExtract = () => {
    setErrorMessage(null);
    extractMutation.mutate();
  };

  const handleStitch = () => {
    setErrorMessage(null);
    stitchMutation.mutate();
  };

  // Derived state
  const hasSentences = positiveSentences && positiveSentences.length > 0;
  const selectionCount = selectedSentenceIds.size;
  const hasExtractedClips = extractedClips.length > 0;

  return (
    <div className="space-y-6">
      {/* Source file selector */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <label htmlFor="extraction-source-file" className="block text-sm font-medium text-gray-700 mb-1.5">
          Source File
        </label>
        {filesLoading ? (
          <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
            <Spinner className="w-4 h-4" />
            Loading files...
          </div>
        ) : (
          <select
            id="extraction-source-file"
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

          {/* Selection count */}
          {hasSentences && (
            <p className="mt-3 text-xs text-gray-500">
              {selectionCount} of {positiveSentences?.length ?? 0} sentences selected
            </p>
          )}
        </div>
      )}

      {/* Source audio/video path input */}
      {selectedSourceId && hasSentences && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <label htmlFor="source-audio-path" className="block text-sm font-medium text-gray-700 mb-1.5">
            Source Audio/Video Path
          </label>
          <input
            id="source-audio-path"
            type="text"
            value={sourceAudioPath}
            onChange={e => setSourceAudioPath(e.target.value)}
            placeholder="/path/to/source/audio.mp3 or /path/to/video.mkv"
            className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                       bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                       outline-none transition-shadow"
          />
          <p className="mt-1.5 text-xs text-gray-400">
            Leave empty to use the uploaded source file path.
          </p>
        </div>
      )}

      {/* Action buttons */}
      {hasSentences && selectionCount > 0 && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={handleExtract}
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
                  Extract Audio
                </>
              )}
            </button>

            {hasExtractedClips && (
              <button
                onClick={handleStitch}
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
                  'Stitch All'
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
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd"
                d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                clipRule="evenodd" />
            </svg>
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
                    <p className="text-sm text-gray-700 truncate">{sentence?.text ?? clip.sentence_id}</p>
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
            <h3 className="text-sm font-semibold text-emerald-900">Stitched Audio Ready</h3>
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
            Download Stitched Audio
          </a>
        </div>
      )}

      {/* Idle state with file selected but no sentences */}
      {selectedSourceId && !selectedSourceId && tabState === 'idle' && !hasSentences && !sentencesLoading && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 text-center">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-gray-50 flex items-center justify-center">
            <svg className="w-8 h-8 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
            </svg>
          </div>
          <p className="text-sm text-gray-500">Select a source file to view sentences.</p>
        </div>
      )}
    </div>
  );
}

// ---- Cross Language Tab ----
function CrossLanguageTab() {
  // Local state
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [selectedSentenceIds, setSelectedSentenceIds] = useState<Set<string>>(new Set());
  const [selectedLanguages, setSelectedLanguages] = useState<Set<string>>(new Set(['fr', 'es']));
  const [results, setResults] = useState<TranslationResult[]>([]);
  const [tabState, setTabState] = useState<TabState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Queries
  const { data: files, isLoading: filesLoading } = useQuery({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const { data: positiveSentences, isLoading: sentencesLoading } = useQuery({
    queryKey: ['crosslang-positive-sentences', selectedSourceId],
    queryFn: async () => {
      if (!selectedSourceId) return [];
      const res = await fetch(`/api/annotations/?source_id=${selectedSourceId}&limit=500`);
      if (!res.ok) throw new Error('Failed to fetch annotations');
      const data = await res.json();
      const positiveAnnotations = (data.annotations || []).filter((a: any) => a.label === true);
      if (positiveAnnotations.length === 0) return [];

      const sentenceRes = await fetch(
        `/api/upload/${selectedSourceId}/sentences?offset=0&limit=1000&annotated_only=true`
      );
      if (!sentenceRes.ok) throw new Error('Failed to fetch sentences');
      const sentenceData = await sentenceRes.json();
      const sentences = sentenceData.sentences || [];

      return sentences
        .filter((s: any) => positiveAnnotations.some((a: any) => a.sentence_id === s.id))
        .map((s: any) => ({
          id: s.id,
          text: s.text,
          index: s.index,
        }));
    },
    enabled: !!selectedSourceId,
  });

  // Mutations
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

  // Handlers
  const toggleSentence = useCallback((id: string) => {
    setSelectedSentenceIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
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

  const handleTranslate = () => {
    setErrorMessage(null);
    translateMutation.mutate();
  };

  // Derived state
  const hasSentences = positiveSentences && positiveSentences.length > 0;
  const selectionCount = selectedSentenceIds.size;
  const langCount = selectedLanguages.size;

  const getLangLabel = (code: string) =>
    TARGET_LANGUAGES.find(l => l.code === code)?.label ?? code;

  return (
    <div className="space-y-6">
      {/* Source file selector */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <label htmlFor="crosslang-source-file" className="block text-sm font-medium text-gray-700 mb-1.5">
          Source File
        </label>
        {filesLoading ? (
          <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
            <Spinner className="w-4 h-4" />
            Loading files...
          </div>
        ) : (
          <select
            id="crosslang-source-file"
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
              Select Sentences to Translate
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
                      ? 'border-blue-300 bg-blue-50 text-blue-700'
                      : 'border-gray-200 bg-white text-gray-600 hover:border-gray-300 hover:bg-gray-50'
                  }`}
                >
                  {label}
                  {isSelected && (
                    <CheckIcon className="w-3.5 h-3.5 inline ml-1.5 text-blue-500" />
                  )}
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
            onClick={handleTranslate}
            disabled={translateMutation.isPending}
            className="inline-flex items-center gap-2 px-6 py-3 text-sm font-semibold text-white
                       bg-violet-600 rounded-lg hover:bg-violet-700 disabled:opacity-50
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
                Translate & Speak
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
                Translating and generating speech for {selectionCount} sentences in {langCount} languages...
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
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd"
                d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                clipRule="evenodd" />
            </svg>
          </button>
        </div>
      )}

      {/* Results: Translation cards */}
      {tabState === 'done' && results.length > 0 && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-gray-900">
              Results ({results.length} sentences)
            </h3>
            <a
              href={`/api/export/?sentence_ids=${results.map(r => r.sentence_id).join(',')}&target_languages=${Array.from(selectedLanguages).join(',')}&formats=audio`}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-violet-700
                         bg-violet-100 rounded-lg hover:bg-violet-200 transition-colors"
            >
              <DownloadIcon className="w-4 h-4" />
              Download All
            </a>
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
                {/* Audio player for extracted clip if available — try the sentence_id */}
                <audio
                  controls
                  src={audioApi.getAudioUrl(result.sentence_id)}
                  className="h-7 w-full max-w-sm opacity-70"
                  preload="metadata"
                />
              </div>

              {/* Translations per language */}
              <div className="divide-y divide-gray-50">
                {Object.entries(result.translations).map(([langCode, t]) => (
                  <div key={langCode} className="p-4 flex flex-col sm:flex-row sm:items-center gap-3">
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider bg-violet-100 text-violet-700 flex-shrink-0 self-start">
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

      {/* Idle state before any selection */}
      {!selectedSourceId && tabState === 'idle' && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 text-center">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-violet-50 flex items-center justify-center">
            <svg className="w-8 h-8 text-violet-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M3 5h12M9 3v2m1.048 9.5A18.022 18.022 0 016.412 9m6.088 9h7M11 21l5-10 5 10M12.751 5C11.783 10.77 8.07 15.61 3 18.129" />
            </svg>
          </div>
          <h3 className="text-sm font-semibold text-gray-900 mb-1">
            Cross-Language Translation
          </h3>
          <p className="text-xs text-gray-500 max-w-sm mx-auto">
            Select a source file, choose sentences, pick target languages, and generate
            translations with text-to-speech audio.
          </p>
        </div>
      )}
    </div>
  );
}

// ---- Main AudioPage ----
export default function AudioPage() {
  const [activeTab, setActiveTab] = useState<Tab>('extraction');

  const tabs: { key: Tab; label: string }[] = [
    { key: 'extraction', label: 'Audio Extraction' },
    { key: 'cross-language', label: 'Cross-Language' },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Audio</h2>
        <p className="mt-1 text-sm text-gray-500">
          Extract audio clips from source media and generate cross-language TTS.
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
      {activeTab === 'extraction' && <AudioExtractionTab />}
      {activeTab === 'cross-language' && <CrossLanguageTab />}
    </div>
  );
}
