import { useState, useCallback } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { exportApi, uploadApi } from '../api/client';
import type { ExportFile, SourceFile, Sentence } from '../types';

// ---- Supported formats ----
const EXPORT_FORMATS = [
  { value: 'csv', label: 'CSV', description: 'Spreadsheet-compatible text file' },
  { value: 'json', label: 'JSON', description: 'Structured data for developers' },
  { value: 'apkg', label: 'Anki (APKG)', description: 'Flashcard deck for Anki' },
] as const;

// ---- Target languages ----
const TARGET_LANGUAGES = [
  { value: 'en', label: 'English' },
  { value: 'ja', label: 'Japanese' },
  { value: 'zh', label: 'Chinese' },
  { value: 'ko', label: 'Korean' },
  { value: 'es', label: 'Spanish' },
  { value: 'fr', label: 'French' },
  { value: 'de', label: 'German' },
  { value: 'pt', label: 'Portuguese' },
  { value: 'ru', label: 'Russian' },
  { value: 'it', label: 'Italian' },
] as const;

// ---- Helpers ----
function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

// ---- Inline SVG icons ----
const Spinner = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={`animate-spin ${className}`} fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
  </svg>
);

// ---- Component ----
export default function ExportPage() {
  const queryClient = useQueryClient();

  // ---- Filter state ----
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [minScore, setMinScore] = useState<string>('0');

  // ---- Export option state ----
  const [selectedFormats, setSelectedFormats] = useState<Set<string>>(new Set(['csv']));
  const [selectedLanguages, setSelectedLanguages] = useState<Set<string>>(new Set(['en']));
  const [deckName, setDeckName] = useState<string>('Evangelion Study Deck');

  // ---- UI state ----
  const [error, setError] = useState<string | null>(null);
  const [exportSuccess, setExportSuccess] = useState<Record<string, string> | null>(null);

  // ---- Queries ----
  const {
    data: files,
    isLoading: filesLoading,
  } = useQuery<SourceFile[]>({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const {
    data: previewData,
    isLoading: previewLoading,
  } = useQuery<any>({
    queryKey: ['export-preview', selectedSourceId, minScore],
    queryFn: () => exportApi.preview({ source_id: selectedSourceId || undefined, min_score: Number(minScore) || undefined }),
  });

  const {
    data: historyData,
    isLoading: historyLoading,
  } = useQuery<{ exports: ExportFile[] }>({
    queryKey: ['export-history'],
    queryFn: () => exportApi.history(),
  });

  const history: ExportFile[] = historyData?.exports ?? [];

  // ---- Mutations ----
  const exportMutation = useMutation({
    mutationFn: async () => {
      const body: {
        formats: string[];
        target_languages?: string[];
        deck_name?: string;
        source_id?: string;
        min_score?: number;
      } = {
        formats: Array.from(selectedFormats),
        target_languages: Array.from(selectedLanguages),
      };

      if (selectedFormats.has('apkg')) {
        body.deck_name = deckName || 'Evangelion Study Deck';
      }

      if (selectedSourceId) {
        body.source_id = selectedSourceId;
      }
      if (Number(minScore) > 0) {
        body.min_score = Number(minScore);
      }

      return exportApi.export(body);
    },
    onSuccess: (data: { exports: Record<string, string> }) => {
      setExportSuccess(data.exports);
      setError(null);
      queryClient.invalidateQueries({ queryKey: ['export-history'] });
    },
    onError: (err: Error) => {
      setError(err.message);
      setExportSuccess(null);
    },
  });

  // ---- Handlers ----
  const toggleFormat = (format: string) => {
    setSelectedFormats(prev => {
      const next = new Set(prev);
      if (next.has(format)) {
        // Don't allow deselecting the last format
        if (next.size === 1) return prev;
        next.delete(format);
      } else {
        next.add(format);
      }
      return next;
    });
  };

  const toggleLanguage = (lang: string) => {
    setSelectedLanguages(prev => {
      const next = new Set(prev);
      if (next.has(lang)) {
        if (next.size === 1) return prev;
        next.delete(lang);
      } else {
        next.add(lang);
      }
      return next;
    });
  };

  const handleExport = () => {
    setError(null);
    setExportSuccess(null);
    exportMutation.mutate();
  };

  const handleDownloadAll = useCallback(() => {
    if (!exportSuccess) return;
    Object.values(exportSuccess).forEach(url => {
      window.open(url, '_blank');
    });
  }, [exportSuccess]);

  // ---- Derived ----
  const previewSentences: Sentence[] = previewData?.sentences ?? [];
  const totalCount: number = previewData?.total_count ?? 0;
  const showAnkiDeckName = selectedFormats.has('apkg');

  // ---- Render ----
  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Export Sentences</h2>
        <p className="mt-1 text-sm text-gray-500">
          Export collected sentences in CSV, JSON, or Anki deck formats.
        </p>
      </div>

      {/* Error banner */}
      {error && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-4 flex items-start gap-3">
          <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd"
            />
          </svg>
          <div>
            <p className="text-sm font-medium text-red-800">Export failed</p>
            <p className="text-sm text-red-600 mt-0.5">{error}</p>
          </div>
          <button onClick={() => setError(null)} className="ml-auto text-red-400 hover:text-red-600">
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
              <path
                fillRule="evenodd"
                d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                clipRule="evenodd"
              />
            </svg>
          </button>
        </div>
      )}

      {/* Success message */}
      {exportSuccess && (
        <div className="rounded-lg bg-green-50 border border-green-200 p-5">
          <div className="flex items-start gap-3">
            <div className="w-8 h-8 rounded-full bg-green-100 flex items-center justify-center flex-shrink-0">
              <svg className="w-5 h-5 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
              </svg>
            </div>
            <div className="flex-1">
              <h3 className="text-sm font-semibold text-green-900">Export Complete</h3>
              <p className="text-sm text-green-700 mt-1">
                Your files have been generated successfully.
              </p>
              <div className="mt-3 space-y-2">
                {Object.entries(exportSuccess).map(([filename, url]) => (
                  <a
                    key={filename}
                    href={url}
                    download
                    className="inline-flex items-center gap-2 text-sm font-medium text-blue-600
                               hover:text-blue-700 bg-white rounded-lg border border-green-200
                               px-3 py-2 transition-colors"
                  >
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                        d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    {filename}
                  </a>
                ))}
              </div>
              <button
                onClick={handleDownloadAll}
                className="mt-3 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white
                           bg-green-600 rounded-lg hover:bg-green-700 transition-colors"
              >
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                </svg>
                Download All
              </button>
            </div>
            <button
              onClick={() => setExportSuccess(null)}
              className="text-green-400 hover:text-green-600"
            >
              <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                <path
                  fillRule="evenodd"
                  d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                  clipRule="evenodd"
                />
              </svg>
            </button>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left column: Preview + Options */}
        <div className="lg:col-span-2 space-y-6">
          {/* Preview Section */}
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-4">Preview</h3>

            {/* Filter controls */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-5">
              <div>
                <label htmlFor="source-filter" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Source File
                </label>
                {filesLoading ? (
                  <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                    <Spinner className="w-4 h-4" />
                    Loading...
                  </div>
                ) : (
                  <select
                    id="source-filter"
                    value={selectedSourceId}
                    onChange={e => setSelectedSourceId(e.target.value)}
                    className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                               bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                               outline-none transition-shadow"
                  >
                    <option value="">All source files</option>
                    {files?.map(f => (
                      <option key={f.id} value={f.id}>
                        {f.title ?? f.filename} ({f.sentence_count} sentences)
                      </option>
                    ))}
                  </select>
                )}
              </div>

              <div>
                <label htmlFor="min-score" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Minimum Score
                </label>
                <input
                  id="min-score"
                  type="number"
                  min="0"
                  max="1"
                  step="0.1"
                  value={minScore}
                  onChange={e => setMinScore(e.target.value)}
                  placeholder="0.0"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                />
              </div>
            </div>

            {/* Sentence count */}
            {previewLoading ? (
              <div className="flex items-center justify-center py-12">
                <Spinner className="w-6 h-6 text-blue-600" />
              </div>
            ) : (
              <>
                <div className="flex items-center gap-2 mb-4">
                  <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-semibold bg-blue-50 text-blue-700">
                    {totalCount} sentence{totalCount !== 1 ? 's' : ''}
                  </span>
                  <span className="text-sm text-gray-500">would be exported</span>
                </div>

                {/* Sample preview */}
                {previewSentences.length > 0 ? (
                  <div className="border border-gray-100 rounded-lg divide-y divide-gray-50 max-h-96 overflow-y-auto">
                    {previewSentences.slice(0, 10).map((sentence, idx) => (
                      <div key={sentence.id ?? idx} className="px-4 py-3 hover:bg-gray-50/50 transition-colors">
                        <div className="flex items-start gap-3">
                          <span className="flex-shrink-0 w-6 h-6 rounded-full bg-gray-100 flex items-center justify-center text-xs font-medium text-gray-500 mt-0.5">
                            {idx + 1}
                          </span>
                          <div className="flex-1 min-w-0">
                            <p className="text-sm text-gray-900 leading-relaxed">{sentence.text}</p>
                            {sentence.language && (
                              <p className="text-xs text-gray-400 mt-1">
                                {sentence.language.toUpperCase()}
                                {sentence.start_ms != null && sentence.end_ms != null && (
                                  <> &middot; {(sentence.start_ms / 1000).toFixed(1)}s - {(sentence.end_ms / 1000).toFixed(1)}s</>
                                )}
                              </p>
                            )}
                          </div>
                        </div>
                      </div>
                    ))}
                    {previewSentences.length > 10 && (
                      <div className="px-4 py-3 text-center text-xs text-gray-400">
                        ... and {previewSentences.length - 10} more sentences
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="bg-gray-50 rounded-lg border border-gray-100 p-8 text-center">
                    <p className="text-sm text-gray-400">No sentences match the current filters.</p>
                    <p className="text-xs text-gray-400 mt-1">
                      Try selecting a different source file or adjusting the minimum score.
                    </p>
                  </div>
                )}
              </>
            )}
          </div>

          {/* Export Options */}
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-4">Export Options</h3>

            {/* Format checkboxes */}
            <div className="mb-6">
              <span className="block text-sm font-medium text-gray-700 mb-3">Format</span>
              <div className="space-y-3">
                {EXPORT_FORMATS.map(fmt => (
                  <label
                    key={fmt.value}
                    className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                      selectedFormats.has(fmt.value)
                        ? 'border-blue-300 bg-blue-50'
                        : 'border-gray-200 hover:border-gray-300 bg-white'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={selectedFormats.has(fmt.value)}
                      onChange={() => toggleFormat(fmt.value)}
                      className="mt-0.5 text-blue-600 focus:ring-blue-500 rounded"
                    />
                    <div>
                      <p className="text-sm font-medium text-gray-900">{fmt.label}</p>
                      <p className="text-xs text-gray-500 mt-0.5">{fmt.description}</p>
                    </div>
                  </label>
                ))}
              </div>
            </div>

            {/* Target languages */}
            <div className="mb-6">
              <span className="block text-sm font-medium text-gray-700 mb-3">
                Target Languages for Inclusion
              </span>
              <div className="flex flex-wrap gap-2">
                {TARGET_LANGUAGES.map(lang => (
                  <button
                    key={lang.value}
                    onClick={() => toggleLanguage(lang.value)}
                    className={`inline-flex items-center px-3 py-1.5 rounded-full text-xs font-medium transition-colors ${
                      selectedLanguages.has(lang.value)
                        ? 'bg-blue-100 text-blue-700 border border-blue-200'
                        : 'bg-gray-50 text-gray-500 border border-gray-200 hover:bg-gray-100'
                    }`}
                  >
                    {lang.label}
                    {selectedLanguages.has(lang.value) && (
                      <svg className="w-3 h-3 ml-1.5" fill="currentColor" viewBox="0 0 20 20">
                        <path
                          fillRule="evenodd"
                          d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z"
                          clipRule="evenodd"
                        />
                      </svg>
                    )}
                  </button>
                ))}
              </div>
            </div>

            {/* Anki deck name */}
            {showAnkiDeckName && (
              <div className="mb-6">
                <label htmlFor="deck-name" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Anki Deck Name
                </label>
                <input
                  id="deck-name"
                  type="text"
                  value={deckName}
                  onChange={e => setDeckName(e.target.value)}
                  placeholder="Evangelion Study Deck"
                  className="w-full sm:w-80 rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                />
              </div>
            )}

            {/* Export button */}
            <button
              onClick={handleExport}
              disabled={exportMutation.isPending || selectedFormats.size === 0}
              className="px-6 py-3 text-sm font-semibold text-white bg-blue-600 rounded-lg
                         hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed
                         transition-colors flex items-center gap-2"
            >
              {exportMutation.isPending ? (
                <>
                  <Spinner className="w-4 h-4" />
                  Exporting...
                </>
              ) : (
                <>
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  Export
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right column: Export History */}
        <div className="space-y-6">
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-4">Export History</h3>

            {historyLoading ? (
              <div className="flex items-center justify-center py-12">
                <Spinner className="w-6 h-6 text-blue-600" />
              </div>
            ) : history.length === 0 ? (
              <div className="text-center py-12">
                <div className="w-12 h-12 mx-auto mb-3 rounded-full bg-gray-100 flex items-center justify-center">
                  <svg className="w-6 h-6 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                  </svg>
                </div>
                <p className="text-sm text-gray-400">No exports yet.</p>
                <p className="text-xs text-gray-400 mt-1">
                  Configure your export options and click Export.
                </p>
              </div>
            ) : (
              <div className="overflow-hidden">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-100">
                      <th className="text-left py-2 px-1 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        File
                      </th>
                      <th className="text-left py-2 px-1 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Format
                      </th>
                      <th className="text-right py-2 px-1 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Size
                      </th>
                      <th className="text-right py-2 px-1 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Download
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-50">
                    {history.map((exp) => (
                      <tr key={exp.filename} className="hover:bg-gray-50/50 transition-colors">
                        <td className="py-2.5 px-1">
                          <div>
                            <p className="text-xs font-medium text-gray-900 truncate max-w-[160px]">
                              {exp.filename}
                            </p>
                            <p className="text-xs text-gray-400 mt-0.5">
                              {formatDate(exp.created_at)}
                            </p>
                          </div>
                        </td>
                        <td className="py-2.5 px-1">
                          <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700 uppercase">
                            {exp.format}
                          </span>
                        </td>
                        <td className="py-2.5 px-1 text-right">
                          <span className="text-xs text-gray-600 font-mono">
                            {formatBytes(exp.size_bytes)}
                          </span>
                        </td>
                        <td className="py-2.5 px-1 text-right">
                          <a
                            href={exp.download_url}
                            download
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium
                                       text-blue-600 hover:text-blue-700 hover:bg-blue-50 rounded-lg
                                       transition-colors"
                          >
                            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                                d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                            </svg>
                            Download
                          </a>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Refresh button */}
            {history.length > 0 && (
              <button
                onClick={() => queryClient.invalidateQueries({ queryKey: ['export-history'] })}
                className="mt-4 text-sm text-blue-600 hover:text-blue-700 font-medium transition-colors"
              >
                Refresh
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
