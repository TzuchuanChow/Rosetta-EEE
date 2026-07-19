import { useState, useCallback, useRef } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { uploadApi } from '../api/client';
import type { SourceFile, ParseStats } from '../types';

const ACCEPTED_TYPES = '.srt,.vtt,.ass,.ssa';
const MEDIA_TYPES = [
  { value: 'movie', label: 'Movie' },
  { value: 'tv_show', label: 'TV Show' },
  { value: 'game', label: 'Game' },
  { value: 'lyrics', label: 'Lyrics' },
  { value: 'podcast', label: 'Podcast' },
] as const;

interface FormData {
  media_type: string;
  title: string;
  language: string;
  episode_number: string;
  season_number: string;
}

const initialForm: FormData = {
  media_type: 'movie',
  title: '',
  language: 'en',
  episode_number: '',
  season_number: '',
};

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

export default function UploadPage() {
  const queryClient = useQueryClient();
  const fileInputRef = useRef<HTMLInputElement>(null);

  // --- State ---
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [form, setForm] = useState<FormData>(initialForm);
  const [dragOver, setDragOver] = useState(false);
  const [parseResult, setParseResult] = useState<ParseStats | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);

  // --- Queries ---
  const {
    data: files,
    isLoading: filesLoading,
    isError: filesError,
    refetch,
  } = useQuery<SourceFile[]>({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  // --- Mutations ---
  const uploadMutation = useMutation({
    mutationFn: async () => {
      if (!selectedFile) throw new Error('No file selected');

      const metadata: Record<string, string> = {
        media_type: form.media_type,
        title: form.title,
        language: form.language,
      };
      if (form.episode_number) metadata.episode_number = form.episode_number;
      if (form.season_number) metadata.season_number = form.season_number;

      return uploadApi.upload(selectedFile, metadata);
    },
    onSuccess: (data: ParseStats) => {
      setParseResult(data);
      setSelectedFile(null);
      setForm(initialForm);
      setUploadError(null);
      queryClient.invalidateQueries({ queryKey: ['source-files'] });
    },
    onError: (err: Error) => {
      setUploadError(err.message);
      setParseResult(null);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => uploadApi.delete(id),
    onSuccess: () => {
      setDeleteConfirm(null);
      queryClient.invalidateQueries({ queryKey: ['source-files'] });
    },
    onError: (err: Error) => {
      setUploadError(err.message);
      setDeleteConfirm(null);
    },
  });

  // --- Handlers ---
  const handleFormChange = (field: keyof FormData) =>
    (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
      setForm(prev => ({ ...prev, [field]: e.target.value }));
    };

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setUploadError(null);
    setParseResult(null);
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);

    const file = e.dataTransfer.files[0];
    if (!file) return;

    const ext = file.name.split('.').pop()?.toLowerCase();
    if (!ext || !['srt', 'vtt', 'ass', 'ssa'].includes(ext)) {
      setUploadError('Unsupported file type. Please upload .srt, .vtt, .ass, or .ssa files.');
      return;
    }
    handleFileSelect(file);
  }, []);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFileSelect(file);
    // Reset input so re-selecting the same file triggers onChange again
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    setUploadError(null);
    uploadMutation.mutate();
  };

  const handleDelete = (id: string) => {
    if (deleteConfirm === id) {
      deleteMutation.mutate(id);
    } else {
      setDeleteConfirm(id);
    }
  };

  const cancelDelete = () => setDeleteConfirm(null);

  // --- Derive media type label ---
  const mediaLabel = (mt: string) =>
    MEDIA_TYPES.find(m => m.value === mt)?.label ?? mt;

  // --- Render ---
  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Upload Subtitles</h2>
        <p className="mt-1 text-sm text-gray-500">
          Upload subtitle files to extract sentences for language learning.
        </p>
      </div>

      {/* Drop Zone (always visible when no file selected) */}
      {!selectedFile && (
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onClick={() => fileInputRef.current?.click()}
          className={`
            relative cursor-pointer rounded-xl border-2 border-dashed p-12
            flex flex-col items-center justify-center gap-3 transition-colors
            ${dragOver
              ? 'border-blue-500 bg-blue-50'
              : 'border-gray-300 bg-gray-50 hover:border-gray-400 hover:bg-gray-100'
            }
          `}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_TYPES}
            onChange={handleInputChange}
            className="hidden"
          />

          {/* Upload icon */}
          <div className="w-14 h-14 rounded-full bg-blue-100 flex items-center justify-center">
            <svg
              className="w-7 h-7 text-blue-600"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
              />
            </svg>
          </div>

          <div className="text-center">
            <p className="text-base font-medium text-gray-700">
              Drag and drop your subtitle file here
            </p>
            <p className="mt-1 text-sm text-gray-500">
              or click to browse — supports .srt, .vtt, .ass, .ssa
            </p>
          </div>
        </div>
      )}

      {/* Error banner */}
      {uploadError && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-4 flex items-start gap-3">
          <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd"
            />
          </svg>
          <div>
            <p className="text-sm font-medium text-red-800">Upload failed</p>
            <p className="text-sm text-red-600 mt-0.5">{uploadError}</p>
          </div>
          <button
            onClick={() => setUploadError(null)}
            className="ml-auto text-red-400 hover:text-red-600"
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
      )}

      {/* Metadata Form (shown after file selected) */}
      {selectedFile && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
          <div className="flex items-center justify-between mb-5">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-lg bg-green-100 flex items-center justify-center">
                <svg className="w-5 h-5 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                </svg>
              </div>
              <div>
                <p className="text-sm font-semibold text-gray-900">{selectedFile.name}</p>
                <p className="text-xs text-gray-500">
                  {(selectedFile.size / 1024).toFixed(1)} KB
                </p>
              </div>
            </div>
            <button
              onClick={() => {
                setSelectedFile(null);
                setUploadError(null);
              }}
              className="text-sm text-gray-400 hover:text-gray-600 transition-colors"
            >
              Remove
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-5">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Media Type */}
              <div>
                <label htmlFor="media_type" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Media Type
                </label>
                <select
                  id="media_type"
                  value={form.media_type}
                  onChange={handleFormChange('media_type')}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                >
                  {MEDIA_TYPES.map(mt => (
                    <option key={mt.value} value={mt.value}>{mt.label}</option>
                  ))}
                </select>
              </div>

              {/* Language */}
              <div>
                <label htmlFor="language" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Language
                </label>
                <input
                  id="language"
                  type="text"
                  value={form.language}
                  onChange={handleFormChange('language')}
                  placeholder="en, ja, zh, ..."
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                />
              </div>

              {/* Title */}
              <div className="sm:col-span-2">
                <label htmlFor="title" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Title
                </label>
                <input
                  id="title"
                  type="text"
                  value={form.title}
                  onChange={handleFormChange('title')}
                  placeholder="e.g. Neon Genesis Evangelion"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                />
              </div>

              {/* Season */}
              <div>
                <label htmlFor="season_number" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Season
                  <span className="text-gray-400 font-normal ml-1">(optional)</span>
                </label>
                <input
                  id="season_number"
                  type="number"
                  min="1"
                  value={form.season_number}
                  onChange={handleFormChange('season_number')}
                  placeholder="e.g. 1"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                />
              </div>

              {/* Episode */}
              <div>
                <label htmlFor="episode_number" className="block text-sm font-medium text-gray-700 mb-1.5">
                  Episode
                  <span className="text-gray-400 font-normal ml-1">(optional)</span>
                </label>
                <input
                  id="episode_number"
                  type="number"
                  min="1"
                  value={form.episode_number}
                  onChange={handleFormChange('episode_number')}
                  placeholder="e.g. 1"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                             outline-none transition-shadow"
                />
              </div>
            </div>

            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={() => {
                  setSelectedFile(null);
                  setUploadError(null);
                }}
                className="px-4 py-2.5 text-sm font-medium text-gray-700
                           bg-white border border-gray-300 rounded-lg
                           hover:bg-gray-50 transition-colors"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={uploadMutation.isPending || !form.title.trim()}
                className="px-5 py-2.5 text-sm font-medium text-white
                           bg-blue-600 rounded-lg
                           hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed
                           transition-colors flex items-center gap-2"
              >
                {uploadMutation.isPending ? (
                  <>
                    <svg className="animate-spin w-4 h-4" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                    Uploading...
                  </>
                ) : (
                  'Upload & Parse'
                )}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Parse Results */}
      {parseResult && (
        <div className="bg-green-50 border border-green-200 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-green-900 mb-3">Parse Results</h3>
          <div className="grid grid-cols-3 gap-4">
            <div className="bg-white rounded-lg border border-green-100 p-3 text-center">
              <p className="text-2xl font-bold text-green-700">{parseResult.total_events}</p>
              <p className="text-xs text-gray-500 mt-1">Total Sentences</p>
            </div>
            <div className="bg-white rounded-lg border border-green-100 p-3 text-center">
              <p className="text-2xl font-bold text-amber-600">{parseResult.filtered_count}</p>
              <p className="text-xs text-gray-500 mt-1">Filtered</p>
            </div>
            <div className="bg-white rounded-lg border border-green-100 p-3 text-center">
              <p className="text-2xl font-bold text-blue-600">{parseResult.merged_count}</p>
              <p className="text-xs text-gray-500 mt-1">Merged</p>
            </div>
          </div>
          <p className="text-xs text-green-700 mt-3">
            Source format: <span className="font-mono font-medium">{parseResult.source_format}</span>
          </p>
        </div>
      )}

      {/* Uploaded Files Table */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-gray-900">Uploaded Files</h3>
          <button
            onClick={() => refetch()}
            className="text-sm text-blue-600 hover:text-blue-700 font-medium transition-colors"
          >
            Refresh
          </button>
        </div>

        {filesLoading && (
          <div className="bg-white rounded-xl border border-gray-200 p-12 flex items-center justify-center">
            <svg className="animate-spin w-6 h-6 text-blue-600" fill="none" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
          </div>
        )}

        {filesError && (
          <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-sm text-red-700">
            Failed to load uploaded files.
          </div>
        )}

        {files && files.length === 0 && (
          <div className="bg-white rounded-xl border border-gray-200 p-12 text-center">
            <p className="text-gray-400 text-sm">No files uploaded yet.</p>
            <p className="text-gray-400 text-xs mt-1">
              Drop a subtitle file above to get started.
            </p>
          </div>
        )}

        {files && files.length > 0 && (
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-100 bg-gray-50">
                  <th className="text-left px-5 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider">
                    File
                  </th>
                  <th className="text-left px-5 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider">
                    Title
                  </th>
                  <th className="text-left px-5 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider">
                    Type
                  </th>
                  <th className="text-center px-5 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider">
                    Sentences
                  </th>
                  <th className="text-left px-5 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider">
                    Uploaded
                  </th>
                  <th className="text-right px-5 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-50">
                {files.map(file => (
                  <tr key={file.id} className="hover:bg-gray-50/50 transition-colors">
                    <td className="px-5 py-3.5">
                      <span className="font-medium text-gray-900 text-xs">{file.filename}</span>
                    </td>
                    <td className="px-5 py-3.5">
                      <span className="text-gray-700">{file.title ?? '-'}</span>
                    </td>
                    <td className="px-5 py-3.5">
                      <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700">
                        {mediaLabel(file.media_type)}
                      </span>
                    </td>
                    <td className="px-5 py-3.5 text-center">
                      <span className="inline-flex items-center justify-center min-w-[2rem] h-6 rounded-full bg-gray-100 text-xs font-semibold text-gray-700 px-2">
                        {file.sentence_count}
                      </span>
                    </td>
                    <td className="px-5 py-3.5 text-gray-500 text-xs">
                      {formatDate(file.uploaded_at)}
                    </td>
                    <td className="px-5 py-3.5 text-right">
                      {deleteConfirm === file.id ? (
                        <div className="flex items-center justify-end gap-2">
                          <span className="text-xs text-red-600 font-medium">Delete?</span>
                          <button
                            onClick={() => deleteMutation.mutate(file.id)}
                            disabled={deleteMutation.isPending}
                            className="px-2.5 py-1 text-xs font-medium text-white bg-red-600 rounded
                                       hover:bg-red-700 disabled:opacity-50 transition-colors"
                          >
                            Yes
                          </button>
                          <button
                            onClick={cancelDelete}
                            className="px-2.5 py-1 text-xs font-medium text-gray-600 bg-gray-100 rounded
                                       hover:bg-gray-200 transition-colors"
                          >
                            No
                          </button>
                        </div>
                      ) : (
                        <button
                          onClick={() => handleDelete(file.id)}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium
                                     text-gray-500 hover:text-red-600 hover:bg-red-50 rounded-lg
                                     transition-colors"
                        >
                          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                              d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                          </svg>
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
