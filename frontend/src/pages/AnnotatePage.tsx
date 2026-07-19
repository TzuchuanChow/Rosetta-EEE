import { useState, useCallback, useEffect, useRef } from 'react';
import { useParams, Link } from 'react-router-dom';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { annotationApi, backendApi, uploadApi } from '../api/client';
import SentenceCard from '../components/SentenceCard';
import type { ScoredSentence, ActiveLearningBatch, BackendInfo, Sentence } from '../types';

const Spinner = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={`animate-spin ${className}`} fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
  </svg>
);

const CATEGORY_LABELS: Record<string, string> = {
  '1': 'vocabulary', '2': 'idiom', '3': 'pattern', '4': 'cultural', '5': 'other',
};

export default function AnnotatePage() {
  const { sourceId } = useParams<{ sourceId?: string }>();
  const queryClient = useQueryClient();
  const cardRef = useRef<HTMLDivElement>(null);

  const [selectedSourceId, setSelectedSourceId] = useState<string>(sourceId ?? '');
  const [selectedBackend, setSelectedBackend] = useState<string>('');
  const [batchSize] = useState<number>(20);
  const [batch, setBatch] = useState<ActiveLearningBatch | null>(null);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [results, setResults] = useState<{ sentence_id: string; label: 'positive' | 'negative' | 'skip' }[]>([]);
  const [batchComplete, setBatchComplete] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [blindMode, setBlindMode] = useState(() => localStorage.getItem('blindMode') !== 'false');
  const [contextMap, setContextMap] = useState<Record<string, { before: Sentence[]; after: Sentence[] }>>({});
  const [toast, setToast] = useState<string | null>(null);

  const { data: files, isLoading: filesLoading } = useQuery({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const { data: backendsData } = useQuery({
    queryKey: ['backends'],
    queryFn: () => backendApi.list(),
  });

  const backends: BackendInfo[] = backendsData?.backends ?? [];

  const startBatchMutation = useMutation({
    mutationFn: () => annotationApi.startActiveLearning({
      source_id: selectedSourceId || undefined,
      backend_name: selectedBackend || undefined,
      batch_size: batchSize,
    }),
    onSuccess: (data: ActiveLearningBatch) => {
      setBatch(data);
      setCurrentIndex(0);
      setResults([]);
      setBatchComplete(false);
      setError(null);
      fetchContextSentences(data.candidates, selectedSourceId);
    },
    onError: (err: Error) => setError(err.message),
  });

  const submitMutation = useMutation({
    mutationFn: (anns: { sentence_id: string; label: boolean }[]) =>
      annotationApi.submitActiveLearning(batch!.batch_id, anns),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['annotation-stats'] }),
    onError: (err: Error) => setError(err.message),
  });

  const fetchContextSentences = async (candidates: ScoredSentence[], sid: string) => {
    if (!candidates.length || !sid) return;
    try {
      const data = await uploadApi.getSentences(sid, 0, 5000, false);
      const allSentences: Sentence[] = data?.sentences ?? data ?? [];
      if (!allSentences.length) return;
      const map: Record<string, { before: Sentence[]; after: Sentence[] }> = {};
      for (const c of candidates) {
        const idx = allSentences.findIndex((s: Sentence) => s.id === c.sentence_id);
        if (idx === -1) continue;
        map[c.sentence_id] = {
          before: allSentences.slice(Math.max(0, idx - 2), idx),
          after: allSentences.slice(idx + 1, idx + 3),
        };
      }
      setContextMap(map);
    } catch { /* best-effort */ }
  };

  const currentSentence: ScoredSentence | null =
    batch && currentIndex < batch.candidates.length ? batch.candidates[currentIndex] : null;

  const positiveCount = results.filter(r => r.label === 'positive').length;
  const negativeCount = results.filter(r => r.label === 'negative').length;
  const skipCount = results.filter(r => r.label === 'skip').length;

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 1500);
  }, []);

  const recordAnnotation = useCallback((label: 'positive' | 'negative' | 'skip') => {
    if (!currentSentence) return;
    const newResult = { sentence_id: currentSentence.sentence_id, label };
    const updated = [...results, newResult];
    setResults(updated);
    if (currentIndex + 1 >= (batch?.candidates.length ?? 0)) {
      setBatchComplete(true);
      const toSubmit = updated.filter(r => r.label !== 'skip').map(r => ({
        sentence_id: r.sentence_id, label: r.label === 'positive',
      }));
      if (toSubmit.length > 0) submitMutation.mutate(toSubmit);
    } else {
      setCurrentIndex(prev => prev + 1);
      cardRef.current?.focus();
    }
  }, [currentSentence, currentIndex, batch, results, submitMutation]);

  const handleAnnotateWithCategory = (_sid: string, label: boolean, _cat: string | null) => {
    recordAnnotation(label ? 'positive' : 'negative');
  };

  const toggleBlindMode = () => {
    const next = !blindMode;
    setBlindMode(next);
    localStorage.setItem('blindMode', String(next));
  };

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (batchComplete || !currentSentence) return;
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) return;
      if (e.key >= '1' && e.key <= '5') {
        e.preventDefault();
        handleAnnotateWithCategory(currentSentence.sentence_id, true, CATEGORY_LABELS[e.key]);
        showToast('Worth Learning: ' + CATEGORY_LABELS[e.key]);
      } else if (e.key === ' ' || e.key === 'x' || e.key === 'X') {
        e.preventDefault();
        recordAnnotation('skip');
        showToast('Skipped');
      } else if (e.key === 'a' || e.key === 'A') {
        e.preventDefault();
        recordAnnotation('positive');
      } else if (e.key === 'd' || e.key === 'D') {
        e.preventDefault();
        recordAnnotation('negative');
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [batchComplete, currentSentence, recordAnnotation, showToast, handleAnnotateWithCategory]);

  const noFiles = !filesLoading && files && files.length === 0;
  if (noFiles) {
    return (
      <div className="space-y-6 p-6">
        <h2 className="text-2xl font-bold text-gray-900">Annotate</h2>
        <p className="text-gray-500">No source files. <Link to="/upload" className="text-blue-600 hover:underline">Upload subtitles</Link></p>
      </div>
    );
  }

  if (batchComplete && batch) {
    const nonSkip = positiveCount + negativeCount;
    const precision = nonSkip > 0 ? ((positiveCount / nonSkip) * 100).toFixed(1) : '0.0';
    return (
      <div className="space-y-6">
        <h2 className="text-2xl font-bold text-gray-900">Annotate</h2>
        <p className="text-sm text-gray-500">Batch complete.</p>
        <div className="bg-white rounded-xl border shadow-sm p-8 text-center">
          <div className="grid grid-cols-3 gap-4 mb-6">
            <div><p className="text-3xl font-bold text-green-700">{positiveCount}</p><p className="text-xs text-green-600">Positive</p></div>
            <div><p className="text-3xl font-bold text-red-700">{negativeCount}</p><p className="text-xs text-red-600">Negative</p></div>
            <div><p className="text-3xl font-bold text-gray-700">{skipCount}</p><p className="text-xs text-gray-500">Skipped</p></div>
          </div>
          <p className="text-2xl font-bold text-blue-600">{precision}%</p>
          <p className="text-xs text-blue-500 mb-4">Precision</p>
          <button onClick={() => { setBatch(null); setBatchComplete(false); setResults([]); setCurrentIndex(0); }}
            className="px-5 py-2.5 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700">
            Start New Batch
          </button>
        </div>
      </div>
    );
  }

  if (batch && currentSentence) {
    const context = contextMap[currentSentence.sentence_id];
    return (
      <div className="space-y-6" ref={cardRef} tabIndex={-1}>
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-2xl font-bold text-gray-900">Annotate</h2>
            <p className="text-sm text-gray-500">Backend: {batch.backend_name}</p>
          </div>
          <label className="flex items-center gap-2 cursor-pointer">
            <span className="text-xs text-gray-500">Blind</span>
            <div className={`relative w-9 h-5 rounded-full transition-colors ${blindMode ? 'bg-blue-600' : 'bg-gray-300'}`} onClick={toggleBlindMode}>
              <div className={`absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white shadow transition-transform ${blindMode ? 'translate-x-4' : ''}`} />
            </div>
          </label>
        </div>
        <div className="bg-white rounded-xl border shadow-sm p-4">
          <div className="flex justify-between mb-2 text-sm">
            <span className="font-medium text-gray-600">Sentence {currentIndex + 1} of {batch.candidates.length}</span>
            <span className="text-xs text-gray-400">{Math.round((currentIndex + 1) / batch.candidates.length * 100)}%</span>
          </div>
          <div className="w-full h-2 bg-gray-100 rounded-full overflow-hidden">
            <div className="h-full bg-blue-500 rounded-full transition-all" style={{ width: `${(currentIndex + 1) / batch.candidates.length * 100}%` }} />
          </div>
          <div className="flex gap-4 mt-3 text-xs text-gray-500">
            <span><span className="inline-block w-2 h-2 rounded-full bg-green-500 mr-1" />{positiveCount} pos</span>
            <span><span className="inline-block w-2 h-2 rounded-full bg-red-500 mr-1" />{negativeCount} neg</span>
            <span><span className="inline-block w-2 h-2 rounded-full bg-gray-400 mr-1" />{skipCount} skip</span>
          </div>
        </div>
        <SentenceCard
          sentence={{ id: currentSentence.sentence_id, text: currentSentence.text, score: currentSentence.score, explanation: currentSentence.explanation }}
          contextSentences={context}
          showActions={true}
          onAnnotate={(_sid, label) => recordAnnotation(label ? 'positive' : 'negative')}
          onSkip={() => recordAnnotation('skip')}
          variant="annotate"
          blindMode={blindMode}
        />
      </div>
    );
  }

  if (startBatchMutation.isPending) {
    return (
      <div className="p-12 flex flex-col items-center gap-4">
        <Spinner className="w-8 h-8 text-blue-600" />
        <p className="text-sm text-gray-600">Scoring sentences...</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-bold text-gray-900">Annotate</h2>
      {error && <div className="bg-red-50 border border-red-200 rounded-lg p-4"><p className="text-sm text-red-700">{error}</p></div>}
      <div className="bg-white rounded-xl border shadow-sm p-6">
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Source File</label>
            <select value={selectedSourceId} onChange={e => setSelectedSourceId(e.target.value)}
              className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white outline-none">
              <option value="">All source files</option>
              {files?.map(f => <option key={f.id} value={f.id}>{f.title ?? f.filename}</option>)}
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Backend</label>
            {backends.filter(b => b.is_ready).map(b => (
              <label key={b.name} className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer mb-2 ${selectedBackend === b.name ? 'border-blue-300 bg-blue-50' : 'border-gray-200'}`}>
                <input type="radio" name="backend" value={b.name} checked={selectedBackend === b.name}
                  onChange={() => setSelectedBackend(b.name)} className="mt-0.5 text-blue-600" />
                <div><p className="text-sm font-medium text-gray-900 capitalize">{b.name}</p><p className="text-xs text-gray-500">{b.description}</p></div>
              </label>
            ))}
          </div>
          <button onClick={() => { setError(null); startBatchMutation.mutate(); }}
            disabled={startBatchMutation.isPending}
            className="px-6 py-3 text-sm font-semibold text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {startBatchMutation.isPending ? 'Scoring...' : 'Start Active Learning'}
          </button>
        </div>
      </div>
      {toast && <div className="fixed bottom-6 left-1/2 -translate-x-1/2 bg-gray-800 text-white text-xs px-4 py-2 rounded-lg shadow-lg z-50">{toast}</div>}
    </div>
  );
}