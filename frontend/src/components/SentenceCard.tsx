import { type FC, type KeyboardEvent, useEffect, useState } from 'react';

export interface Sentence {
  id: string;
  text: string;
  score?: number;
  explanation?: string | null;
  source?: string;
  cefr_level?: string | null;
}

export interface ContextSentences {
  before: Sentence[];
  after: Sentence[];
}

interface SentenceCardProps {
  sentence: Sentence;
  contextSentences?: ContextSentences;
  showActions: boolean;
  onAnnotate?: (sentenceId: string, label: boolean) => void;
  onSkip?: (sentenceId: string) => void;
  variant: 'annotate' | 'display' | 'compare';
  blindMode?: boolean;
}

function scoreColor(score: number): string {
  if (score > 0.7) return 'bg-green-100 text-green-800 border-green-300';
  if (score > 0.4) return 'bg-yellow-100 text-yellow-800 border-yellow-300';
  return 'bg-red-100 text-red-800 border-red-300';
}

function scoreLabel(score: number): string {
  if (score > 0.7) return 'Great';
  if (score > 0.4) return 'Good';
  return 'Review';
}

function cefrColor(level: string): string {
  switch (level) {
    case 'A1':
    case 'A2':
      return 'bg-emerald-100 text-emerald-700 border-emerald-300';
    case 'B1':
    case 'B2':
      return 'bg-blue-100 text-blue-700 border-blue-300';
    case 'C1':
    case 'C2':
      return 'bg-purple-100 text-purple-700 border-purple-300';
    default:
      return 'bg-gray-100 text-gray-600 border-gray-300';
  }
}

const KEYBOARD_HINT = '1-5: Worth Learning + category  Space: Not Sure  x: Skip';

const SentenceCard: FC<SentenceCardProps> = ({
  sentence,
  contextSentences,
  showActions,
  onAnnotate,
  onSkip,
  variant,
  blindMode = true,
}) => {
  const [revealed, setRevealed] = useState(false);
  const [agree, setAgree] = useState<boolean | null>(null);
  const [showToast, setShowToast] = useState<string | null>(null);

  useEffect(() => {
    setRevealed(false);
    setAgree(null);
    setShowToast(null);
  }, [sentence.id]);

  const handleAnnotate = (label: boolean) => {
    setRevealed(true);
    if (sentence.score !== undefined) {
      const agrees = (label && sentence.score > 0.5) || (!label && sentence.score <= 0.5);
      setAgree(agrees);
      setTimeout(() => setAgree(null), 2000);
    }
    onAnnotate?.(sentence.id, label);
  };

  const handleSkip = () => {
    onSkip?.(sentence.id);
  };

  const handleKeyDown =
    (cb: (() => void) | undefined) => (e: KeyboardEvent<HTMLButtonElement>) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        cb?.();
      }
    };

  return (
    <article
      className="rounded-xl bg-white border border-gray-200 shadow-sm p-6 space-y-4"
      aria-label={`Sentence card: ${sentence.text.slice(0, 60)}...`}
    >
      {/* Context sentences before */}
      {contextSentences?.before && contextSentences.before.length > 0 && (
        <div className="space-y-1">
          {contextSentences.before.map((s, i) => (
            <p key={`before-${i}`} className="text-sm text-gray-400 text-right leading-relaxed">
              {s.text}
            </p>
          ))}
        </div>
      )}

      {/* Score badge + CEFR badge + source row */}
      <div className="flex items-center justify-between flex-wrap gap-2">
        {sentence.score !== undefined && !blindMode && (
          <span
            className={`inline-flex items-center rounded-full border px-3 py-0.5 text-xs font-semibold ${scoreColor(sentence.score)}`}
            aria-label={`Score: ${sentence.score.toFixed(2)} — ${scoreLabel(sentence.score)}`}
          >
            {scoreLabel(sentence.score)}
            <span className="ml-1 opacity-70">{(sentence.score * 100).toFixed(0)}%</span>
          </span>
        )}
        {sentence.score !== undefined && blindMode && revealed && (
          <span
            className={`inline-flex items-center rounded-full border px-3 py-0.5 text-xs font-semibold ${scoreColor(sentence.score)}`}
            aria-label={`Score: ${sentence.score.toFixed(2)} — ${scoreLabel(sentence.score)}`}
          >
            {scoreLabel(sentence.score)}
            <span className="ml-1 opacity-70">{(sentence.score * 100).toFixed(0)}%</span>
          </span>
        )}

        {sentence.cefr_level && !blindMode && (
          <span
            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cefrColor(sentence.cefr_level)}`}
            aria-label={`CEFR Level: ${sentence.cefr_level}`}
            title={`CEFR ${sentence.cefr_level}`}
          >
            {sentence.cefr_level}
          </span>
        )}
        {sentence.cefr_level && blindMode && revealed && (
          <span
            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cefrColor(sentence.cefr_level)}`}
            aria-label={`CEFR Level: ${sentence.cefr_level}`}
            title={`CEFR ${sentence.cefr_level}`}
          >
            {sentence.cefr_level}
          </span>
        )}

        {sentence.source && (
          <span className="text-xs text-gray-400 truncate max-w-[200px]" title={sentence.source}>
            Source: {sentence.source}
          </span>
        )}

        {/* Agree/disagree indicator */}
        {agree !== null && (
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold transition-opacity ${
              agree
                ? 'bg-green-100 text-green-700 border border-green-300'
                : 'bg-red-100 text-red-700 border border-red-300'
            }`}
          >
            {agree ? '✓ Agree' : '✗ Disagree'}
          </span>
        )}
      </div>

      {/* Sentence text */}
      <p
        className={
          variant === 'compare'
            ? 'text-base text-gray-800 leading-relaxed'
            : 'text-xl text-gray-900 leading-relaxed font-medium'
        }
        lang="en"
      >
        {sentence.text}
      </p>

      {/* Explanation (revealed in blind mode or always in display mode) */}
      {sentence.explanation && (!blindMode || revealed) && (
        <p className="text-sm text-gray-500 italic leading-relaxed">
          {sentence.explanation}
        </p>
      )}

      {/* Context sentences after */}
      {contextSentences?.after && contextSentences.after.length > 0 && (
        <div className="space-y-1">
          {contextSentences.after.map((s, i) => (
            <p key={`after-${i}`} className="text-sm text-gray-400 text-left leading-relaxed">
              {s.text}
            </p>
          ))}
        </div>
      )}

      {/* Compare variant: multiple score slots */}
      {variant === 'compare' && (
        <div className="flex gap-4 flex-wrap pt-2" aria-label="Model comparison scores">
          <span className="text-xs text-gray-400 w-full">Compare scores will appear here.</span>
        </div>
      )}

      {/* Action buttons */}
      {showActions && (
        <div
          className="flex items-center gap-3 pt-2 border-t border-gray-100"
          role="group"
          aria-label="Sentence actions"
        >
          <button
            type="button"
            onClick={() => handleAnnotate(true)}
            onKeyDown={handleKeyDown(() => handleAnnotate(true))}
            className="inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-medium
                       bg-green-50 text-green-700 border border-green-200
                       hover:bg-green-100 hover:border-green-300
                       focus:outline-none focus:ring-2 focus:ring-green-400 focus:ring-offset-2
                       transition-colors"
            aria-label="Worth Learning"
          >
            <svg
              aria-hidden="true"
              className="h-4 w-4"
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3H14z"
              />
            </svg>
            Worth Learning
          </button>

          <button
            type="button"
            onClick={() => handleAnnotate(false)}
            onKeyDown={handleKeyDown(() => handleAnnotate(false))}
            className="inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-medium
                       bg-red-50 text-red-700 border border-red-200
                       hover:bg-red-100 hover:border-red-300
                       focus:outline-none focus:ring-2 focus:ring-red-400 focus:ring-offset-2
                       transition-colors"
            aria-label="Skip This"
          >
            <svg
              aria-hidden="true"
              className="h-4 w-4"
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3H10z"
              />
            </svg>
            Skip This
          </button>

          <button
            type="button"
            onClick={handleSkip}
            onKeyDown={handleKeyDown(handleSkip)}
            className="inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-medium
                       bg-gray-50 text-gray-600 border border-gray-200
                       hover:bg-gray-100 hover:border-gray-300
                       focus:outline-none focus:ring-2 focus:ring-gray-400 focus:ring-offset-2
                       transition-colors"
            aria-label="Not Sure"
          >
            <svg
              aria-hidden="true"
              className="h-4 w-4"
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M13 5l7 7-7 7M5 5l7 7-7 7"
              />
            </svg>
            Not Sure
          </button>
        </div>
      )}

      {/* Keyboard hint */}
      {showActions && blindMode && (
        <div className="text-center text-[10px] text-gray-400 pt-0">
          {KEYBOARD_HINT}
        </div>
      )}

      {/* Toast for keyboard shortcut feedback */}
      {showToast && (
        <div className="fixed bottom-6 left-1/2 -translate-x-1/2 bg-gray-800 text-white text-xs px-4 py-2 rounded-lg shadow-lg z-50 transition-opacity">
          {showToast}
        </div>
      )}
    </article>
  );
};

export default SentenceCard;
