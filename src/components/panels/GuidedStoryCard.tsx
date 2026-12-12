import type { ReactNode } from 'react';
import { ArrowLeft, ArrowRight, CheckCircle2, Compass, Sparkles } from 'lucide-react';

interface GuidedStoryCardProps {
  stepIndex: number;
  totalSteps: number;
  stepTitle: string;
  narrative: ReactNode;
  actionPrompt: string;
  actionDone: boolean;
  liveFeedback?: ReactNode;
  stepControl: ReactNode;
  onSelectStep: (idx: number) => void;
  onPrev: () => void;
  onNext: () => void;
  finalCtaLabel?: string;
}

export function GuidedStoryCard({
  stepIndex,
  totalSteps,
  stepTitle,
  narrative,
  actionPrompt,
  actionDone,
  liveFeedback,
  stepControl,
  onSelectStep,
  onPrev,
  onNext,
  finalCtaLabel = '解鎖完整自由實驗台',
}: GuidedStoryCardProps) {
  const isLast = stepIndex >= totalSteps - 1;

  return (
    <aside className="reading-pane" aria-label="新手引導劇本">
      <section className="story-card">
        <div className="story-header">
          <span className="story-step-badge mono-num">
            <Compass size={14} color="var(--accent-compute)" />
            <span>
              Step {stepIndex + 1} / {totalSteps}
            </span>
          </span>

          <div className="step-dots" role="tablist" aria-label="導覽步驟切換">
            {Array.from({ length: totalSteps }).map((_, idx) => {
              const active = idx === stepIndex;
              const passed = idx < stepIndex;
              return (
                <button
                  key={idx}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  aria-label={`跳至第 ${idx + 1} 步`}
                  className={`step-dot${active ? ' active' : passed ? ' passed' : ''}`}
                  onClick={() => onSelectStep(idx)}
                >
                  <span className="mono-num">{idx + 1}</span>
                </button>
              );
            })}
          </div>
        </div>

        <h2 className="story-title">{stepTitle}</h2>

        <div className="story-narrative">{narrative}</div>

        <div className={`step-nudge${actionDone ? ' done' : ''}`}>
          <div className="step-nudge-head">
            {actionDone ? (
              <CheckCircle2 size={15} color="var(--accent-ok)" />
            ) : (
              <Sparkles size={15} color="var(--accent-memory)" />
            )}
            <span>{actionDone ? '觀察完成' : '動手試一下'}</span>
          </div>
          <div className="step-nudge-text">{actionPrompt}</div>
          {actionDone && liveFeedback && (
            <div className="step-feedback-ok">{liveFeedback}</div>
          )}
        </div>

        <div className="story-control-slot" aria-label="本步專屬控制項">
          {stepControl}
        </div>

        <div className="story-footer">
          <button
            type="button"
            className="btn-secondary"
            disabled={stepIndex === 0}
            style={{ opacity: stepIndex === 0 ? 0.45 : 1 }}
            onClick={onPrev}
          >
            <ArrowLeft size={14} />
            <span>上一步</span>
          </button>

          <button
            type="button"
            className={isLast ? 'btn-unlock-cta' : 'btn-next-cta'}
            onClick={onNext}
          >
            <span>{isLast ? finalCtaLabel : '下一步'}</span>
            <ArrowRight size={14} />
          </button>
        </div>
      </section>
    </aside>
  );
}
