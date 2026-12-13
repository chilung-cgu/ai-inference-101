import { useState, type ReactNode } from 'react';
import {
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  FlaskConical,
  MessageSquareQuote,
  SlidersHorizontal,
} from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import { GlossaryTerm } from '../controls/GlossaryTerm';

interface GuidedReadingPaneProps {
  instrument: InstrumentSpec;
  completedExperimentIds: Record<string, boolean>;
  calibrationPanel?: ReactNode;
}

function renderTextWithGlossary(text: string): ReactNode {
  const tokens: Array<{ match: string; id: Parameters<typeof GlossaryTerm>[0]['id'] }> = [
    { match: 'Coordinated Omission', id: 'coordinated-omission' },
    { match: 'Continuous Batching', id: 'continuous-batching' },
    { match: 'PagedAttention', id: 'paged-attention' },
    { match: 'Prefix Caching', id: 'prefix-caching' },
    { match: 'Chunked Prefill', id: 'chunked-prefill' },
    { match: 'Little’s Law', id: 'littles-law' },
    { match: 'KV Cache', id: 'kv-cache' },
    { match: 'Tensor Core', id: 'tensor-core' },
    { match: 'Arithmetic Intensity', id: 'ai' },
    { match: '算術強度', id: 'ai' },
    { match: 'Ridge Point', id: 'ridge' },
    { match: 'AllReduce', id: 'allreduce' },
    { match: 'Preemption', id: 'preemption' },
    { match: 'Goodput', id: 'goodput' },
    { match: 'Prefill', id: 'prefill' },
    { match: 'Decode', id: 'decode' },
    { match: 'TFLOPS', id: 'flops' },
    { match: 'Batch', id: 'batch-size' },
    { match: 'HBM', id: 'vram' },
    { match: 'VRAM', id: 'vram' },
    { match: 'TTFT', id: 'ttft' },
    { match: 'TPOT', id: 'tpot' },
    { match: 'OOM', id: 'oom' },
    { match: 'GQA', id: 'gqa' },
    { match: '量化', id: 'quantization' },
    { match: 'token', id: 'token' },
  ];

  // Link the first occurrence of up to 3 glossary terms per paragraph to keep prose clean
  let parts: Array<string | ReactNode> = [text];
  let linkedCount = 0;

  for (const item of tokens) {
    if (linkedCount >= 3) break;
    const nextParts: Array<string | ReactNode> = [];
    let replacedThisTerm = false;

    for (const part of parts) {
      if (typeof part !== 'string' || replacedThisTerm) {
        nextParts.push(part);
        continue;
      }
      const idx = part.indexOf(item.match);
      if (idx === -1) {
        nextParts.push(part);
        continue;
      }
      const before = part.slice(0, idx);
      const hit = part.slice(idx, idx + item.match.length);
      const after = part.slice(idx + item.match.length);
      if (before) nextParts.push(before);
      nextParts.push(
        <GlossaryTerm key={`${item.id}-${idx}`} id={item.id}>
          {hit}
        </GlossaryTerm>,
      );
      if (after) nextParts.push(after);
      replacedThisTerm = true;
      linkedCount += 1;
    }
    parts = nextParts;
  }

  return <>{parts}</>;
}

export function GuidedReadingPane({
  instrument,
  completedExperimentIds,
  calibrationPanel,
}: GuidedReadingPaneProps) {
  const [qaOpen, setQaOpen] = useState(false);
  const [calOpen, setCalOpen] = useState(false);

  return (
    <aside className="reading-pane" aria-label="原理導讀與面試防禦">
      <section className="reading-card">
        <h2 className="section-heading">
          <BookOpen size={16} color="var(--accent-compute)" />
          <span>
            {instrument.code} · {instrument.title}
          </span>
        </h2>
        <p className="intuition-quote">{renderTextWithGlossary(instrument.oneLineIntition)}</p>
        <p className="analogy-box">
          <strong>生活畫面：</strong>
          {renderTextWithGlossary(instrument.analogy)}
        </p>
      </section>

      {instrument.microExperiments.length > 0 && (
        <section className="reading-card">
          <h3 className="section-heading">
            <FlaskConical size={16} color="var(--accent-memory)" />
            <span>30 秒動手微實驗（拉動左方控制項自動判讀）</span>
          </h3>
          <div className="experiment-list">
            {instrument.microExperiments.map((exp, idx) => {
              const done = Boolean(completedExperimentIds[exp.id]);
              return (
                <div key={exp.id} className={`experiment-item${done ? ' done' : ''}`}>
                  <div className="experiment-head">
                    <span>
                      實驗 {idx + 1}：{exp.title}
                    </span>
                    {done ? (
                      <CheckCircle2 size={16} color="var(--accent-ok)" aria-label="已完成" />
                    ) : (
                      <Circle size={15} color="var(--ink-muted)" aria-label="待完成" />
                    )}
                  </div>
                  <div className="experiment-body">
                    <div>
                      <strong>操作：</strong>
                      {exp.actionHint}
                    </div>
                    <div>
                      <strong>觀察：</strong>
                      {exp.observeHint}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      <section className="reading-card">
        <h3 className="section-heading">核心物理結論（點擊虛線名詞看白話）</h3>
        <ul className="takeaway-list">
          {instrument.keyTakeaways.map((point) => (
            <li key={point}>{renderTextWithGlossary(point)}</li>
          ))}
        </ul>
        {instrument.deepMathNote && (
          <details style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
            <summary style={{ cursor: 'pointer', fontWeight: 600 }}>
              補充：計算公式邊界（有興趣再展開）
            </summary>
            <div className="formula-pill mono-num" style={{ marginTop: 8 }}>
              {instrument.deepMathNote}
            </div>
          </details>
        )}
      </section>

      <section className="reading-card">
        <button
          type="button"
          className="accordion-btn"
          aria-expanded={qaOpen}
          onClick={() => setQaOpen(!qaOpen)}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
            <MessageSquareQuote size={16} color="var(--accent-compute)" />
            <span>30 秒面試追問（附白話公式答法）</span>
          </span>
          {qaOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </button>

        {qaOpen && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 4 }}>
            <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--ink-primary)' }}>
              Q：{instrument.interviewQa.question}
            </div>
            {instrument.interviewQa.formulaLine && (
              <div className="formula-pill mono-num">{instrument.interviewQa.formulaLine}</div>
            )}
            <ol
              style={{
                margin: 0,
                paddingLeft: 18,
                display: 'flex',
                flexDirection: 'column',
                gap: 6,
                fontSize: 13,
                color: 'var(--ink-secondary)',
              }}
            >
              {instrument.interviewQa.answerSteps.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          </div>
        )}
      </section>

      {calibrationPanel && (
        <section className="reading-card">
          <button
            type="button"
            className="accordion-btn"
            aria-expanded={calOpen}
            onClick={() => setCalOpen(!calOpen)}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
              <SlidersHorizontal size={16} color="var(--accent-cal)" />
              <span>填入我的實測數據（Colab L4 / T4 Calibration）</span>
            </span>
            {calOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {calOpen && calibrationPanel}
        </section>
      )}
    </aside>
  );
}
