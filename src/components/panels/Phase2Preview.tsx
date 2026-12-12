import { ArrowRight, Wrench } from 'lucide-react';
import type { InstrumentId, InstrumentSpec } from '../../data/curriculum';

interface Phase2PreviewProps {
  instrument: InstrumentSpec;
  onJumpReady: (id: InstrumentId) => void;
}

export function Phase2Preview({ instrument, onJumpReady }: Phase2PreviewProps) {
  return (
    <>
      <section className="instrument-column">
        <div className="lab-mat" style={{ minHeight: 280, justifyContent: 'center' }}>
          <div className="stage-header-row">
            <span className="stage-eyebrow">
              <Wrench size={14} />
              {instrument.code} · {instrument.stageTag}
            </span>
            <span className="status-badge balanced">Phase 2 預留儀器台</span>
          </div>

          <div
            style={{
              background: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 14,
              padding: 18,
              display: 'flex',
              flexDirection: 'column',
              gap: 12,
            }}
          >
            <h1 style={{ margin: 0, fontSize: 20 }}>{instrument.title}</h1>
            <p style={{ margin: 0, fontSize: 14, color: 'var(--ink-secondary)' }}>
              這台儀器屬於 <strong>Phase 2 擴充規劃</strong>。等你在手機與筆電確認「01 Prefill vs Decode」與「02 GPU Roofline」的操作手感與視覺工藝後，就會依照相同物理模擬標準打造此儀器。
            </p>
            <div className="btn-row">
              <button
                type="button"
                className="btn-primary-soft"
                onClick={() => onJumpReady('prefill-decode')}
              >
                <span>回到 01 Prefill vs Decode</span>
                <ArrowRight size={14} />
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onJumpReady('roofline')}
              >
                <span>前往 02 GPU Roofline</span>
                <ArrowRight size={14} />
              </button>
            </div>
          </div>
        </div>
      </section>

      <aside className="reading-pane">
        <section className="reading-card">
          <h2 className="section-heading">本儀器預定核心直覺</h2>
          <p className="intuition-quote">{instrument.oneLineIntition}</p>
          <p className="analogy-box">
            <strong>生活畫面：</strong>
            {instrument.analogy}
          </p>
          <ul className="takeaway-list">
            {instrument.keyTakeaways.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </section>
      </aside>
    </>
  );
}
