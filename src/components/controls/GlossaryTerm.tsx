import { useEffect, useState, type ReactNode } from 'react';
import { HelpCircle, X } from 'lucide-react';
import { GLOSSARY_TERMS, type GlossaryId } from '../../data/glossary';

interface GlossaryTermProps {
  id: GlossaryId;
  children: ReactNode;
}

export function GlossaryTerm({ id, children }: GlossaryTermProps) {
  const [open, setOpen] = useState(false);
  const entry = GLOSSARY_TERMS[id];

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <span className="glossary-wrapper">
      <button
        type="button"
        className={`glossary-trigger${open ? ' active' : ''}`}
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
      >
        <span>{children}</span>
        <HelpCircle size={11} className="glossary-icon" aria-hidden="true" />
      </button>

      {open && (
        <span className="glossary-card" role="region" aria-label={entry.title}>
          <span className="glossary-card-head">
            <span>
              <strong>{entry.title}</strong>{' '}
              <span className="mono-num" style={{ color: 'var(--ink-muted)', fontSize: 11 }}>
                ({entry.enTerm})
              </span>
            </span>
            <button
              type="button"
              className="glossary-close"
              aria-label={`關閉 ${entry.title} 說明`}
              onClick={() => setOpen(false)}
            >
              <X size={13} />
            </button>
          </span>
          <span className="glossary-card-body">{entry.plainDef}</span>
          <span className="glossary-card-example mono-num">例子：{entry.concreteExample}</span>
          <span className="glossary-diff-line">{entry.commonlyConfusedWith}</span>
        </span>
      )}
    </span>
  );
}
