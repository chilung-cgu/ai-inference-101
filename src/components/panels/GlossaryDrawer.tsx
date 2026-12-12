import { useEffect, useMemo, useState } from 'react';
import { BookMarked, Search, X } from 'lucide-react';
import {
  GLOSSARY_CATEGORIES,
  GLOSSARY_LIST,
  type GlossaryCategory,
} from '../../data/glossary';

interface GlossaryDrawerProps {
  open: boolean;
  onClose: () => void;
}

export function GlossaryDrawer({ open, onClose }: GlossaryDrawerProps) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<GlossaryCategory | 'all'>('all');

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return GLOSSARY_LIST.filter((item) => {
      if (category !== 'all' && item.category !== category) return false;
      if (!q) return true;
      return (
        item.title.toLowerCase().includes(q) ||
        item.enTerm.toLowerCase().includes(q) ||
        item.plainDef.toLowerCase().includes(q) ||
        item.commonlyConfusedWith.toLowerCase().includes(q)
      );
    });
  }, [query, category]);

  if (!open) return null;

  return (
    <div
      className="drawer-backdrop glossary-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="名詞速查表"
      onClick={onClose}
    >
      <div className="glossary-drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            paddingBottom: 8,
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <div>
            <div
              style={{
                fontWeight: 700,
                fontSize: 15,
                display: 'flex',
                alignItems: 'center',
                gap: 7,
              }}
            >
              <BookMarked size={16} color="var(--accent-compute)" />
              <span>AI 推論名詞速查字典 ({GLOSSARY_LIST.length} 詞)</span>
            </div>
            <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
              忘記圖表縮寫時隨時點開，每詞附「別搞混」面試防雷對比
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="關閉名詞速查表"
            onClick={onClose}
          >
            <X size={16} />
          </button>
        </div>

        <div className="glossary-search-wrap">
          <Search size={14} className="glossary-search-icon" aria-hidden="true" />
          <input
            type="search"
            className="glossary-search-input"
            placeholder="搜尋名詞或縮寫（例如：KV、ECC、OOM、TPOT）"
            aria-label="搜尋名詞"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        <div className="glossary-cat-row" role="group" aria-label="名詞分類篩選">
          <button
            type="button"
            className={`seg-btn${category === 'all' ? ' active' : ''}`}
            onClick={() => setCategory('all')}
          >
            全部 ({GLOSSARY_LIST.length})
          </button>
          {GLOSSARY_CATEGORIES.map((cat) => (
            <button
              key={cat.id}
              type="button"
              className={`seg-btn${category === cat.id ? ' active' : ''}`}
              onClick={() => setCategory(cat.id)}
            >
              {cat.label}
            </button>
          ))}
        </div>

        <div className="glossary-list-scroll">
          {filtered.length === 0 ? (
            <div style={{ fontSize: 13, color: 'var(--ink-muted)', padding: '18px 4px' }}>
              找不到符合「{query}」的名詞，試著清空搜尋框或切換分類。
            </div>
          ) : (
            filtered.map((entry) => (
              <div key={entry.id} className="glossary-drawer-item">
                <div className="glossary-card-head">
                  <strong style={{ fontSize: 13.5 }}>{entry.title}</strong>
                  <span className="mono-num" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                    {entry.enTerm}
                  </span>
                </div>
                <div className="glossary-card-body">{entry.plainDef}</div>
                <div className="glossary-card-example mono-num">例子：{entry.concreteExample}</div>
                <div className="glossary-diff-line">{entry.commonlyConfusedWith}</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
