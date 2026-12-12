import { useEffect, type ReactNode } from 'react';
import { Activity, BookMarked, ChevronDown, Moon, Sun, X } from 'lucide-react';
import { INSTRUMENTS, type InstrumentId, type InstrumentSpec } from '../../data/curriculum';

export type ThemeMode = 'light' | 'dark';

interface AppShellProps {
  currentInstrument: InstrumentSpec;
  theme: ThemeMode;
  drawerOpen: boolean;
  glossaryOpen: boolean;
  completedChallengeCount: number;
  totalChallengeCount: number;
  onToggleTheme: () => void;
  onSetDrawerOpen: (open: boolean) => void;
  onSetGlossaryOpen: (open: boolean) => void;
  onSelectInstrument: (id: InstrumentId) => void;
  children: ReactNode;
}

export function AppShell({
  currentInstrument,
  theme,
  drawerOpen,
  glossaryOpen,
  completedChallengeCount,
  totalChallengeCount,
  onToggleTheme,
  onSetDrawerOpen,
  onSetGlossaryOpen,
  onSelectInstrument,
  children,
}: AppShellProps) {
  useEffect(() => {
    if (!drawerOpen) return;
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onSetDrawerOpen(false);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [drawerOpen, onSetDrawerOpen]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <span className="brand-badge" aria-hidden="true">
              <Activity size={15} />
            </span>
            <span>AI Inference 101</span>
          </div>

          <button
            type="button"
            className="instrument-picker-btn"
            aria-expanded={drawerOpen}
            aria-label="切換實驗儀器"
            onClick={() => onSetDrawerOpen(!drawerOpen)}
          >
            <span className="mono-num" style={{ color: 'var(--accent-compute)' }}>
              {currentInstrument.code === '00' ? '00 暖身' : `${currentInstrument.code} / 08`}
            </span>
            <span className="instrument-picker-title">{currentInstrument.shortTitle}</span>
            <ChevronDown size={15} />
          </button>
        </div>

        <div className="topbar-right">
          <div className="progress-pill mono-num" title="已觸發的微實驗觀察">
            實驗探索 {completedChallengeCount} / {totalChallengeCount}
          </div>

          <button
            type="button"
            className="glossary-top-btn"
            aria-expanded={glossaryOpen}
            aria-label="開啟名詞速查表"
            title="開啟 22 詞名詞速查字典"
            onClick={() => onSetGlossaryOpen(true)}
          >
            <BookMarked size={15} />
            <span>名詞表</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            aria-label={theme === 'light' ? '切換至深色示波器模式' : '切換至紙感實驗室模式'}
            title={theme === 'light' ? '深色示波器模式' : '紙感實驗室模式'}
          >
            {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
          </button>
        </div>
      </header>

      <main className="workspace-main">{children}</main>

      {drawerOpen && (
        <div
          className="drawer-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="儀器目錄"
          onClick={() => onSetDrawerOpen(false)}
        >
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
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
                <div style={{ fontWeight: 700, fontSize: 15 }}>推論效能物理儀器目錄</div>
                <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                  Phase 1.5（00 暖身＋01–02 支援新手導覽 ⇄ 自由實驗，03–08 Phase 2 預留）
                </div>
              </div>
              <button
                type="button"
                className="icon-btn"
                aria-label="關閉目錄"
                onClick={() => onSetDrawerOpen(false)}
              >
                <X size={16} />
              </button>
            </div>

            {INSTRUMENTS.map((item) => {
              const isActive = item.id === currentInstrument.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`drawer-item${isActive ? ' active' : ''}`}
                  onClick={() => {
                    onSelectInstrument(item.id);
                    onSetDrawerOpen(false);
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 13, fontWeight: 700 }}>
                      <span className="mono-num" style={{ marginRight: 6, color: 'var(--accent-compute)' }}>
                        {item.code}
                      </span>
                      {item.title}
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--ink-secondary)', marginTop: 2 }}>
                      {item.stageTag} · {item.oneLineIntition}
                    </div>
                  </div>
                  <span className={`drawer-item-badge ${item.status}`}>
                    {item.status === 'ready' ? '可操作' : 'Phase 2'}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
