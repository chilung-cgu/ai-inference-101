import { useCallback, useEffect, useState } from 'react';
import { getInstrumentSpec, type InstrumentId } from './data/curriculum';
import { formatInstrumentHash, readInstrumentFromHash } from './lib/urlHash';
import { AppShell, type ThemeMode } from './components/layout/AppShell';
import { BasicsWarmupInstrument } from './components/instruments/BasicsWarmupInstrument';
import { PrefillDecodeInstrument } from './components/instruments/PrefillDecodeInstrument';
import { RooflineInstrument } from './components/instruments/RooflineInstrument';
import { KvCacheInstrument } from './components/instruments/KvCacheInstrument';
import { PagedAttentionInstrument } from './components/instruments/PagedAttentionInstrument';
import { ContinuousBatchingInstrument } from './components/instruments/ContinuousBatchingInstrument';
import { PoissonGoodputInstrument } from './components/instruments/PoissonGoodputInstrument';
import { MetricsDiagnosticsInstrument } from './components/instruments/MetricsDiagnosticsInstrument';
import { MultiGpuInstrument } from './components/instruments/MultiGpuInstrument';
import { GlossaryDrawer } from './components/panels/GlossaryDrawer';

const THEME_STORAGE_KEY = 'ai_inf_101_theme_v1';
const PROGRESS_STORAGE_KEY = 'ai_inf_101_progress_v1';
const GUIDED_DONE_STORAGE_KEY = 'ai_inf_101_guided_done_v1';
const TOTAL_CHALLENGES = 16;

function loadTheme(): ThemeMode {
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    return raw === 'dark' ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

function loadRecord(key: string): Record<string, boolean> {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return {};
    return JSON.parse(raw) as Record<string, boolean>;
  } catch {
    return {};
  }
}

export function App() {
  const [guidedDone, setGuidedDone] = useState<Record<string, boolean>>(() =>
    loadRecord(GUIDED_DONE_STORAGE_KEY),
  );
  const [instrumentId, setInstrumentId] = useState<InstrumentId>(() => {
    const initialGuided = loadRecord(GUIDED_DONE_STORAGE_KEY);
    const defaultEntry: InstrumentId = initialGuided['basics-warmup']
      ? 'prefill-decode'
      : 'basics-warmup';
    return readInstrumentFromHash(
      typeof window !== 'undefined' ? window.location.hash : '',
      defaultEntry,
    );
  });
  const [theme, setTheme] = useState<ThemeMode>(loadTheme);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [completedIds, setCompletedIds] = useState<Record<string, boolean>>(() =>
    loadRecord(PROGRESS_STORAGE_KEY),
  );

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage quota errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(PROGRESS_STORAGE_KEY, JSON.stringify(completedIds));
    } catch {
      // Ignore storage quota errors
    }
  }, [completedIds]);

  useEffect(() => {
    try {
      window.localStorage.setItem(GUIDED_DONE_STORAGE_KEY, JSON.stringify(guidedDone));
    } catch {
      // Ignore storage quota errors
    }
  }, [guidedDone]);

  useEffect(() => {
    const onHashChange = () => {
      setInstrumentId((prev) => readInstrumentFromHash(window.location.hash, prev));
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const handleSelectInstrument = useCallback((id: InstrumentId) => {
    setInstrumentId(id);
    const nextHash = formatInstrumentHash(id);
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    }
  }, []);

  const handleMarkCompleted = useCallback((experimentId: string) => {
    setCompletedIds((prev) => {
      if (prev[experimentId]) return prev;
      return { ...prev, [experimentId]: true };
    });
  }, []);

  const handleCompleteGuided = useCallback((id: InstrumentId) => {
    setGuidedDone((prev) => {
      if (prev[id]) return prev;
      return { ...prev, [id]: true };
    });
  }, []);

  const currentInstrument = getInstrumentSpec(instrumentId);
  const completedCount = Object.values(completedIds).filter(Boolean).length;

  return (
    <>
      <AppShell
        currentInstrument={currentInstrument}
        theme={theme}
        drawerOpen={drawerOpen}
        glossaryOpen={glossaryOpen}
        completedChallengeCount={completedCount}
        totalChallengeCount={TOTAL_CHALLENGES}
        onToggleTheme={() => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))}
        onSetDrawerOpen={setDrawerOpen}
        onSetGlossaryOpen={setGlossaryOpen}
        onSelectInstrument={handleSelectInstrument}
      >
        {currentInstrument.id === 'basics-warmup' && (
          <BasicsWarmupInstrument
            onFinishToPrefill={() => {
              handleCompleteGuided('basics-warmup');
              handleSelectInstrument('prefill-decode');
            }}
          />
        )}
        {currentInstrument.id === 'prefill-decode' && (
          <PrefillDecodeInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['prefill-decode'])}
            onCompleteGuided={() => handleCompleteGuided('prefill-decode')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'roofline' && (
          <RooflineInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['roofline'])}
            onCompleteGuided={() => handleCompleteGuided('roofline')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'kv-cache-vram' && (
          <KvCacheInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['kv-cache-vram'])}
            onCompleteGuided={() => handleCompleteGuided('kv-cache-vram')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'paged-attention' && (
          <PagedAttentionInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['paged-attention'])}
            onCompleteGuided={() => handleCompleteGuided('paged-attention')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'continuous-batching' && (
          <ContinuousBatchingInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['continuous-batching'])}
            onCompleteGuided={() => handleCompleteGuided('continuous-batching')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'poisson-goodput' && (
          <PoissonGoodputInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['poisson-goodput'])}
            onCompleteGuided={() => handleCompleteGuided('poisson-goodput')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'metrics-diagnostics' && (
          <MetricsDiagnosticsInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['metrics-diagnostics'])}
            onCompleteGuided={() => handleCompleteGuided('metrics-diagnostics')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
        {currentInstrument.id === 'multi-gpu-tp-pp' && (
          <MultiGpuInstrument
            instrument={currentInstrument}
            completedIds={completedIds}
            guidedCompleted={Boolean(guidedDone['multi-gpu-tp-pp'])}
            onCompleteGuided={() => handleCompleteGuided('multi-gpu-tp-pp')}
            onMarkCompleted={handleMarkCompleted}
          />
        )}
      </AppShell>
      <GlossaryDrawer open={glossaryOpen} onClose={() => setGlossaryOpen(false)} />
    </>
  );
}

export default App;
