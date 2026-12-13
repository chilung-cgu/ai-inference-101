import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Cpu, Pause, Play, RotateCcw, Sparkles } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import {
  GPU_PRESETS,
  PRECISION_PRESETS,
  getGpuSpec,
  type GpuId,
  type PrecisionId,
} from '../../physics/hardware';
import { MODEL_PRESETS, getModelSpec, type ModelId } from '../../physics/models';
import {
  comparePrefillDecodeCalibration,
  elapsedMsToVisualProgress,
  simulatePrefillDecode,
  visualProgressToElapsedMs,
  type PrefillDecodeCalibrationInput,
} from '../../physics/prefillDecode';
import { GlossaryTerm } from '../controls/GlossaryTerm';
import { LabSlider } from '../controls/LabSlider';
import { ModeSwitchBar, type InstrumentMode } from '../controls/ModeSwitchBar';
import { SegmentedControl } from '../controls/SegmentedControl';
import { ColabRecipeBox } from '../panels/ColabRecipeBox';
import { GuidedReadingPane } from '../panels/GuidedReadingPane';
import { GuidedStoryCard } from '../panels/GuidedStoryCard';

const CAL_STORAGE_KEY = 'ai_inf_101_pd_cal_v1';

interface StoredPdCal {
  enabled: boolean;
  ttftMs: number;
  tpotMs: number;
  outputTokens: number;
  label: string;
}

const DEFAULT_CAL: StoredPdCal = {
  enabled: false,
  ttftMs: 6.96,
  tpotMs: 2.59,
  outputTokens: 32,
  label: 'llama.cpp · T4 · SmolLM2-135M · C=1',
};

function loadStoredCal(): StoredPdCal {
  try {
    const raw = window.localStorage.getItem(CAL_STORAGE_KEY);
    if (!raw) return DEFAULT_CAL;
    const parsed = JSON.parse(raw) as Partial<StoredPdCal>;
    return {
      enabled: Boolean(parsed.enabled),
      ttftMs: typeof parsed.ttftMs === 'number' && parsed.ttftMs >= 0 ? parsed.ttftMs : DEFAULT_CAL.ttftMs,
      tpotMs: typeof parsed.tpotMs === 'number' && parsed.tpotMs >= 0 ? parsed.tpotMs : DEFAULT_CAL.tpotMs,
      outputTokens:
        typeof parsed.outputTokens === 'number' && parsed.outputTokens >= 1
          ? parsed.outputTokens
          : DEFAULT_CAL.outputTokens,
      label: typeof parsed.label === 'string' && parsed.label ? parsed.label : DEFAULT_CAL.label,
    };
  } catch {
    return DEFAULT_CAL;
  }
}

function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 100) return `${ms.toFixed(0)} ms`;
  if (ms >= 10) return `${ms.toFixed(1)} ms`;
  return `${ms.toFixed(2)} ms`;
}

interface PrefillDecodeInstrumentProps {
  instrument: InstrumentSpec;
  completedIds: Record<string, boolean>;
  guidedCompleted: boolean;
  onCompleteGuided: () => void;
  onMarkCompleted: (experimentId: string) => void;
}

export function PrefillDecodeInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: PrefillDecodeInstrumentProps) {
  const [mode, setMode] = useState<InstrumentMode>(() => (guidedCompleted ? 'sandbox' : 'guided'));
  const [guidedStep, setGuidedStep] = useState<number>(0);
  const [hasInspectedDecode, setHasInspectedDecode] = useState<boolean>(false);
  const [hasChangedStep4Tuning, setHasChangedStep4Tuning] = useState<boolean>(false);

  const [gpuId, setGpuId] = useState<GpuId>('l4');
  const [modelId, setModelId] = useState<ModelId>('llama3-8b');
  const [precisionId, setPrecisionId] = useState<PrecisionId>('bf16');
  const [promptTokens, setPromptTokens] = useState<number>(512);
  const [outputTokens, setOutputTokens] = useState<number>(32);
  const [queueWaitMs, setQueueWaitMs] = useState<number>(0);
  const [overheadMsPerStep, setOverheadMsPerStep] = useState<number>(0.8);

  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [playProgress, setPlayProgress] = useState<number>(0);
  const [pulsePhase, setPulsePhase] = useState<number>(0);

  const [cal, setCal] = useState<StoredPdCal>(loadStoredCal);

  useEffect(() => {
    try {
      window.localStorage.setItem(CAL_STORAGE_KEY, JSON.stringify(cal));
    } catch {
      // Ignore storage quota errors
    }
  }, [cal]);

  const sim = useMemo(
    () =>
      simulatePrefillDecode({
        gpuId,
        modelId,
        precisionId,
        promptTokens,
        outputTokens,
        queueWaitMs,
        overheadMsPerStep,
      }),
    [gpuId, modelId, precisionId, promptTokens, outputTokens, queueWaitMs, overheadMsPerStep],
  );

  const bf16Baseline = useMemo(
    () =>
      simulatePrefillDecode({
        gpuId,
        modelId,
        precisionId: 'bf16',
        promptTokens,
        outputTokens,
        queueWaitMs,
        overheadMsPerStep,
      }),
    [gpuId, modelId, promptTokens, outputTokens, queueWaitMs, overheadMsPerStep],
  );

  const gpuSpec = getGpuSpec(gpuId);
  const modelSpec = getModelSpec(modelId);

  // Detect micro-experiment completions
  useEffect(() => {
    if (promptTokens >= 4096) {
      onMarkCompleted('pd-long-prompt');
    }
    if (gpuId === 'l4' && (precisionId === 'int4' || precisionId === 'fp8')) {
      onMarkCompleted('pd-quant-speedup');
    }
  }, [promptTokens, gpuId, precisionId, onMarkCompleted]);

  // 60fps loop driving both smooth bus/SM schematic pulses and playhead timeline
  const lastFrameRef = useRef<number | null>(null);
  useEffect(() => {
    let rafId = 0;
    const tick = (now: number) => {
      if (lastFrameRef.current === null) {
        lastFrameRef.current = now;
      }
      const dtSec = Math.min(0.05, (now - lastFrameRef.current) / 1000);
      lastFrameRef.current = now;

      setPulsePhase((prev) => (prev + dtSec * 1.4) % 1);
      if (isPlaying) {
        setPlayProgress((prev) => {
          const next = prev + dtSec / 3.6;
          return next >= 1 ? 0 : next;
        });
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      lastFrameRef.current = null;
    };
  }, [isPlaying]);

  const currentElapsedMs = visualProgressToElapsedMs(
    playProgress,
    sim.ttftMs,
    sim.totalLatencyMs,
  );
  const playheadLeftPct =
    sim.totalLatencyMs > 0 ? Math.min(99.5, (currentElapsedMs / sim.totalLatencyMs) * 100) : 0;
  const currentPhase: 'queue' | 'prefill' | 'decode' =
    currentElapsedMs < queueWaitMs
      ? 'queue'
      : currentElapsedMs < sim.ttftMs
        ? 'prefill'
        : 'decode';

  const activeComputePct =
    currentPhase === 'prefill'
      ? sim.prefillComputeUtilPct
      : currentPhase === 'decode'
        ? sim.decodeComputeUtilPct
        : 0;
  const activeBwPct =
    currentPhase === 'prefill'
      ? sim.prefillBandwidthUtilPct
      : currentPhase === 'decode'
        ? sim.decodeBandwidthUtilPct
        : 0;

  const litTileCount = Math.max(
    currentPhase === 'queue' ? 0 : 1,
    Math.round((activeComputePct / 100) * 16),
  );

  const emittedCount = sim.tokenTimestampsMs.filter((ts) => ts <= currentElapsedMs + 0.001).length;
  const visibleTokenLimit = Math.min(24, outputTokens);

  const queueSharePct = sim.totalLatencyMs > 0 ? (queueWaitMs / sim.totalLatencyMs) * 100 : 0;
  const prefillSharePct = sim.totalLatencyMs > 0 ? (sim.prefillMs / sim.totalLatencyMs) * 100 : 100;
  const decodeSharePct = Math.max(0, 100 - queueSharePct - prefillSharePct);

  const calInput: PrefillDecodeCalibrationInput = {
    ttftMs: cal.ttftMs,
    tpotMs: cal.tpotMs,
    outputTokens: cal.outputTokens,
  };
  const calDiff = cal.enabled && mode === 'sandbox' ? comparePrefillDecodeCalibration(sim, calInput) : null;

  const vramPct = Math.min(100, (sim.totalVramGiB / sim.usableVramGiB) * 100);
  const weightsShareVramPct =
    sim.totalVramGiB > 0 ? (sim.weightsGiB / sim.usableVramGiB) * 100 : 0;

  const showAllFourKpis = mode === 'sandbox' || guidedStep >= 3;

  const jumpPlayheadToPhase = (target: 'prefill' | 'decode') => {
    setIsPlaying(false);
    if (sim.totalLatencyMs <= 0) return;
    if (target === 'prefill') {
      const midPrefillMs = queueWaitMs + sim.prefillMs * 0.5;
      setPlayProgress(elapsedMsToVisualProgress(midPrefillMs, sim.ttftMs, sim.totalLatencyMs));
    } else {
      const midDecodeMs = sim.ttftMs + Math.max(0, sim.totalLatencyMs - sim.ttftMs) * 0.55;
      setPlayProgress(elapsedMsToVisualProgress(midDecodeMs, sim.ttftMs, sim.totalLatencyMs));
      setHasInspectedDecode(true);
    }
  };

  const renderGuidedCard = () => {
    if (guidedStep === 0) {
      return (
        <GuidedStoryCard
          stepIndex={0}
          totalSteps={4}
          stepTitle="兩階段拆解：Prefill（讀題）vs Decode（吐字）"
          narrative={
            <>
              送出請求後 GPU 會先經過 <GlossaryTerm id="prefill">Prefill</GlossaryTerm>（吃算力、算出第 1 顆字並決定{' '}
              <GlossaryTerm id="ttft">TTFT</GlossaryTerm>），接著進入 <GlossaryTerm id="decode">Decode</GlossaryTerm>（每吐 1 顆字都要重搬一次{' '}
              <GlossaryTerm id="weights">權重</GlossaryTerm>，決定 <GlossaryTerm id="tpot">TPOT</GlossaryTerm>）。
            </>
          }
          actionPrompt="點下面兩個「定格」按鈕，比較 Prefill 與 Decode 時右邊 Tensor Core 瓷磚的亮燈差異。"
          actionDone={hasInspectedDecode}
          liveFeedback={`目前模擬：Prefill 算力利用率達 ${sim.prefillComputeUtilPct.toFixed(0)}%，進到 Decode 卻掉到 ${sim.decodeComputeUtilPct.toFixed(1)}%（頻寬利用率 ${sim.decodeBandwidthUtilPct.toFixed(0)}%）！`}
          stepControl={
            <div className="btn-row">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => jumpPlayheadToPhase('prefill')}
              >
                定格看 Prefill（讀題瞬間）
              </button>
              <button
                type="button"
                className="btn-primary-soft"
                onClick={() => jumpPlayheadToPhase('decode')}
              >
                定格看 Decode（吐字瞬間）
              </button>
            </div>
          }
          onSelectStep={setGuidedStep}
          onPrev={() => setGuidedStep(0)}
          onNext={() => {
            setIsPlaying(true);
            setGuidedStep(1);
          }}
        />
      );
    }

    if (guidedStep === 1) {
      return (
        <GuidedStoryCard
          stepIndex={1}
          totalSteps={4}
          stepTitle="長 Prompt 拖慢首字，但不拖慢吐字"
          narrative={
            <>
              當你貼入整份文件或長對話時，GPU 在 Prefill 階段要一口氣消化所有 Token，甚至有平方級計算；但進入 Decode 逐字輸出時，只會略微增加讀取{' '}
              <GlossaryTerm id="kv-cache">KV Cache</GlossaryTerm> 的負擔。
            </>
          }
          actionPrompt="把 Prompt 長度拉到 4,096 tokens 以上，觀察上面 TTFT 與 TPOT 的變化幅度。"
          actionDone={promptTokens >= 4096}
          liveFeedback={`在 ${gpuSpec.shortName} 上，Prompt=${promptTokens} tokens 時 TTFT 升至 ${formatMs(sim.ttftMs)}，但每顆字的 TPOT 仍維持 ${sim.tpotMs !== null ? `${sim.tpotMs.toFixed(1)} ms/tok` : 'N/A'}——兩者瓶頸完全不同！`}
          stepControl={
            <LabSlider
              id="pd-guided-prompt"
              label="Prompt 長度 (P)"
              value={promptTokens}
              min={64}
              max={8192}
              scale="log2"
              unit="tokens"
              onChange={setPromptTokens}
            />
          }
          onSelectStep={setGuidedStep}
          onPrev={() => setGuidedStep(0)}
          onNext={() => setGuidedStep(2)}
        />
      );
    }

    if (guidedStep === 2) {
      return (
        <GuidedStoryCard
          stepIndex={2}
          totalSteps={4}
          stepTitle="用量化直接壓低頻寬搬運牆"
          narrative={
            <>
              既然 Decode 卡在「每吐 1 字都要搬一次整包權重」，如果我們用{' '}
              <GlossaryTerm id="quantization">量化</GlossaryTerm>（例如 FP8 或 INT4）把權重體積縮小 2～4 倍，貨車每趟要搬的貨物就會瞬間變少！
            </>
          }
          actionPrompt="在下方將模型精度從 BF16 切換到 FP8 或 INT4 AWQ。"
          actionDone={precisionId === 'fp8' || precisionId === 'int4'}
          liveFeedback={`權重從 BF16 的 ${bf16Baseline.weightsGiB.toFixed(1)} GiB 降到 ${sim.weightsGiB.toFixed(1)} GiB，TPOT 也從 ${bf16Baseline.tpotMs !== null ? bf16Baseline.tpotMs.toFixed(1) : 'N/A'} ms 降到 ${sim.tpotMs !== null ? sim.tpotMs.toFixed(1) : 'N/A'} ms！`}
          stepControl={
            <SegmentedControl
              label="模型精度 / 量化"
              value={precisionId}
              options={PRECISION_PRESETS.map((p) => ({
                value: p.id,
                label: p.shortLabel,
                title: p.note,
              }))}
              onChange={setPrecisionId}
            />
          }
          onSelectStep={setGuidedStep}
          onPrev={() => setGuidedStep(1)}
          onNext={() => setGuidedStep(3)}
        />
      );
    }

    return (
      <GuidedStoryCard
        stepIndex={3}
        totalSteps={4}
        stepTitle="真實世界為何比理論慢？排隊與固定開銷"
        narrative={
          <>
            理論物理公式只算了純硬體時間；在真實服務上，請求可能先在佇列排隊（灰條），而且每吐一個字都要付一次{' '}
            <GlossaryTerm id="cuda-kernel">CUDA Kernel 與排程開銷</GlossaryTerm>。
          </>
        }
        actionPrompt="試著拉高「排隊等待」，或把「單步排程開銷」降到 0 ms 對比純硬體下限。"
        actionDone={hasChangedStep4Tuning}
        liveFeedback={`目前包含排隊 ${queueWaitMs} ms、單步固定開銷 ${overheadMsPerStep.toFixed(1)} ms，總延遲 ${formatMs(sim.totalLatencyMs)}。按下方即可解鎖完整自由實驗台！`}
        stepControl={
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <LabSlider
              id="pd-guided-queue"
              label="排隊等待 (Queue Wait)"
              value={queueWaitMs}
              min={0}
              max={400}
              step={5}
              unit="ms"
              onChange={(val) => {
                setQueueWaitMs(val);
                setHasChangedStep4Tuning(true);
              }}
            />
            <LabSlider
              id="pd-guided-overhead"
              label="單步排程固定開銷"
              value={overheadMsPerStep}
              min={0}
              max={5}
              step={0.1}
              formatValue={(v) => `${v.toFixed(1)} ms`}
              onChange={(val) => {
                setOverheadMsPerStep(val);
                setHasChangedStep4Tuning(true);
              }}
            />
          </div>
        }
        onSelectStep={setGuidedStep}
        onPrev={() => setGuidedStep(2)}
        onNext={() => {
          onCompleteGuided();
          setMode('sandbox');
        }}
        finalCtaLabel="解鎖完整自由實驗台"
      />
    );
  };

  return (
    <>
      <section className="instrument-column">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            flexWrap: 'wrap',
          }}
        >
          <ModeSwitchBar
            mode={mode}
            onChange={setMode}
            guidedStepLabel={`${guidedStep + 1}/4`}
          />
          <span className="mono-num" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
            {gpuSpec.shortName} × {modelSpec.shortName}
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <Cpu size={14} />
                01 · {gpuSpec.shortName} × {modelSpec.shortName}
              </span>
              {!sim.fitsInVram ? (
                <span className="status-badge alert">
                  <AlertTriangle size={13} />
                  VRAM 超載 ({sim.totalVramGiB.toFixed(1)} / {sim.usableVramGiB} GiB)
                </span>
              ) : (
                <span
                  className={`status-badge ${currentPhase === 'prefill' ? 'compute' : currentPhase === 'decode' ? 'memory' : 'balanced'}`}
                >
                  {currentPhase === 'queue' && '正在排隊等 Slot'}
                  {currentPhase === 'prefill' &&
                    `Prefill 階段 · ${sim.prefillBottleneck === 'compute' ? '算力滿載 (Compute-Bound)' : '頻寬主導'}`}
                  {currentPhase === 'decode' &&
                    `Decode 階段 · ${sim.decodeBottleneck === 'memory' ? '卡在頻寬牆 (Memory-Bound)' : '算力受限'}`}
                </span>
              )}
            </div>

            {/* Live Hardware Flow Schematic */}
            <div className="schematic-grid" aria-label="GPU 記憶體搬運與算力流向示意圖">
              <div className="hw-box">
                <div className="hw-box-title">
                  <span>HBM VRAM</span>
                  <span className="mono-num">
                    {sim.totalVramGiB.toFixed(2)} / {sim.usableVramGiB} GiB
                  </span>
                </div>
                <div className="meter-bar-bg" style={{ height: 12 }}>
                  <div
                    style={{
                      width: `${Math.min(100, weightsShareVramPct)}%`,
                      background: 'var(--accent-memory)',
                    }}
                    title={`模型權重 ${sim.weightsGiB.toFixed(2)} GiB`}
                  />
                  <div
                    style={{
                      width: `${Math.max(0, vramPct - weightsShareVramPct)}%`,
                      background: 'var(--accent-compute)',
                    }}
                    title={`KV Cache ${sim.totalKvGiB.toFixed(2)} GiB`}
                  />
                </div>
                <div style={{ fontSize: 11, color: 'var(--ink-muted)' }} className="mono-num">
                  權重 {sim.weightsGiB.toFixed(2)}G · KV {sim.totalKvGiB.toFixed(2)}G
                </div>
              </div>

              <div className="hw-box" style={{ alignItems: 'center', textAlign: 'center' }}>
                <div className="hw-box-title" style={{ width: '100%', justifyContent: 'center' }}>
                  <span>頻寬匯流排 {gpuSpec.memBandwidthGBs} GB/s</span>
                </div>
                <svg
                  viewBox="0 0 120 26"
                  style={{ width: '100%', height: 26, display: 'block' }}
                  aria-hidden="true"
                >
                  <line
                    x1="6"
                    y1="13"
                    x2="114"
                    y2="13"
                    stroke="var(--border-strong)"
                    strokeWidth="4"
                    strokeLinecap="round"
                  />
                  {currentPhase !== 'queue' && (
                    <>
                      <line
                        x1="6"
                        y1="13"
                        x2="114"
                        y2="13"
                        stroke="var(--accent-memory)"
                        strokeWidth={activeBwPct > 70 ? 4 : 2.5}
                        strokeOpacity={Math.max(0.25, activeBwPct / 100)}
                        strokeLinecap="round"
                      />
                      {[0, 0.33, 0.66].map((offset) => {
                        const speed = currentPhase === 'decode' ? 1 : 0.65;
                        const x = 10 + (((pulsePhase * speed + offset) % 1) * 100);
                        return (
                          <circle
                            key={offset}
                            cx={x}
                            cy="13"
                            r={activeBwPct > 65 ? 4.2 : 3}
                            fill="var(--accent-memory)"
                          />
                        );
                      })}
                    </>
                  )}
                </svg>
                <div className="mono-num" style={{ fontSize: 11, fontWeight: 700 }}>
                  頻寬壓力 {activeBwPct.toFixed(0)}%
                </div>
              </div>

              <div className="hw-box">
                <div className="hw-box-title">
                  <span>Tensor Cores</span>
                  <span className="mono-num" style={{ color: 'var(--accent-compute)' }}>
                    {activeComputePct.toFixed(0)}%
                  </span>
                </div>
                <div className="sm-grid" aria-hidden="true">
                  {Array.from({ length: 16 }).map((_, idx) => (
                    <div
                      key={idx}
                      className={`sm-tile${idx < litTileCount ? ' lit' : ''}`}
                    />
                  ))}
                </div>
                <div className="mono-num" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                  峰值 {sim.peakTflops} TFLOPS
                </div>
              </div>
            </div>

            {/* Interactive Streaming Timeline */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div className="stage-header-row">
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => setIsPlaying(!isPlaying)}
                    aria-label={isPlaying ? '暫停時間軸' : '播放時間軸'}
                  >
                    {isPlaying ? <Pause size={13} /> : <Play size={13} />}
                    <span>{isPlaying ? '暫停' : '播放'}</span>
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => {
                      setPlayProgress(0);
                      setIsPlaying(true);
                    }}
                    aria-label="重播時間軸"
                  >
                    <RotateCcw size={13} />
                    <span>重播</span>
                  </button>
                </div>
                <span className="mono-num" style={{ fontSize: 12, fontWeight: 700 }}>
                  t = {formatMs(currentElapsedMs)} / {formatMs(sim.totalLatencyMs)}
                </span>
              </div>

              <div className="timeline-track" title="請求生命週期比例尺：灰=排隊、藍=Prefill、橘=Decode">
                {queueSharePct > 0 && (
                  <div className="timeline-seg-queue" style={{ width: `${queueSharePct}%` }} />
                )}
                <div className="timeline-seg-prefill" style={{ width: `${prefillSharePct}%` }} />
                <div className="timeline-seg-decode" style={{ width: `${decodeSharePct}%` }} />
                <div
                  className="timeline-playhead"
                  style={{ left: `${playheadLeftPct}%` }}
                />
              </div>

              <input
                type="range"
                aria-label="拖曳檢視時間點"
                className="lab-slider-input"
                style={{ margin: '2px 0' }}
                min={0}
                max={1000}
                value={Math.round(playProgress * 1000)}
                onChange={(e) => {
                  setIsPlaying(false);
                  const next = Number(e.target.value) / 1000;
                  setPlayProgress(next);
                  const nextMs = visualProgressToElapsedMs(next, sim.ttftMs, sim.totalLatencyMs);
                  if (nextMs >= sim.ttftMs) {
                    setHasInspectedDecode(true);
                  }
                }}
              />

              {calDiff && (
                <div
                  style={{
                    padding: '6px 9px',
                    borderRadius: 9,
                    background: 'var(--accent-cal-soft)',
                    border: '1px solid rgba(124, 58, 237, 0.3)',
                    fontSize: 12,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 3,
                  }}
                >
                  <div className="mono-num" style={{ fontWeight: 700, color: 'var(--accent-cal)' }}>
                    實測對照（{cal.label}）：TTFT {cal.ttftMs.toFixed(2)} ms（理論 {sim.ttftMs.toFixed(2)} ms） · TPOT{' '}
                    {cal.tpotMs.toFixed(2)} ms/tok（理論 {sim.tpotMs !== null ? sim.tpotMs.toFixed(2) : 'N/A'}）
                  </div>
                  <div style={{ color: 'var(--ink-secondary)' }}>{calDiff.diagnosisText}</div>
                </div>
              )}

              <div className="token-tape" aria-label="串流 Token 吐字時間帶">
                {Array.from({ length: visibleTokenLimit }).map((_, idx) => {
                  const tokenNumber = idx + 1;
                  const arrived = tokenNumber <= emittedCount;
                  const cls = arrived
                    ? tokenNumber === 1
                      ? 'token-chip emitted-first'
                      : 'token-chip emitted-decode'
                    : 'token-chip';
                  return (
                    <span key={tokenNumber} className={`${cls} mono-num`}>
                      t{tokenNumber}
                    </span>
                  );
                })}
                {outputTokens > visibleTokenLimit && (
                  <span className="mono-num" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                    +{outputTokens - visibleTokenLimit} tokens
                  </span>
                )}
              </div>
            </div>

            {sim.fallbackNote && (
              <div style={{ fontSize: 12, color: 'var(--accent-memory)', fontWeight: 600 }}>
                注意：{sim.fallbackNote}
              </div>
            )}

            {/* Progressive KPI Strip: 2 core KPIs in Guided Steps 1–3, all 4 in Step 4 / Sandbox */}
            <div className={`kpi-strip${showAllFourKpis ? '' : ' two-col'}`}>
              <div className="kpi-tile">
                <span className="kpi-label">TTFT（首字延遲）</span>
                <span className="kpi-value mono-num" style={{ color: 'var(--accent-compute)' }}>
                  {formatMs(sim.ttftMs)}
                </span>
                <span className="kpi-sub mono-num">AI {sim.prefillAI.toFixed(0)} FLOP/B</span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">TPOT（逐字間隔）</span>
                <span className="kpi-value mono-num" style={{ color: 'var(--accent-memory)' }}>
                  {sim.tpotMs !== null ? `${sim.tpotMs.toFixed(2)} ms` : 'N/A'}
                </span>
                <span className="kpi-sub mono-num">
                  {sim.tpotMs !== null ? `AI ${sim.decodeAI.toFixed(2)} FLOP/B` : '單 token 無間隔'}
                </span>
              </div>
              {showAllFourKpis && (
                <>
                  <div className="kpi-tile">
                    <span className="kpi-label">E2E 總延遲</span>
                    <span className="kpi-value mono-num">{formatMs(sim.totalLatencyMs)}</span>
                    <span className="kpi-sub mono-num">{outputTokens} tokens</span>
                  </div>
                  <div className="kpi-tile">
                    <span className="kpi-label">Decode 生成速率</span>
                    <span className="kpi-value mono-num">
                      {sim.decodeTokPerSec !== null ? `${sim.decodeTokPerSec.toFixed(1)} tok/s` : 'N/A'}
                    </span>
                    <span className="kpi-sub mono-num">
                      E2E {sim.endToEndTokPerSec.toFixed(1)} tok/s
                    </span>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Full Control Deck only shown in Sandbox Mode */}
        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="推論參數控制面板">
            <div className="preset-grid">
              <SegmentedControl
                label="GPU 硬體規格"
                value={gpuId}
                options={GPU_PRESETS.map((g) => ({ value: g.id, label: g.shortName, title: g.note }))}
                onChange={setGpuId}
              />
              <SegmentedControl
                label="模型精度 / 量化"
                value={precisionId}
                options={PRECISION_PRESETS.map((p) => ({
                  value: p.id,
                  label: p.shortLabel,
                  title: p.note,
                }))}
                onChange={setPrecisionId}
              />
            </div>

            <SegmentedControl
              label="模型規模與 GQA 結構"
              value={modelId}
              options={MODEL_PRESETS.map((m) => ({
                value: m.id,
                label: m.shortName,
                title: m.note,
              }))}
              onChange={setModelId}
            />

            <div className="slider-grid">
              <LabSlider
                id="pd-prompt-slider"
                label="Prompt 長度 (P)"
                value={promptTokens}
                min={64}
                max={8192}
                scale="log2"
                unit="tokens"
                hint="觀察 Prefill 隨長度急劇拉長，但 TPOT 幾乎只隨總長度線性微增"
                onChange={setPromptTokens}
              />
              <LabSlider
                id="pd-output-slider"
                label="輸出長度 (O)"
                value={outputTokens}
                min={1}
                max={128}
                step={1}
                unit="tokens"
                hint="設為 1 時驗證為什麼單 token 無法計算 TPOT"
                onChange={setOutputTokens}
              />
              <LabSlider
                id="pd-queue-slider"
                label="排隊等待 (Queue Wait)"
                value={queueWaitMs}
                min={0}
                max={400}
                step={5}
                unit="ms"
                hint="高併發塞車時，等待時間會直接計入客戶端 TTFT"
                onChange={setQueueWaitMs}
              />
              <LabSlider
                id="pd-overhead-slider"
                label="單步排程固定開銷"
                value={overheadMsPerStep}
                min={0}
                max={5}
                step={0.1}
                formatValue={(v) => `${v.toFixed(1)} ms`}
                hint="設 0 ms 看純硬體下限；設 0.8 ms 看真實 CUDA/Python 啟動損耗"
                onChange={setOverheadMsPerStep}
              />
            </div>
          </div>
        )}
      </section>

      {mode === 'guided' ? (
        renderGuidedCard()
      ) : (
        <GuidedReadingPane
          instrument={instrument}
          completedExperimentIds={completedIds}
          calibrationPanel={
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 4 }}>
              <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                填入你在 Colab 或本機實測到的 TTFT 與 TPOT，立即比對與理論物理下限的差距。
              </div>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn-primary-soft"
                  onClick={() => {
                    setGpuId('t4');
                    setModelId('smollm2-135m');
                    setPrecisionId('int4');
                    setPromptTokens(64);
                    setOutputTokens(32);
                    setQueueWaitMs(0);
                    setOverheadMsPerStep(0);
                    setCal({
                      enabled: true,
                      ttftMs: 6.96,
                      tpotMs: 2.59,
                      outputTokens: 32,
                      label: 'llama.cpp · T4 · SmolLM2-135M · C=1',
                    });
                  }}
                >
                  <Sparkles size={13} />
                  <span>載入範例：llama.cpp · T4 · C=1</span>
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setCal((prev) => ({ ...prev, enabled: !prev.enabled }))}
                >
                  {cal.enabled ? '隱藏疊圖' : '顯示疊圖'}
                </button>
              </div>

              <div className="cal-grid">
                <label className="cal-field">
                  <span>實測 TTFT (ms)</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    className="cal-input mono-num"
                    value={cal.ttftMs}
                    onChange={(e) =>
                      setCal((prev) => ({ ...prev, enabled: true, ttftMs: Number(e.target.value) || 0 }))
                    }
                  />
                </label>
                <label className="cal-field">
                  <span>實測 TPOT (ms/tok)</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    className="cal-input mono-num"
                    value={cal.tpotMs}
                    onChange={(e) =>
                      setCal((prev) => ({ ...prev, enabled: true, tpotMs: Number(e.target.value) || 0 }))
                    }
                  />
                </label>
              </div>

              <ColabRecipeBox instrument="prefill-decode" />
            </div>
          }
        />
      )}
    </>
  );
}
