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
  simulatePrefillDecode,
  type PrefillDecodeCalibrationInput,
} from '../../physics/prefillDecode';
import { LabSlider } from '../controls/LabSlider';
import { SegmentedControl } from '../controls/SegmentedControl';
import { GuidedReadingPane } from '../panels/GuidedReadingPane';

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
  label: 'Stage 5 T4 (SmolLM2-135M C=1)',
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
  onMarkCompleted: (experimentId: string) => void;
}

export function PrefillDecodeInstrument({
  instrument,
  completedIds,
  onMarkCompleted,
}: PrefillDecodeInstrumentProps) {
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
        // Complete full visual playback in ~3.6 seconds regardless of real ms scale so slow runs stay crisp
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

  const currentElapsedMs = playProgress * sim.totalLatencyMs;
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
  const calDiff = cal.enabled ? comparePrefillDecodeCalibration(sim, calInput) : null;

  const vramPct = Math.min(100, (sim.totalVramGiB / sim.usableVramGiB) * 100);
  const weightsShareVramPct =
    sim.totalVramGiB > 0 ? (sim.weightsGiB / sim.usableVramGiB) * 100 : 0;

  return (
    <>
      <section className="instrument-column">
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
                  style={{ left: `${Math.min(99.5, playProgress * 100)}%` }}
                />
              </div>

              {/* Manual timeline scrubber */}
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
                  setPlayProgress(Number(e.target.value) / 1000);
                }}
              />

              {/* Calibration track overlay when enabled */}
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

              {/* Token Emission Tape */}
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

            {/* 4-Tile KPI Strip */}
            <div className="kpi-strip">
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
              <div className="kpi-tile">
                <span className="kpi-label">E2E 總延遲</span>
                <span className="kpi-value mono-num">{formatMs(sim.totalLatencyMs)}</span>
                <span className="kpi-sub mono-num">
                  {outputTokens} tokens
                </span>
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
            </div>
          </div>
        </div>

        {/* Control Deck */}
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
      </section>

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
                    label: 'Stage 5 T4 (SmolLM2-135M C=1)',
                  });
                }}
              >
                <Sparkles size={13} />
                <span>載入 Stage 5 T4 實測</span>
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
          </div>
        }
      />
    </>
  );
}
