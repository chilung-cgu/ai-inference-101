import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, Layers } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import {
  GPU_PRESETS,
  PRECISION_PRESETS,
  type GpuId,
  type PrecisionId,
} from '../../physics/hardware';
import { MODEL_PRESETS, type ModelId } from '../../physics/models';
import { type KvDtypeId, simulateKvCache } from '../../physics/kvCache';
import { GlossaryTerm } from '../controls/GlossaryTerm';
import { LabSlider } from '../controls/LabSlider';
import { ModeSwitchBar } from '../controls/ModeSwitchBar';
import { SegmentedControl } from '../controls/SegmentedControl';
import { ColabRecipeBox } from '../panels/ColabRecipeBox';
import { GuidedReadingPane } from '../panels/GuidedReadingPane';
import { GuidedStoryCard } from '../panels/GuidedStoryCard';

interface Props {
  instrument: InstrumentSpec;
  completedIds: Record<string, boolean>;
  guidedCompleted: boolean;
  onCompleteGuided: () => void;
  onMarkCompleted: (experimentId: string) => void;
}

const KV_DTYPE_OPTIONS: { value: KvDtypeId; label: string; title: string }[] = [
  { value: 'fp16', label: 'FP16 / BF16 (2 B)', title: '預設精準度，每顆 KV 元素佔 2 Bytes' },
  { value: 'fp8', label: 'FP8 KV (1 B)', title: '--kv-cache-dtype fp8，KV 體積立刻減半' },
];

export function KvCacheInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: Props) {
  const [mode, setMode] = useState<'guided' | 'sandbox'>('guided');
  const [stepIndex, setStepIndex] = useState(0);

  const [gpuId, setGpuId] = useState<GpuId>('l4');
  const [modelId, setModelId] = useState<ModelId>('llama3-8b');
  const [weightPrecision, setWeightPrecision] = useState<PrecisionId>('bf16');
  const [kvDtype, setKvDtype] = useState<KvDtypeId>('fp16');
  const [gpuMemUtil, setGpuMemUtil] = useState(0.9);
  const [contextLen, setContextLen] = useState(4096);
  const [concurrency, setConcurrency] = useState(16);

  const sim = useMemo(
    () =>
      simulateKvCache({
        gpuId,
        modelId,
        weightPrecision,
        kvDtype,
        gpuMemoryUtilization: gpuMemUtil,
        contextLen,
        concurrency,
      }),
    [gpuId, modelId, weightPrecision, kvDtype, gpuMemUtil, contextLen, concurrency],
  );

  // Auto-detect micro-experiments
  useEffect(() => {
    if (
      gpuId === 'l4' &&
      modelId === 'llama3-8b' &&
      weightPrecision === 'int4' &&
      concurrency >= 16 &&
      sim.status === 'healthy'
    ) {
      onMarkCompleted('kv-quant-unlock');
    }
    if (
      contextLen >= 16384 &&
      (sim.status === 'oom-kv' || sim.status === 'oom-weights' || sim.kvUsagePct >= 90)
    ) {
      onMarkCompleted('kv-length-squeeze');
    }
  }, [gpuId, modelId, weightPrecision, concurrency, contextLen, sim.status, sim.kvUsagePct, onMarkCompleted]);

  const statusTone =
    sim.status === 'healthy'
      ? 'balanced'
      : sim.status === 'tight'
        ? 'memory'
        : 'alert';

  const statusLabel =
    sim.status === 'healthy'
      ? '顯存充裕・安全運行'
      : sim.status === 'tight'
        ? '空間緊繃・逼近 Preemption'
        : sim.status === 'oom-weights'
          ? '權重 OOM・連模型都裝不下'
          : 'KV Pool 爆倉・觸發 OOM / 驅逐';

  // Progressive KPI strip reveals 2 -> 3 -> 4 tiles in Guided Mode
  const showConcurrencyKpi = mode === 'sandbox' || stepIndex >= 1;
  const showCtxLimitKpi = mode === 'sandbox' || stepIndex >= 2;
  const visibleKpiCount = 2 + (showConcurrencyKpi ? 1 : 0) + (showCtxLimitKpi ? 1 : 0);
  const kpiColClass =
    visibleKpiCount === 2 ? ' two-col' : visibleKpiCount === 3 ? ' three-col' : '';

  const vramBarTotal = Math.max(sim.usableVramGiB, sim.totalUsedGiB);
  const weightW = (sim.weightsGiB / vramBarTotal) * 100;
  const overheadW = (sim.activationOverheadGiB / vramBarTotal) * 100;
  const kvW = (sim.totalKvRequiredGiB / vramBarTotal) * 100;
  const budgetLineX = Math.min(100, (sim.vllmBudgetGiB / vramBarTotal) * 100);

  const stepConfigs = useMemo(() => {
    const step0Done = modelId !== 'llama3-8b' || gpuMemUtil !== 0.9;
    const step1Done = contextLen >= 8192 || concurrency >= 24;
    const step2Done = weightPrecision !== 'bf16';
    const step3Done = kvDtype === 'fp8' || modelId === 'qwen25-7b';

    return [
      {
        title: '步驟 1／4：看懂餐車與備餐檯 — 權重佔完後還剩多少空間？',
        narrative: (
          <p>
            買一張 <strong className="mono-num">{sim.gpuShortName}</strong> 並不代表整張卡都能裝{' '}
            <GlossaryTerm id="kv-cache">KV Cache</GlossaryTerm>。vLLM 會先把{' '}
            <GlossaryTerm id="gpu-mem-util">--gpu-memory-utilization</GlossaryTerm> 比例內的空間擺進{' '}
            <GlossaryTerm id="weights">模型權重</GlossaryTerm> 與 CUDA 緩衝，剩下的才是真能服務使用者的 KV Pool。
          </p>
        ),
        actionPrompt: '切換模型（如 Qwen2.5-7B）或調整 --gpu-memory-utilization，觀察 KV Pool 如何重新劃分。',
        actionDone: step0Done,
        liveFeedback: `目前在 ${sim.gpuName} 上裝載 ${sim.modelShortName}（${weightPrecision.toUpperCase()}）：權重就佔去 ${sim.weightsGiB.toFixed(1)} GiB，vLLM 預算 ${sim.vllmBudgetGiB.toFixed(1)} GiB 裡僅剩 ${sim.kvPoolGiB.toFixed(1)} GiB 可給 KV Pool。`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="選擇模型（對照 GQA 結構）"
              value={modelId}
              options={MODEL_PRESETS.filter((m) => m.id !== 'smollm2-135m').map((m) => ({
                value: m.id,
                label: m.shortName,
              }))}
              onChange={setModelId}
            />
            <LabSlider
              id="kv-guided-util"
              label="--gpu-memory-utilization"
              value={gpuMemUtil}
              min={0.6}
              max={0.96}
              step={0.02}
              formatValue={(v) => `${(v * 100).toFixed(0)}%`}
              onChange={setGpuMemUtil}
            />
          </div>
        ),
      },
      {
        title: '步驟 2／4：氣球效應 — 並發數 × 上下文一乘就爆紅線',
        narrative: (
          <p>
            在 <GlossaryTerm id="prefill">Prefill</GlossaryTerm> 與 <GlossaryTerm id="decode">Decode</GlossaryTerm> 期間，
            每位並發客人都要把整段對話歷史的 K/V 向量留在 <GlossaryTerm id="vram">VRAM</GlossaryTerm>。
            把 Context Length 或併發人數拉高，看看綠色 KV Cache 如何一瞬間衝破虛線警戒線！
          </p>
        ),
        actionPrompt: '把「單筆平均 Context 長度」推到 8192 以上，或把「並發請求數」拉到 >= 24，觀察 OOM 何時發生。',
        actionDone: step1Done,
        liveFeedback: `單筆 ${contextLen} tokens 在 ${sim.modelShortName} 上佔 ${sim.kvPerRequestMiB.toFixed(0)} MiB；${concurrency} 筆同時在線共需 ${sim.totalKvRequiredGiB.toFixed(2)} GiB，目前 KV 池使用率 ${sim.kvUsagePct.toFixed(0)}%（安全上限 ${sim.maxConcurrentRequests} 筆）。`,
        control: (
          <div className="guided-controls-stack">
            <LabSlider
              id="kv-guided-ctx"
              label="單筆平均 Context 長度"
              value={contextLen}
              min={512}
              max={32768}
              scale="log2"
              unit="tok"
              onChange={setContextLen}
            />
            <LabSlider
              id="kv-guided-conc"
              label="同時在線併發數 (Concurrency)"
              value={concurrency}
              min={1}
              max={128}
              step={1}
              unit="req"
              onChange={setConcurrency}
            />
          </div>
        ),
      },
      {
        title: '步驟 3／4：權重量化解放餐車 — INT4 AWQ 一舉擴充多倍 KV 池',
        narrative: (
          <p>
            當顯存被模型權重塞滿時，啟用 <GlossaryTerm id="quantization">量化（Quantization）</GlossaryTerm>（如{' '}
            <code>FP8</code> 或 <code>INT4 AWQ</code>）可以把權重從 2 Bytes/參數壓縮到 ~0.55 Byte/參數，
            多省下來的 GiB 全數變成能接待更多客人的 KV Pool。
          </p>
        ),
        actionPrompt: '將「權重精度」從 BF16 切換為 FP8 或 INT4 AWQ，觀察綠色 KV 可容納空間變化。',
        actionDone: step2Done,
        liveFeedback: `目前精度 ${weightPrecision.toUpperCase()} 下，權重佔 ${sim.weightsGiB.toFixed(1)} GiB、KV Pool 達 ${sim.kvPoolGiB.toFixed(1)} GiB，在 ${contextLen} tokens 下最多同時安全服務 ${sim.maxConcurrentRequests} 筆請求。`,
        control: (
          <SegmentedControl
            label="權重精度（Weight Precision）"
            value={weightPrecision}
            options={PRECISION_PRESETS.map((p) => ({
              value: p.id,
              label: p.shortLabel,
            }))}
            onChange={setWeightPrecision}
          />
        ),
      },
      {
        title: '步驟 4／4：最後大絕 — GQA 模型體質 + FP8 KV Cache',
        narrative: (
          <p>
            除了壓縮權重，選擇 <GlossaryTerm id="gqa">GQA</GlossaryTerm> 頭數更精簡的模型（例如{' '}
            <code>Qwen2.5-7B</code> 每 token 只要 <code>56 KiB</code>，不到 Llama-3-8B 一半），或開啟{' '}
            <code>--kv-cache-dtype fp8</code>，能再把 KV Cache 體積直接砍半！
          </p>
        ),
        actionPrompt: '把「KV Cache 資料型態」切換為 FP8 KV (1 B)，或切到 Qwen2.5-7B 驗證容量翻倍。',
        actionDone: step3Done,
        liveFeedback: `每顆 token KV 佔用已降至 ${sim.kvKiBPerToken.toFixed(0)} KiB/tok；這張 ${sim.gpuShortName} 目前在 ${sim.kvPoolGiB.toFixed(1)} GiB KV Pool 內總共能裝下 ${sim.maxTotalKvTokens.toLocaleString()} 個 KV tokens！`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="KV Cache 資料型態"
              value={kvDtype}
              options={KV_DTYPE_OPTIONS}
              onChange={setKvDtype}
            />
            <SegmentedControl
              label="模型架構對比 (GQA 差異)"
              value={modelId}
              options={MODEL_PRESETS.filter((m) => m.id !== 'smollm2-135m').map((m) => ({
                value: m.id,
                label: m.shortName,
              }))}
              onChange={setModelId}
            />
          </div>
        ),
      },
    ];
  }, [
    sim,
    weightPrecision,
    concurrency,
    contextLen,
    kvDtype,
    modelId,
    gpuMemUtil,
  ]);

  const activeStep = stepConfigs[stepIndex] ?? stepConfigs[0];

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
            guidedStepLabel={`${stepIndex + 1} / ${stepConfigs.length}${guidedCompleted ? ' ✓' : ''}`}
          />
          <span className="mono-num" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
            {sim.gpuShortName} · {sim.modelShortName} · {sim.kvKiBPerToken.toFixed(0)} KiB/tok
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <Layers size={14} />
                03 · VRAM 預算水缸：{sim.gpuName}
              </span>
              <span className={`status-badge ${statusTone}`}>
                {sim.status === 'healthy' ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
                <span>{statusLabel}</span>
              </span>
            </div>

            {/* Stacked Horizontal VRAM Gauge */}
            <div className="vram-gauge-wrap" aria-label="VRAM 分配視覺條">
              <div className="vram-gauge-meta">
                <span className="mono-num">
                  已用需求：{sim.totalUsedGiB.toFixed(2)} GiB / 預算上限 {sim.vllmBudgetGiB.toFixed(2)} GiB
                  （硬體可用 {sim.usableVramGiB.toFixed(1)} GiB）
                </span>
                <span className="mono-num">
                  {sim.remainingHeadroomGiB >= 0
                    ? `剩餘緩衝 +${sim.remainingHeadroomGiB.toFixed(2)} GiB`
                    : `超出預算 ${Math.abs(sim.remainingHeadroomGiB).toFixed(2)} GiB`}
                </span>
              </div>

              <div className="vram-bar-track">
                <div
                  className="vram-seg vram-seg--weights"
                  style={{ width: `${Math.min(100, weightW)}%` }}
                  title={`模型權重 ${sim.weightsGiB.toFixed(2)} GiB`}
                >
                  {weightW > 12 ? `權重 ${sim.weightsGiB.toFixed(1)}G` : ''}
                </div>
                <div
                  className="vram-seg vram-seg--overhead"
                  style={{ width: `${Math.min(100, overheadW)}%` }}
                  title={`CUDA / 激活緩衝 ${sim.activationOverheadGiB.toFixed(1)} GiB`}
                />
                <div
                  className={`vram-seg ${
                    sim.status === 'oom-kv' || sim.status === 'oom-weights'
                      ? 'vram-seg--kv-danger'
                      : 'vram-seg--kv'
                  }`}
                  style={{ width: `${Math.min(100, kvW)}%` }}
                  title={`KV Cache 總需求 ${sim.totalKvRequiredGiB.toFixed(2)} GiB`}
                >
                  {kvW > 14 ? `KV ${sim.totalKvRequiredGiB.toFixed(1)}G` : ''}
                </div>
                <div
                  className="vram-budget-marker"
                  style={{ left: `${budgetLineX}%` }}
                  title={`--gpu-memory-utilization=${(gpuMemUtil * 100).toFixed(0)}% 上限線`}
                >
                  <span className="vram-budget-tag mono-num">
                    {(gpuMemUtil * 100).toFixed(0)}% 線
                  </span>
                </div>
              </div>

              <div className="vram-legend-row">
                <span className="legend-dot legend-dot--weights">
                  模型權重 <strong className="mono-num">{sim.weightsGiB.toFixed(1)} GiB</strong>
                </span>
                <span className="legend-dot legend-dot--overhead">
                  CUDA/激活 <strong className="mono-num">{sim.activationOverheadGiB.toFixed(1)} GiB</strong>
                </span>
                <span className="legend-dot legend-dot--kv">
                  KV 佔用 <strong className="mono-num">{sim.totalKvRequiredGiB.toFixed(2)} GiB</strong>
                </span>
              </div>
            </div>

            {/* Dynamic Progressive KPI Strip */}
            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">單 token KV 大小</span>
                <span className="kpi-value mono-num">{sim.kvKiBPerToken.toFixed(0)} KiB</span>
                <span className="kpi-sub mono-num">
                  單筆 {contextLen} tok = {sim.kvPerRequestMiB.toFixed(0)} MiB
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">KV Pool 總容量</span>
                <span className="kpi-value mono-num">{sim.kvPoolGiB.toFixed(2)} GiB</span>
                <span className="kpi-sub mono-num">
                  可裝 {sim.maxTotalKvTokens.toLocaleString()} tokens
                </span>
              </div>
              {showConcurrencyKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">安全最大併發數</span>
                  <span
                    className={`kpi-value mono-num ${
                      sim.maxConcurrentRequests < concurrency ? 'text-danger' : 'text-ok'
                    }`}
                  >
                    {sim.maxConcurrentRequests} req
                  </span>
                  <span className="kpi-sub mono-num">目前設定 {concurrency} req</span>
                </div>
              )}
              {showCtxLimitKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">當前併發下 Context 上限</span>
                  <span className="kpi-value mono-num">
                    {sim.maxModelLenAtConcurrency.toLocaleString()} tok
                  </span>
                  <span className="kpi-sub mono-num">KV 佔比 {sim.kvUsagePct.toFixed(0)}%</span>
                </div>
              )}
            </div>
          </div>
        </div>

        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="KV Cache 實驗參數控制">
            <div className="preset-grid">
              <SegmentedControl
                label="目標 GPU"
                value={gpuId}
                options={GPU_PRESETS.map((g) => ({ value: g.id, label: g.shortName, title: g.note }))}
                onChange={setGpuId}
              />
              <SegmentedControl
                label="模型架構（GQA 差異）"
                value={modelId}
                options={MODEL_PRESETS.map((m) => ({ value: m.id, label: m.shortName }))}
                onChange={setModelId}
              />
              <SegmentedControl
                label="權重精度"
                value={weightPrecision}
                options={PRECISION_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
                onChange={setWeightPrecision}
              />
              <SegmentedControl
                label="KV Cache Dtype"
                value={kvDtype}
                options={KV_DTYPE_OPTIONS}
                onChange={setKvDtype}
              />
            </div>

            <div className="slider-grid">
              <LabSlider
                id="kv-context-len"
                label="單請求 Context Length"
                value={contextLen}
                min={256}
                max={65536}
                scale="log2"
                unit="tokens"
                onChange={setContextLen}
              />
              <LabSlider
                id="kv-concurrency"
                label="並發請求數 (Concurrency)"
                value={concurrency}
                min={1}
                max={128}
                step={1}
                unit="req"
                onChange={setConcurrency}
              />
              <LabSlider
                id="kv-gpu-util"
                label="--gpu-memory-utilization"
                value={gpuMemUtil}
                min={0.5}
                max={0.98}
                step={0.02}
                formatValue={(v) => `${(v * 100).toFixed(0)}%`}
                onChange={setGpuMemUtil}
              />
            </div>
          </div>
        )}
      </section>

      {mode === 'guided' ? (
        <GuidedStoryCard
          stepIndex={stepIndex}
          totalSteps={stepConfigs.length}
          stepTitle={activeStep.title}
          narrative={activeStep.narrative}
          actionPrompt={activeStep.actionPrompt}
          actionDone={activeStep.actionDone}
          liveFeedback={activeStep.liveFeedback}
          stepControl={activeStep.control}
          onSelectStep={setStepIndex}
          onPrev={() => setStepIndex((i) => Math.max(0, i - 1))}
          onNext={() => {
            if (stepIndex < stepConfigs.length - 1) {
              setStepIndex((i) => i + 1);
            } else {
              onCompleteGuided();
              setMode('sandbox');
            }
          }}
          finalCtaLabel="完成導覽，進入自由實驗室"
        />
      ) : (
        <GuidedReadingPane
          instrument={instrument}
          completedExperimentIds={completedIds}
          calibrationPanel={
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 4 }}>
              <ColabRecipeBox instrument="kv-cache-vram" />
            </div>
          }
        />
      )}
    </>
  );
}
