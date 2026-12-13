import { useEffect, useMemo, useState } from 'react';
import { Network } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import {
  GPU_PRESETS,
  PRECISION_PRESETS,
  type GpuId,
  type PrecisionId,
} from '../../physics/hardware';
import { MODEL_PRESETS, type ModelId } from '../../physics/models';
import {
  type InterconnectId,
  type ParallelStrategy,
  simulateMultiGpu,
} from '../../physics/multiGpu';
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

const GPU_COUNT_OPTIONS = [
  { value: '1', label: '1 卡' },
  { value: '2', label: '2 卡' },
  { value: '4', label: '4 卡' },
  { value: '8', label: '8 卡' },
] as const;

const STRATEGY_OPTIONS: { value: ParallelStrategy; label: string }[] = [
  { value: 'tp', label: 'TP (Tensor Parallel)' },
  { value: 'pp', label: 'PP (Pipeline Parallel)' },
  { value: 'dp', label: 'DP (多副本 Data)' },
];

const INTERCONNECT_OPTIONS: { value: InterconnectId; label: string }[] = [
  { value: 'nvlink', label: 'NVLink 高速互連' },
  { value: 'pcie4', label: 'PCIe Gen4 (無 NVLink)' },
];

export function MultiGpuInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: Props) {
  const [mode, setMode] = useState<'guided' | 'sandbox'>('guided');
  const [stepIndex, setStepIndex] = useState(0);

  const [gpuId, setGpuId] = useState<GpuId>('l4');
  const [modelId, setModelId] = useState<ModelId>('llama3-70b');
  const [precision, setPrecision] = useState<PrecisionId>('bf16');
  const [numGpus, setNumGpus] = useState<1 | 2 | 4 | 8>(1);
  const [strategy, setStrategy] = useState<ParallelStrategy>('tp');
  const [interconnect, setInterconnect] = useState<InterconnectId>('nvlink');
  const [concurrency, setConcurrency] = useState(8);

  const sim = useMemo(
    () =>
      simulateMultiGpu({
        gpuId,
        modelId,
        precision,
        numGpus,
        strategy,
        interconnect,
        concurrency,
        avgSeqLen: 2048,
      }),
    [gpuId, modelId, precision, numGpus, strategy, interconnect, concurrency],
  );

  useEffect(() => {
    if (
      modelId === 'llama3-70b' &&
      strategy === 'tp' &&
      numGpus >= 4 &&
      interconnect === 'pcie4'
    ) {
      onMarkCompleted('mgpu-pcie-cliff');
    }
    if (
      (modelId === 'llama3-8b' && strategy === 'dp' && numGpus >= 2 && sim.fitsInVram) ||
      (modelId === 'llama3-70b' && strategy === 'pp' && interconnect === 'pcie4' && numGpus >= 4)
    ) {
      onMarkCompleted('mgpu-dp-vs-pp');
    }
  }, [modelId, strategy, numGpus, interconnect, sim.fitsInVram, onMarkCompleted]);

  const showReqSpeedKpi = mode === 'sandbox' || stepIndex >= 1;
  const showClusterKpi = mode === 'sandbox' || stepIndex >= 2;
  const visibleKpiCount = 2 + (showReqSpeedKpi ? 1 : 0) + (showClusterKpi ? 1 : 0);
  const kpiColClass =
    visibleKpiCount === 2 ? ' two-col' : visibleKpiCount === 3 ? ' three-col' : '';

  const totalBarMs =
    sim.effectiveTpotMs !== null && sim.effectiveTpotMs > 0 ? sim.effectiveTpotMs : 1;
  const computeSharePct =
    sim.computeMemMsPerToken !== null ? (sim.computeMemMsPerToken / totalBarMs) * 100 : 0;
  const commSharePctBar =
    sim.commOverheadMsPerToken !== null ? (sim.commOverheadMsPerToken / totalBarMs) * 100 : 0;

  const stepConfigs = useMemo(() => {
    const step0Done = sim.fitsInVram;
    const step1Done = interconnect === 'pcie4' && strategy === 'tp' && numGpus >= 4;
    const step2Done = strategy === 'pp';
    const step3Done = strategy === 'dp' && sim.fitsInVram;

    const commMsText =
      sim.commOverheadMsPerToken !== null ? `${sim.commOverheadMsPerToken.toFixed(2)} ms/tok` : 'N/A';
    const commPctText = sim.commSharePct !== null ? `${sim.commSharePct.toFixed(0)}%` : 'N/A';
    const tpotText = sim.effectiveTpotMs !== null ? `${sim.effectiveTpotMs.toFixed(2)} ms` : 'N/A';
    const clusterText =
      sim.clusterThroughputTokPerSec !== null
        ? `${sim.clusterThroughputTokPerSec.toFixed(0)} tok/s`
        : 'N/A（VRAM 超限）';

    return [
      {
        title: '步驟 1／4：為什麼 70B 非得多卡不可？先體驗單卡 OOM 再拉到 8 卡',
        narrative: (
          <p>
            Llama-3-70B 光是 <GlossaryTerm id="weights">BF16 權重</GlossaryTerm> 就重達{' '}
            <span className="mono-num">{sim.weightsTotalGiB.toFixed(0)} GiB</span>。單張 24 GB{' '}
            <span className="mono-num">{sim.gpuName}</span> 會直接紅字 OOM（無法執行）；把卡數切到 8 卡（或套用量化）分攤權重，才能安全啟動並留出空間給{' '}
            <GlossaryTerm id="kv-cache">KV Cache</GlossaryTerm>。
          </p>
        ),
        actionPrompt: '把「GPU 卡數」從 1 卡調到 8 卡（或同時開量化），消除單卡 VRAM 超限紅燈！',
        actionDone: step0Done,
        liveFeedback: `目前配置 ${numGpus} 卡 ${sim.gpuName}（${precision.toUpperCase()}）：總權重 ${sim.weightsTotalGiB.toFixed(1)} GiB，每張卡需負擔 ${sim.weightsPerGpuGiB.toFixed(1)} GiB（${sim.fitsInVram ? '可安全啟動' : 'VRAM 超限，速度顯示 N/A'}）。`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="GPU 卡數"
              value={String(numGpus)}
              options={[...GPU_COUNT_OPTIONS]}
              onChange={(v) => setNumGpus(Number(v) as 1 | 2 | 4 | 8)}
            />
            <SegmentedControl
              label="精度對照"
              value={precision}
              options={PRECISION_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
              onChange={setPrecision}
            />
          </div>
        ),
      },
      {
        title: '步驟 2／4：無 NVLink 硬開 TP？掉進 160 次 AllReduce 的通訊牆！',
        narrative: (
          <p>
            <GlossaryTerm id="tp-vs-pp">Tensor Parallelism (TP)</GlossaryTerm> 雖然能讓多張卡同步算同一層來壓低單筆延遲，
            代價是每生成「1 顆 token」就得做 <span className="mono-num">{sim.allReduceCountPerToken}</span> 次阻塞式{' '}
            <GlossaryTerm id="allreduce">AllReduce</GlossaryTerm>。一旦離開 NVLink 掉到一般 PCIe，通訊延遲就會反客為主！
          </p>
        ),
        actionPrompt: '確保卡數 >= 4 且在 TP 模式下將互連切到「PCIe Gen4 (無 NVLink)」，看橘紅色通訊時間條暴漲！',
        actionDone: step1Done,
        liveFeedback: sim.fitsInVram
          ? `目前每次生成需 ${sim.allReduceCountPerToken} 次 AllReduce，通訊耗時 ${commMsText}（佔單步總延遲 ${commPctText}），單筆 TPOT = ${tpotText}！`
          : `目前單卡 VRAM 超限，請先增加卡數或套用量化才能量測通訊延遲。`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="卡間互連匯流排"
              value={interconnect}
              options={INTERCONNECT_OPTIONS}
              onChange={setInterconnect}
            />
            <SegmentedControl
              label="並行策略"
              value={strategy}
              options={STRATEGY_OPTIONS}
              onChange={setStrategy}
            />
          </div>
        ),
      },
      {
        title: '步驟 3／4：沒有 NVLink 時改換 PP — 用 Bubble 換回通訊自由',
        narrative: (
          <p>
            沒有 NVLink（或跨機器部署）時，把策略改為 <strong>Pipeline Parallelism (PP)</strong>：每卡只管連續幾層、層間只需點對點單向交棒一次，
            徹底避開 AllReduce 延遲地獄；高併發時多微批次可接力重疊撐起叢集總吞吐（總吞吐＝單請求速度 × 在途並發），但單筆請求仍得走完所有階段因此 TPOT 較慢。
          </p>
        ),
        actionPrompt: '把策略切到「PP (Pipeline Parallel)」，對比通訊佔比、單請求與叢集吞吐的真實權衡。',
        actionDone: step2Done,
        liveFeedback: sim.fitsInVram
          ? `策略 ${strategy.toUpperCase()} 下：通訊只佔 ${commPctText}（閒置氣泡約 ${sim.ppBubbleRatioPct.toFixed(0)}%），叢集總輸出 ${clusterText}。`
          : `目前單卡 VRAM 超限（${clusterText}），請先增加卡數或套用量化。`,
        control: (
          <SegmentedControl
            label="切換並行策略"
            value={strategy}
            options={STRATEGY_OPTIONS}
            onChange={setStrategy}
          />
        ),
      },
      {
        title: '步驟 4／4：黃金結論 — 單卡裝得下就選 DP，別盲目亂拆 TP',
        narrative: (
          <p>
            如果是 Llama-3-8B（INT4 只佔 4 GiB，BF16 佔 15 GiB），單張 L4 本來就塞得下！此時用多張卡跑{' '}
            <strong>DP（Data Parallel 獨立副本）</strong> 完全零通訊損耗，總吞吐幾乎完美隨卡數線性放大！
          </p>
        ),
        actionPrompt: '把模型切到 Llama-3-8B 並選「DP (多副本 Data)」，體驗零通訊損耗的線性擴展。',
        actionDone: step3Done,
        liveFeedback: `${sim.verdictTitle}：${sim.verdictReason}`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="切換模型尺寸"
              value={modelId}
              options={MODEL_PRESETS.filter((m) => m.id !== 'smollm2-135m').map((m) => ({
                value: m.id,
                label: m.shortName,
              }))}
              onChange={setModelId}
            />
            <SegmentedControl
              label="切換策略 (試試 DP)"
              value={strategy}
              options={STRATEGY_OPTIONS}
              onChange={setStrategy}
            />
          </div>
        ),
      },
    ];
  }, [sim, numGpus, precision, interconnect, strategy, modelId]);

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
            {numGpus}x {sim.gpuName} · {strategy.toUpperCase()} ·{' '}
            {sim.commSharePct !== null ? `通訊 ${sim.commSharePct.toFixed(0)}%` : 'VRAM 超限'}
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <Network size={14} />
                08 · 多卡並行決策面板：{numGpus}x {sim.gpuName}
              </span>
              <span className={`status-badge ${sim.fitsInVram ? 'balanced' : 'alert'}`}>
                {sim.fitsInVram ? 'VRAM 合法可啟動' : '單卡 VRAM 超限'}
              </span>
            </div>

            {/* Decision Verdict Banner */}
            <div
              className={`verdict-banner ${
                sim.fitsInVram && sim.commSharePct !== null && sim.commSharePct < 30 ? 'is-good' : 'is-warn'
              }`}
            >
              <strong>{sim.verdictTitle}</strong>
              <p>{sim.verdictReason}</p>
            </div>

            {/* Latency Breakdown Bar (handles OOM honestly as N/A) */}
            {sim.fitsInVram &&
            sim.effectiveTpotMs !== null &&
            sim.computeMemMsPerToken !== null &&
            sim.commOverheadMsPerToken !== null &&
            sim.commSharePct !== null ? (
              <div className="latency-decomp-wrap">
                <div className="vram-gauge-meta">
                  <span>
                    單顆 Token 延遲拆解（TPOT = <strong className="mono-num">{sim.effectiveTpotMs.toFixed(2)} ms</strong>）
                  </span>
                  <span className="mono-num">
                    通訊佔比 {sim.commSharePct.toFixed(1)}%
                  </span>
                </div>
                <div className="vram-bar-track">
                  <div
                    className="vram-seg vram-seg--kv"
                    style={{ width: `${computeSharePct}%` }}
                    title={`計算與讀顯存 ${sim.computeMemMsPerToken.toFixed(2)} ms`}
                  >
                    {computeSharePct > 18 ? `算/讀 ${sim.computeMemMsPerToken.toFixed(1)}ms` : ''}
                  </div>
                  <div
                    className="vram-seg vram-seg--kv-danger"
                    style={{ width: `${commSharePctBar}%` }}
                    title={`卡間通訊開銷 ${sim.commOverheadMsPerToken.toFixed(2)} ms`}
                  >
                    {commSharePctBar > 16 ? `通訊 ${sim.commOverheadMsPerToken.toFixed(1)}ms` : ''}
                  </div>
                </div>
                <div className="vram-legend-row">
                  <span className="legend-dot legend-dot--kv">
                    計算 / HBM 讀取 <strong className="mono-num">{sim.computeMemMsPerToken.toFixed(2)} ms</strong>
                  </span>
                  <span className="legend-dot legend-dot--weights">
                    跨卡通訊開銷 <strong className="mono-num">{sim.commOverheadMsPerToken.toFixed(2)} ms</strong>
                  </span>
                </div>
              </div>
            ) : (
              <div className="latency-decomp-wrap">
                <div className="vram-gauge-meta">
                  <span>
                    單顆 Token 延遲拆解：<strong className="mono-num text-danger">N/A（單卡 VRAM 超限，無法裝載執行）</strong>
                  </span>
                  <span className="mono-num text-danger">缺口或超限請增加卡數 / 量化</span>
                </div>
              </div>
            )}

            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">單卡權重負載</span>
                <span className={`kpi-value mono-num ${sim.fitsInVram ? '' : 'text-danger'}`}>
                  {sim.weightsPerGpuGiB.toFixed(1)} GiB
                </span>
                <span className="kpi-sub mono-num">
                  卡上限 {sim.usableVramPerGpuGiB.toFixed(1)} GiB
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">每 token 同步次數</span>
                <span className="kpi-value mono-num">{sim.allReduceCountPerToken} 次</span>
                <span className="kpi-sub mono-num">
                  {strategy === 'tp' ? '每層 2 次 AllReduce' : strategy === 'pp' ? '僅階段交界 P2P' : '零卡間通訊'}
                </span>
              </div>
              {showReqSpeedKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">單請求生成速度</span>
                  <span className={`kpi-value mono-num ${sim.fitsInVram ? '' : 'text-danger'}`}>
                    {sim.perRequestTokPerSec !== null ? `${sim.perRequestTokPerSec.toFixed(1)} tok/s` : 'N/A'}
                  </span>
                  <span className="kpi-sub mono-num">
                    {sim.effectiveTpotMs !== null ? `TPOT ${sim.effectiveTpotMs.toFixed(1)} ms` : 'VRAM 超限無法執行'}
                  </span>
                </div>
              )}
              {showClusterKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">叢集總吞吐估算</span>
                  <span className={`kpi-value mono-num ${sim.fitsInVram ? 'text-ok' : 'text-danger'}`}>
                    {sim.clusterThroughputTokPerSec !== null
                      ? `${sim.clusterThroughputTokPerSec.toFixed(0)} tok/s`
                      : 'N/A'}
                  </span>
                  <span className="kpi-sub mono-num">
                    {sim.fitsInVram ? `在途並發 ${sim.effectiveBatchInFlight} req` : '請增加卡數或量化'}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>

        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="多卡策略控制">
            <div className="preset-grid">
              <SegmentedControl
                label="單卡型號"
                value={gpuId}
                options={GPU_PRESETS.map((g) => ({ value: g.id, label: g.shortName }))}
                onChange={setGpuId}
              />
              <SegmentedControl
                label="模型尺寸"
                value={modelId}
                options={MODEL_PRESETS.filter((m) => m.id !== 'smollm2-135m').map((m) => ({
                  value: m.id,
                  label: m.shortName,
                }))}
                onChange={setModelId}
              />
              <SegmentedControl
                label="精度"
                value={precision}
                options={PRECISION_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
                onChange={setPrecision}
              />
              <SegmentedControl
                label="卡數"
                value={String(numGpus)}
                options={[...GPU_COUNT_OPTIONS]}
                onChange={(v) => setNumGpus(Number(v) as 1 | 2 | 4 | 8)}
              />
              <SegmentedControl
                label="並行策略"
                value={strategy}
                options={STRATEGY_OPTIONS}
                onChange={setStrategy}
              />
              <SegmentedControl
                label="互連匯流排"
                value={interconnect}
                options={INTERCONNECT_OPTIONS}
                onChange={setInterconnect}
              />
            </div>

            <div className="slider-grid">
              <LabSlider
                id="mg-conc"
                label="叢集在線並發數 (Concurrency)"
                value={concurrency}
                min={1}
                max={64}
                step={1}
                unit="req"
                onChange={setConcurrency}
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
              <ColabRecipeBox instrument="multi-gpu-tp-pp" />
            </div>
          }
        />
      )}
    </>
  );
}
