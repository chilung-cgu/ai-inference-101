import { useEffect, useMemo, useState } from 'react';
import { CalendarClock } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import {
  type SchedulerMode,
  simulateBatchingScheduler,
} from '../../physics/batchingScheduler';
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

const SCHEDULER_OPTIONS: { value: SchedulerMode; label: string }[] = [
  { value: 'static', label: 'Static Batching' },
  { value: 'continuous', label: 'Continuous (未切塊)' },
  { value: 'chunked-prefill', label: 'Chunked Prefill' },
];

const SPEC_OPTIONS = [
  { value: 'off', label: '標準 Decode' },
  { value: 'on', label: 'Speculative 解碼' },
] as const;

export function ContinuousBatchingInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: Props) {
  const [mode, setMode] = useState<'guided' | 'sandbox'>('guided');
  const [stepIndex, setStepIndex] = useState(0);

  const [schedMode, setSchedMode] = useState<SchedulerMode>('static');
  const [maxBatchSize, setMaxBatchSize] = useState(4);
  const [longPrefill, setLongPrefill] = useState(4096);
  const [chunkSize, setChunkSize] = useState(512);
  const [speculativeEnabled, setSpeculativeEnabled] = useState(false);

  const sim = useMemo(
    () =>
      simulateBatchingScheduler({
        mode: schedMode,
        maxBatchSize,
        longPrefillTokens: longPrefill,
        prefillChunkSize: chunkSize,
        shortDecodeSteps: 8,
        longDecodeSteps: 22,
        speculativeEnabled,
      }),
    [schedMode, maxBatchSize, longPrefill, chunkSize, speculativeEnabled],
  );

  useEffect(() => {
    if (schedMode === 'continuous' && sim.bubbleWastePct <= 15) {
      onMarkCompleted('batch-kill-bubble');
    }
    if (schedMode === 'chunked-prefill' && longPrefill >= 4096 && chunkSize <= 512) {
      onMarkCompleted('batch-chunked-rescue');
    }
  }, [schedMode, sim.bubbleWastePct, longPrefill, chunkSize, onMarkCompleted]);

  const showUtilKpi = mode === 'sandbox' || stepIndex >= 1;
  const showHolKpi = mode === 'sandbox' || stepIndex >= 2;
  const visibleKpiCount = 2 + (showUtilKpi ? 1 : 0) + (showHolKpi ? 1 : 0);
  const kpiColClass =
    visibleKpiCount === 2 ? ' two-col' : visibleKpiCount === 3 ? ' three-col' : '';

  const stepConfigs = useMemo(() => {
    const step0Done = maxBatchSize !== 4 || schedMode !== 'static';
    const step1Done = schedMode === 'continuous' || schedMode === 'chunked-prefill';
    const step2Done = schedMode === 'chunked-prefill' && chunkSize <= 512;
    const step3Done = speculativeEnabled;

    const throughputText =
      sim.throughputTokPerSec !== null ? `${sim.throughputTokPerSec.toFixed(0)} tok/s` : '未完成';
    const p99Text = sim.p99ItlMs !== null ? `${sim.p99ItlMs.toFixed(0)} ms` : '未完成';
    const avgItlText = sim.avgItlMs !== null ? `${sim.avgItlMs.toFixed(1)} ms` : '未完成';

    return [
      {
        title: '步驟 1／4：Static Batching 的痛 — 短客人陪最慢長文乾等空轉',
        narrative: (
          <p>
            早期 <GlossaryTerm id="batch-size">Batch</GlossaryTerm> 必須整批同進同出：第 1 位客人要寫 22 個字，另外幾位第 8 步就講完了，
            卻被迫佔著灰色「空泡（Bubble）」乾等，讓整張 GPU 算力大量放空。
          </p>
        ),
        actionPrompt: '調整並發槽位數或觀察 Static Batching 右半部滿滿的灰色 Bubble 浪費佔比。',
        actionDone: step0Done,
        liveFeedback: `目前 Static Batching（${maxBatchSize} slots）下，排程空泡浪費高達 ${sim.bubbleWastePct.toFixed(0)}%，GPU 有效忙碌率僅 ${sim.gpuComputeUtilizationPct.toFixed(0)}%，整體吞吐 ${throughputText}。`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="排程模式（先體驗 Static）"
              value={schedMode}
              options={SCHEDULER_OPTIONS}
              onChange={setSchedMode}
            />
            <LabSlider
              id="cb-guided-slots"
              label="並發槽位數 (max_num_seqs)"
              value={maxBatchSize}
              min={3}
              max={6}
              step={1}
              unit="slots"
              onChange={setMaxBatchSize}
            />
          </div>
        ),
      },
      {
        title: '步驟 2／4：Iteration-level 排程解放，卻踩到 Prefill 隊頭阻塞',
        narrative: (
          <p>
            三種排程跑的是完全同一批 <span className="mono-num">{sim.totalRequests}</span> 筆請求（共{' '}
            <span className="mono-num">{sim.totalDecodeTokens}</span> tokens）。切到{' '}
            <GlossaryTerm id="continuous-batching">Continuous Batching</GlossaryTerm>，Wave 1 短請求一結束立刻釋出空槽位接手 Wave 2，
            第 0 槽長輸出不必乾等；但一旦新進的 <span className="mono-num">{longPrefill}</span> tok 長 Prompt 做整包{' '}
            <code>Prefill</code>，仍在執行的 Decode 槽位瞬間被迫暫停凍結！這就是{' '}
            <GlossaryTerm id="hol-blocking">隊頭阻塞（HoL Blocking）</GlossaryTerm>。
          </p>
        ),
        actionPrompt: '切換到「Continuous (未切塊)」觀察 Wave 2 長 Prompt 進場時的紅色 HoL 卡頓尖刺！',
        actionDone: step1Done,
        liveFeedback: `目前空泡已降至 ${sim.bubbleWastePct.toFixed(0)}%、有效利用率 ${sim.gpuComputeUtilizationPct.toFixed(0)}%，但未切塊長 Prefill 造成了 ${sim.holBlockingSpikeMs.toFixed(0)} ms 的單步停頓，把 P99 ITL 拉高到 ${p99Text}！`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="切換為 Continuous Batching"
              value={schedMode}
              options={SCHEDULER_OPTIONS}
              onChange={setSchedMode}
            />
            <LabSlider
              id="cb-guided-longp"
              label="突發長 Prompt 長度"
              value={longPrefill}
              min={1024}
              max={8192}
              scale="log2"
              unit="tok"
              onChange={setLongPrefill}
            />
          </div>
        ),
      },
      {
        title: '步驟 3／4：Chunked Prefill 把大貨車拆包，救回 P99 滑順打字感',
        narrative: (
          <p>
            打開 <GlossaryTerm id="chunked-prefill">Chunked Prefill</GlossaryTerm>（對應 vLLM{' '}
            <code>--max-num-batched-tokens</code>），規定長 Prompt 每次只能拿固定小塊跟線上 Decode 輪流混跑，
            從根本上消除百毫秒級卡頓尖刺。
          </p>
        ),
        actionPrompt: '切到「Chunked Prefill」並把 Chunk 設為 <= 512，觀察 P99 ITL 銳減！',
        actionDone: step2Done,
        liveFeedback: `切換 Chunk=${chunkSize} 後，最大單步延遲被鎖在 ${sim.holBlockingSpikeMs.toFixed(0)} ms，P99 ITL 直接壓低到 ${p99Text}（平均 ITL ${avgItlText}）！`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="啟用 Chunked Prefill"
              value={schedMode}
              options={SCHEDULER_OPTIONS}
              onChange={setSchedMode}
            />
            <LabSlider
              id="cb-guided-chunk"
              label="--max-num-batched-tokens (Chunk)"
              value={chunkSize}
              min={128}
              max={2048}
              scale="log2"
              unit="tok"
              onChange={setChunkSize}
            />
          </div>
        ),
      },
      {
        title: '步驟 4／4：進階加碼 — Speculative Decoding 如何用小草稿加速生成',
        narrative: (
          <p>
            既然 Decode 本質是 <GlossaryTerm id="bandwidth">Memory-bound</GlossaryTerm>、每次搬整包權重只吐 1 顆 token 很浪費，
            Speculative Decoding 讓小模型一次猜多顆字給大模型同一趟平行批改，單步時間只略增一點卻一次產出多顆 token，使等效 ITL 與吞吐同步飛躍！
          </p>
        ),
        actionPrompt: '開啟「Speculative 解碼」觀察平均等效 ITL 與總吞吐的躍升。',
        actionDone: step3Done,
        liveFeedback: `目前平均等效 ITL = ${avgItlText}、總輸出吞吐 ${throughputText}，完成 ${sim.completedRequests} / ${sim.totalRequests} 筆請求！`,
        control: (
          <SegmentedControl
            label="Speculative Decoding 開關"
            value={speculativeEnabled ? 'on' : 'off'}
            options={[...SPEC_OPTIONS]}
            onChange={(v) => setSpeculativeEnabled(v === 'on')}
          />
        ),
      },
    ];
  }, [sim, maxBatchSize, schedMode, longPrefill, chunkSize, speculativeEnabled]);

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
            Slot 0–{sim.visibleSlots - 1} ·{' '}
            {sim.truncated
              ? '未完成（超過模擬步數上限）'
              : `P99 ITL ${sim.p99ItlMs !== null ? `${sim.p99ItlMs.toFixed(0)} ms` : '未完成'}`}
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <CalendarClock size={14} />
                05 · GPU 排程步進甘特圖（Slot 0–{sim.visibleSlots - 1}）
              </span>
              <span
                className={`status-badge ${
                  sim.truncated || (sim.p99ItlMs !== null && sim.p99ItlMs > 80)
                    ? 'alert'
                    : 'balanced'
                } mono-num`}
              >
                {sim.truncated
                  ? `未完成（${sim.completedRequests}/${sim.totalRequests} 筆）`
                  : `P99 ITL：${sim.p99ItlMs !== null ? `${sim.p99ItlMs.toFixed(0)} ms` : '未完成'}`}
              </span>
            </div>

            {/* Step-by-Step Slot Timeline Matrix */}
            <div className="timeline-matrix-wrap" aria-label="GPU 排程甘特圖">
              <div className="timeline-columns">
                {sim.steps.map((step) => {
                  const widthFlex = Math.min(3.5, Math.max(0.85, step.durationMs / 24));
                  return (
                    <div
                      key={step.stepIndex}
                      className={`timeline-step-col ${step.hasHolSpike ? 'is-hol' : ''}`}
                      style={{ flex: widthFlex }}
                      title={`Step ${step.stepIndex}: ${step.durationMs.toFixed(0)} ms${step.prefillTokens > 0 ? ` (Prefill ${step.prefillTokens} tok)` : ''}`}
                    >
                      {step.slots.map((phase, slotIdx) => (
                        <div
                          key={slotIdx}
                          className={`timeline-cell timeline-cell--${phase}`}
                        />
                      ))}
                      <span className="timeline-step-lbl mono-num">
                        {step.hasHolSpike ? `${step.durationMs.toFixed(0)}ms!` : step.stepIndex}
                      </span>
                    </div>
                  );
                })}
              </div>

              <div className="vram-legend-row">
                <span className="legend-dot legend-dot--prefill">Prefill 算力塊</span>
                <span className="legend-dot legend-dot--decode">Decode 推進中</span>
                <span className="legend-dot legend-dot--bubble">Bubble 空等 / 暫停</span>
                <span className="legend-dot legend-dot--hol">紅框：HoL 阻塞尖刺</span>
              </div>
            </div>

            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">總有效輸出吞吐</span>
                <span className={`kpi-value mono-num ${sim.truncated ? 'text-danger' : ''}`}>
                  {sim.throughputTokPerSec !== null
                    ? `${sim.throughputTokPerSec.toFixed(0)} tok/s`
                    : '未完成'}
                </span>
                <span className="kpi-sub mono-num">
                  完成 {sim.completedRequests} / {sim.totalRequests} 筆請求
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">P99 Decode 卡頓 (ITL)</span>
                <span
                  className={`kpi-value mono-num ${
                    sim.truncated || (sim.p99ItlMs !== null && sim.p99ItlMs > 80)
                      ? 'text-danger'
                      : 'text-ok'
                  }`}
                >
                  {sim.p99ItlMs !== null ? `${sim.p99ItlMs.toFixed(0)} ms` : '未完成'}
                </span>
                <span className="kpi-sub mono-num">
                  平均等效 {sim.avgItlMs !== null ? `${sim.avgItlMs.toFixed(1)} ms` : '未完成'}
                </span>
              </div>
              {showUtilKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">GPU 計算槽位忙碌度</span>
                  <span className="kpi-value mono-num">
                    {sim.gpuComputeUtilizationPct.toFixed(0)}%
                  </span>
                  <span className="kpi-sub mono-num">空泡率 {sim.bubbleWastePct.toFixed(0)}%</span>
                </div>
              )}
              {showHolKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">最大單步阻塞峰值</span>
                  <span className="kpi-value mono-num">{sim.holBlockingSpikeMs.toFixed(0)} ms</span>
                  <span className="kpi-sub mono-num">
                    {schedMode === 'chunked-prefill' ? `Chunk=${chunkSize}` : '無切塊上限'}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>

        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="排程實驗控制">
            <div className="preset-grid">
              <SegmentedControl
                label="排程器架構"
                value={schedMode}
                options={SCHEDULER_OPTIONS}
                onChange={setSchedMode}
              />
              <SegmentedControl
                label="Speculative Decoding"
                value={speculativeEnabled ? 'on' : 'off'}
                options={[...SPEC_OPTIONS]}
                onChange={(v) => setSpeculativeEnabled(v === 'on')}
              />
            </div>
            <div className="slider-grid">
              <LabSlider
                id="cb-batch-slots"
                label="並發槽位數 (max_num_seqs)"
                value={maxBatchSize}
                min={3}
                max={6}
                step={1}
                unit="slots"
                onChange={setMaxBatchSize}
              />
              <LabSlider
                id="cb-long-prefill"
                label="突發長 Prompt 長度"
                value={longPrefill}
                min={512}
                max={8192}
                scale="log2"
                unit="tok"
                onChange={setLongPrefill}
              />
              <LabSlider
                id="cb-chunk-size"
                label="--max-num-batched-tokens"
                value={chunkSize}
                min={128}
                max={2048}
                scale="log2"
                unit="tok"
                onChange={setChunkSize}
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
              <ColabRecipeBox instrument="continuous-batching" />
            </div>
          }
        />
      )}
    </>
  );
}
