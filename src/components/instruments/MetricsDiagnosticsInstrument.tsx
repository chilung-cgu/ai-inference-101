import { type MouseEvent, useEffect, useMemo, useState } from 'react';
import { CheckCircle2, Stethoscope, XCircle } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import {
  BLIND_TRIAGE_QUIZ,
  FAULT_SCENARIO_PRESETS,
  type FaultScenarioId,
  simulateMetricsTelemetry,
} from '../../physics/metricsDiagnostics';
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

const CHUNKED_OPTIONS = [
  { value: 'on', label: '開啟 Chunked Prefill' },
  { value: 'off', label: '關閉 Chunked Prefill' },
] as const;

export function MetricsDiagnosticsInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: Props) {
  const [mode, setMode] = useState<'guided' | 'sandbox'>('guided');
  const [stepIndex, setStepIndex] = useState(0);

  const [scenario, setScenario] = useState<FaultScenarioId>('healthy');
  const [trafficLoadPct, setTrafficLoadPct] = useState(55);
  const [kvHeadroomPct, setKvHeadroomPct] = useState(45);
  const [chunkedPrefillEnabled, setChunkedPrefillEnabled] = useState(true);
  const [cursorTimeSec, setCursorTimeSec] = useState(14);

  const [triageQuizIdx, setTriageQuizIdx] = useState(0);
  const [blindModeActive, setBlindModeActive] = useState(false);
  const [selectedChoice, setSelectedChoice] = useState<FaultScenarioId | null>(null);

  const activePreset =
    FAULT_SCENARIO_PRESETS.find((p) => p.id === scenario) ?? FAULT_SCENARIO_PRESETS[0];

  const applyScenarioPreset = (id: FaultScenarioId) => {
    const preset = FAULT_SCENARIO_PRESETS.find((p) => p.id === id);
    if (!preset) return;
    setBlindModeActive(false);
    setSelectedChoice(null);
    setScenario(preset.id);
    setTrafficLoadPct(preset.trafficLoadPct);
    setKvHeadroomPct(preset.kvHeadroomPct);
    setChunkedPrefillEnabled(preset.chunkedPrefillEnabled);
  };

  const startBlindQuiz = (idx: number) => {
    const q = BLIND_TRIAGE_QUIZ[idx];
    const preset = FAULT_SCENARIO_PRESETS.find((p) => p.id === q.hiddenScenario);
    if (!preset) return;
    setTriageQuizIdx(idx);
    setBlindModeActive(true);
    setSelectedChoice(null);
    setScenario(preset.id);
    setTrafficLoadPct(preset.trafficLoadPct);
    setKvHeadroomPct(preset.kvHeadroomPct);
    setChunkedPrefillEnabled(preset.chunkedPrefillEnabled);
  };

  const sim = useMemo(
    () =>
      simulateMetricsTelemetry({
        scenario,
        trafficLoadPct,
        kvHeadroomPct,
        chunkedPrefillEnabled,
      }),
    [scenario, trafficLoadPct, kvHeadroomPct, chunkedPrefillEnabled],
  );

  const [visitedScenarios, setVisitedScenarios] = useState<Set<FaultScenarioId>>(
    () => new Set(['healthy']),
  );

  useEffect(() => {
    setVisitedScenarios((prev) => {
      if (prev.has(scenario)) return prev;
      const next = new Set(prev);
      next.add(scenario);
      return next;
    });
  }, [scenario]);

  useEffect(() => {
    if (
      visitedScenarios.has('kv-thrash') &&
      visitedScenarios.has('prefill-spike')
    ) {
      onMarkCompleted('metrics-kv-vs-prefill');
    }
  }, [visitedScenarios, onMarkCompleted]);

  const activeQuiz = BLIND_TRIAGE_QUIZ[triageQuizIdx] ?? BLIND_TRIAGE_QUIZ[0];
  const quizIsCorrect = selectedChoice !== null && selectedChoice === activeQuiz.hiddenScenario;

  useEffect(() => {
    if (blindModeActive && quizIsCorrect) {
      onMarkCompleted('metrics-blind-triage');
    }
  }, [blindModeActive, quizIsCorrect, onMarkCompleted]);

  const showTtftKpi = mode === 'sandbox' || stepIndex >= 1;
  const showTpotKpi = mode === 'sandbox' || stepIndex >= 2;
  const visibleKpiCount = 2 + (showTtftKpi ? 1 : 0) + (showTpotKpi ? 1 : 0);
  const kpiColClass =
    visibleKpiCount === 2 ? ' two-col' : visibleKpiCount === 3 ? ' three-col' : '';

  const cursorSample = sim.series[cursorTimeSec] ?? sim.series[0];

  const trackW = 540;
  const trackH = 56;
  const padX = 28;
  const padY = 8;
  const innerW = trackW - padX - 10;
  const innerH = trackH - padY * 2;
  const xAt = (t: number) => padX + (t / 29) * innerW;

  const handleTrackScrub = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = (e.clientX - rect.left) / rect.width;
    const t = Math.max(0, Math.min(29, Math.round(ratio * 29)));
    setCursorTimeSec(t);
  };

  const makePath = (vals: number[], maxVal: number) =>
    vals
      .map((v, i) => {
        const y = padY + innerH - (Math.min(maxVal, v) / Math.max(1, maxVal)) * innerH;
        return `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');

  const waitingPath = makePath(sim.series.map((s) => s.requestsWaiting), 40);
  const kvPath = makePath(sim.series.map((s) => s.kvCacheUsagePct), 100);
  const ttftPath = makePath(sim.series.map((s) => s.ttftP95Ms), 2000);
  const tpotPath = makePath(sim.series.map((s) => s.tpotP95Ms), 140);

  const stepConfigs = useMemo(() => {
    const step0Done = cursorTimeSec !== 14;
    const step1Done = visitedScenarios.has('kv-thrash');
    const step2Done = visitedScenarios.has('prefill-spike') && chunkedPrefillEnabled;
    const step3Done = visitedScenarios.has('backend-throttle') || Boolean(completedIds['metrics-blind-triage']);

    return [
      {
        title: '步驟 1／4：看懂四軌同步診斷法 — 別在單一指標盲猜',
        narrative: (
          <p>
            線上警鈴大作時，單看「P99 變慢」無法動手修。要把 vLLM <code>/metrics</code> 的{' '}
            <code>num_requests_waiting</code>、<GlossaryTerm id="kv-cache">gpu_cache_usage_perc</GlossaryTerm>、
            <GlossaryTerm id="ttft">TTFT</GlossaryTerm> 與 <GlossaryTerm id="tpot">TPOT</GlossaryTerm> 並列時間軸對看，也可直接點擊波形任一秒，10 秒鎖定元兇！
          </p>
        ),
        actionPrompt: '拖曳下方時間游標（或直接點擊上方任一條波形圖），觀察同步切片變化。',
        actionDone: step0Done,
        liveFeedback: `t=${cursorTimeSec}s 瞬時切片：waiting=${cursorSample.requestsWaiting} 筆、KV=${cursorSample.kvCacheUsagePct}%、TTFT=${cursorSample.ttftP95Ms} ms、TPOT=${cursorSample.tpotP95Ms} ms、Preemptions=${cursorSample.preemptionsTotal}。`,
        control: (
          <LabSlider
            id="md-guided-cursor"
            label="同步檢視時間游標 (t)"
            value={cursorTimeSec}
            min={0}
            max={29}
            step={1}
            unit="s"
            onChange={setCursorTimeSec}
          />
        ),
      },
      {
        title: '步驟 2／4：指紋 A — KV Cache 見頂 + Preemption 累積雪崩',
        narrative: (
          <p>
            當並發擠滿顯存池，<code>gpu_cache_usage_perc</code> 會死死頂住 <code>98%–100%</code>，
            接著引發 <GlossaryTerm id="preemption">Preemption（驅逐重算）</GlossaryTerm> 計數器一路往上跳，
            把已算好的 KV 踢掉重算，造成 TTFT 與 TPOT 雙雙潰堤。
          </p>
        ),
        actionPrompt: '點選注入「KV 雪崩」故障，看右上角 Preemptions 累加計數與紫色 KV 曲線如何貼頂。',
        actionDone: step1Done,
        liveFeedback: `目前場景「${activePreset.shortLabel}」：KV 峰值 ${sim.peakKvPct.toFixed(1)}%、累計 Preemptions = ${sim.totalPreemptions} 次、waiting 峰值 ${sim.peakWaiting} 筆。`,
        control: (
          <SegmentedControl
            label="故障情境注入"
            value={scenario}
            options={FAULT_SCENARIO_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
            onChange={(id) => applyScenarioPreset(id as FaultScenarioId)}
          />
        ),
      },
      {
        title: '步驟 3／4：指紋 B — KV 明明很空，為何 t=12–18s 雙雙尖刺？',
        narrative: (
          <p>
            如果 <code>Preemptions = 0</code>、KV 使用率也只有 ~60%，卻突然在突發時段看到 TTFT 與 TPOT 同步尖刺，
            這幾乎就是沒開 <GlossaryTerm id="chunked-prefill">Chunked Prefill</GlossaryTerm> 導致長 Prompt{' '}
            <GlossaryTerm id="hol-blocking">HoL 阻塞</GlossaryTerm>！開回 Chunked Prefill 立刻見證對 TPOT 的救贖（TTFT 仍高但 Decode 恢復平穩）。
          </p>
        ),
        actionPrompt: '切換「長 Prefill 阻塞」後，將 Chunked Prefill 切回「開啟」，看 TPOT 尖刺瞬間消風！',
        actionDone: step2Done,
        liveFeedback: `當前 Preemptions = ${sim.totalPreemptions}、Peak TTFT = ${sim.peakTtftMs} ms、Peak TPOT = ${sim.peakTpotMs} ms（Chunked Prefill: ${chunkedPrefillEnabled ? '開啟' : '關閉'}）。`,
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="比較 KV 雪崩 vs 長 Prefill 阻塞"
              value={scenario}
              options={FAULT_SCENARIO_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
              onChange={(id) => applyScenarioPreset(id as FaultScenarioId)}
            />
            <SegmentedControl
              label="--enable-chunked-prefill"
              value={chunkedPrefillEnabled ? 'on' : 'off'}
              options={[...CHUNKED_OPTIONS]}
              onChange={(v) => setChunkedPrefillEnabled(v === 'on')}
            />
          </div>
        ),
      },
      {
        title: '步驟 4／4：指紋 C — 不排隊不缺 KV 卻很慢？小心硬體降頻／功耗牆',
        narrative: (
          <p>
            最常讓新手誤判的情境：<code>waiting ≈ 0</code> 且 <code>KV &lt; 45%</code>，但全程 Decode TPOT 都慢 2 倍！
            這時擴大 KV 參數完全沒用，真正原因往往是 GPU 過熱降頻、功耗牆限制或 CUDA Graph 未生效。
          </p>
        ),
        actionPrompt: '點選「硬體降頻」對照波形，再切進自由實驗室挑戰「盲測故障判讀（Blind Fault Triage）」！',
        actionDone: step3Done,
        liveFeedback: `系統診斷建議：${sim.recommendedAction}`,
        control: (
          <SegmentedControl
            label="對比全部 4 種線上故障指紋"
            value={scenario}
            options={FAULT_SCENARIO_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
            onChange={(id) => applyScenarioPreset(id as FaultScenarioId)}
          />
        ),
      },
    ];
  }, [
    scenario,
    visitedScenarios,
    completedIds,
    cursorTimeSec,
    cursorSample,
    activePreset.shortLabel,
    sim,
    chunkedPrefillEnabled,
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
            t={cursorTimeSec}s · Preemptions={sim.totalPreemptions}
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <Stethoscope size={14} />
                07 · Prometheus /metrics 四軌同步波形（
                {blindModeActive ? '盲測模式・答案隱藏' : activePreset.label}）
              </span>
              <span className={`status-badge ${sim.totalPreemptions > 0 ? 'alert' : 'balanced'} mono-num`}>
                Preemptions: {sim.totalPreemptions}
              </span>
            </div>

            {/* Synchronized 4-track charts with click-to-scrub */}
            <div className="metrics-tracks-stack">
              {[
                {
                  label: '1. vllm:num_requests_waiting',
                  val: `${cursorSample.requestsWaiting} req`,
                  path: waitingPath,
                  cls: 'track-line--waiting',
                },
                {
                  label: '2. vllm:gpu_cache_usage_perc',
                  val: `${cursorSample.kvCacheUsagePct.toFixed(1)}%`,
                  path: kvPath,
                  cls: 'track-line--kv',
                },
                {
                  label: '3. vllm:time_to_first_token (P95)',
                  val: `${cursorSample.ttftP95Ms} ms`,
                  path: ttftPath,
                  cls: 'track-line--ttft',
                },
                {
                  label: '4. vllm:time_per_output_token (P95)',
                  val: `${cursorSample.tpotP95Ms} ms`,
                  path: tpotPath,
                  cls: 'track-line--tpot',
                },
              ].map((track) => (
                <div key={track.label} className="metric-track-box">
                  <div className="metric-track-head">
                    <code>{track.label}</code>
                    <strong className="mono-num">
                      @ t={cursorTimeSec}s: {track.val}
                    </strong>
                  </div>
                  <svg
                    viewBox={`0 0 ${trackW} ${trackH}`}
                    className="metric-track-svg"
                    style={{ cursor: 'crosshair' }}
                    onClick={handleTrackScrub}
                  >
                    <line
                      x1={xAt(cursorTimeSec)}
                      y1={0}
                      x2={xAt(cursorTimeSec)}
                      y2={trackH}
                      className="crosshair-line"
                    />
                    <path d={track.path} className={`track-line ${track.cls}`} />
                  </svg>
                </div>
              ))}
            </div>

            <div className="triage-diagnosis-banner">
              {blindModeActive ? (
                <p>
                  <strong>盲測排查進行中：</strong>請對照四條曲線與上方 Preemptions 計數，在下方的「盲測故障判讀」選出真實根因！
                </p>
              ) : (
                <p>
                  <strong>現場指標判讀：</strong>
                  {sim.primarySignature} <strong>處置建議：</strong>
                  {sim.recommendedAction}
                </p>
              )}
            </div>

            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">峰值排隊 waiting</span>
                <span className="kpi-value mono-num">{sim.peakWaiting} req</span>
                <span className="kpi-sub mono-num">t={cursorTimeSec}s 為 {cursorSample.requestsWaiting}</span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">KV 最高水位</span>
                <span className={`kpi-value mono-num ${sim.peakKvPct > 94 ? 'text-danger' : ''}`}>
                  {sim.peakKvPct.toFixed(1)}%
                </span>
                <span className="kpi-sub mono-num">累積驅逐 {sim.totalPreemptions} 次</span>
              </div>
              {showTtftKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">峰值 P95 TTFT</span>
                  <span className="kpi-value mono-num">{sim.peakTtftMs} ms</span>
                  <span className="kpi-sub mono-num">t={cursorTimeSec}s 為 {cursorSample.ttftP95Ms} ms</span>
                </div>
              )}
              {showTpotKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">峰值 P95 TPOT</span>
                  <span className="kpi-value mono-num">{sim.peakTpotMs} ms</span>
                  <span className="kpi-sub mono-num">t={cursorTimeSec}s 為 {cursorSample.tpotP95Ms} ms</span>
                </div>
              )}
            </div>
          </div>
        </div>

        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="/metrics 故障注入與盲測">
            <div className="preset-grid">
              <SegmentedControl
                label="一鍵故障情境注入"
                value={scenario}
                options={FAULT_SCENARIO_PRESETS.map((p) => ({ value: p.id, label: p.shortLabel }))}
                onChange={(id) => applyScenarioPreset(id as FaultScenarioId)}
              />
              <SegmentedControl
                label="Chunked Prefill 開關"
                value={chunkedPrefillEnabled ? 'on' : 'off'}
                options={[...CHUNKED_OPTIONS]}
                onChange={(v) => setChunkedPrefillEnabled(v === 'on')}
              />
            </div>

            <div className="slider-grid">
              <LabSlider
                id="md-cursor"
                label="同步時間軸檢視游標"
                value={cursorTimeSec}
                min={0}
                max={29}
                step={1}
                unit="s"
                onChange={setCursorTimeSec}
              />
              <LabSlider
                id="md-load"
                label="流量負載強度"
                value={trafficLoadPct}
                min={25}
                max={115}
                step={5}
                unit="%"
                onChange={setTrafficLoadPct}
              />
              <LabSlider
                id="md-headroom"
                label="KV Pool 餘裕度"
                value={kvHeadroomPct}
                min={5}
                max={75}
                step={5}
                unit="%"
                onChange={setKvHeadroomPct}
              />
            </div>

            {/* Blind Fault Triage Interactive Challenge */}
            <div className="blind-triage-box">
              <div className="blind-triage-head">
                <strong>盲測故障判讀實戰（Blind Fault Triage）</strong>
                <div className="blind-triage-tabs">
                  {BLIND_TRIAGE_QUIZ.map((q, idx) => (
                    <button
                      key={q.id}
                      type="button"
                      className={`btn-mini ${blindModeActive && triageQuizIdx === idx ? 'is-active' : ''}`}
                      onClick={() => startBlindQuiz(idx)}
                    >
                      考題 #{idx + 1}
                    </button>
                  ))}
                </div>
              </div>

              {blindModeActive ? (
                <div className="blind-triage-body">
                  <p className="blind-q-prompt">{activeQuiz.prompt}</p>
                  <div className="blind-choices">
                    {activeQuiz.choices.map((c) => {
                      const picked = selectedChoice === c.id;
                      const isRight = c.id === activeQuiz.hiddenScenario;
                      return (
                        <button
                          key={c.id}
                          type="button"
                          className={`blind-choice-btn ${
                            picked ? (isRight ? 'is-correct' : 'is-wrong') : ''
                          }`}
                          onClick={() => setSelectedChoice(c.id)}
                        >
                          {c.label}
                        </button>
                      );
                    })}
                  </div>
                  {selectedChoice !== null && (
                    <p className={`blind-feedback ${quizIsCorrect ? 'text-ok' : 'text-danger'}`}>
                      {quizIsCorrect ? <CheckCircle2 size={14} /> : <XCircle size={14} />}{' '}
                      {quizIsCorrect
                        ? '判讀正確！這套排查邏輯已標記完成挑戰，真正遇到線上手忙腳亂時也能 10 秒抓出根因。'
                        : '再看一次四條軌跡與 Preemptions 累計值：先排除 KV 沒滿卻誤調 VRAM 的選項！'}
                    </p>
                  )}
                </div>
              ) : (
                <p className="blind-hint">
                  點選上方「考題 #1 / #2 / #3」隱藏目前故障標籤，測試自己能不能只看 4 條監控波形選出正確根因！
                </p>
              )}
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
          finalCtaLabel="完成導覽，進入自由實驗與盲測"
        />
      ) : (
        <GuidedReadingPane
          instrument={instrument}
          completedExperimentIds={completedIds}
          calibrationPanel={
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 4 }}>
              <ColabRecipeBox instrument="metrics-diagnostics" />
            </div>
          }
        />
      )}
    </>
  );
}
