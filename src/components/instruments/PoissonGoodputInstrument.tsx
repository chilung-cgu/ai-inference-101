import { useEffect, useMemo, useState } from 'react';
import { Activity } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import { simulateQueueingGoodput } from '../../physics/queueingGoodput';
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

const TRAFFIC_CA_OPTIONS = [
  { value: '0', label: '均勻到達 (Ca^2=0)' },
  { value: '1', label: 'Poisson 到達 (Ca^2=1)' },
  { value: '2.5', label: '突發暴衝 (Ca^2=2.5)' },
] as const;

export function PoissonGoodputInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: Props) {
  const [mode, setMode] = useState<'guided' | 'sandbox'>('guided');
  const [stepIndex, setStepIndex] = useState(0);

  const [arrivalRate, setArrivalRate] = useState(7.5);
  const [serviceCap, setServiceCap] = useState(12.0);
  const [cvSquared, setCvSquared] = useState(1.0);
  const [ttftSloMs, setTtftSloMs] = useState(500);
  const [closedConcurrency, setClosedConcurrency] = useState(8);

  const sim = useMemo(
    () =>
      simulateQueueingGoodput({
        arrivalRateRps: arrivalRate,
        serviceCapacityRps: serviceCap,
        cvSquared,
        ttftSloMs,
        tpotSloMs: 50,
        avgOutputTokens: 256,
        closedLoopConcurrency: closedConcurrency,
      }),
    [arrivalRate, serviceCap, cvSquared, ttftSloMs, closedConcurrency],
  );

  useEffect(() => {
    if (sim.rho >= 0.9 && sim.goodputRps < sim.rawThroughputRps * 0.5) {
      onMarkCompleted('goodput-collapse');
    }
    if (cvSquared >= 2.0 && sim.ttftTrueP95Ms > sim.ttftOmittedP95Ms * 1.5) {
      onMarkCompleted('goodput-burst-omission');
    }
  }, [sim.rho, sim.goodputRps, sim.rawThroughputRps, cvSquared, sim.ttftTrueP95Ms, sim.ttftOmittedP95Ms, onMarkCompleted]);

  const showOmittedKpi = mode === 'sandbox' || stepIndex >= 2;
  const showLittlesKpi = mode === 'sandbox' || stepIndex >= 3;
  const visibleKpiCount = 2 + (showOmittedKpi ? 1 : 0) + (showLittlesKpi ? 1 : 0);
  const kpiColClass =
    visibleKpiCount === 2 ? ' two-col' : visibleKpiCount === 3 ? ' three-col' : '';

  const chartW = 580;
  const chartH = 215;
  const padL = 48;
  const padR = 18;
  const padT = 20;
  const padB = 34;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const maxLambda = serviceCap * 1.3;
  const maxYThroughput = serviceCap * 1.15;
  const xForLambda = (l: number) => padL + (Math.min(maxLambda, l) / maxLambda) * plotW;
  const yForRps = (r: number) => padT + plotH - (Math.min(maxYThroughput, r) / maxYThroughput) * plotH;

  const maxLatDisplay = Math.max(ttftSloMs * 2.5, 2500);
  const yForLat = (ms: number) => padT + plotH - (Math.min(maxLatDisplay, ms) / maxLatDisplay) * plotH;

  const rawPath = sim.curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xForLambda(p.arrivalRateRps).toFixed(1)} ${yForRps(p.rawThroughputRps).toFixed(1)}`)
    .join(' ');
  const goodputPath = sim.curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xForLambda(p.arrivalRateRps).toFixed(1)} ${yForRps(p.goodputRps).toFixed(1)}`)
    .join(' ');

  const trueLatPath = sim.curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xForLambda(p.arrivalRateRps).toFixed(1)} ${yForLat(p.ttftTrueP95Ms).toFixed(1)}`)
    .join(' ');
  const omittedLatPath = sim.curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xForLambda(p.arrivalRateRps).toFixed(1)} ${yForLat(p.ttftOmittedP95Ms).toFixed(1)}`)
    .join(' ');

  const stepConfigs = useMemo(() => {
    const step0Done = arrivalRate >= 9;
    const step1Done = sim.rho >= 0.9;
    const step2Done = cvSquared >= 2.0;
    const step3Done = serviceCap !== 12;

    const waitDesc =
      sim.queueWaitMs !== null
        ? `平均穩態排隊等待 ${sim.queueWaitMs.toFixed(0)} ms，真實 P95 TTFT 已來到 ${sim.ttftTrueP95Ms.toFixed(0)} ms`
        : `已超載無穩態（lambda >= mu），30s 暫態 P95 TTFT 發散超過 ${sim.ttftTrueP95Ms.toFixed(0)} ms`;

    const littlesDesc =
      sim.littlesLawConcurrency !== null && sim.queueWaitMs !== null
        ? `在到達率 ${arrivalRate.toFixed(1)} req/s 與平均總停留時間 ${((sim.queueWaitMs + sim.meanServiceTimeMs) / 1000).toFixed(2)} s 下，系統穩態平均累積 L = ${sim.littlesLawConcurrency.toFixed(1)} 筆並發請求。`
        : `目前到達率 ${arrivalRate.toFixed(1)} >= 服務容量 ${serviceCap.toFixed(0)} req/s，系統沒有穩態（佇列持續淨增長 +${sim.backlogGrowthRps.toFixed(1)} req/s），Little’s Law 必須在 lambda < mu 才有有限均值！`;

    return [
      {
        title: '步驟 1／4：為什麼到達率才 80%，排隊就開始悄悄積水？',
        narrative: (
          <p>
            就算平均到達率 <span className="mono-num">lambda</span> 還沒達到系統上限{' '}
            <span className="mono-num">mu = {serviceCap.toFixed(0)} req/s</span>，
            真實使用者不是軍人齊步走，而是隨機 <strong>Poisson（Ca^2 = 1）</strong> 湧入：
            只要幾秒鐘連續來幾筆，前面還沒消化完就得開始排隊。
          </p>
        ),
        actionPrompt: '把「到達率 (lambda)」推到 >= 9 req/s，看紅色排隊曲線如何開始抬頭！',
        actionDone: step0Done,
        liveFeedback: `目前利用率 rho = ${(sim.rho * 100).toFixed(0)}%（${arrivalRate.toFixed(1)} / ${serviceCap.toFixed(0)} req/s）：${waitDesc}。`,
        control: (
          <LabSlider
            id="pg-guided-lambda"
            label="到達率 lambda (req/s)"
            value={arrivalRate}
            min={1}
            max={serviceCap * 1.25}
            step={0.5}
            unit="req/s"
            onChange={setArrivalRate}
          />
        ),
      },
      {
        title: '步驟 2／4：吞吐還在天花板，Goodput 卻雪崩歸零的瞬間',
        narrative: (
          <p>
            注意看上方第一張圖：超過膝蓋轉折點（約 <span className="mono-num">{sim.kneeRps.toFixed(1)} req/s</span>）後，
            藍色「總吞吐（Raw Throughput）」看起來依然硬挺，但因全員排隊超時（超過 {ttftSloMs} ms SLO），
            橘色真正及格的 <GlossaryTerm id="goodput">Goodput</GlossaryTerm> 直接跌回零！
          </p>
        ),
        actionPrompt: '把 lambda 推到讓 rho >= 0.90（約 >= 11 req/s），親眼看橘線與藍線徹底分道揚鑣。',
        actionDone: step1Done,
        liveFeedback: `目前 Raw 吞吐 = ${sim.rawThroughputRps.toFixed(1)} req/s，但 SLO 合格率僅 ${sim.sloPassRatePct.toFixed(0)}%，因此真正有用的 Goodput 只剩 ${sim.goodputRps.toFixed(1)} req/s！`,
        control: (
          <div className="guided-controls-stack">
            <LabSlider
              id="pg-guided-lambda2"
              label="到達率 lambda (推高看雪崩)"
              value={arrivalRate}
              min={2}
              max={serviceCap * 1.25}
              step={0.5}
              unit="req/s"
              onChange={setArrivalRate}
            />
            <LabSlider
              id="pg-guided-slo"
              label="TTFT 服務及格線 (SLO)"
              value={ttftSloMs}
              min={250}
              max={1200}
              step={50}
              unit="ms"
              onChange={setTtftSloMs}
            />
          </div>
        ),
      },
      {
        title: '步驟 3／4：Coordinated Omission — 為什麼閉環壓測總是報喜不報憂？',
        narrative: (
          <p>
            第二張圖的綠色虛線就是惡名昭彰的 <GlossaryTerm id="coordinated-omission">Coordinated Omission</GlossaryTerm>：
            固定 {closedConcurrency} 條 Thread 的壓測工具等上一筆回傳才發下一筆，伺服器一卡它就自己放慢手腳，
            漏記所有在門外苦等的時間，做出「延遲完美穩在幾百毫秒」的假報告。
          </p>
        ),
        actionPrompt: '切換「到達間隔變異 Ca^2」為突發暴衝 (2.5)，比較紅色真曲線與綠色假安全線的落差！',
        actionDone: step2Done,
        liveFeedback: `以 Kingman G/G/1（Ca^2=${cvSquared}、Cs^2=1）計算，真實 Open-loop P95 TTFT 高達 ${sim.ttftTrueP95Ms.toFixed(0)} ms，但 Closed-loop 測法只回報 ${sim.ttftOmittedP95Ms.toFixed(0)} ms（嚴重低估 ${(sim.ttftTrueP95Ms - sim.ttftOmittedP95Ms).toFixed(0)} ms）！`,
        control: (
          <SegmentedControl
            label="到達間隔變異 Ca^2（G/G/1 固定 Cs^2=1）"
            value={String(cvSquared)}
            options={[...TRAFFIC_CA_OPTIONS]}
            onChange={(v) => setCvSquared(Number(v))}
          />
        ),
      },
      {
        title: '步驟 4／4：Little’s Law — 用 L = lambda * W 預警顯存跟著爆（且只在 lambda < mu 有穩態）',
        narrative: (
          <p>
            排隊塞車不只害體驗超時：根據 <GlossaryTerm id="littles-law">Little’s Law（L = lambda * W）</GlossaryTerm>，
            只要總停留時間 W 因排隊膨脹 5 倍，系統內同時積壓在途的請求數 L 也會瞬間暴增 5 倍；而一旦 lambda &gt;= mu，佇列將無限累加而「無穩態」。
          </p>
        ),
        actionPrompt: '調整下方「GPU 服務上限容量 mu」，觀察穩態 L 與超載「無穩態」的臨界切換。',
        actionDone: step3Done,
        liveFeedback: littlesDesc,
        control: (
          <LabSlider
            id="pg-guided-cap"
            label="GPU 服務上限容量 mu (req/s)"
            value={serviceCap}
            min={6}
            max={24}
            step={1}
            unit="req/s"
            onChange={setServiceCap}
          />
        ),
      },
    ];
  }, [sim, arrivalRate, serviceCap, ttftSloMs, closedConcurrency, cvSquared]);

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
            rho = {(sim.rho * 100).toFixed(0)}% · Knee ≈ {sim.kneeRps.toFixed(1)} req/s
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <Activity size={14} />
                06 · Goodput 懸崖 &amp; Coordinated Omission 對照
              </span>
              <span
                className={`status-badge ${!sim.hasSteadyState || sim.sloPassRatePct < 50 ? 'alert' : sim.rho >= 0.8 ? 'memory' : 'balanced'} mono-num`}
              >
                {sim.hasSteadyState ? `Goodput ${sim.goodputRps.toFixed(1)} req/s` : '超載無穩態 · Goodput 0'}
              </span>
            </div>

            {/* Chart 1: Raw Throughput vs Goodput */}
            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="telemetry-svg"
              role="img"
              aria-label="Raw Throughput 與 Goodput 對照曲線"
            >
              <text x={padL} y={13} className="chart-subtitle">
                1. 總吞吐（藍虛線）vs 真正合乎 SLO 的 Goodput（橘實線）
              </text>
              <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} className="axis-line" />
              <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} className="axis-line" />

              <line
                x1={xForLambda(sim.kneeRps)}
                y1={padT}
                x2={xForLambda(sim.kneeRps)}
                y2={padT + plotH}
                className="knee-line"
              />
              <text x={xForLambda(sim.kneeRps) + 4} y={padT + 12} className="knee-label mono-num">
                SLA Knee {sim.kneeRps.toFixed(1)}
              </text>

              <path d={rawPath} className="curve-raw-rps" />
              <path d={goodputPath} className="curve-goodput-rps" />

              <circle cx={xForLambda(arrivalRate)} cy={yForRps(sim.rawThroughputRps)} r={5} className="dot-raw" />
              <circle cx={xForLambda(arrivalRate)} cy={yForRps(sim.goodputRps)} r={6} className="dot-goodput" />

              <text x={padL + plotW / 2} y={chartH - 8} textAnchor="middle" className="axis-label">
                請求到達率 lambda (req/s)
              </text>
              <text x={8} y={padT + 12} className="axis-label">RPS</text>
            </svg>

            {/* Chart 2: True Open-Loop P95 vs Omitted Closed-Loop */}
            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="telemetry-svg"
              role="img"
              aria-label="Open-loop 真 P95 與 Closed-loop 假安全對照"
            >
              <text x={padL} y={13} className="chart-subtitle">
                2. 真實 Open-Loop P95 TTFT（紅實線）vs Closed-Loop 漏計假線（綠虛線）
              </text>
              <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} className="axis-line" />
              <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} className="axis-line" />

              <line
                x1={padL}
                y1={yForLat(ttftSloMs)}
                x2={padL + plotW}
                y2={yForLat(ttftSloMs)}
                className="slo-limit-line"
              />
              <text x={padL + 6} y={yForLat(ttftSloMs) - 5} className="slo-label mono-num">
                TTFT SLO = {ttftSloMs} ms
              </text>

              <path d={omittedLatPath} className="curve-omitted-lat" />
              <path d={trueLatPath} className="curve-true-lat" />

              <circle cx={xForLambda(arrivalRate)} cy={yForLat(sim.ttftOmittedP95Ms)} r={5} className="dot-omitted" />
              <circle cx={xForLambda(arrivalRate)} cy={yForLat(sim.ttftTrueP95Ms)} r={6} className="dot-true-lat" />

              <text x={padL + plotW / 2} y={chartH - 8} textAnchor="middle" className="axis-label">
                請求到達率 lambda (req/s)
              </text>
              <text x={8} y={padT + 12} className="axis-label">ms</text>
            </svg>

            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">Goodput (合格吞吐)</span>
                <span className={`kpi-value mono-num ${sim.sloPassRatePct < 50 ? 'text-danger' : 'text-ok'}`}>
                  {sim.goodputRps.toFixed(1)} req/s
                </span>
                <span className="kpi-sub mono-num">
                  Raw {sim.rawThroughputRps.toFixed(1)} · 合格 {sim.sloPassRatePct.toFixed(0)}%
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">真實 P95 TTFT</span>
                <span className={`kpi-value mono-num ${sim.ttftTrueP95Ms > ttftSloMs || !sim.hasSteadyState ? 'text-danger' : 'text-ok'}`}>
                  {sim.hasSteadyState
                    ? `${sim.ttftTrueP95Ms.toFixed(0)} ms`
                    : `> ${sim.ttftTrueP95Ms.toFixed(0)} ms`}
                </span>
                <span className="kpi-sub mono-num">
                  {sim.queueWaitMs !== null
                    ? `穩態排隊 ${sim.queueWaitMs.toFixed(0)} ms`
                    : '30s 持續超載暫態推估'}
                </span>
              </div>
              {showOmittedKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">Closed-loop 假報告</span>
                  <span className="kpi-value mono-num">{sim.ttftOmittedP95Ms.toFixed(0)} ms</span>
                  <span className="kpi-sub mono-num">少測 {(sim.ttftTrueP95Ms - sim.ttftOmittedP95Ms).toFixed(0)} ms</span>
                </div>
              )}
              {showLittlesKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">Little’s Law (L = lambda*W)</span>
                  <span className={`kpi-value mono-num ${sim.hasSteadyState ? '' : 'text-danger'}`}>
                    {sim.littlesLawConcurrency !== null
                      ? `${sim.littlesLawConcurrency.toFixed(1)} req`
                      : '無穩態'}
                  </span>
                  <span className="kpi-sub mono-num">
                    {sim.hasSteadyState
                      ? '穩態在途平均請求數'
                      : sim.backlogGrowthRps > 0
                        ? `佇列每秒淨增 +${sim.backlogGrowthRps.toFixed(1)} req`
                        : '逼近發散 (rho >= 98%)'}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>

        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="Goodput 實驗控制">
            <div className="preset-grid">
              <SegmentedControl
                label="到達間隔變異 Ca^2（Kingman G/G/1，固定服務變異 Cs^2=1）"
                value={String(cvSquared)}
                options={[...TRAFFIC_CA_OPTIONS]}
                onChange={(v) => setCvSquared(Number(v))}
              />
            </div>
            <div className="slider-grid">
              <LabSlider
                id="pg-lambda"
                label="到達率 lambda (req/s)"
                value={arrivalRate}
                min={0.5}
                max={serviceCap * 1.25}
                step={0.5}
                unit="req/s"
                onChange={setArrivalRate}
              />
              <LabSlider
                id="pg-mu"
                label="系統極限容量 mu (req/s)"
                value={serviceCap}
                min={6}
                max={24}
                step={1}
                unit="req/s"
                onChange={setServiceCap}
              />
              <LabSlider
                id="pg-slo"
                label="TTFT SLO 及格線"
                value={ttftSloMs}
                min={200}
                max={1500}
                step={50}
                unit="ms"
                onChange={setTtftSloMs}
              />
              <LabSlider
                id="pg-closed"
                label="Closed-loop 壓測併發執行緒數"
                value={closedConcurrency}
                min={1}
                max={32}
                step={1}
                unit="threads"
                onChange={setClosedConcurrency}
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
              <ColabRecipeBox instrument="poisson-goodput" />
            </div>
          }
        />
      )}
    </>
  );
}
