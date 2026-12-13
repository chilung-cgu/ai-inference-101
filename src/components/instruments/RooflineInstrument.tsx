import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Gauge, MoveHorizontal, Sparkles } from 'lucide-react';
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
  attainableRooflineTflops,
  batchSizeFromTargetAI,
  evaluateMeasuredHardwareRoof,
  evaluateRooflineCalibration,
  simulateRoofline,
} from '../../physics/roofline';
import {
  ROOFLINE_BOUNDS,
  aiToX,
  resolveLabelPositions,
  tflopsToY,
  xToAi,
  type LabelBoxInput,
} from '../../physics/rooflineGeometry';
import { GlossaryTerm } from '../controls/GlossaryTerm';
import { LabSlider } from '../controls/LabSlider';
import { ModeSwitchBar, type InstrumentMode } from '../controls/ModeSwitchBar';
import { SegmentedControl } from '../controls/SegmentedControl';
import { ColabRecipeBox } from '../panels/ColabRecipeBox';
import { GuidedReadingPane } from '../panels/GuidedReadingPane';
import { GuidedStoryCard } from '../panels/GuidedStoryCard';

const RF_CAL_STORAGE_KEY = 'ai_inf_101_rf_cal_v2';

type RfCalMode = 'hw-roof' | 'vllm-point';

interface StoredRfCal {
  enabled: boolean;
  calMode: RfCalMode;
  measuredBwGBs: number;
  measuredPeakTflops: number;
  hwLabel: string;
  tokPerSec: number;
  batchSize: number;
  label: string;
}

const DEFAULT_RF_CAL: StoredRfCal = {
  enabled: false,
  calMode: 'hw-roof',
  measuredBwGBs: 247.7,
  measuredPeakTflops: 58.4,
  hwLabel: '實測 L4 (512 MiB 探針)',
  tokPerSec: 861.15,
  batchSize: 4,
  label: 'llama.cpp · T4 · C=4 · 861.15 tok/s',
};

function loadStoredRfCal(): StoredRfCal {
  try {
    const raw = window.localStorage.getItem(RF_CAL_STORAGE_KEY);
    if (!raw) return DEFAULT_RF_CAL;
    const parsed = JSON.parse(raw) as Partial<StoredRfCal>;
    return {
      enabled: Boolean(parsed.enabled),
      calMode: parsed.calMode === 'vllm-point' ? 'vllm-point' : 'hw-roof',
      measuredBwGBs:
        typeof parsed.measuredBwGBs === 'number' && parsed.measuredBwGBs > 0
          ? parsed.measuredBwGBs
          : DEFAULT_RF_CAL.measuredBwGBs,
      measuredPeakTflops:
        typeof parsed.measuredPeakTflops === 'number' && parsed.measuredPeakTflops > 0
          ? parsed.measuredPeakTflops
          : DEFAULT_RF_CAL.measuredPeakTflops,
      hwLabel: typeof parsed.hwLabel === 'string' && parsed.hwLabel ? parsed.hwLabel : DEFAULT_RF_CAL.hwLabel,
      tokPerSec: typeof parsed.tokPerSec === 'number' && parsed.tokPerSec > 0 ? parsed.tokPerSec : 861.15,
      batchSize: typeof parsed.batchSize === 'number' && parsed.batchSize >= 1 ? parsed.batchSize : 4,
      label: typeof parsed.label === 'string' && parsed.label ? parsed.label : DEFAULT_RF_CAL.label,
    };
  } catch {
    return DEFAULT_RF_CAL;
  }
}

const AI_TICKS = [0.5, 1, 4, 16, 64, 256, 1024, 4096];
const TFLOPS_TICKS = [0.1, 1, 10, 100, 1000];

function buildCurvePolyline(peakTflops: number, memBandwidthGBs: number): string {
  const b = ROOFLINE_BOUNDS;
  const ridge = (peakTflops * 1000) / memBandwidthGBs;
  const samples = [b.minAi, Math.min(b.maxAi, Math.max(b.minAi, ridge)), b.maxAi];
  return samples
    .map((ai) => {
      const x = aiToX(ai);
      const y = tflopsToY(attainableRooflineTflops(ai, peakTflops, memBandwidthGBs));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

/**
 * Memory-slope-only polyline for Guided Step 0 before Compute Roof is revealed.
 */
function buildMemorySlopePolyline(memBandwidthGBs: number): string {
  const b = ROOFLINE_BOUNDS;
  const maxAiBeforeTop = Math.min(b.maxAi, (b.maxTflops * 1000) / memBandwidthGBs);
  const samples = [b.minAi, maxAiBeforeTop];
  return samples
    .map((ai) => {
      const x = aiToX(ai);
      const y = tflopsToY((ai * memBandwidthGBs) / 1000);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

interface RooflineInstrumentProps {
  instrument: InstrumentSpec;
  completedIds: Record<string, boolean>;
  guidedCompleted: boolean;
  onCompleteGuided: () => void;
  onMarkCompleted: (experimentId: string) => void;
}

export function RooflineInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: RooflineInstrumentProps) {
  const [mode, setMode] = useState<InstrumentMode>(() => (guidedCompleted ? 'sandbox' : 'guided'));
  const [guidedStep, setGuidedStep] = useState<number>(0);
  const [hasSwitchedGpuStep0, setHasSwitchedGpuStep0] = useState<boolean>(false);

  const [gpuId, setGpuId] = useState<GpuId>('l4');
  const [compareGpuId, setCompareGpuId] = useState<GpuId | 'none'>('none');
  const [modelId, setModelId] = useState<ModelId>('llama3-8b');
  const [precisionId, setPrecisionId] = useState<PrecisionId>('bf16');
  const [batchSize, setBatchSize] = useState<number>(1);
  const [contextLen, setContextLen] = useState<number>(1024);
  const [promptLen, setPromptLen] = useState<number>(512);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [cal, setCal] = useState<StoredRfCal>(loadStoredRfCal);

  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(RF_CAL_STORAGE_KEY, JSON.stringify(cal));
    } catch {
      // Ignore storage quota errors
    }
  }, [cal]);

  const sim = useMemo(
    () =>
      simulateRoofline({
        gpuId,
        compareGpuId: compareGpuId === 'none' ? null : compareGpuId,
        modelId,
        precisionId,
        batchSize,
        contextLen,
        promptLen,
      }),
    [gpuId, compareGpuId, modelId, precisionId, batchSize, contextLen, promptLen],
  );

  useEffect(() => {
    if (gpuId === 'l4' && batchSize >= 256) {
      onMarkCompleted('rf-push-batch');
    }
    if (batchSize >= 128 && contextLen >= 8192) {
      onMarkCompleted('rf-long-context-pullback');
    }
  }, [gpuId, batchSize, contextLen, onMarkCompleted]);

  const calEval = useMemo(() => {
    if (!cal.enabled || mode !== 'sandbox' || cal.calMode !== 'vllm-point') return null;
    return evaluateRooflineCalibration(
      {
        gpuId,
        compareGpuId: compareGpuId === 'none' ? null : compareGpuId,
        modelId,
        precisionId,
        contextLen,
        promptLen,
      },
      cal.tokPerSec,
      cal.batchSize,
    );
  }, [cal, mode, gpuId, compareGpuId, modelId, precisionId, contextLen, promptLen]);

  const hwRoofEval = useMemo(() => {
    if (!cal.enabled || mode !== 'sandbox' || cal.calMode !== 'hw-roof') return null;
    return evaluateMeasuredHardwareRoof(
      sim.primaryCurve,
      cal.measuredBwGBs,
      cal.measuredPeakTflops,
    );
  }, [cal, mode, sim.primaryCurve]);

  // Progressive SVG Layer Flags
  const showComputeRoof = mode === 'sandbox' || guidedStep >= 1;
  const showRidgeAndPrefill = mode === 'sandbox' || guidedStep >= 1;
  const allowDragDecode = mode === 'sandbox' || guidedStep >= 2;
  const showUtilMeters = mode === 'sandbox' || guidedStep >= 2;
  const showTrafficSplit = mode === 'sandbox' || guidedStep >= 3;
  const showRidgeKpi = mode === 'sandbox' || guidedStep >= 1;
  const showThroughputKpi = mode === 'sandbox' || guidedStep >= 2;
  const kpiColClass = showThroughputKpi ? '' : showRidgeKpi ? ' three-col' : ' two-col';

  const goToStep = (nextIdx: number) => {
    // Entering Step 3 (Context Length pullback) at B=1 hides the effect; auto-bump to 256 if < 128.
    if (nextIdx === 3 && batchSize < 128) {
      setBatchSize(256);
    }
    setGuidedStep(nextIdx);
  };

  const updateBatchFromPointer = (clientX: number) => {
    if (!allowDragDecode) return;
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((clientX - rect.left) / rect.width) * ROOFLINE_BOUNDS.width;
    const targetAI = xToAi(svgX);
    const nextBatch = batchSizeFromTargetAI(modelId, precisionId, contextLen, targetAI);
    setBatchSize(nextBatch);
  };

  const b = ROOFLINE_BOUNDS;
  const ridgeX = aiToX(sim.primaryCurve.ridgePoint);
  const ridgeY = tflopsToY(sim.primaryCurve.peakTflops);
  const decodeX = aiToX(sim.decodePoint.ai);
  const decodeY = tflopsToY(sim.decodePoint.attainableTflops);
  const prefillX = aiToX(sim.prefillPoint.ai);
  const prefillY = tflopsToY(sim.prefillPoint.attainableTflops);

  const calX = calEval ? aiToX(calEval.aiAtMeasuredBatch) : 0;
  const calY = calEval ? tflopsToY(calEval.achievedTflops) : 0;
  const calCeilY = calEval ? tflopsToY(calEval.ceilingTflops) : 0;

  const hwRidgeX = hwRoofEval ? aiToX(hwRoofEval.measuredRidgePoint) : 0;
  const hwRidgeY = hwRoofEval ? tflopsToY(hwRoofEval.measuredPeakTflops) : 0;

  const resolvedLabels = useMemo(() => {
    const boxes: LabelBoxInput[] = [
      {
        id: 'decode',
        anchorX: decodeX,
        anchorY: decodeY,
        width: 124,
        height: 22,
        preferBelow: true,
      },
    ];
    if (showRidgeAndPrefill) {
      boxes.unshift({
        id: 'ridge',
        anchorX: ridgeX,
        anchorY: ridgeY,
        width: 118,
        height: 22,
        preferBelow: false,
      });
      boxes.push({
        id: 'prefill',
        anchorX: prefillX,
        anchorY: prefillY,
        width: 112,
        height: 22,
        preferBelow: true,
      });
    }
    if (calEval) {
      boxes.push({
        id: 'cal',
        anchorX: calX,
        anchorY: calY,
        width: 118,
        height: 22,
        preferBelow: true,
      });
    }
    if (hwRoofEval) {
      boxes.push({
        id: 'hw-roof',
        anchorX: hwRidgeX,
        anchorY: hwRidgeY,
        width: 126,
        height: 22,
        preferBelow: true,
      });
    }
    return resolveLabelPositions(boxes, b);
  }, [
    showRidgeAndPrefill,
    ridgeX,
    ridgeY,
    decodeX,
    decodeY,
    prefillX,
    prefillY,
    calEval,
    calX,
    calY,
    hwRoofEval,
    hwRidgeX,
    hwRidgeY,
    b,
  ]);

  const labelMap = Object.fromEntries(resolvedLabels.map((item) => [item.id, item]));
  const gpuSpec = getGpuSpec(gpuId);
  const modelSpec = getModelSpec(modelId);

  const regimeText =
    sim.decodePoint.regime === 'memory-bound'
      ? '記憶體頻寬受限 (Memory-Bound)'
      : sim.decodePoint.regime === 'ridge-zone'
        ? '轉折平衡區 (Ridge Zone)'
        : '算力屋頂區 (Compute-Bound)';
  const regimeBadgeClass =
    sim.decodePoint.regime === 'memory-bound'
      ? 'memory'
      : sim.decodePoint.regime === 'ridge-zone'
        ? 'balanced'
        : 'compute';

  const renderGuidedCard = () => {
    if (guidedStep === 0) {
      return (
        <GuidedStoryCard
          stepIndex={0}
          totalSteps={4}
          stepTitle="先看斜坡：記憶體頻寬的物理天花板"
          narrative={
            <>
              這張是 <GlossaryTerm id="log-log">雙對數座標</GlossaryTerm> 圖：橘色斜坡代表 GPU 的「記憶體頻寬上限」。單筆 Decode（橘點）的{' '}
              <GlossaryTerm id="ai">算術強度</GlossaryTerm> 只有約 1，所以它被壓在左下角斜坡上，遠低於規格表的{' '}
              <GlossaryTerm id="flops">TFLOPS</GlossaryTerm> 峰值。
            </>
          }
          actionPrompt="試著把主戰 GPU 從 L4 (300 GB/s) 切換到 H100 (3,350 GB/s)，看整條頻寬斜坡怎麼移動。"
          actionDone={hasSwitchedGpuStep0 || gpuId !== 'l4'}
          liveFeedback={`目前選用 ${sim.primaryCurve.shortName}（頻寬 ${sim.primaryCurve.memBandwidthGBs} GB/s），Decode B=${batchSize} 可達算力為 ${sim.decodePoint.attainableTflops.toFixed(2)} TFLOPS——頻寬越寬，斜坡就越高！`}
          stepControl={
            <SegmentedControl
              label="主戰 GPU 規格（比較頻寬斜坡）"
              value={gpuId}
              options={[
                { value: 'l4', label: 'L4 (300 GB/s)' },
                { value: 'h100', label: 'H100 (3,350 GB/s)' },
              ]}
              onChange={(next) => {
                setGpuId(next);
                setHasSwitchedGpuStep0(true);
              }}
            />
          }
          onSelectStep={goToStep}
          onPrev={() => goToStep(0)}
          onNext={() => goToStep(1)}
        />
      );
    }

    if (guidedStep === 1) {
      const compareText = sim.compareCurve
        ? sim.compareCurve.ridgePoint < sim.primaryCurve.ridgePoint
          ? `對照卡 ${sim.compareCurve.shortName} 的 Ridge Point 是 ${sim.compareCurve.ridgePoint.toFixed(0)}，比主戰卡 ${sim.primaryCurve.shortName}（${sim.primaryCurve.ridgePoint.toFixed(0)}）更低，代表它更快撞上算力平頂！`
          : `對照卡 ${sim.compareCurve.shortName} 的 Ridge Point 是 ${sim.compareCurve.ridgePoint.toFixed(0)}，高於主戰卡 ${sim.primaryCurve.shortName}（${sim.primaryCurve.ridgePoint.toFixed(0)}），需要更大批次才會進入算力區。`
        : '請打開一張虛線對照卡比較兩張 GPU 的 Ridge Point。';

      return (
        <GuidedStoryCard
          stepIndex={1}
          totalSteps={4}
          stepTitle="加上平頂屋頂：Ridge Point 與 Prefill 的位置"
          narrative={
            <>
              斜坡往上爬到某個高度，就會撞到這張卡的「算力平頂（Tensor Core 峰值）」，交會的轉折點就是{' '}
              <GlossaryTerm id="ridge">Ridge Point</GlossaryTerm>。注意右邊藍色 <strong>Prefill 點</strong>天生就在算力平頂上！
            </>
          }
          actionPrompt="在下方打開一張「虛線對照卡」（例如對照 H100、A100 或 T4），比較兩張卡的 Ridge Point 位置。"
          actionDone={compareGpuId !== 'none'}
          liveFeedback={compareText}
          stepControl={
            <SegmentedControl
              label="虛線對照卡"
              value={compareGpuId}
              options={[
                { value: 'none', label: '無對照' },
                ...GPU_PRESETS.filter((g) => g.id !== gpuId).map((g) => ({
                  value: g.id,
                  label: g.shortName.replace(' ★', ''),
                })),
              ]}
              onChange={setCompareGpuId}
            />
          }
          onSelectStep={goToStep}
          onPrev={() => goToStep(0)}
          onNext={() => goToStep(2)}
        />
      );
    }

    if (guidedStep === 2) {
      return (
        <GuidedStoryCard
          stepIndex={2}
          totalSteps={4}
          stepTitle="把橘色 Decode 點往右拉：Batch Size 的魔力"
          narrative={
            <>
              如果同時讓多位使用者一起 Decode（拉高 <GlossaryTerm id="batch-size">Batch Size</GlossaryTerm>），GPU 只要搬一次權重就能算出所有人的下一個字——這正是{' '}
              <GlossaryTerm id="continuous-batching">Continuous Batching</GlossaryTerm> 提升總吞吐量的核心原理。
            </>
          }
          actionPrompt="直接抓圖上的橘色 Decode 圓點往右拖，或用下方滑桿把 Batch Size 拉到 64 以上。"
          actionDone={batchSize >= 64}
          liveFeedback={`目前 Batch=${batchSize} 時，算術強度來到 ${sim.decodePoint.ai.toFixed(1)} FLOPs/Byte，整批總吞吐衝上 ${sim.decodePoint.throughputTokPerSec.toFixed(0)} tok/s！`}
          stepControl={
            <LabSlider
              id="rf-guided-batch"
              label="併發 Batch Size (B)"
              value={batchSize}
              min={1}
              max={1024}
              scale="log2"
              unit="reqs"
              onChange={setBatchSize}
            />
          }
          onSelectStep={goToStep}
          onPrev={() => goToStep(1)}
          onNext={() => goToStep(3)}
        />
      );
    }

    const oomBridge = !sim.fitsInVram
      ? ` 順便注意上方紅燈：這組設定總共需要 ${sim.totalVramGiB.toFixed(1)} GiB，已超過單卡 ${sim.usableVramGiB} GiB 上限（OOM）——這正是下一台「03 KV Cache 水位儀」要帶你精算的關鍵！`
      : '';

    return (
      <GuidedStoryCard
        stepIndex={3}
        totalSteps={4}
        stepTitle="高階陷阱：長 Context 如何把大 Batch 拉回頻寬牆"
        narrative={
          <>
            即使把 Batch 拉到 256，只要 <GlossaryTerm id="prompt-vs-context">Context 長度</GlossaryTerm> 越來越長，每筆請求還是得把自己的全部{' '}
            <GlossaryTerm id="kv-cache">KV Cache</GlossaryTerm> 搬出來算一遍——這塊資料量會把高 Batch 再度拉回左側頻寬區！
          </>
        }
        actionPrompt="把 Context 長度拉到 8,192 tokens 以上，觀察下方的「KV Read 搬運佔比條」與橘點動向。"
        actionDone={contextLen >= 8192 && batchSize >= 128}
        liveFeedback={`KV Read 搬運佔比已達 ${sim.decodePoint.kvTrafficSharePct.toFixed(0)}%，Decode 算術強度被壓在 ${sim.decodePoint.ai.toFixed(1)} FLOPs/Byte。${oomBridge}`}
        stepControl={
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <LabSlider
              id="rf-guided-context"
              label="Context 長度 (S)"
              value={contextLen}
              min={128}
              max={16384}
              scale="log2"
              unit="tokens"
              onChange={setContextLen}
            />
            {batchSize < 128 && (
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setBatchSize(256)}
              >
                一鍵設為 Batch = 256 方便觀察
              </button>
            )}
          </div>
        }
        onSelectStep={goToStep}
        onPrev={() => goToStep(2)}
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
                <Gauge size={14} />
                02 · {gpuSpec.shortName} Roofline ({modelSpec.shortName})
              </span>
              {!sim.fitsInVram ? (
                <span className="status-badge alert">
                  <AlertTriangle size={13} />
                  VRAM 超載 ({sim.totalVramGiB.toFixed(1)} / {sim.usableVramGiB} GiB)
                </span>
              ) : (
                <span className={`status-badge ${regimeBadgeClass}`}>{regimeText}</span>
              )}
            </div>

            {/* Interactive Log-Log Roofline Plot */}
            <div style={{ position: 'relative' }}>
              <svg
                ref={svgRef}
                viewBox={`0 0 ${b.width} ${b.height}`}
                style={{
                  width: '100%',
                  height: 'auto',
                  maxHeight: '340px',
                  display: 'block',
                  background: 'var(--bg-surface)',
                  borderRadius: 12,
                  border: '1px solid var(--border-subtle)',
                  touchAction: isDragging ? 'none' : 'pan-y',
                  userSelect: 'none',
                }}
                role="img"
                aria-label="GPU Roofline 雙對數互動圖，可拖曳橘色 Decode 工作點"
                onPointerMove={(e) => {
                  if (!isDragging) return;
                  updateBatchFromPointer(e.clientX);
                }}
                onPointerUp={(e) => {
                  if (!isDragging) return;
                  setIsDragging(false);
                  e.currentTarget.releasePointerCapture(e.pointerId);
                }}
                onPointerCancel={() => setIsDragging(false)}
              >
                {/* Memory-bound vs Compute-bound background zones */}
                <rect
                  x={b.padLeft}
                  y={b.padTop}
                  width={Math.max(
                    0,
                    (showComputeRoof ? ridgeX : b.width - b.padRight) - b.padLeft,
                  )}
                  height={b.height - b.padTop - b.padBottom}
                  fill="var(--accent-memory)"
                  fillOpacity="0.06"
                />
                {showComputeRoof && (
                  <rect
                    x={ridgeX}
                    y={b.padTop}
                    width={Math.max(0, b.width - b.padRight - ridgeX)}
                    height={b.height - b.padTop - b.padBottom}
                    fill="var(--accent-compute)"
                    fillOpacity="0.055"
                  />
                )}

                {/* Grid lines */}
                {AI_TICKS.map((tick) => {
                  const x = aiToX(tick);
                  return (
                    <g key={`x-${tick}`}>
                      <line
                        x1={x}
                        y1={b.padTop}
                        x2={x}
                        y2={b.height - b.padBottom}
                        stroke="var(--border-subtle)"
                        strokeWidth="1"
                      />
                      <text
                        x={x}
                        y={b.height - b.padBottom + 16}
                        textAnchor="middle"
                        fontSize="10"
                        fill="var(--ink-muted)"
                        className="mono-num"
                      >
                        {tick}
                      </text>
                    </g>
                  );
                })}
                {TFLOPS_TICKS.map((tick) => {
                  const y = tflopsToY(tick);
                  return (
                    <g key={`y-${tick}`}>
                      <line
                        x1={b.padLeft}
                        y1={y}
                        x2={b.width - b.padRight}
                        y2={y}
                        stroke="var(--border-subtle)"
                        strokeWidth="1"
                      />
                      <text
                        x={b.padLeft - 8}
                        y={y + 3.5}
                        textAnchor="end"
                        fontSize="10"
                        fill="var(--ink-muted)"
                        className="mono-num"
                      >
                        {tick}
                      </text>
                    </g>
                  );
                })}

                <text
                  x={(b.padLeft + b.width - b.padRight) / 2}
                  y={b.height - 8}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="600"
                  fill="var(--ink-secondary)"
                >
                  算術強度 Arithmetic Intensity (FLOPs / Byte · Log Scale)
                </text>
                <text
                  x={16}
                  y={(b.padTop + b.height - b.padBottom) / 2}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="600"
                  fill="var(--ink-secondary)"
                  transform={`rotate(-90 16 ${(b.padTop + b.height - b.padBottom) / 2})`}
                >
                  可達算力 TFLOPS
                </text>

                {/* Comparison GPU dashed curve */}
                {showComputeRoof && sim.compareCurve && (
                  <polyline
                    fill="none"
                    stroke="var(--ink-muted)"
                    strokeWidth="2"
                    strokeDasharray="6 4"
                    points={buildCurvePolyline(
                      sim.compareCurve.peakTflops,
                      sim.compareCurve.memBandwidthGBs,
                    )}
                  />
                )}

                {/* Ridge vertical dashed guide */}
                {showRidgeAndPrefill && (
                  <line
                    x1={ridgeX}
                    y1={ridgeY}
                    x2={ridgeX}
                    y2={b.height - b.padBottom}
                    stroke="var(--ink-secondary)"
                    strokeWidth="1.5"
                    strokeDasharray="4 4"
                  />
                )}

                {/* Primary Roofline curve (slope only in Step 0, full roof from Step 1+) */}
                {showComputeRoof ? (
                  <polyline
                    fill="none"
                    stroke="var(--ink-primary)"
                    strokeWidth="3"
                    strokeLinejoin="round"
                    points={buildCurvePolyline(
                      sim.primaryCurve.peakTflops,
                      sim.primaryCurve.memBandwidthGBs,
                    )}
                  />
                ) : (
                  <polyline
                    fill="none"
                    stroke="var(--accent-memory)"
                    strokeWidth="3"
                    strokeLinejoin="round"
                    points={buildMemorySlopePolyline(sim.primaryCurve.memBandwidthGBs)}
                  />
                )}

                {showRidgeAndPrefill && (
                  <>
                    <circle cx={ridgeX} cy={ridgeY} r="4.5" fill="var(--ink-primary)" />
                    <circle
                      cx={prefillX}
                      cy={prefillY}
                      r="6"
                      fill="var(--accent-compute)"
                      stroke="var(--bg-surface)"
                      strokeWidth="2"
                    />
                  </>
                )}

                {hwRoofEval && (
                  <>
                    <polyline
                      fill="none"
                      stroke="var(--accent-cal)"
                      strokeWidth="2.5"
                      strokeDasharray="6 4"
                      points={buildCurvePolyline(
                        hwRoofEval.measuredPeakTflops,
                        hwRoofEval.measuredBwGBs,
                      )}
                    />
                    <circle
                      cx={hwRidgeX}
                      cy={hwRidgeY}
                      r="5"
                      fill="var(--accent-cal)"
                      stroke="var(--bg-surface)"
                      strokeWidth="1.5"
                    />
                  </>
                )}

                {calEval && (
                  <>
                    <line
                      x1={calX}
                      y1={calCeilY}
                      x2={calX}
                      y2={calY}
                      stroke="var(--accent-cal)"
                      strokeWidth="1.5"
                      strokeDasharray="3 3"
                    />
                    <polygon
                      points={`${calX},${calY - 7} ${calX + 7},${calY} ${calX},${calY + 7} ${calX - 7},${calY}`}
                      fill="var(--accent-cal)"
                      stroke="var(--bg-surface)"
                      strokeWidth="1.5"
                    />
                  </>
                )}

                {/* Decode Operating Point (draggable from Step 2+) */}
                <g
                  style={{
                    cursor: allowDragDecode ? (isDragging ? 'grabbing' : 'grab') : 'default',
                    touchAction: allowDragDecode ? 'none' : 'auto',
                  }}
                  onPointerDown={(e) => {
                    if (!allowDragDecode) return;
                    e.stopPropagation();
                    setIsDragging(true);
                    svgRef.current?.setPointerCapture(e.pointerId);
                  }}
                >
                  <circle
                    cx={decodeX}
                    cy={decodeY}
                    r="16"
                    fill="var(--accent-memory)"
                    fillOpacity="0.18"
                  />
                  <circle
                    cx={decodeX}
                    cy={decodeY}
                    r="8"
                    fill="var(--accent-memory)"
                    stroke="var(--bg-surface)"
                    strokeWidth="2.5"
                  />
                </g>

                {showRidgeAndPrefill && labelMap.ridge && (
                  <g transform={`translate(${labelMap.ridge.x}, ${labelMap.ridge.y})`}>
                    <rect
                      width={labelMap.ridge.width}
                      height={labelMap.ridge.height}
                      rx="6"
                      fill="var(--bg-surface-muted)"
                      stroke="var(--border-strong)"
                    />
                    <text
                      x={labelMap.ridge.width / 2}
                      y={14.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--ink-primary)"
                      className="mono-num"
                    >
                      Ridge {sim.primaryCurve.ridgePoint.toFixed(0)}
                    </text>
                  </g>
                )}

                {labelMap.decode && (
                  <g transform={`translate(${labelMap.decode.x}, ${labelMap.decode.y})`}>
                    <rect
                      width={labelMap.decode.width}
                      height={labelMap.decode.height}
                      rx="6"
                      fill="var(--bg-surface)"
                      stroke="var(--accent-memory)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={labelMap.decode.width / 2}
                      y={14.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--accent-memory)"
                      className="mono-num"
                    >
                      Decode B={batchSize} ({sim.decodePoint.ai.toFixed(1)})
                    </text>
                  </g>
                )}

                {showRidgeAndPrefill && labelMap.prefill && (
                  <g transform={`translate(${labelMap.prefill.x}, ${labelMap.prefill.y})`}>
                    <rect
                      width={labelMap.prefill.width}
                      height={labelMap.prefill.height}
                      rx="6"
                      fill="var(--bg-surface)"
                      stroke="var(--accent-compute)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={labelMap.prefill.width / 2}
                      y={14.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--accent-compute)"
                      className="mono-num"
                    >
                      Prefill ({sim.prefillPoint.ai.toFixed(0)})
                    </text>
                  </g>
                )}

                {hwRoofEval && labelMap['hw-roof'] && (
                  <g
                    transform={`translate(${labelMap['hw-roof'].x}, ${labelMap['hw-roof'].y})`}
                  >
                    <rect
                      width={labelMap['hw-roof'].width}
                      height={labelMap['hw-roof'].height}
                      rx="6"
                      fill="var(--bg-surface)"
                      stroke="var(--accent-cal)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={labelMap['hw-roof'].width / 2}
                      y={14.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--accent-cal)"
                      className="mono-num"
                    >
                      實機屋頂 {hwRoofEval.measuredRidgePoint.toFixed(0)}
                    </text>
                  </g>
                )}

                {calEval && labelMap.cal && (
                  <g transform={`translate(${labelMap.cal.x}, ${labelMap.cal.y})`}>
                    <rect
                      width={labelMap.cal.width}
                      height={labelMap.cal.height}
                      rx="6"
                      fill="var(--bg-surface)"
                      stroke="var(--accent-cal)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={labelMap.cal.width / 2}
                      y={14.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--accent-cal)"
                      className="mono-num"
                    >
                      實測 {calEval.efficiencyPct.toFixed(0)}%
                    </text>
                  </g>
                )}
              </svg>

              {allowDragDecode && (
                <div
                  style={{
                    marginTop: 5,
                    fontSize: 11,
                    color: 'var(--ink-secondary)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                    flexWrap: 'wrap',
                  }}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <MoveHorizontal size={13} color="var(--accent-memory)" />
                    <span>提示：可以直接在圖上左右拖曳橘色 Decode 圓點調整 Batch Size</span>
                  </span>
                  {sim.compareCurve && (
                    <span className="mono-num">
                      虛線對照：{sim.compareCurve.shortName}（Ridge {sim.compareCurve.ridgePoint.toFixed(0)}）
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Progressive Companion Meters */}
            {(showUtilMeters || showTrafficSplit) && (
              <div className="meter-list">
                {showUtilMeters && (
                  <div className="meter-card">
                    <div className="hw-box-title">
                      <span>HBM 頻寬飽和 vs 算力利用率 (Decode)</span>
                    </div>
                    <div style={{ fontSize: 11, display: 'flex', justifyContent: 'space-between' }} className="mono-num">
                      <span>頻寬 {sim.decodePoint.bandwidthUtilPct.toFixed(0)}%</span>
                      <span>算力 {sim.decodePoint.computeUtilPct.toFixed(1)}%</span>
                    </div>
                    <div className="meter-bar-bg">
                      <div
                        style={{
                          width: `${sim.decodePoint.bandwidthUtilPct}%`,
                          background: 'var(--accent-memory)',
                        }}
                      />
                    </div>
                    <div className="meter-bar-bg">
                      <div
                        style={{
                          width: `${sim.decodePoint.computeUtilPct}%`,
                          background: 'var(--accent-compute)',
                        }}
                      />
                    </div>
                  </div>
                )}

                {showTrafficSplit && (
                  <div className="meter-card">
                    <div className="hw-box-title">
                      <span>單步記憶體搬運佔比（Weights vs KV Cache）</span>
                    </div>
                    <div style={{ fontSize: 11, display: 'flex', justifyContent: 'space-between' }} className="mono-num">
                      <span style={{ color: 'var(--accent-memory)' }}>
                        Weights {sim.decodePoint.weightTrafficSharePct.toFixed(0)}%
                      </span>
                      <span style={{ color: 'var(--accent-compute)' }}>
                        KV Read {sim.decodePoint.kvTrafficSharePct.toFixed(0)}%
                      </span>
                    </div>
                    <div className="meter-bar-bg" style={{ height: 14 }}>
                      <div
                        style={{
                          width: `${sim.decodePoint.weightTrafficSharePct}%`,
                          background: 'var(--accent-memory)',
                        }}
                      />
                      <div
                        style={{
                          width: `${sim.decodePoint.kvTrafficSharePct}%`,
                          background: 'var(--accent-compute)',
                        }}
                      />
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                      當 KV Read 佔比逼近或超過 Weights，拉高 Batch 也救不動算術強度。
                    </div>
                  </div>
                )}
              </div>
            )}

            {hwRoofEval && (
              <div
                style={{
                  padding: '6px 10px',
                  borderRadius: 9,
                  background: 'var(--accent-cal-soft)',
                  border: '1px solid rgba(124, 58, 237, 0.3)',
                  fontSize: 12,
                }}
              >
                <span className="mono-num" style={{ fontWeight: 700, color: 'var(--accent-cal)' }}>
                  實機紫色虛線（{cal.hwLabel}）：頻寬 {hwRoofEval.measuredBwGBs.toFixed(1)} GB/s（規格{' '}
                  {hwRoofEval.bwEfficiencyPct.toFixed(1)}%） · 算力{' '}
                  {hwRoofEval.measuredPeakTflops.toFixed(1)} TFLOPS（規格{' '}
                  {hwRoofEval.computeEfficiencyPct.toFixed(1)}%）
                </span>
                {' — '}
                <span>{hwRoofEval.diagnosisText} </span>
                <GlossaryTerm id="effective-roof">什麼是有效屋頂？</GlossaryTerm>
              </div>
            )}

            {calEval && (
              <div
                style={{
                  padding: '6px 10px',
                  borderRadius: 9,
                  background: 'var(--accent-cal-soft)',
                  border: '1px solid rgba(124, 58, 237, 0.3)',
                  fontSize: 12,
                }}
              >
                <span className="mono-num" style={{ fontWeight: 700, color: 'var(--accent-cal)' }}>
                  實測紫色菱形（{cal.label}）：{calEval.achievedTflops.toFixed(2)} /{' '}
                  {calEval.ceilingTflops.toFixed(2)} TFLOPS（{calEval.efficiencyPct.toFixed(1)}%，以並發 C=
                  {cal.batchSize} 近似 Batch 估算 AI）
                </span>
                {' — '}
                <span>{calEval.diagnosisText}</span>
              </div>
            )}

            {/* Progressive KPI Strip: 2 tiles in Step 1, 3 tiles in Step 2, all 4 tiles in Step 3+ / Sandbox */}
            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">Decode 算術強度</span>
                <span className="kpi-value mono-num" style={{ color: 'var(--accent-memory)' }}>
                  {sim.decodePoint.ai.toFixed(2)}
                </span>
                <span className="kpi-sub mono-num">FLOPs / Byte</span>
              </div>
              {showRidgeKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">硬體轉折點 Ridge</span>
                  <span className="kpi-value mono-num">{sim.primaryCurve.ridgePoint.toFixed(0)}</span>
                  <span className="kpi-sub mono-num">
                    {sim.primaryCurve.peakTflops}T / {sim.primaryCurve.memBandwidthGBs}G
                  </span>
                </div>
              )}
              <div className="kpi-tile">
                <span className="kpi-label">預估可達效能</span>
                <span className="kpi-value mono-num" style={{ color: 'var(--accent-compute)' }}>
                  {sim.decodePoint.attainableTflops.toFixed(2)}
                </span>
                <span className="kpi-sub mono-num">TFLOPS</span>
              </div>
              {showThroughputKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">批次總吞吐</span>
                  <span className="kpi-value mono-num">
                    {sim.decodePoint.throughputTokPerSec >= 1000
                      ? `${(sim.decodePoint.throughputTokPerSec / 1000).toFixed(2)}k`
                      : sim.decodePoint.throughputTokPerSec.toFixed(0)}{' '}
                    tok/s
                  </span>
                  <span className="kpi-sub mono-num">
                    單步 {sim.decodePoint.stepTimeMs.toFixed(2)} ms
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Full Control Deck only in Sandbox Mode */}
        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="Roofline 實驗參數控制">
            <div className="preset-grid">
              <SegmentedControl
                label="主戰 GPU 規格"
                value={gpuId}
                options={GPU_PRESETS.map((g) => ({ value: g.id, label: g.shortName, title: g.note }))}
                onChange={setGpuId}
              />
              <SegmentedControl
                label="虛線對照卡（觀察 Ridge 位移）"
                value={compareGpuId}
                options={[
                  { value: 'none', label: '無對照' },
                  ...GPU_PRESETS.filter((g) => g.id !== gpuId).map((g) => ({
                    value: g.id,
                    label: g.shortName.replace(' ★', ''),
                  })),
                ]}
                onChange={setCompareGpuId}
              />
            </div>

            <div className="preset-grid">
              <SegmentedControl
                label="模型規模"
                value={modelId}
                options={MODEL_PRESETS.map((m) => ({
                  value: m.id,
                  label: m.shortName,
                  title: m.note,
                }))}
                onChange={setModelId}
              />
              <SegmentedControl
                label="權重與 KV 精度"
                value={precisionId}
                options={PRECISION_PRESETS.map((p) => ({
                  value: p.id,
                  label: p.shortLabel,
                  title: p.note,
                }))}
                onChange={setPrecisionId}
              />
            </div>

            <div className="slider-grid">
              <LabSlider
                id="rf-batch-slider"
                label="併發 Batch Size (B)"
                value={batchSize}
                min={1}
                max={1024}
                scale="log2"
                unit="reqs"
                hint="B=1 時每搬一次權重只算 1 token；拉大 B 可分攤權重搬運"
                onChange={setBatchSize}
              />
              <LabSlider
                id="rf-context-slider"
                label="Context 長度 (S)"
                value={contextLen}
                min={128}
                max={16384}
                scale="log2"
                unit="tokens"
                hint="序列越長，每筆請求需讀取的 KV Cache 越重，AI 天花板下降"
                onChange={setContextLen}
              />
              <LabSlider
                id="rf-prompt-slider"
                label="Prefill Prompt 長度"
                value={promptLen}
                min={64}
                max={4096}
                scale="log2"
                unit="tokens"
                hint="對比藍色 Prefill 點為何天然落在右側 Compute-Bound 屋頂"
                onChange={setPromptLen}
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
              <SegmentedControl
                label="選擇實測對照類型"
                value={cal.calMode}
                options={[
                  { value: 'hw-roof', label: '實機有效屋頂 (PyTorch)' },
                  { value: 'vllm-point', label: '真模型實測點 (tok/s)' },
                ]}
                onChange={(next) => setCal((prev) => ({ ...prev, calMode: next }))}
              />

              {cal.calMode === 'hw-roof' ? (
                <>
                  <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                    填入 PyTorch 探針量出的顯存有效頻寬與算力屋頂，在圖上疊出你的紫色「實機有效屋頂線」。
                  </div>
                  <div className="btn-row">
                    <button
                      type="button"
                      className="btn-primary-soft"
                      onClick={() => {
                        setGpuId('l4');
                        setPrecisionId('bf16');
                        setCal((prev) => ({
                          ...prev,
                          enabled: true,
                          calMode: 'hw-roof',
                          measuredBwGBs: 247.7,
                          measuredPeakTflops: 58.4,
                          hwLabel: '實測 L4 (512 MiB 探針)',
                        }));
                      }}
                    >
                      <Sparkles size={13} />
                      <span>載入 L4 實測範例 (247.7 GB/s)</span>
                    </button>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setCal((prev) => ({ ...prev, enabled: !prev.enabled }))}
                    >
                      {cal.enabled ? '隱藏實機紫線' : '顯示實機紫線'}
                    </button>
                  </div>
                  <div className="cal-grid">
                    <label className="cal-field">
                      <span>實測頻寬 (GB/s)</span>
                      <input
                        type="number"
                        step="0.1"
                        min="1"
                        className="cal-input mono-num"
                        value={cal.measuredBwGBs}
                        onChange={(e) =>
                          setCal((prev) => ({
                            ...prev,
                            enabled: true,
                            calMode: 'hw-roof',
                            measuredBwGBs: Math.max(1, Number(e.target.value) || 1),
                          }))
                        }
                      />
                    </label>
                    <label className="cal-field">
                      <span>實測算力屋頂 (TFLOPS)</span>
                      <input
                        type="number"
                        step="0.1"
                        min="0.1"
                        className="cal-input mono-num"
                        value={cal.measuredPeakTflops}
                        onChange={(e) =>
                          setCal((prev) => ({
                            ...prev,
                            enabled: true,
                            calMode: 'hw-roof',
                            measuredPeakTflops: Math.max(0.1, Number(e.target.value) || 0.1),
                          }))
                        }
                      />
                    </label>
                  </div>
                </>
              ) : (
                <>
                  <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                    填入真模型引擎（如 llama.cpp / vLLM）實測到的「整輪請求總輸出吞吐量（tok/s）」與並發數，在 Roofline 圖上畫出紫色實測菱形並估算硬體效率。註：預設範例來自 Stage 5 llama.cpp（T4, SmolLM2-135M），861.15 tok/s 為整輪請求的總輸出吞吐量，C=4 是客戶端同時在途並發數，並非實測的 GPU micro-batch size，此處用來近似估算算術強度。
                  </div>
                  <div className="btn-row">
                    <button
                      type="button"
                      className="btn-primary-soft"
                      onClick={() => {
                        setGpuId('t4');
                        setModelId('smollm2-135m');
                        setPrecisionId('int4');
                        setBatchSize(4);
                        setContextLen(128);
                        setCal((prev) => ({
                          ...prev,
                          enabled: true,
                          calMode: 'vllm-point',
                          tokPerSec: 861.15,
                          batchSize: 4,
                          label: 'llama.cpp · T4 · C=4 · 861.15 tok/s',
                        }));
                      }}
                    >
                      <Sparkles size={13} />
                      <span>載入範例：llama.cpp · T4 · C=4 (861.15 tok/s)</span>
                    </button>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setCal((prev) => ({ ...prev, enabled: !prev.enabled }))}
                    >
                      {cal.enabled ? '隱藏實測菱形' : '顯示實測菱形'}
                    </button>
                  </div>
                  <div className="cal-grid">
                    <label className="cal-field">
                      <span>整輪總輸出吞吐 (tok/s)</span>
                      <input
                        type="number"
                        step="0.1"
                        min="1"
                        className="cal-input mono-num"
                        value={cal.tokPerSec}
                        onChange={(e) =>
                          setCal((prev) => ({
                            ...prev,
                            enabled: true,
                            calMode: 'vllm-point',
                            tokPerSec: Math.max(1, Number(e.target.value) || 1),
                          }))
                        }
                      />
                    </label>
                    <label className="cal-field">
                      <span>客戶端並發 C（近似 Batch）</span>
                      <input
                        type="number"
                        step="1"
                        min="1"
                        max="1024"
                        className="cal-input mono-num"
                        value={cal.batchSize}
                        onChange={(e) =>
                          setCal((prev) => ({
                            ...prev,
                            enabled: true,
                            calMode: 'vllm-point',
                            batchSize: Math.max(1, Math.min(1024, Number(e.target.value) || 1)),
                          }))
                        }
                      />
                    </label>
                  </div>
                </>
              )}

              <ColabRecipeBox instrument="roofline" />
            </div>
          }
        />
      )}
    </>
  );
}
