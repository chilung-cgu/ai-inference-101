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
  evaluateRooflineCalibration,
  simulateRoofline,
} from '../../physics/roofline';
import {
  ROOFLINE_BOUNDS,
  aiToX,
  resolveLabelPositions,
  tflopsToY,
  xToAi,
} from '../../physics/rooflineGeometry';
import { LabSlider } from '../controls/LabSlider';
import { SegmentedControl } from '../controls/SegmentedControl';
import { GuidedReadingPane } from '../panels/GuidedReadingPane';

const RF_CAL_STORAGE_KEY = 'ai_inf_101_rf_cal_v1';

interface StoredRfCal {
  enabled: boolean;
  tokPerSec: number;
  batchSize: number;
  label: string;
}

const DEFAULT_RF_CAL: StoredRfCal = {
  enabled: false,
  tokPerSec: 861.15,
  batchSize: 4,
  label: 'Stage 5 T4 C=4',
};

function loadStoredRfCal(): StoredRfCal {
  try {
    const raw = window.localStorage.getItem(RF_CAL_STORAGE_KEY);
    if (!raw) return DEFAULT_RF_CAL;
    const parsed = JSON.parse(raw) as Partial<StoredRfCal>;
    return {
      enabled: Boolean(parsed.enabled),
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
  const samples = [
    b.minAi,
    Math.min(b.maxAi, Math.max(b.minAi, ridge)),
    b.maxAi,
  ];
  return samples
    .map((ai) => {
      const x = aiToX(ai);
      const y = tflopsToY(attainableRooflineTflops(ai, peakTflops, memBandwidthGBs));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

interface RooflineInstrumentProps {
  instrument: InstrumentSpec;
  completedIds: Record<string, boolean>;
  onMarkCompleted: (experimentId: string) => void;
}

export function RooflineInstrument({
  instrument,
  completedIds,
  onMarkCompleted,
}: RooflineInstrumentProps) {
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
    if (!cal.enabled) return null;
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
  }, [cal, gpuId, compareGpuId, modelId, precisionId, contextLen, promptLen]);

  const updateBatchFromPointer = (clientX: number) => {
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

  const resolvedLabels = useMemo(() => {
    const boxes = [
      {
        id: 'ridge',
        anchorX: ridgeX,
        anchorY: ridgeY,
        width: 118,
        height: 22,
        preferBelow: false,
      },
      {
        id: 'decode',
        anchorX: decodeX,
        anchorY: decodeY,
        width: 124,
        height: 22,
        preferBelow: true,
      },
      {
        id: 'prefill',
        anchorX: prefillX,
        anchorY: prefillY,
        width: 112,
        height: 22,
        preferBelow: true,
      },
    ];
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
    return resolveLabelPositions(boxes, b);
  }, [ridgeX, ridgeY, decodeX, decodeY, prefillX, prefillY, calEval, calX, calY, b]);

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

  return (
    <>
      <section className="instrument-column">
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
                  width={Math.max(0, ridgeX - b.padLeft)}
                  height={b.height - b.padTop - b.padBottom}
                  fill="var(--accent-memory)"
                  fillOpacity="0.06"
                />
                <rect
                  x={ridgeX}
                  y={b.padTop}
                  width={Math.max(0, b.width - b.padRight - ridgeX)}
                  height={b.height - b.padTop - b.padBottom}
                  fill="var(--accent-compute)"
                  fillOpacity="0.055"
                />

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

                {/* Axis labels */}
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
                {sim.compareCurve && (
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
                <line
                  x1={ridgeX}
                  y1={ridgeY}
                  x2={ridgeX}
                  y2={b.height - b.padBottom}
                  stroke="var(--ink-secondary)"
                  strokeWidth="1.5"
                  strokeDasharray="4 4"
                />

                {/* Primary GPU Roofline curve */}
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

                {/* Ridge Point marker */}
                <circle cx={ridgeX} cy={ridgeY} r="4.5" fill="var(--ink-primary)" />

                {/* Prefill Operating Point (Cobalt Blue) */}
                <circle
                  cx={prefillX}
                  cy={prefillY}
                  r="6"
                  fill="var(--accent-compute)"
                  stroke="var(--bg-surface)"
                  strokeWidth="2"
                />

                {/* Calibration Marker & Gap line */}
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

                {/* Draggable Decode Operating Point (Glowing Amber) */}
                <g
                  style={{ cursor: isDragging ? 'grabbing' : 'grab', touchAction: 'none' }}
                  onPointerDown={(e) => {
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

                {/* Non-overlapping resolved label pills */}
                {labelMap.ridge && (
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

                {labelMap.prefill && (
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
            </div>

            {/* Companion Utilization & Memory Traffic Breakdown */}
            <div className="meter-list">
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
            </div>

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
                  {calEval.ceilingTflops.toFixed(2)} TFLOPS（{calEval.efficiencyPct.toFixed(1)}%）
                </span>
                {' — '}
                <span>{calEval.diagnosisText}</span>
              </div>
            )}

            {/* 4-Tile KPI Strip */}
            <div className="kpi-strip">
              <div className="kpi-tile">
                <span className="kpi-label">Decode 算術強度</span>
                <span className="kpi-value mono-num" style={{ color: 'var(--accent-memory)' }}>
                  {sim.decodePoint.ai.toFixed(2)}
                </span>
                <span className="kpi-sub mono-num">FLOPs / Byte</span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">硬體轉折點 Ridge</span>
                <span className="kpi-value mono-num">
                  {sim.primaryCurve.ridgePoint.toFixed(0)}
                </span>
                <span className="kpi-sub mono-num">
                  {sim.primaryCurve.peakTflops}T / {sim.primaryCurve.memBandwidthGBs}G
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">預估可達效能</span>
                <span className="kpi-value mono-num" style={{ color: 'var(--accent-compute)' }}>
                  {sim.decodePoint.attainableTflops.toFixed(2)}
                </span>
                <span className="kpi-sub mono-num">TFLOPS</span>
              </div>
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
            </div>
          </div>
        </div>

        {/* Control Deck */}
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
      </section>

      <GuidedReadingPane
        instrument={instrument}
        completedExperimentIds={completedIds}
        calibrationPanel={
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 4 }}>
            <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
              填入實測輸出吞吐量（tokens/s）與並發數，在 Roofline 圖上畫出紫色實測菱形並算出硬體效率。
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
                  setCal({
                    enabled: true,
                    tokPerSec: 861.15,
                    batchSize: 4,
                    label: 'Stage 5 T4 C=4',
                  });
                }}
              >
                <Sparkles size={13} />
                <span>載入 Stage 5 T4 C=4 實測</span>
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
                <span>實測吞吐 (tok/s)</span>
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
                      tokPerSec: Math.max(1, Number(e.target.value) || 1),
                    }))
                  }
                />
              </label>
              <label className="cal-field">
                <span>實測 Batch Size</span>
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
                      batchSize: Math.max(1, Math.min(1024, Number(e.target.value) || 1)),
                    }))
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
