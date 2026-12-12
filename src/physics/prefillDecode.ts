import {
  computeRidgePoint,
  getEffectivePeakTflops,
  getGpuSpec,
  getPrecisionSpec,
  type GpuId,
  type PrecisionId,
} from './hardware';
import {
  computeKvBytesPerToken,
  computeModelWeightsGiB,
  getModelSpec,
  type ModelId,
} from './models';

export interface PrefillDecodeInput {
  gpuId: GpuId;
  modelId: ModelId;
  precisionId: PrecisionId;
  promptTokens: number;
  outputTokens: number;
  queueWaitMs: number;
  overheadMsPerStep: number;
}

export type BottleneckKind = 'compute' | 'memory' | 'balanced';

export interface PrefillDecodeResult {
  weightsGiB: number;
  kvPerTokenBytes: number;
  totalKvGiB: number;
  totalVramGiB: number;
  usableVramGiB: number;
  fitsInVram: boolean;
  peakTflops: number;
  memBandwidthGBs: number;
  ridgePoint: number;
  fallbackNote: string | null;

  prefillFlops: number;
  prefillBytes: number;
  prefillAI: number;
  prefillComputeMs: number;
  prefillMemMs: number;
  prefillMs: number;
  prefillBottleneck: BottleneckKind;
  prefillComputeUtilPct: number;
  prefillBandwidthUtilPct: number;

  ttftMs: number;
  tpotMs: number | null;
  avgDecodeStepMs: number | null;
  totalLatencyMs: number;
  decodeTokPerSec: number | null;
  endToEndTokPerSec: number;

  decodeAI: number;
  decodeBottleneck: BottleneckKind;
  decodeComputeUtilPct: number;
  decodeBandwidthUtilPct: number;

  /**
   * Cumulative elapsed milliseconds at which each generated token (1..outputTokens) arrives.
   * Token 1 arrives at ttftMs.
   */
  tokenTimestampsMs: number[];
}

export interface PrefillDecodeCalibrationInput {
  ttftMs: number;
  tpotMs: number;
  outputTokens: number;
}

export interface PrefillDecodeCalibrationDiff {
  ttftDeltaMs: number;
  ttftRatio: number;
  tpotDeltaMs: number | null;
  tpotRatio: number | null;
  measuredEndToEndMs: number;
  diagnosisText: string;
}

function classifyBottleneck(computeMs: number, memMs: number): BottleneckKind {
  const maxVal = Math.max(computeMs, memMs);
  if (maxVal === 0) return 'balanced';
  const diffRatio = Math.abs(computeMs - memMs) / maxVal;
  if (diffRatio <= 0.1) return 'balanced';
  return computeMs > memMs ? 'compute' : 'memory';
}

export function simulatePrefillDecode(params: PrefillDecodeInput): PrefillDecodeResult {
  const gpu = getGpuSpec(params.gpuId);
  const model = getModelSpec(params.modelId);
  const precision = getPrecisionSpec(params.precisionId);

  const { peakTflops, fallbackNote } = getEffectivePeakTflops(gpu, precision);
  const peakFlopsPerSec = peakTflops * 1e12;
  const memBytesPerSec = gpu.memBandwidthGBs * 1e9;
  const ridgePoint = computeRidgePoint(peakTflops, gpu.memBandwidthGBs);

  const N = model.paramsB * 1e9;
  const L = model.layers;
  const d = model.hiddenDim;
  const P = Math.max(1, Math.round(params.promptTokens));
  const O = Math.max(1, Math.round(params.outputTokens));
  const queueWaitMs = Math.max(0, params.queueWaitMs);
  const overheadMs = Math.max(0, params.overheadMsPerStep);

  const weightsBytes = N * precision.bytesPerWeight;
  const weightsGiB = computeModelWeightsGiB(model, precision.bytesPerWeight);
  const kvPerTokenBytes = computeKvBytesPerToken(model, precision.bytesPerKv);
  const totalKvBytes = kvPerTokenBytes * (P + O);
  const totalKvGiB = totalKvBytes / (1024 ** 3);
  const totalVramGiB = weightsGiB + totalKvGiB;
  const fitsInVram = totalVramGiB <= gpu.usableVramGiB;

  // Prefill processes all P prompt tokens in parallel:
  // Linear projections = 2 * N * P FLOPs; Attention QK^T & AV = 4 * L * d * P^2 FLOPs.
  const prefillFlops = 2 * N * P + 4 * L * d * P * P;
  const prefillBytes = weightsBytes + kvPerTokenBytes * P;
  const prefillAI = prefillFlops / prefillBytes;
  const prefillComputeMs = (prefillFlops / peakFlopsPerSec) * 1000;
  const prefillMemMs = (prefillBytes / memBytesPerSec) * 1000;
  const prefillCoreMs = Math.max(prefillComputeMs, prefillMemMs);
  const prefillMs = prefillCoreMs + overheadMs;
  const prefillBottleneck = classifyBottleneck(prefillComputeMs, prefillMemMs);
  const prefillComputeUtilPct = prefillCoreMs > 0 ? Math.min(100, (prefillComputeMs / prefillCoreMs) * 100) : 0;
  const prefillBandwidthUtilPct = prefillCoreMs > 0 ? Math.min(100, (prefillMemMs / prefillCoreMs) * 100) : 0;

  const ttftMs = queueWaitMs + prefillMs;
  const tokenTimestampsMs: number[] = [ttftMs];

  let elapsedMs = ttftMs;
  let decodeComputeSumMs = 0;
  let decodeMemSumMs = 0;
  let decodeFlopsSum = 0;
  let decodeBytesSum = 0;

  for (let step = 1; step < O; step += 1) {
    const ctx = P + step;
    const stepFlops = 2 * N + 4 * L * d * ctx;
    const stepBytes = weightsBytes + kvPerTokenBytes * ctx;
    const stepComputeMs = (stepFlops / peakFlopsPerSec) * 1000;
    const stepMemMs = (stepBytes / memBytesPerSec) * 1000;
    const stepCoreMs = Math.max(stepComputeMs, stepMemMs);
    const stepMs = stepCoreMs + overheadMs;

    elapsedMs += stepMs;
    tokenTimestampsMs.push(elapsedMs);

    decodeComputeSumMs += stepComputeMs;
    decodeMemSumMs += stepMemMs;
    decodeFlopsSum += stepFlops;
    decodeBytesSum += stepBytes;
  }

  // Reference single-step decode metrics (at midpoint context if O > 1, else P + 1)
  const midCtx = P + Math.max(1, Math.floor(O / 2));
  const refStepFlops = 2 * N + 4 * L * d * midCtx;
  const refStepBytes = weightsBytes + kvPerTokenBytes * midCtx;
  const refComputeMs = (refStepFlops / peakFlopsPerSec) * 1000;
  const refMemMs = (refStepBytes / memBytesPerSec) * 1000;
  const refCoreMs = Math.max(refComputeMs, refMemMs);

  const decodeAI = O > 1 && decodeBytesSum > 0 ? decodeFlopsSum / decodeBytesSum : refStepFlops / refStepBytes;
  const decodeBottleneck =
    O > 1
      ? classifyBottleneck(decodeComputeSumMs, decodeMemSumMs)
      : classifyBottleneck(refComputeMs, refMemMs);
  const decodeComputeUtilPct =
    O > 1 && Math.max(decodeComputeSumMs, decodeMemSumMs) > 0
      ? Math.min(100, (decodeComputeSumMs / Math.max(decodeComputeSumMs, decodeMemSumMs)) * 100)
      : Math.min(100, (refComputeMs / refCoreMs) * 100);
  const decodeBandwidthUtilPct =
    O > 1 && Math.max(decodeComputeSumMs, decodeMemSumMs) > 0
      ? Math.min(100, (decodeMemSumMs / Math.max(decodeComputeSumMs, decodeMemSumMs)) * 100)
      : Math.min(100, (refMemMs / refCoreMs) * 100);

  const totalLatencyMs = tokenTimestampsMs[tokenTimestampsMs.length - 1];
  const tpotMs = O > 1 ? (totalLatencyMs - ttftMs) / (O - 1) : null;
  const avgDecodeStepMs = tpotMs;
  const decodeTokPerSec = tpotMs !== null && tpotMs > 0 ? 1000 / tpotMs : null;
  const endToEndTokPerSec = totalLatencyMs > 0 ? (O * 1000) / totalLatencyMs : 0;

  return {
    weightsGiB,
    kvPerTokenBytes,
    totalKvGiB,
    totalVramGiB,
    usableVramGiB: gpu.usableVramGiB,
    fitsInVram,
    peakTflops,
    memBandwidthGBs: gpu.memBandwidthGBs,
    ridgePoint,
    fallbackNote,
    prefillFlops,
    prefillBytes,
    prefillAI,
    prefillComputeMs,
    prefillMemMs,
    prefillMs,
    prefillBottleneck,
    prefillComputeUtilPct,
    prefillBandwidthUtilPct,
    ttftMs,
    tpotMs,
    avgDecodeStepMs,
    totalLatencyMs,
    decodeTokPerSec,
    endToEndTokPerSec,
    decodeAI,
    decodeBottleneck,
    decodeComputeUtilPct,
    decodeBandwidthUtilPct,
    tokenTimestampsMs,
  };
}

export function comparePrefillDecodeCalibration(
  sim: PrefillDecodeResult,
  measured: PrefillDecodeCalibrationInput,
): PrefillDecodeCalibrationDiff {
  const safeTokens = Math.max(1, Math.round(measured.outputTokens));
  const measuredEndToEndMs =
    safeTokens > 1 ? measured.ttftMs + measured.tpotMs * (safeTokens - 1) : measured.ttftMs;
  const ttftDeltaMs = measured.ttftMs - sim.ttftMs;
  const ttftRatio = sim.ttftMs > 0 ? measured.ttftMs / sim.ttftMs : 1;

  const tpotDeltaMs = sim.tpotMs !== null ? measured.tpotMs - sim.tpotMs : null;
  const tpotRatio = sim.tpotMs !== null && sim.tpotMs > 0 ? measured.tpotMs / sim.tpotMs : null;

  let diagnosisText = '實測數據與物理模型接近，代表伺服器排程與記憶體搬運開銷在合理範圍內。';
  if (!sim.fitsInVram) {
    diagnosisText = '目前模型權重已超過單卡可用 VRAM，實測需要依賴量化、CPU offload 或多卡切分。';
  } else if (tpotRatio !== null && tpotRatio > 2.2 && sim.weightsGiB < 1.0) {
    diagnosisText =
      '小模型理論權重搬運下限極低（次毫秒級），實測多出來的 TPOT 主要來自 CUDA kernel 啟動、Python/HTTP 排程與串流封裝固定開銷。';
  } else if (ttftRatio > 1.5 && ttftDeltaMs > 3) {
    diagnosisText =
      '實測 TTFT 顯著高於理論推算，通常代表存在伺服器排隊等待、Tokenizer 處理或冷啟動暖機時間。';
  } else if (tpotRatio !== null && tpotRatio > 1.35) {
    diagnosisText =
      '實測 TPOT 高於物理下限，常見原因包含實務頻寬利用率約 65–80%、額外同步開銷或背景並發爭搶頻寬。';
  }

  return {
    ttftDeltaMs,
    ttftRatio,
    tpotDeltaMs,
    tpotRatio,
    measuredEndToEndMs,
    diagnosisText,
  };
}

const PREFILL_VISUAL_SPLIT = 0.35;

/**
 * Two-zone visual pacing helper: dedicates 35% of playback progress to [0, ttftMs]
 * so Queue + Prefill stay clearly observable even when Decode dominates total latency.
 */
export function visualProgressToElapsedMs(
  progress: number,
  ttftMs: number,
  totalLatencyMs: number,
): number {
  const p = Math.max(0, Math.min(1, progress));
  if (totalLatencyMs <= 0) return 0;
  if (totalLatencyMs <= ttftMs || ttftMs <= 0) {
    return p * totalLatencyMs;
  }
  if (p <= PREFILL_VISUAL_SPLIT) {
    return (p / PREFILL_VISUAL_SPLIT) * ttftMs;
  }
  const decodeSpan = totalLatencyMs - ttftMs;
  return ttftMs + ((p - PREFILL_VISUAL_SPLIT) / (1 - PREFILL_VISUAL_SPLIT)) * decodeSpan;
}

export function elapsedMsToVisualProgress(
  elapsedMs: number,
  ttftMs: number,
  totalLatencyMs: number,
): number {
  if (totalLatencyMs <= 0) return 0;
  const t = Math.max(0, Math.min(totalLatencyMs, elapsedMs));
  if (totalLatencyMs <= ttftMs || ttftMs <= 0) {
    return t / totalLatencyMs;
  }
  if (t <= ttftMs) {
    return (t / ttftMs) * PREFILL_VISUAL_SPLIT;
  }
  const decodeSpan = totalLatencyMs - ttftMs;
  return PREFILL_VISUAL_SPLIT + ((t - ttftMs) / decodeSpan) * (1 - PREFILL_VISUAL_SPLIT);
}
