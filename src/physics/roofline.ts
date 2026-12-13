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

export interface RooflineInput {
  gpuId: GpuId;
  compareGpuId: GpuId | null;
  modelId: ModelId;
  precisionId: PrecisionId;
  batchSize: number;
  contextLen: number;
  promptLen: number;
}

export type RooflineRegime = 'memory-bound' | 'ridge-zone' | 'compute-bound';

export interface RooflineCurveSpec {
  gpuId: GpuId;
  gpuName: string;
  shortName: string;
  peakTflops: number;
  memBandwidthGBs: number;
  ridgePoint: number;
  fallbackNote: string | null;
}

export interface RooflineOperatingPoint {
  ai: number;
  attainableTflops: number;
  computeUtilPct: number;
  bandwidthUtilPct: number;
  stepTimeMs: number;
  throughputTokPerSec: number;
  weightsBytes: number;
  kvReadBytes: number;
  totalBytes: number;
  weightTrafficSharePct: number;
  kvTrafficSharePct: number;
  regime: RooflineRegime;
}

export interface RooflineResult {
  primaryCurve: RooflineCurveSpec;
  compareCurve: RooflineCurveSpec | null;
  decodePoint: RooflineOperatingPoint;
  prefillPoint: RooflineOperatingPoint;
  weightsGiB: number;
  totalKvGiB: number;
  totalVramGiB: number;
  usableVramGiB: number;
  fitsInVram: boolean;
}

export interface RooflineCalibrationEvaluation {
  aiAtMeasuredBatch: number;
  achievedTflops: number;
  ceilingTflops: number;
  efficiencyPct: number;
  fitsUnderCeiling: boolean;
  diagnosisText: string;
}

function classifyRegime(ai: number, ridgePoint: number): RooflineRegime {
  if (ai < ridgePoint * 0.85) return 'memory-bound';
  if (ai > ridgePoint * 1.15) return 'compute-bound';
  return 'ridge-zone';
}

export function attainableRooflineTflops(
  ai: number,
  peakTflops: number,
  memBandwidthGBs: number,
): number {
  const memoryRoofTflops = (ai * memBandwidthGBs) / 1000;
  return Math.min(peakTflops, memoryRoofTflops);
}

function buildCurveSpec(gpuId: GpuId, precisionId: PrecisionId): RooflineCurveSpec {
  const gpu = getGpuSpec(gpuId);
  const precision = getPrecisionSpec(precisionId);
  const { peakTflops, fallbackNote } = getEffectivePeakTflops(gpu, precision);
  return {
    gpuId,
    gpuName: gpu.name,
    shortName: gpu.shortName,
    peakTflops,
    memBandwidthGBs: gpu.memBandwidthGBs,
    ridgePoint: computeRidgePoint(peakTflops, gpu.memBandwidthGBs),
    fallbackNote,
  };
}

export function simulateRoofline(params: RooflineInput): RooflineResult {
  const gpu = getGpuSpec(params.gpuId);
  const model = getModelSpec(params.modelId);
  const precision = getPrecisionSpec(params.precisionId);

  const primaryCurve = buildCurveSpec(params.gpuId, params.precisionId);
  const compareCurve =
    params.compareGpuId && params.compareGpuId !== params.gpuId
      ? buildCurveSpec(params.compareGpuId, params.precisionId)
      : null;

  const N = model.paramsB * 1e9;
  const L = model.layers;
  const d = model.hiddenDim;
  const B = Math.max(1, Math.min(1024, Math.round(params.batchSize)));
  const S = Math.max(1, Math.round(params.contextLen));
  const P = Math.max(1, Math.round(params.promptLen));

  const weightsBytes = N * precision.bytesPerWeight;
  const weightsGiB = computeModelWeightsGiB(model, precision.bytesPerWeight);
  const kvPerTokenBytes = computeKvBytesPerToken(model, precision.bytesPerKv);

  // Decode operating point across batch B at context length S
  // Weights are loaded once per forward step and amortized across all B tokens;
  // each sequence in the batch must still read its own S tokens of KV Cache.
  const decodeKvReadBytes = B * kvPerTokenBytes * S;
  const decodeTotalBytes = weightsBytes + decodeKvReadBytes;
  const decodeTotalFlops = B * (2 * N + 4 * L * d * S);
  const decodeAI = decodeTotalFlops / decodeTotalBytes;
  const decodeAttainableTflops = attainableRooflineTflops(
    decodeAI,
    primaryCurve.peakTflops,
    primaryCurve.memBandwidthGBs,
  );
  const decodeMemRoofTflops = (decodeAI * primaryCurve.memBandwidthGBs) / 1000;
  const decodeComputeUtilPct = Math.min(100, (decodeAttainableTflops / primaryCurve.peakTflops) * 100);
  const decodeBandwidthUtilPct =
    decodeMemRoofTflops > 0
      ? Math.min(100, (decodeAttainableTflops / decodeMemRoofTflops) * 100)
      : 100;
  const decodeStepTimeMs = (decodeTotalFlops / (decodeAttainableTflops * 1e12)) * 1000;
  const decodeThroughputTokPerSec = decodeStepTimeMs > 0 ? B / (decodeStepTimeMs / 1000) : 0;

  const decodePoint: RooflineOperatingPoint = {
    ai: decodeAI,
    attainableTflops: decodeAttainableTflops,
    computeUtilPct: decodeComputeUtilPct,
    bandwidthUtilPct: decodeBandwidthUtilPct,
    stepTimeMs: decodeStepTimeMs,
    throughputTokPerSec: decodeThroughputTokPerSec,
    weightsBytes,
    kvReadBytes: decodeKvReadBytes,
    totalBytes: decodeTotalBytes,
    weightTrafficSharePct: (weightsBytes / decodeTotalBytes) * 100,
    kvTrafficSharePct: (decodeKvReadBytes / decodeTotalBytes) * 100,
    regime: classifyRegime(decodeAI, primaryCurve.ridgePoint),
  };

  // Prefill operating point (batch = 1 request of promptLen P tokens)
  const prefillKvBytes = kvPerTokenBytes * P;
  const prefillTotalBytes = weightsBytes + prefillKvBytes;
  const prefillTotalFlops = 2 * N * P + 4 * L * d * P * P;
  const prefillAI = prefillTotalFlops / prefillTotalBytes;
  const prefillAttainableTflops = attainableRooflineTflops(
    prefillAI,
    primaryCurve.peakTflops,
    primaryCurve.memBandwidthGBs,
  );
  const prefillMemRoofTflops = (prefillAI * primaryCurve.memBandwidthGBs) / 1000;
  const prefillComputeUtilPct = Math.min(100, (prefillAttainableTflops / primaryCurve.peakTflops) * 100);
  const prefillBandwidthUtilPct =
    prefillMemRoofTflops > 0
      ? Math.min(100, (prefillAttainableTflops / prefillMemRoofTflops) * 100)
      : 100;
  const prefillStepTimeMs = (prefillTotalFlops / (prefillAttainableTflops * 1e12)) * 1000;

  const prefillPoint: RooflineOperatingPoint = {
    ai: prefillAI,
    attainableTflops: prefillAttainableTflops,
    computeUtilPct: prefillComputeUtilPct,
    bandwidthUtilPct: prefillBandwidthUtilPct,
    stepTimeMs: prefillStepTimeMs,
    throughputTokPerSec: prefillStepTimeMs > 0 ? P / (prefillStepTimeMs / 1000) : 0,
    weightsBytes,
    kvReadBytes: prefillKvBytes,
    totalBytes: prefillTotalBytes,
    weightTrafficSharePct: (weightsBytes / prefillTotalBytes) * 100,
    kvTrafficSharePct: (prefillKvBytes / prefillTotalBytes) * 100,
    regime: classifyRegime(prefillAI, primaryCurve.ridgePoint),
  };

  const totalKvGiB = decodeKvReadBytes / (1024 ** 3);
  const totalVramGiB = weightsGiB + totalKvGiB;

  return {
    primaryCurve,
    compareCurve,
    decodePoint,
    prefillPoint,
    weightsGiB,
    totalKvGiB,
    totalVramGiB,
    usableVramGiB: gpu.usableVramGiB,
    fitsInVram: totalVramGiB <= gpu.usableVramGiB,
  };
}

/**
 * Invert target Arithmetic Intensity back to Batch Size [1, 1024] when dragging the
 * Decode point directly along the Roofline plot.
 * Since AI(B) = B * f / (W + B * kv) is monotonic in B (and capped at f / kv):
 *   B = (targetAI * W) / (f - targetAI * kv)
 */
export function batchSizeFromTargetAI(
  modelId: ModelId,
  precisionId: PrecisionId,
  contextLen: number,
  targetAI: number,
): number {
  const model = getModelSpec(modelId);
  const precision = getPrecisionSpec(precisionId);
  const N = model.paramsB * 1e9;
  const L = model.layers;
  const d = model.hiddenDim;
  const S = Math.max(1, Math.round(contextLen));

  const W = N * precision.bytesPerWeight;
  const kv = computeKvBytesPerToken(model, precision.bytesPerKv) * S;
  const f = 2 * N + 4 * L * d * S;

  if (targetAI <= 0) return 1;
  const denominator = f - targetAI * kv;
  if (denominator <= 0) return 1024;
  const rawBatch = (targetAI * W) / denominator;
  return Math.max(1, Math.min(1024, Math.round(rawBatch)));
}

/**
 * Convert real measured Decode throughput (tokens/s) at a given batch size into achieved TFLOPS
 * and compare against the theoretical Roofline ceiling.
 */
export function evaluateRooflineCalibration(
  params: Omit<RooflineInput, 'batchSize'>,
  measuredTokPerSec: number,
  measuredBatchSize: number,
): RooflineCalibrationEvaluation {
  const safeBatch = Math.max(1, Math.min(1024, Math.round(measuredBatchSize)));
  const safeTokPerSec = Math.max(0.1, measuredTokPerSec);
  const model = getModelSpec(params.modelId);
  const S = Math.max(1, Math.round(params.contextLen));

  const simAtMeasured = simulateRoofline({
    ...params,
    batchSize: safeBatch,
  });

  const N = model.paramsB * 1e9;
  const flopsPerToken = 2 * N + 4 * model.layers * model.hiddenDim * S;
  const achievedTflops = (safeTokPerSec * flopsPerToken) / 1e12;
  const ceilingTflops = simAtMeasured.decodePoint.attainableTflops;
  const efficiencyPct = ceilingTflops > 0 ? (achievedTflops / ceilingTflops) * 100 : 0;
  const fitsUnderCeiling = achievedTflops <= ceilingTflops * 1.02;

  let diagnosisText = `實測達成理論 Roofline 上限的 ${efficiencyPct.toFixed(1)}%。`;
  if (!fitsUnderCeiling) {
    diagnosisText =
      '實測算力高於目前所選 GPU/Batch 的理論屋頂，請核對模型參數量、精度或 Batch 設定是否與實機一致。';
  } else if (efficiencyPct >= 70) {
    diagnosisText = `達成理論上限的 ${efficiencyPct.toFixed(1)}%，屬於非常貼近硬體極限的優良表現（真實系統通常落在 65%–85%）。`;
  } else if (efficiencyPct >= 35) {
    diagnosisText = `達成理論上限的 ${efficiencyPct.toFixed(1)}%，常見損耗來自 Kernel 啟動間隙、Attention 排程與實務頻寬折損。`;
  } else {
    diagnosisText = `目前僅達理論上限的 ${efficiencyPct.toFixed(1)}%，若同時為小模型或極低 Batch，主要受限於 Python/HTTP 排程與固定啟動延遲。`;
  }

  return {
    aiAtMeasuredBatch: simAtMeasured.decodePoint.ai,
    achievedTflops,
    ceilingTflops,
    efficiencyPct,
    fitsUnderCeiling,
    diagnosisText,
  };
}

export interface MeasuredHardwareRoofResult {
  measuredBwGBs: number;
  measuredPeakTflops: number;
  measuredRidgePoint: number;
  bwEfficiencyPct: number;
  computeEfficiencyPct: number;
  diagnosisText: string;
}

/**
 * Evaluate a user's real PyTorch hardware probe measurements (Bandwidth GB/s + Peak TFLOPS)
 * against the theoretical datasheet Roofline curve.
 */
export function evaluateMeasuredHardwareRoof(
  specCurve: RooflineCurveSpec,
  measuredBwGBs: number,
  measuredPeakTflops: number,
): MeasuredHardwareRoofResult {
  const bw = Math.max(1, measuredBwGBs);
  const tflops = Math.max(0.1, measuredPeakTflops);
  const measuredRidgePoint = computeRidgePoint(tflops, bw);
  const bwEfficiencyPct = (bw / specCurve.memBandwidthGBs) * 100;
  const computeEfficiencyPct = (tflops / specCurve.peakTflops) * 100;

  let diagnosisText = `實測有效頻寬達規格表的 ${bwEfficiencyPct.toFixed(1)}%、持續算力達 ${computeEfficiencyPct.toFixed(1)}%。真實 GPU 受功耗牆與記憶體控制器開銷影響，通常落在規格的 60%–85%。`;
  if (bwEfficiencyPct > 105 || computeEfficiencyPct > 105) {
    diagnosisText =
      '實測值超過所選 GPU 規格書上限！請確認上方主戰 GPU 型號是否選對，或檢查測試矩陣是否過小落入 L2 Cache。';
  } else if (bwEfficiencyPct < 45 && computeEfficiencyPct < 45) {
    diagnosisText =
      '實測明顯低於典型有效屋頂（< 45%），可能存在散熱降頻、虛擬化資源共享或測試矩陣尚未吃滿核心。';
  }

  return {
    measuredBwGBs: bw,
    measuredPeakTflops: tflops,
    measuredRidgePoint,
    bwEfficiencyPct,
    computeEfficiencyPct,
    diagnosisText,
  };
}
