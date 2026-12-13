import {
  type GpuId,
  type PrecisionId,
  getGpuSpec,
  getPrecisionSpec,
} from './hardware';
import {
  type ModelId,
  computeKvBytesPerToken,
  computeModelWeightsGiB,
  getModelSpec,
} from './models';

export type KvDtypeId = 'fp16' | 'fp8';

export interface KvCacheInput {
  gpuId: GpuId;
  modelId: ModelId;
  weightPrecision: PrecisionId;
  kvDtype: KvDtypeId;
  gpuMemoryUtilization: number;
  contextLen: number;
  concurrency: number;
  cudaOverheadGiB?: number;
}

export type KvMemoryStatus = 'healthy' | 'tight' | 'oom-kv' | 'oom-weights';

export interface KvCacheResult {
  gpuName: string;
  gpuShortName: string;
  modelName: string;
  modelShortName: string;
  usableVramGiB: number;
  vllmBudgetGiB: number;
  weightsGiB: number;
  activationOverheadGiB: number;
  kvPoolGiB: number;
  kvBytesPerToken: number;
  kvKiBPerToken: number;
  kvPerRequestMiB: number;
  kvPerRequestGiB: number;
  totalKvRequiredGiB: number;
  totalUsedGiB: number;
  remainingHeadroomGiB: number;
  kvUsagePct: number;
  maxConcurrentRequests: number;
  maxTotalKvTokens: number;
  maxModelLenAtConcurrency: number;
  status: KvMemoryStatus;
  weightsPctOfBudget: number;
  overheadPctOfBudget: number;
  kvUsedPctOfBudget: number;
}

const GIB_BYTES = 1024 ** 3;
const MIB_BYTES = 1024 ** 2;

export function simulateKvCache(input: KvCacheInput): KvCacheResult {
  const gpu = getGpuSpec(input.gpuId);
  const model = getModelSpec(input.modelId);
  const precision = getPrecisionSpec(input.weightPrecision);

  const util = Math.min(0.98, Math.max(0.4, input.gpuMemoryUtilization));
  const contextLen = Math.max(64, Math.round(input.contextLen));
  const concurrency = Math.max(1, Math.round(input.concurrency));
  const activationOverheadGiB = input.cudaOverheadGiB ?? 1.2;

  const usableVramGiB = gpu.usableVramGiB;
  const vllmBudgetGiB = usableVramGiB * util;
  const weightsGiB = computeModelWeightsGiB(model, precision.bytesPerWeight);

  const kvBytesPerElem = input.kvDtype === 'fp8' ? 1 : 2;
  const kvBytesPerToken = computeKvBytesPerToken(model, kvBytesPerElem);
  const kvKiBPerToken = kvBytesPerToken / 1024;

  const kvPerRequestBytes = kvBytesPerToken * contextLen;
  const kvPerRequestMiB = kvPerRequestBytes / MIB_BYTES;
  const kvPerRequestGiB = kvPerRequestBytes / GIB_BYTES;

  const kvPoolGiB = Math.max(0, vllmBudgetGiB - weightsGiB - activationOverheadGiB);
  const totalKvRequiredGiB = kvPerRequestGiB * concurrency;
  const totalUsedGiB = weightsGiB + activationOverheadGiB + totalKvRequiredGiB;
  const remainingHeadroomGiB = vllmBudgetGiB - totalUsedGiB;

  const kvUsagePct =
    kvPoolGiB > 0 ? Math.min(200, (totalKvRequiredGiB / kvPoolGiB) * 100) : 200;

  const maxConcurrentRequests =
    kvPerRequestGiB > 0 ? Math.floor(kvPoolGiB / kvPerRequestGiB) : 0;
  const maxTotalKvTokens =
    kvBytesPerToken > 0 ? Math.floor((kvPoolGiB * GIB_BYTES) / kvBytesPerToken) : 0;
  const maxModelLenAtConcurrency =
    concurrency > 0 && kvBytesPerToken > 0
      ? Math.floor((kvPoolGiB * GIB_BYTES) / (concurrency * kvBytesPerToken))
      : 0;

  let status: KvMemoryStatus = 'healthy';
  if (weightsGiB + activationOverheadGiB > vllmBudgetGiB) {
    status = 'oom-weights';
  } else if (totalUsedGiB > vllmBudgetGiB) {
    status = 'oom-kv';
  } else if (remainingHeadroomGiB / Math.max(vllmBudgetGiB, 1e-6) < 0.12) {
    status = 'tight';
  }

  const budgetDenom = Math.max(vllmBudgetGiB, 1e-6);

  return {
    gpuName: gpu.name,
    gpuShortName: gpu.shortName,
    modelName: model.name,
    modelShortName: model.shortName,
    usableVramGiB,
    vllmBudgetGiB,
    weightsGiB,
    activationOverheadGiB,
    kvPoolGiB,
    kvBytesPerToken,
    kvKiBPerToken,
    kvPerRequestMiB,
    kvPerRequestGiB,
    totalKvRequiredGiB,
    totalUsedGiB,
    remainingHeadroomGiB,
    kvUsagePct,
    maxConcurrentRequests,
    maxTotalKvTokens,
    maxModelLenAtConcurrency,
    status,
    weightsPctOfBudget: (weightsGiB / budgetDenom) * 100,
    overheadPctOfBudget: (activationOverheadGiB / budgetDenom) * 100,
    kvUsedPctOfBudget: (totalKvRequiredGiB / budgetDenom) * 100,
  };
}
