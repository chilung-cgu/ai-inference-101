import { type GpuId, type PrecisionId, getGpuSpec, getPrecisionSpec } from './hardware';
import { type ModelId, computeKvBytesPerToken, computeModelWeightsGiB, getModelSpec } from './models';

export type ParallelStrategy = 'tp' | 'pp' | 'dp';
export type InterconnectId = 'pcie4' | 'nvlink';

export interface MultiGpuInput {
  gpuId: GpuId;
  modelId: ModelId;
  precision: PrecisionId;
  numGpus: 1 | 2 | 4 | 8;
  strategy: ParallelStrategy;
  interconnect: InterconnectId;
  concurrency: number;
  avgSeqLen: number;
}

export interface MultiGpuResult {
  gpuName: string;
  modelName: string;
  numGpus: number;
  strategy: ParallelStrategy;
  interconnect: InterconnectId;
  weightsTotalGiB: number;
  weightsPerGpuGiB: number;
  usableVramPerGpuGiB: number;
  kvHeadroomPerGpuGiB: number;
  fitsInVram: boolean;
  allReduceCountPerToken: number;
  computeMemMsPerToken: number;
  commOverheadMsPerToken: number;
  commSharePct: number;
  effectiveTpotMs: number;
  ppBubbleRatioPct: number;
  clusterThroughputTokPerSec: number;
  perRequestTokPerSec: number;
  verdictTitle: string;
  verdictReason: string;
}

const INTERCONNECT_SPECS: Record<
  InterconnectId,
  { bwGBs: number; latencyUs: number; label: string }
> = {
  pcie4: { bwGBs: 24, latencyUs: 45, label: 'PCIe Gen4 x16（無 NVLink）' },
  nvlink: { bwGBs: 360, latencyUs: 6, label: 'NVLink / NVSwitch 高速互連' },
};

export function simulateMultiGpu(input: MultiGpuInput): MultiGpuResult {
  const gpu = getGpuSpec(input.gpuId);
  const model = getModelSpec(input.modelId);
  const precision = getPrecisionSpec(input.precision);
  const gpus = input.numGpus;
  const link = INTERCONNECT_SPECS[input.interconnect];

  const weightsTotalGiB = computeModelWeightsGiB(model, precision.bytesPerWeight);
  const splitFactor = input.strategy === 'dp' ? 1 : gpus;
  const weightsPerGpuGiB = weightsTotalGiB / splitFactor;
  const overheadPerGpuGiB = 1.2;
  const usableVramPerGpuGiB = gpu.usableVramGiB;

  const kvBytesPerToken = computeKvBytesPerToken(model, precision.bytesPerKv);
  const reqKvGiBPerGpu =
    ((kvBytesPerToken * input.avgSeqLen) / (1024 ** 3)) /
    (input.strategy === 'tp' ? gpus : input.strategy === 'pp' ? gpus : 1);
  const perGpuConc =
    input.strategy === 'dp' ? Math.max(1, input.concurrency / gpus) : input.concurrency;

  const kvHeadroomPerGpuGiB =
    usableVramPerGpuGiB - weightsPerGpuGiB - overheadPerGpuGiB - reqKvGiBPerGpu * perGpuConc;
  const fitsInVram = weightsPerGpuGiB + overheadPerGpuGiB < usableVramPerGpuGiB && kvHeadroomPerGpuGiB >= 0;

  // Baseline single-GPU memory-bound decode step time
  const effectiveBwGBs = gpu.memBandwidthGBs * 0.78;
  const gibToGB = 1024 ** 3 / 1e9;
  const kvActivePerGpuGiB = reqKvGiBPerGpu * perGpuConc;
  const singleGpuStepMs = (((weightsPerGpuGiB + kvActivePerGpuGiB) * gibToGB) / effectiveBwGBs) * 1000;

  // Communication calculation per generated token
  const layers = model.layers;
  const hiddenBytes = model.hiddenDim * 2; // FP16 activation vector per token

  let allReduceCountPerToken = 0;
  let commOverheadMsPerToken = 0;
  let ppBubbleRatioPct = 0;
  let computeMemMsPerToken = singleGpuStepMs;
  let ppStageStepMs = singleGpuStepMs;
  let ppBubbleFraction = 0;

  if (gpus === 1) {
    computeMemMsPerToken = singleGpuStepMs;
    commOverheadMsPerToken = 0;
  } else if (input.strategy === 'tp') {
    // 2 blocking AllReduces per transformer layer (Attention + MLP)
    allReduceCountPerToken = 2 * layers;
    const msgMB = (hiddenBytes * Math.min(8, input.concurrency)) / 1e6;
    const ringFactor = (2 * (gpus - 1)) / gpus;
    const bwCostMs = (msgMB * ringFactor) / link.bwGBs;
    const latCostMs = (link.latencyUs / 1000) * Math.log2(gpus) * 1.4;
    commOverheadMsPerToken = allReduceCountPerToken * (latCostMs + bwCostMs);
    computeMemMsPerToken = singleGpuStepMs;
  } else if (input.strategy === 'pp') {
    // PP sends activations once between stage boundaries: gpus - 1 point-to-point hops
    allReduceCountPerToken = 0;
    const p2pMsgMB = (hiddenBytes * Math.min(8, input.concurrency)) / 1e6;
    const p2pHopMs = link.latencyUs / 1000 + p2pMsgMB / link.bwGBs;
    commOverheadMsPerToken = (gpus - 1) * p2pHopMs;
    const microbatches = Math.max(1, Math.min(input.concurrency, gpus * 2));
    ppBubbleFraction = (gpus - 1) / (microbatches + gpus - 1);
    ppBubbleRatioPct = ppBubbleFraction * 100;
    ppStageStepMs = singleGpuStepMs + p2pHopMs;
    // PP keeps total weights/layers across all stages so single-request decode does NOT speed up by gpus!
    computeMemMsPerToken = singleGpuStepMs * gpus * (1 + ppBubbleFraction * 0.45);
  } else {
    // DP replicas: zero inter-GPU communication per step
    allReduceCountPerToken = 0;
    commOverheadMsPerToken = 0;
    computeMemMsPerToken = singleGpuStepMs;
  }

  const effectiveTpotMs = computeMemMsPerToken + commOverheadMsPerToken;
  const commSharePct =
    effectiveTpotMs > 0 ? (commOverheadMsPerToken / effectiveTpotMs) * 100 : 0;

  const perRequestTokPerSec = effectiveTpotMs > 0 ? 1000 / effectiveTpotMs : 0;
  const effectiveBatchInFlight =
    input.strategy === 'dp'
      ? input.concurrency
      : Math.min(input.concurrency, 32);
  const clusterThroughputTokPerSec = !fitsInVram
    ? 0
    : input.strategy === 'pp' && gpus > 1
      ? (1000 / ppStageStepMs) * (1 - ppBubbleFraction) * effectiveBatchInFlight
      : perRequestTokPerSec * effectiveBatchInFlight;

  let verdictTitle = '配置均衡';
  let verdictReason =
    '權重順利切分或複製到各卡，且通訊延遲在合理範圍內。';

  if (!fitsInVram) {
    verdictTitle = '單卡 VRAM 超限（無法裝載或 KV 不足）';
    verdictReason =
      input.strategy === 'dp'
        ? `DP 不拆分權重，每張卡都必須塞進完整 ${weightsTotalGiB.toFixed(1)} GiB 模型；改用 TP 或 PP 才放得下。`
        : `目前每卡需 ${weightsPerGpuGiB.toFixed(1)} GiB 權重與 KV 空間，建議增加卡數或套用 FP8 / INT4 量化。`;
  } else if (gpus > 1 && input.strategy === 'tp' && input.interconnect === 'pcie4') {
    verdictTitle = '警告：PCIe 上跑 TP 陷入 AllReduce 延遲地獄';
    verdictReason = `每個 token 要同步做 ${allReduceCountPerToken} 次 AllReduce，PCIe 通訊吃掉 ${commSharePct.toFixed(0)}% 時間！無 NVLink 時改用 PP 或量化會更划算。`;
  } else if (gpus > 1 && input.strategy === 'dp' && fitsInVram) {
    verdictTitle = '單卡放得下：DP 零通訊擴展效率最高';
    verdictReason = `${gpus} 張卡各自獨立服務請求，完全沒有 AllReduce 或 PP bubble 損耗，總吞吐線性放大。`;
  } else if (gpus > 1 && input.strategy === 'pp') {
    verdictTitle = 'PP 省下通訊頻寬，但單筆延遲較 TP 慢';
    verdictReason = `Pipeline Bubble 約佔 ${ppBubbleRatioPct.toFixed(0)}%，適合多並發吞吐或無 NVLink 的跨機部署，但單筆 TTFT 與 TPOT 不會像 TP 般縮短。`;
  } else if (gpus > 1 && input.strategy === 'tp' && input.interconnect === 'nvlink') {
    verdictTitle = 'NVLink + TP：低延遲大模型首選';
    verdictReason = `高速互連將 ${allReduceCountPerToken} 次 AllReduce 壓到只佔 ${commSharePct.toFixed(0)}%，成功同時切分 VRAM 並加速單請求生成。`;
  }

  return {
    gpuName: gpu.name,
    modelName: model.name,
    numGpus: gpus,
    strategy: input.strategy,
    interconnect: input.interconnect,
    weightsTotalGiB,
    weightsPerGpuGiB,
    usableVramPerGpuGiB,
    kvHeadroomPerGpuGiB,
    fitsInVram,
    allReduceCountPerToken,
    computeMemMsPerToken,
    commOverheadMsPerToken,
    commSharePct,
    effectiveTpotMs,
    ppBubbleRatioPct,
    clusterThroughputTokPerSec,
    perRequestTokPerSec,
    verdictTitle,
    verdictReason,
  };
}
