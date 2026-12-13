export type GpuId = 'l4' | 't4' | 'a100' | 'h100';
export type PrecisionId = 'bf16' | 'fp8' | 'int4';

export interface GpuSpec {
  id: GpuId;
  name: string;
  shortName: string;
  arch: string;
  vramTotalGB: number;
  usableVramGiB: number;
  memBandwidthGBs: number;
  bf16Tflops: number;
  fp8Tflops: number | null;
  tag?: string;
  note: string;
}

export interface PrecisionSpec {
  id: PrecisionId;
  label: string;
  shortLabel: string;
  bytesPerWeight: number;
  bytesPerKv: number;
  useFp8Compute: boolean;
  note: string;
}

export const GPU_PRESETS: readonly GpuSpec[] = [
  {
    id: 'l4',
    name: 'NVIDIA L4 (24 GB)',
    shortName: 'L4 ★',
    arch: 'Ada Lovelace',
    vramTotalGB: 24,
    usableVramGiB: 22.5,
    memBandwidthGBs: 300,
    bf16Tflops: 121,
    fp8Tflops: 242,
    tag: 'Colab 實戰主卡',
    note: '開啟 ECC 後 nvidia-smi 約 22.5 GiB、PyTorch 可見 22.03 GiB（15 GiB 權重後餘 6.84 GiB）；GDDR6 規格 300 GB/s（512 MiB 讀取實測約 248 GB/s、copy 約 202 GB/s），72W 持續 BF16 實測 58.4 TFLOPS，支援原生 FP8。',
  },
  {
    id: 't4',
    name: 'NVIDIA T4 (16 GB)',
    shortName: 'T4',
    arch: 'Turing',
    vramTotalGB: 16,
    usableVramGiB: 15.0,
    memBandwidthGBs: 320,
    bf16Tflops: 65,
    fp8Tflops: null,
    tag: 'Stage 5 基準卡',
    note: 'Turing 架構無原生 BF16 與 FP8 Tensor Core，FP16 峰值 65 TFLOPS。',
  },
  {
    id: 'a100',
    name: 'NVIDIA A100 (80 GB SXM)',
    shortName: 'A100',
    arch: 'Ampere',
    vramTotalGB: 80,
    usableVramGiB: 79.2,
    memBandwidthGBs: 2039,
    bf16Tflops: 312,
    fp8Tflops: null,
    note: 'HBM2e 頻寬達 2,039 GB/s，是 L4 的 6.8 倍，但尚未內建原生 FP8 算力。',
  },
  {
    id: 'h100',
    name: 'NVIDIA H100 (80 GB SXM)',
    shortName: 'H100',
    arch: 'Hopper',
    vramTotalGB: 80,
    usableVramGiB: 79.2,
    memBandwidthGBs: 3350,
    bf16Tflops: 989,
    fp8Tflops: 1979,
    note: 'HBM3 3,350 GB/s 配上 989 TFLOPS BF16，Ridge Point 約 295 FLOPs/Byte。',
  },
] as const;

export const PRECISION_PRESETS: readonly PrecisionSpec[] = [
  {
    id: 'bf16',
    label: 'BF16 / FP16',
    shortLabel: 'BF16',
    bytesPerWeight: 2,
    bytesPerKv: 2,
    useFp8Compute: false,
    note: '基準精度：每個權重與 KV 元素各佔 2 Bytes。',
  },
  {
    id: 'fp8',
    label: 'FP8 (W8A8)',
    shortLabel: 'FP8',
    bytesPerWeight: 1,
    bytesPerKv: 1,
    useFp8Compute: true,
    note: '權重與 KV Cache 減半為 1 Byte；Ada/Hopper 可啟用倍速 FP8 Tensor Core。',
  },
  {
    id: 'int4',
    label: 'INT4 (AWQ)',
    shortLabel: 'INT4 AWQ',
    bytesPerWeight: 0.55,
    bytesPerKv: 2,
    useFp8Compute: false,
    note: '權重壓縮至 ~0.55 Bytes/param（含 group scale），計算時反量化回 FP16；KV Cache 仍維持 FP16。',
  },
] as const;

export function getGpuSpec(id: GpuId): GpuSpec {
  const found = GPU_PRESETS.find((gpu) => gpu.id === id);
  if (!found) throw new Error(`Unknown GPU id: ${id}`);
  return found;
}

export function getPrecisionSpec(id: PrecisionId): PrecisionSpec {
  const found = PRECISION_PRESETS.find((p) => p.id === id);
  if (!found) throw new Error(`Unknown Precision id: ${id}`);
  return found;
}

export interface EffectivePeakResult {
  peakTflops: number;
  usedNativeFp8: boolean;
  fallbackNote: string | null;
}

/**
 * Determine achievable peak Tensor Core TFLOPS for a GPU + precision combination.
 * T4 and A100 lack native FP8 Tensor Cores, so W8A8 falls back to FP16/BF16 compute.
 */
export function getEffectivePeakTflops(
  gpu: GpuSpec,
  precision: PrecisionSpec,
): EffectivePeakResult {
  if (precision.useFp8Compute) {
    if (gpu.fp8Tflops !== null) {
      return {
        peakTflops: gpu.fp8Tflops,
        usedNativeFp8: true,
        fallbackNote: null,
      };
    }
    return {
      peakTflops: gpu.bf16Tflops,
      usedNativeFp8: false,
      fallbackNote: `${gpu.shortName} 無原生 FP8 Tensor Core，算力上限退回 ${gpu.bf16Tflops} TFLOPS（但記憶體搬運仍享 1 Byte 減半）。`,
    };
  }
  return {
    peakTflops: gpu.bf16Tflops,
    usedNativeFp8: false,
    fallbackNote: null,
  };
}

/**
 * Hardware Ridge Point (FLOPs / Byte) = Peak Compute (FLOP/s) / Memory Bandwidth (Byte/s).
 * Since TFLOPS = 1e12 FLOP/s and GB/s = 1e9 Byte/s, ratio = (peakTflops * 1000) / memBandwidthGBs.
 */
export function computeRidgePoint(peakTflops: number, memBandwidthGBs: number): number {
  return (peakTflops * 1000) / memBandwidthGBs;
}
