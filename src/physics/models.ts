export type ModelId = 'llama3-8b' | 'qwen25-7b' | 'llama3-70b' | 'smollm2-135m';

export interface ModelSpec {
  id: ModelId;
  name: string;
  shortName: string;
  paramsB: number;
  layers: number;
  hiddenDim: number;
  numQHeads: number;
  numKvHeads: number;
  headDim: number;
  tag?: string;
  note: string;
}

export const MODEL_PRESETS: readonly ModelSpec[] = [
  {
    id: 'llama3-8b',
    name: 'Llama-3-8B (GQA 8:1)',
    shortName: 'Llama-3-8B ★',
    paramsB: 8.03,
    layers: 32,
    hiddenDim: 4096,
    numQHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    tag: 'Stage 6 主戰模型',
    note: '32 層、8 KV heads、head_dim=128，BF16 每 token KV Cache 剛好 128 KiB。',
  },
  {
    id: 'qwen25-7b',
    name: 'Qwen2.5-7B (GQA 7:1)',
    shortName: 'Qwen2.5-7B',
    paramsB: 7.61,
    layers: 28,
    hiddenDim: 3584,
    numQHeads: 28,
    numKvHeads: 4,
    headDim: 128,
    note: '僅 4 個 KV heads，BF16 每 token KV Cache 只有 56 KiB，高併發特別省記憶體。',
  },
  {
    id: 'llama3-70b',
    name: 'Llama-3-70B (GQA 8:1)',
    shortName: 'Llama-3-70B',
    paramsB: 70.6,
    layers: 80,
    hiddenDim: 8192,
    numQHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    note: '單張 L4 / A100 在 BF16 下放不下，用來對比單卡 VRAM 牆與量化效果。',
  },
  {
    id: 'smollm2-135m',
    name: 'SmolLM2-135M (Stage 5 小模型)',
    shortName: 'SmolLM2-135M',
    paramsB: 0.135,
    layers: 30,
    hiddenDim: 576,
    numQHeads: 9,
    numKvHeads: 3,
    headDim: 64,
    tag: 'Stage 5 實測對照',
    note: '參數僅 0.135B，在 T4 理論搬運下限只有 ~0.3 ms，因此實測延遲主要由排程固定開銷主導。',
  },
] as const;

export function getModelSpec(id: ModelId): ModelSpec {
  const found = MODEL_PRESETS.find((model) => model.id === id);
  if (!found) throw new Error(`Unknown Model id: ${id}`);
  return found;
}

/**
 * Exact KV cache memory per token in bytes:
 * 2 (K and V) * layers * numKvHeads * headDim * bytesPerKv
 */
export function computeKvBytesPerToken(model: ModelSpec, bytesPerKv: number): number {
  return 2 * model.layers * model.numKvHeads * model.headDim * bytesPerKv;
}

/**
 * Total model weights footprint in GiB (1024^3 bytes).
 * Decimal parameter count (paramsB * 1e9) converted to GiB for realistic VRAM comparison.
 */
export function computeModelWeightsGiB(model: ModelSpec, bytesPerWeight: number): number {
  const bytes = model.paramsB * 1e9 * bytesPerWeight;
  return bytes / (1024 ** 3);
}
