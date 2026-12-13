import { describe, expect, it } from 'vitest';
import {
  computeRidgePoint,
  getEffectivePeakTflops,
  getGpuSpec,
  getPrecisionSpec,
} from '../physics/hardware';
import { computeKvBytesPerToken, getModelSpec } from '../physics/models';
import {
  comparePrefillDecodeCalibration,
  elapsedMsToVisualProgress,
  simulatePrefillDecode,
  visualProgressToElapsedMs,
} from '../physics/prefillDecode';
import {
  batchSizeFromTargetAI,
  evaluateMeasuredHardwareRoof,
  evaluateRooflineCalibration,
  simulateRoofline,
} from '../physics/roofline';

describe('Hardware & Model Physics Constants', () => {
  it('computes exact Llama-3-8B BF16 KV cache per token as 131,072 bytes (128 KiB)', () => {
    const llama8b = getModelSpec('llama3-8b');
    const bf16 = getPrecisionSpec('bf16');
    expect(computeKvBytesPerToken(llama8b, bf16.bytesPerKv)).toBe(131072);
  });

  it('computes exact Ridge Points for L4, T4, and H100', () => {
    const l4 = getGpuSpec('l4');
    const t4 = getGpuSpec('t4');
    const h100 = getGpuSpec('h100');

    expect(computeRidgePoint(l4.bf16Tflops, l4.memBandwidthGBs)).toBeCloseTo(403.33, 2);
    expect(computeRidgePoint(t4.bf16Tflops, t4.memBandwidthGBs)).toBeCloseTo(203.125, 3);
    expect(computeRidgePoint(h100.bf16Tflops, h100.memBandwidthGBs)).toBeCloseTo(295.22, 2);
  });

  it('falls back to FP16/BF16 compute when FP8 is selected on T4 or A100', () => {
    const t4 = getGpuSpec('t4');
    const fp8 = getPrecisionSpec('fp8');
    const peak = getEffectivePeakTflops(t4, fp8);
    expect(peak.peakTflops).toBe(65);
    expect(peak.usedNativeFp8).toBe(false);
    expect(peak.fallbackNote).toBeTruthy();
  });
});

describe('Prefill vs Decode Simulator', () => {
  it('returns null TPOT when outputTokens === 1', () => {
    const res = simulatePrefillDecode({
      gpuId: 'l4',
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      promptTokens: 512,
      outputTokens: 1,
      queueWaitMs: 0,
      overheadMsPerStep: 0.5,
    });
    expect(res.tpotMs).toBeNull();
    expect(res.decodeTokPerSec).toBeNull();
    expect(res.tokenTimestampsMs).toHaveLength(1);
    expect(res.tokenTimestampsMs[0]).toBeCloseTo(res.ttftMs, 6);
  });

  it('satisfies TTFT + TPOT * (O - 1) = totalLatencyMs and detects VRAM overflow on L4 70B BF16', () => {
    const okRes = simulatePrefillDecode({
      gpuId: 'l4',
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      promptTokens: 512,
      outputTokens: 32,
      queueWaitMs: 25,
      overheadMsPerStep: 0.8,
    });
    expect(okRes.fitsInVram).toBe(true);
    expect(okRes.tpotMs).not.toBeNull();
    expect(okRes.ttftMs + okRes.tpotMs! * 31).toBeCloseTo(okRes.totalLatencyMs, 6);
    expect(okRes.prefillAI).toBeGreaterThan(okRes.ridgePoint);
    expect(okRes.decodeAI).toBeLessThan(10);

    const overflowRes = simulatePrefillDecode({
      gpuId: 'l4',
      modelId: 'llama3-70b',
      precisionId: 'bf16',
      promptTokens: 512,
      outputTokens: 16,
      queueWaitMs: 0,
      overheadMsPerStep: 0.8,
    });
    expect(overflowRes.fitsInVram).toBe(false);
  });

  it('matches Stage 5 T4 calibration arithmetic and diagnoses small-model overhead', () => {
    const t4Small = simulatePrefillDecode({
      gpuId: 't4',
      modelId: 'smollm2-135m',
      precisionId: 'int4',
      promptTokens: 64,
      outputTokens: 32,
      queueWaitMs: 0,
      overheadMsPerStep: 0,
    });
    const diff = comparePrefillDecodeCalibration(t4Small, {
      ttftMs: 6.96,
      tpotMs: 2.59,
      outputTokens: 32,
    });
    expect(diff.measuredEndToEndMs).toBeCloseTo(6.96 + 2.59 * 31, 4);
    expect(diff.tpotRatio!).toBeGreaterThan(2.2);
    expect(diff.diagnosisText).toContain('CUDA kernel');
  });

  it('maps two-zone visual pacing cleanly at boundaries and round-trips accurately', () => {
    expect(visualProgressToElapsedMs(0, 20, 1000)).toBeCloseTo(0, 6);
    expect(visualProgressToElapsedMs(0.35, 20, 1000)).toBeCloseTo(20, 6);
    expect(visualProgressToElapsedMs(1, 20, 1000)).toBeCloseTo(1000, 6);

    const midDecodeProgress = elapsedMsToVisualProgress(510, 20, 1000);
    expect(visualProgressToElapsedMs(midDecodeProgress, 20, 1000)).toBeCloseTo(510, 4);

    // Edge case: 1-token output (totalLatencyMs === ttftMs)
    expect(visualProgressToElapsedMs(0.5, 25, 25)).toBeCloseTo(12.5, 6);
    expect(elapsedMsToVisualProgress(12.5, 25, 25)).toBeCloseTo(0.5, 6);
  });
});

describe('Roofline Simulator', () => {
  it('places batch=1 Decode near 1 FLOP/Byte and strictly below L4 ridge point', () => {
    const res = simulateRoofline({
      gpuId: 'l4',
      compareGpuId: 'h100',
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      batchSize: 1,
      contextLen: 1024,
      promptLen: 512,
    });
    expect(res.decodePoint.ai).toBeCloseTo(1.0, 1);
    expect(res.decodePoint.regime).toBe('memory-bound');
    expect(res.prefillPoint.ai).toBeGreaterThan(res.primaryCurve.ridgePoint);
    expect(res.compareCurve?.ridgePoint).toBeCloseTo(295.22, 2);
  });

  it('demonstrates long context pulling high-batch Decode back via KV Cache traffic share', () => {
    const shortCtx = simulateRoofline({
      gpuId: 'l4',
      compareGpuId: null,
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      batchSize: 256,
      contextLen: 256,
      promptLen: 512,
    });
    const longCtx = simulateRoofline({
      gpuId: 'l4',
      compareGpuId: null,
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      batchSize: 256,
      contextLen: 16384,
      promptLen: 512,
    });
    expect(longCtx.decodePoint.kvTrafficSharePct).toBeGreaterThan(
      shortCtx.decodePoint.kvTrafficSharePct,
    );
    expect(longCtx.decodePoint.ai).toBeLessThan(shortCtx.decodePoint.ai);
  });

  it('inverts target AI cleanly back to clamped batchSize [1, 1024]', () => {
    const sim = simulateRoofline({
      gpuId: 'l4',
      compareGpuId: null,
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      batchSize: 64,
      contextLen: 1024,
      promptLen: 512,
    });
    const recovered = batchSizeFromTargetAI('llama3-8b', 'bf16', 1024, sim.decodePoint.ai);
    expect(Math.abs(recovered - 64)).toBeLessThanOrEqual(1);
    expect(batchSizeFromTargetAI('llama3-8b', 'bf16', 1024, 0.1)).toBe(1);
    expect(batchSizeFromTargetAI('llama3-8b', 'bf16', 1024, 5000)).toBe(1024);
  });

  it('evaluates Stage 5 T4 C=4 throughput calibration cleanly', () => {
    const evalRes = evaluateRooflineCalibration(
      {
        gpuId: 't4',
        compareGpuId: null,
        modelId: 'smollm2-135m',
        precisionId: 'int4',
        contextLen: 128,
        promptLen: 64,
      },
      861.15,
      4,
    );
    expect(evalRes.achievedTflops).toBeGreaterThan(0);
    expect(evalRes.fitsUnderCeiling).toBe(true);
    expect(evalRes.efficiencyPct).toBeLessThan(100);
  });

  it('evaluates real L4 measured hardware roofline (225.2 GB/s, 66.58 TFLOPS) and flags L2 overshoot', () => {
    const l4Sim = simulateRoofline({
      gpuId: 'l4',
      compareGpuId: null,
      modelId: 'llama3-8b',
      precisionId: 'bf16',
      batchSize: 1,
      contextLen: 1024,
      promptLen: 512,
    });
    const hw = evaluateMeasuredHardwareRoof(l4Sim.primaryCurve, 225.2, 66.58);
    expect(hw.bwEfficiencyPct).toBeCloseTo(75.07, 1);
    expect(hw.computeEfficiencyPct).toBeCloseTo(55.02, 1);
    expect(hw.measuredRidgePoint).toBeCloseTo(295.65, 1);
    expect(hw.diagnosisText).toContain('75.1%');

    const l2Overshoot = evaluateMeasuredHardwareRoof(l4Sim.primaryCurve, 780, 120);
    expect(l2Overshoot.diagnosisText).toContain('L2 Cache');
  });
});
