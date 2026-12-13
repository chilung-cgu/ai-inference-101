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
import { simulateKvCache } from '../physics/kvCache';
import { simulatePagedAttention } from '../physics/pagedAttention';
import { simulateBatchingScheduler } from '../physics/batchingScheduler';
import { simulateQueueingGoodput } from '../physics/queueingGoodput';
import {
  FAULT_SCENARIO_PRESETS,
  simulateMetricsTelemetry,
} from '../physics/metricsDiagnostics';
import { simulateMultiGpu } from '../physics/multiGpu';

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

describe('Phase 2 Physics Models (03 - 08)', () => {
  it('03 kvCache computes exact Llama-3-8B weights + 128 KiB/tok KV headroom and INT4 unlock', () => {
    const bf16 = simulateKvCache({
      gpuId: 'l4',
      modelId: 'llama3-8b',
      weightPrecision: 'bf16',
      kvDtype: 'fp16',
      gpuMemoryUtilization: 0.9,
      contextLen: 4096,
      concurrency: 16,
    });
    expect(bf16.kvKiBPerToken).toBe(128);
    expect(bf16.kvPerRequestMiB).toBe(512);
    expect(bf16.status).toBe('oom-kv');

    const int4Fp8Kv = simulateKvCache({
      gpuId: 'l4',
      modelId: 'llama3-8b',
      weightPrecision: 'int4',
      kvDtype: 'fp8',
      gpuMemoryUtilization: 0.9,
      contextLen: 4096,
      concurrency: 32,
    });
    expect(int4Fp8Kv.kvKiBPerToken).toBe(64);
    expect(int4Fp8Kv.status).toBe('healthy');
    expect(int4Fp8Kv.maxConcurrentRequests).toBeGreaterThan(32);
  });

  it('04 pagedAttention slashes contiguous fragmentation and shares prefix blocks under APC', () => {
    const noApc = simulatePagedAttention({
      blockSizeTokens: 16,
      maxModelLen: 16384,
      kvPoolTokensCapacity: 65536,
      kvBytesPerToken: 128 * 1024,
      activeRequests: 8,
      avgPromptTokens: 1280,
      avgGenTokens: 256,
      sharedSystemPromptTokens: 1024,
      enablePrefixCaching: false,
    });
    expect(noApc.pagedMemorySavedVsContiguousPct).toBeGreaterThan(80);
    expect(noApc.pagedMaxConcurrency).toBeGreaterThan(noApc.contiguousMaxConcurrency);
    expect(noApc.sharedPrefixBlocks).toBe(0);

    const withApc = simulatePagedAttention({
      blockSizeTokens: 16,
      maxModelLen: 16384,
      kvPoolTokensCapacity: 65536,
      kvBytesPerToken: 128 * 1024,
      activeRequests: 8,
      avgPromptTokens: 1280,
      avgGenTokens: 256,
      sharedSystemPromptTokens: 1024,
      enablePrefixCaching: true,
    });
    expect(withApc.sharedPrefixBlocks).toBe(64);
    expect(withApc.prefixSavedTokens).toBeGreaterThan(0);
    expect(withApc.pagedAllocatedBlocks).toBeLessThan(noApc.pagedAllocatedBlocks);

    // Exact physical conservation without double-counting shared prefix blocks:
    // physicalUsedTokens + pagedTailWasteTokens === pagedAllocatedTokens
    expect(noApc.physicalUsedTokens + noApc.pagedTailWasteTokens).toBe(noApc.pagedAllocatedTokens);
    expect(withApc.physicalUsedTokens + withApc.pagedTailWasteTokens).toBe(withApc.pagedAllocatedTokens);

    // Exact review case: 8 reqs, shared 512 tok, APC=true -> ~98.2% physical fill (never clamped 100%)
    const apc512 = simulatePagedAttention({
      blockSizeTokens: 16,
      maxModelLen: 8192,
      kvPoolTokensCapacity: 65536,
      kvBytesPerToken: 128 * 1024,
      activeRequests: 8,
      avgPromptTokens: 640,
      avgGenTokens: 256,
      sharedSystemPromptTokens: 512,
      enablePrefixCaching: true,
    });
    expect(apc512.physicalUsedTokens + apc512.pagedTailWasteTokens).toBe(apc512.pagedAllocatedTokens);
    expect(apc512.pagedPhysicalUtilizationPct).toBeGreaterThan(95);
    expect(apc512.pagedPhysicalUtilizationPct).toBeLessThan(99.5);
    expect(apc512.logicalToPhysicalRatio).toBeGreaterThan(1.5);
  });

  it('05 batchingScheduler contrasts static bubbles, continuous HoL spike, and chunked prefill rescue', () => {
    const stat = simulateBatchingScheduler({
      mode: 'static',
      maxBatchSize: 4,
      longPrefillTokens: 4096,
      prefillChunkSize: 512,
      shortDecodeSteps: 8,
      longDecodeSteps: 22,
      speculativeEnabled: false,
    });
    const cont = simulateBatchingScheduler({
      mode: 'continuous',
      maxBatchSize: 4,
      longPrefillTokens: 4096,
      prefillChunkSize: 512,
      shortDecodeSteps: 8,
      longDecodeSteps: 22,
      speculativeEnabled: false,
    });
    const chunked = simulateBatchingScheduler({
      mode: 'chunked-prefill',
      maxBatchSize: 4,
      longPrefillTokens: 4096,
      prefillChunkSize: 512,
      shortDecodeSteps: 8,
      longDecodeSteps: 22,
      speculativeEnabled: false,
    });

    expect(stat.bubbleWastePct).toBeGreaterThan(cont.bubbleWastePct);
    expect(cont.truncated).toBe(false);
    expect(chunked.truncated).toBe(false);
    expect(cont.p99ItlMs!).toBeGreaterThan(150);
    expect(chunked.p99ItlMs!).toBeLessThan(cont.p99ItlMs! * 0.45);

    // Shared arrival workload invariant across all 3 modes: exact same requests & tokens
    expect(stat.totalRequests).toBe(8);
    expect(cont.totalRequests).toBe(stat.totalRequests);
    expect(chunked.totalRequests).toBe(stat.totalRequests);
    expect(stat.completedRequests).toBe(stat.totalRequests);
    expect(cont.completedRequests).toBe(cont.totalRequests);
    expect(chunked.completedRequests).toBe(chunked.totalRequests);
    expect(cont.totalDecodeTokens).toBe(stat.totalDecodeTokens);
    expect(chunked.totalDecodeTokens).toBe(stat.totalDecodeTokens);

    // Speculative decoding runs the exact same token count faster without double-counting
    const spec = simulateBatchingScheduler({
      mode: 'chunked-prefill',
      maxBatchSize: 4,
      longPrefillTokens: 4096,
      prefillChunkSize: 512,
      shortDecodeSteps: 8,
      longDecodeSteps: 22,
      speculativeEnabled: true,
    });
    expect(spec.truncated).toBe(false);
    expect(spec.totalDecodeTokens).toBe(chunked.totalDecodeTokens);
    expect(spec.throughputTokPerSec!).toBeGreaterThan(chunked.throughputTokPerSec! * 1.25);
    expect(spec.throughputTokPerSec!).toBeLessThan(chunked.throughputTokPerSec! * 2.1);

    // Boundary regression test: 4 slots, 8192-tok prompt, 128-tok chunk, spec OFF -> all 3 finish 8 reqs / 78 tokens cleanly
    for (const mode of ['static', 'continuous', 'chunked-prefill'] as const) {
      const boundary = simulateBatchingScheduler({
        mode,
        maxBatchSize: 4,
        longPrefillTokens: 8192,
        prefillChunkSize: 128,
        shortDecodeSteps: 8,
        longDecodeSteps: 22,
        speculativeEnabled: false,
      });
      expect(boundary.truncated).toBe(false);
      expect(boundary.completedRequests).toBe(8);
      expect(boundary.totalDecodeTokens).toBe(78);
      expect(boundary.throughputTokPerSec).not.toBeNull();
      expect(boundary.p99ItlMs).not.toBeNull();
    }

    // Truncated guard test: if iteration safety limit hits, return truncated=true and nulls (never partial numbers)
    const truncatedRun = simulateBatchingScheduler({
      mode: 'chunked-prefill',
      maxBatchSize: 4,
      longPrefillTokens: 8192,
      prefillChunkSize: 128,
      shortDecodeSteps: 8,
      longDecodeSteps: 22,
      speculativeEnabled: false,
      maxIterationsOverride: 10,
    });
    expect(truncatedRun.truncated).toBe(true);
    expect(truncatedRun.completedRequests).toBeLessThan(truncatedRun.totalRequests);
    expect(truncatedRun.throughputTokPerSec).toBeNull();
    expect(truncatedRun.avgItlMs).toBeNull();
    expect(truncatedRun.p99ItlMs).toBeNull();
  });

  it('06 queueingGoodput exhibits SLO Goodput collapse, Coordinated Omission gap, and unstable overload state', () => {
    const healthy = simulateQueueingGoodput({
      arrivalRateRps: 4,
      serviceCapacityRps: 12,
      cvSquared: 1,
      ttftSloMs: 500,
      tpotSloMs: 50,
      avgOutputTokens: 256,
      closedLoopConcurrency: 8,
    });
    const nearSat = simulateQueueingGoodput({
      arrivalRateRps: 11.4,
      serviceCapacityRps: 12,
      cvSquared: 2.5,
      ttftSloMs: 500,
      tpotSloMs: 50,
      avgOutputTokens: 256,
      closedLoopConcurrency: 8,
    });
    const overloaded = simulateQueueingGoodput({
      arrivalRateRps: 15,
      serviceCapacityRps: 12,
      cvSquared: 1,
      ttftSloMs: 500,
      tpotSloMs: 50,
      avgOutputTokens: 256,
      closedLoopConcurrency: 8,
    });

    expect(healthy.hasSteadyState).toBe(true);
    expect(healthy.sloPassRatePct).toBeGreaterThan(80);
    expect(healthy.littlesLawConcurrency).toBeGreaterThan(0);

    expect(nearSat.hasSteadyState).toBe(true);
    expect(nearSat.ttftTrueP95Ms).toBeGreaterThan(nearSat.ttftOmittedP95Ms * 2);
    expect(nearSat.goodputRps).toBeLessThan(nearSat.rawThroughputRps * 0.25);
    expect(nearSat.littlesLawConcurrency!).toBeGreaterThan(healthy.littlesLawConcurrency!);

    // Non-stationary overload (lambda > mu): NO steady-state Little's Law L
    expect(overloaded.hasSteadyState).toBe(false);
    expect(overloaded.littlesLawConcurrency).toBeNull();
    expect(overloaded.queueWaitMs).toBeNull();
    expect(overloaded.backlogGrowthRps).toBe(3);
    expect(overloaded.goodputRps).toBe(0);
  });

  it('07 metricsDiagnostics produces distinct signatures for KV thrash vs unchunked prefill vs hardware throttle', () => {
    const kvPreset = FAULT_SCENARIO_PRESETS.find((p) => p.id === 'kv-thrash')!;
    const kvRes = simulateMetricsTelemetry({
      scenario: 'kv-thrash',
      trafficLoadPct: kvPreset.trafficLoadPct,
      kvHeadroomPct: kvPreset.kvHeadroomPct,
      chunkedPrefillEnabled: kvPreset.chunkedPrefillEnabled,
    });
    expect(kvRes.peakKvPct).toBeGreaterThan(95);
    expect(kvRes.totalPreemptions).toBeGreaterThan(0);

    const prefillRes = simulateMetricsTelemetry({
      scenario: 'prefill-spike',
      trafficLoadPct: 72,
      kvHeadroomPct: 38,
      chunkedPrefillEnabled: false,
    });
    expect(prefillRes.totalPreemptions).toBe(0);
    expect(prefillRes.peakTpotMs).toBeGreaterThan(70);

    const prefillMitigated = simulateMetricsTelemetry({
      scenario: 'prefill-spike',
      trafficLoadPct: 72,
      kvHeadroomPct: 38,
      chunkedPrefillEnabled: true,
    });
    expect(prefillMitigated.peakTpotMs).toBeLessThan(45);
    expect(prefillMitigated.peakTtftMs).toBeGreaterThan(650);
  });

  it('08 multiGpu exposes PCIe AllReduce penalty vs NVLink TP, PP tradeoff, and DP for single-GPU fits', () => {
    const tpNvlink = simulateMultiGpu({
      gpuId: 'a100',
      modelId: 'llama3-70b',
      precision: 'bf16',
      numGpus: 4,
      strategy: 'tp',
      interconnect: 'nvlink',
      concurrency: 8,
      avgSeqLen: 2048,
    });
    const tpPcie = simulateMultiGpu({
      gpuId: 'a100',
      modelId: 'llama3-70b',
      precision: 'bf16',
      numGpus: 4,
      strategy: 'tp',
      interconnect: 'pcie4',
      concurrency: 8,
      avgSeqLen: 2048,
    });
    expect(tpNvlink.allReduceCountPerToken).toBe(160);
    expect(tpPcie.commSharePct!).toBeGreaterThan(tpNvlink.commSharePct!);
    expect(tpPcie.effectiveTpotMs!).toBeGreaterThan(tpNvlink.effectiveTpotMs!);
    expect(tpNvlink.clusterThroughputTokPerSec!).toBeCloseTo(
      tpNvlink.perRequestTokPerSec! * tpNvlink.effectiveBatchInFlight,
      5,
    );

    const dp8b = simulateMultiGpu({
      gpuId: 'l4',
      modelId: 'llama3-8b',
      precision: 'int4',
      numGpus: 4,
      strategy: 'dp',
      interconnect: 'pcie4',
      concurrency: 16,
      avgSeqLen: 2048,
    });
    expect(dp8b.fitsInVram).toBe(true);
    expect(dp8b.commOverheadMsPerToken).toBe(0);
    expect(dp8b.clusterThroughputTokPerSec!).toBeCloseTo(
      dp8b.perRequestTokPerSec! * dp8b.effectiveBatchInFlight,
      5,
    );

    // Exact review case: 4x L4, Llama-3-8B, BF16, PCIe, C=8 under PP -> exact token conservation
    const pp8b = simulateMultiGpu({
      gpuId: 'l4',
      modelId: 'llama3-8b',
      precision: 'bf16',
      numGpus: 4,
      strategy: 'pp',
      interconnect: 'pcie4',
      concurrency: 8,
      avgSeqLen: 2048,
    });
    expect(pp8b.fitsInVram).toBe(true);
    expect(pp8b.clusterThroughputTokPerSec!).toBeCloseTo(
      pp8b.perRequestTokPerSec! * pp8b.effectiveBatchInFlight,
      5,
    );

    // PP pipelining sustains high multi-request cluster throughput while single-request TPOT stays slower than NVLink TP
    const ppPcie = simulateMultiGpu({
      gpuId: 'a100',
      modelId: 'llama3-70b',
      precision: 'bf16',
      numGpus: 4,
      strategy: 'pp',
      interconnect: 'pcie4',
      concurrency: 16,
      avgSeqLen: 2048,
    });
    expect(ppPcie.fitsInVram).toBe(true);
    expect(ppPcie.clusterThroughputTokPerSec!).toBeCloseTo(
      ppPcie.perRequestTokPerSec! * ppPcie.effectiveBatchInFlight,
      5,
    );
    expect(tpNvlink.effectiveTpotMs!).toBeLessThan(ppPcie.effectiveTpotMs!);

    // OOM 1x L4 + Llama-3-70B returns nulls (rendered as N/A in UI, never fake tok/s)
    const oom70b = simulateMultiGpu({
      gpuId: 'l4',
      modelId: 'llama3-70b',
      precision: 'bf16',
      numGpus: 1,
      strategy: 'tp',
      interconnect: 'nvlink',
      concurrency: 8,
      avgSeqLen: 2048,
    });
    expect(oom70b.fitsInVram).toBe(false);
    expect(oom70b.perRequestTokPerSec).toBeNull();
    expect(oom70b.clusterThroughputTokPerSec).toBeNull();
    expect(oom70b.effectiveTpotMs).toBeNull();
  });
});
