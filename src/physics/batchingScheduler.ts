export type SchedulerMode = 'static' | 'continuous' | 'chunked-prefill';

export interface BatchingSchedulerInput {
  mode: SchedulerMode;
  maxBatchSize: number;
  longPrefillTokens: number;
  prefillChunkSize: number;
  shortDecodeSteps: number;
  longDecodeSteps: number;
  speculativeEnabled: boolean;
  maxIterationsOverride?: number;
}

export type SlotPhase = 'prefill' | 'decode' | 'bubble' | 'idle';

export interface TimelineStep {
  stepIndex: number;
  durationMs: number;
  prefillTokens: number;
  activeDecodeCount: number;
  bubbleCount: number;
  hasHolSpike: boolean;
  slots: SlotPhase[];
}

export interface BatchingSchedulerResult {
  mode: SchedulerMode;
  visibleSlots: number;
  steps: TimelineStep[];
  totalTimeMs: number;
  totalRequests: number;
  totalDecodeTokens: number;
  truncated: boolean;
  throughputTokPerSec: number | null;
  avgItlMs: number | null;
  p99ItlMs: number | null;
  holBlockingSpikeMs: number;
  gpuComputeUtilizationPct: number;
  bubbleWastePct: number;
  completedRequests: number;
}

interface WorkloadReqSpec {
  id: number;
  arrivalIter: number;
  promptTokens: number;
  decodeTokens: number;
}

interface ReqRuntimeState extends WorkloadReqSpec {
  prefillRemaining: number;
  decodeRemaining: number;
  lastTokenTimeMs: number | null;
  slotIndex: number | null;
  finished: boolean;
}

const DECODE_BASE_STEP_MS = 18;
const PREFILL_MS_PER_TOKEN = 0.042;

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function buildSharedWorkload(
  slotsCount: number,
  shortSteps: number,
  longSteps: number,
  longPrefill: number,
): WorkloadReqSpec[] {
  const wave2ArrivalIter = Math.min(4, shortSteps);
  const requests: WorkloadReqSpec[] = [];

  // Wave 1: 1 long-output request + (slotsCount - 1) short-output requests
  for (let i = 0; i < slotsCount; i++) {
    requests.push({
      id: i,
      arrivalIter: 0,
      promptTokens: i === 0 ? 256 : 192,
      decodeTokens: i === 0 ? longSteps : shortSteps,
    });
  }

  // Wave 2: 1 heavy long-prompt request + (slotsCount - 1) short requests
  for (let i = 0; i < slotsCount; i++) {
    requests.push({
      id: slotsCount + i,
      arrivalIter: wave2ArrivalIter,
      promptTokens: i === 0 ? longPrefill : 192,
      decodeTokens: shortSteps,
    });
  }

  return requests;
}

export function simulateBatchingScheduler(
  input: BatchingSchedulerInput,
): BatchingSchedulerResult {
  const slotsCount = Math.min(6, Math.max(3, Math.round(input.maxBatchSize)));
  const shortSteps = Math.max(4, Math.round(input.shortDecodeSteps));
  const longSteps = Math.max(shortSteps + 4, Math.round(input.longDecodeSteps));
  const longPrefill = Math.max(256, Math.round(input.longPrefillTokens));
  const chunkSize = Math.max(128, Math.round(input.prefillChunkSize));

  const maxTokensPerDecodeStep = input.speculativeEnabled ? 2 : 1;
  const effectiveDecodeMs = DECODE_BASE_STEP_MS * (input.speculativeEnabled ? 1.12 : 1.0);

  // ALL 3 modes execute the EXACT SAME arrival workload of (2 * slotsCount) requests
  const workload = buildSharedWorkload(slotsCount, shortSteps, longSteps, longPrefill);
  const states: ReqRuntimeState[] = workload.map((spec) => ({
    ...spec,
    prefillRemaining: spec.promptTokens,
    decodeRemaining: spec.decodeTokens,
    lastTokenTimeMs: null,
    slotIndex: null,
    finished: false,
  }));

  const steps: TimelineStep[] = [];
  const decodeItlSamples: number[] = [];
  let nowMs = 0;
  let totalDecodeTokens = 0;
  let totalSlotCycles = 0;
  let activeSlotCycles = 0;
  let bubbleSlotCycles = 0;
  let holBlockingSpikeMs = 0;

  if (input.mode === 'static') {
    // Run Wave 1 as Batch 1 (with tail bubble waits), then Wave 2 as Batch 2
    const batches = [
      states.slice(0, slotsCount),
      states.slice(slotsCount, slotsCount * 2),
    ];

    for (const batch of batches) {
      const batchPrefillTok = batch.reduce((sum, r) => sum + r.prefillRemaining, 0);
      const prefillMs = batchPrefillTok * PREFILL_MS_PER_TOKEN + 8;
      nowMs += prefillMs;
      holBlockingSpikeMs = Math.max(holBlockingSpikeMs, prefillMs);
      for (const r of batch) {
        r.prefillRemaining = 0;
      }

      totalSlotCycles += slotsCount;
      activeSlotCycles += slotsCount;
      if (steps.length < 36) {
        steps.push({
          stepIndex: steps.length,
          durationMs: prefillMs,
          prefillTokens: batchPrefillTok,
          activeDecodeCount: 0,
          bubbleCount: 0,
          hasHolSpike: prefillMs > 45,
          slots: Array.from({ length: slotsCount }, () => 'prefill'),
        });
      }

      while (batch.some((r) => r.decodeRemaining > 0)) {
        const slotPhases: SlotPhase[] = [];
        let active = 0;
        let bubble = 0;
        nowMs += effectiveDecodeMs;

        for (let i = 0; i < slotsCount; i++) {
          const req = batch[i];
          if (req.decodeRemaining > 0) {
            const emitted = Math.min(maxTokensPerDecodeStep, req.decodeRemaining);
            req.decodeRemaining -= emitted;
            totalDecodeTokens += emitted;
            if (req.lastTokenTimeMs !== null) {
              decodeItlSamples.push((nowMs - req.lastTokenTimeMs) / emitted);
            }
            req.lastTokenTimeMs = nowMs;
            if (req.decodeRemaining === 0) req.finished = true;
            slotPhases.push('decode');
            active++;
          } else {
            slotPhases.push('bubble');
            bubble++;
          }
        }

        totalSlotCycles += slotsCount;
        activeSlotCycles += active;
        bubbleSlotCycles += bubble;

        if (steps.length < 36) {
          steps.push({
            stepIndex: steps.length,
            durationMs: effectiveDecodeMs,
            prefillTokens: 0,
            activeDecodeCount: active,
            bubbleCount: bubble,
            hasHolSpike: false,
            slots: slotPhases,
          });
        }
      }
    }
  } else {
    // Continuous or Chunked Prefill:
    // Each freed slot immediately admits the next waiting request by requestId;
    // active decode requests stay in their own slots and track true per-request ITL!
    const slots: Array<ReqRuntimeState | null> = Array.from({ length: slotsCount }, () => null);
    let nextQueueIdx = 0;
    let iter = 0;
    const totalPromptWork = workload.reduce((sum, r) => sum + r.promptTokens, 0);
    const totalDecodeWork = workload.reduce((sum, r) => sum + r.decodeTokens, 0);
    const computedMaxIters = Math.max(
      200,
      Math.ceil(totalPromptWork / chunkSize) + totalDecodeWork + slotsCount * 4 + 32,
    );
    const maxIters =
      input.maxIterationsOverride !== undefined
        ? Math.max(1, Math.round(input.maxIterationsOverride))
        : computedMaxIters;

    while (states.some((r) => !r.finished) && iter < maxIters) {
      // Admit arrived waiting requests into free slots ONLY (never overwrite an active slot)
      for (let sIdx = 0; sIdx < slotsCount; sIdx++) {
        if (slots[sIdx] === null && nextQueueIdx < states.length) {
          const candidate = states[nextQueueIdx];
          if (candidate.arrivalIter <= iter) {
            slots[sIdx] = candidate;
            candidate.slotIndex = sIdx;
            nextQueueIdx++;
          }
        }
      }

      const prefillIndices: number[] = [];
      const decodeIndices: number[] = [];
      for (let sIdx = 0; sIdx < slotsCount; sIdx++) {
        const req = slots[sIdx];
        if (!req) continue;
        if (req.prefillRemaining > 0) {
          prefillIndices.push(sIdx);
        } else if (req.decodeRemaining > 0) {
          decodeIndices.push(sIdx);
        }
      }

      const slotPhases: SlotPhase[] = Array.from({ length: slotsCount }, () => 'idle');
      let prefillTokensThisStep = 0;
      let activeDecodes = 0;
      let bubbleCount = 0;
      let stepDurationMs = 0;
      let hasHolSpike = false;

      if (input.mode === 'continuous' && prefillIndices.length > 0) {
        // Unchunked continuous batching pauses all co-running decode slots to finish prefill!
        for (const sIdx of prefillIndices) {
          const req = slots[sIdx]!;
          prefillTokensThisStep += req.prefillRemaining;
          req.prefillRemaining = 0;
          slotPhases[sIdx] = 'prefill';
          activeSlotCycles++;
        }
        for (const sIdx of decodeIndices) {
          slotPhases[sIdx] = 'bubble';
          bubbleCount++;
          bubbleSlotCycles++;
        }
        stepDurationMs = prefillTokensThisStep * PREFILL_MS_PER_TOKEN + 8;
        nowMs += stepDurationMs;
        holBlockingSpikeMs = Math.max(holBlockingSpikeMs, stepDurationMs);
        hasHolSpike = stepDurationMs > 45;
      } else {
        // Either decode-only iteration OR chunked-prefill co-scheduled with decode
        if (prefillIndices.length > 0) {
          let budget = input.mode === 'chunked-prefill' ? chunkSize : Number.MAX_SAFE_INTEGER;
          for (const sIdx of prefillIndices) {
            if (budget <= 0) {
              slotPhases[sIdx] = 'bubble';
              bubbleCount++;
              bubbleSlotCycles++;
              continue;
            }
            const req = slots[sIdx]!;
            const take = Math.min(budget, req.prefillRemaining);
            req.prefillRemaining -= take;
            budget -= take;
            prefillTokensThisStep += take;
            slotPhases[sIdx] = 'prefill';
            activeSlotCycles++;
          }
        }

        const hasDecode = decodeIndices.length > 0;
        const prefillCostMs =
          prefillTokensThisStep > 0
            ? prefillTokensThisStep * PREFILL_MS_PER_TOKEN * (hasDecode ? 0.75 : 1.0) +
              (hasDecode ? 0 : 8)
            : 0;
        stepDurationMs = (hasDecode ? effectiveDecodeMs : 0) + prefillCostMs;
        nowMs += stepDurationMs;
        if (prefillTokensThisStep > 0) {
          holBlockingSpikeMs = Math.max(holBlockingSpikeMs, stepDurationMs);
          hasHolSpike = prefillCostMs > 55;
        }

        for (const sIdx of decodeIndices) {
          const req = slots[sIdx]!;
          const emitted = Math.min(maxTokensPerDecodeStep, req.decodeRemaining);
          req.decodeRemaining -= emitted;
          totalDecodeTokens += emitted;
          if (req.lastTokenTimeMs !== null) {
            decodeItlSamples.push((nowMs - req.lastTokenTimeMs) / emitted);
          }
          req.lastTokenTimeMs = nowMs;
          slotPhases[sIdx] = 'decode';
          activeDecodes++;
          activeSlotCycles++;

          if (req.decodeRemaining === 0) {
            req.finished = true;
            slots[sIdx] = null;
          }
        }
      }

      totalSlotCycles += slotsCount;

      if (steps.length < 36) {
        steps.push({
          stepIndex: steps.length,
          durationMs: stepDurationMs,
          prefillTokens: prefillTokensThisStep,
          activeDecodeCount: activeDecodes,
          bubbleCount,
          hasHolSpike,
          slots: slotPhases,
        });
      }

      iter++;
    }
  }

  const completedRequests = states.filter((r) => r.finished).length;
  const truncated = completedRequests < workload.length;
  const sortedItl = [...decodeItlSamples].sort((a, b) => a - b);
  const rawAvgItlMs =
    sortedItl.length > 0
      ? sortedItl.reduce((acc, v) => acc + v, 0) / sortedItl.length
      : effectiveDecodeMs;
  const rawP99ItlMs = percentile(sortedItl, 99);

  const totalTimeMs = nowMs;
  const rawThroughputTokPerSec =
    totalTimeMs > 0 ? totalDecodeTokens / (totalTimeMs / 1000) : 0;
  const gpuComputeUtilizationPct =
    totalSlotCycles > 0 ? (activeSlotCycles / totalSlotCycles) * 100 : 0;
  const bubbleWastePct =
    totalSlotCycles > 0 ? (bubbleSlotCycles / totalSlotCycles) * 100 : 0;

  return {
    mode: input.mode,
    visibleSlots: slotsCount,
    steps,
    totalTimeMs,
    totalRequests: workload.length,
    totalDecodeTokens,
    truncated,
    throughputTokPerSec: truncated ? null : rawThroughputTokPerSec,
    avgItlMs: truncated ? null : rawAvgItlMs,
    p99ItlMs: truncated ? null : rawP99ItlMs,
    holBlockingSpikeMs,
    gpuComputeUtilizationPct,
    bubbleWastePct,
    completedRequests,
  };
}
