export type SchedulerMode = 'static' | 'continuous' | 'chunked-prefill';

export interface BatchingSchedulerInput {
  mode: SchedulerMode;
  maxBatchSize: number;
  longPrefillTokens: number;
  prefillChunkSize: number;
  shortDecodeSteps: number;
  longDecodeSteps: number;
  speculativeEnabled: boolean;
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
  totalDecodeTokens: number;
  throughputTokPerSec: number;
  avgItlMs: number;
  p99ItlMs: number;
  holBlockingSpikeMs: number;
  gpuComputeUtilizationPct: number;
  bubbleWastePct: number;
  completedRequests: number;
}

const DECODE_BASE_STEP_MS = 18;
const PREFILL_MS_PER_TOKEN = 0.042;

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

export function simulateBatchingScheduler(
  input: BatchingSchedulerInput,
): BatchingSchedulerResult {
  const slotsCount = Math.min(6, Math.max(3, Math.round(input.maxBatchSize)));
  const shortSteps = Math.max(4, Math.round(input.shortDecodeSteps));
  const longSteps = Math.max(shortSteps + 4, Math.round(input.longDecodeSteps));
  const longPrefill = Math.max(256, Math.round(input.longPrefillTokens));
  const chunkSize = Math.max(128, Math.round(input.prefillChunkSize));

  // Speculative decoding generates multiple accepted tokens per slightly longer verification step
  const acceptedTokensPerStep = input.speculativeEnabled ? 2.0 : 1.0;
  const effectiveDecodeMs = DECODE_BASE_STEP_MS * (input.speculativeEnabled ? 1.12 : 1.0);

  const steps: TimelineStep[] = [];
  const decodeItlSamples: number[] = [];
  let totalTimeMs = 0;
  let totalDecodeTokens = 0;
  let totalSlotCycles = 0;
  let activeSlotCycles = 0;
  let bubbleSlotCycles = 0;
  let completedRequests = 0;
  let holBlockingSpikeMs = 0;

  if (input.mode === 'static') {
    // Batch 1 contains 1 long request + (slotsCount - 1) short requests.
    // All short requests finish early and sit as wasted BUBBLE slots until the long one ends.
    const batch1Steps = longSteps;
    const prefillMs = longPrefill * PREFILL_MS_PER_TOKEN + 8;

    // Step 0: static batch runs prefill before any decode begins
    totalTimeMs += prefillMs;
    holBlockingSpikeMs = prefillMs;
    steps.push({
      stepIndex: 0,
      durationMs: prefillMs,
      prefillTokens: longPrefill + (slotsCount - 1) * 192,
      activeDecodeCount: 0,
      bubbleCount: 0,
      hasHolSpike: true,
      slots: Array.from({ length: slotsCount }, () => 'prefill'),
    });

    for (let s = 0; s < batch1Steps; s++) {
      const slotPhases: SlotPhase[] = [];
      let active = 0;
      let bubble = 0;
      for (let i = 0; i < slotsCount; i++) {
        const target = i === 0 ? longSteps : shortSteps;
        if (s < target) {
          slotPhases.push('decode');
          active++;
        } else {
          slotPhases.push('bubble');
          bubble++;
        }
      }
      totalTimeMs += effectiveDecodeMs;
      totalDecodeTokens += active * acceptedTokensPerStep;
      activeSlotCycles += active;
      bubbleSlotCycles += bubble;
      totalSlotCycles += slotsCount;
      for (let a = 0; a < active; a++) {
        decodeItlSamples.push(effectiveDecodeMs / acceptedTokensPerStep);
      }
      if (steps.length < 28) {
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
    completedRequests = slotsCount;
  } else {
    // Continuous or Chunked Prefill:
    // Slots immediately refill with short follow-up requests when finished,
    // and at step 5 a heavy long-prompt request arrives!
    const arrivalTriggerStep = 4;
    const remaining: number[] = Array.from({ length: slotsCount }, (_, idx) =>
      idx === 0 ? Math.min(longSteps, shortSteps + 8) : shortSteps,
    );
    let longPrefillRemaining = 0;
    let longReqInserted = false;
    let totalTargetReqs = slotsCount * 2 + 2;
    let spawnedReqs = slotsCount;

    const maxSimSteps = 32;
    for (let s = 0; s < maxSimSteps; s++) {
      // Inject a giant prompt arrival at step 4 to showcase HoL vs Chunked Prefill
      if (s === arrivalTriggerStep && !longReqInserted) {
        longPrefillRemaining = longPrefill;
        longReqInserted = true;
      }

      const slotPhases: SlotPhase[] = [];
      let prefillTokensThisStep = 0;
      let activeDecodes = 0;
      let hasHolSpike = false;
      let stepDurationMs = effectiveDecodeMs;

      if (longPrefillRemaining > 0) {
        if (input.mode === 'continuous') {
          // Unchunked continuous batching pauses active decodes to process entire prompt!
          prefillTokensThisStep = longPrefillRemaining;
          const stallMs = longPrefillRemaining * PREFILL_MS_PER_TOKEN;
          stepDurationMs = stallMs;
          holBlockingSpikeMs = Math.max(holBlockingSpikeMs, stallMs);
          hasHolSpike = stallMs > 45;
          longPrefillRemaining = 0;

          for (let i = 0; i < slotsCount; i++) {
            slotPhases.push(i === 0 ? 'prefill' : remaining[i] > 0 ? 'bubble' : 'idle');
          }
          // Every active decode waiting suffers this ITL spike
          for (let i = 1; i < slotsCount; i++) {
            if (remaining[i] > 0) {
              decodeItlSamples.push(effectiveDecodeMs / acceptedTokensPerStep + stallMs);
            }
          }
          bubbleSlotCycles += Math.max(0, slotsCount - 1);
          activeSlotCycles += 1;
        } else {
          // Chunked prefill runs at most `chunkSize` tokens alongside co-running decodes!
          const chunk = Math.min(chunkSize, longPrefillRemaining);
          prefillTokensThisStep = chunk;
          longPrefillRemaining -= chunk;
          const chunkCostMs = chunk * PREFILL_MS_PER_TOKEN;
          stepDurationMs = effectiveDecodeMs + chunkCostMs * 0.75;
          holBlockingSpikeMs = Math.max(holBlockingSpikeMs, stepDurationMs);
          hasHolSpike = chunkCostMs > 55;

          for (let i = 0; i < slotsCount; i++) {
            if (i === 0) {
              slotPhases.push('prefill');
              activeSlotCycles += 1;
            } else if (remaining[i] > 0) {
              slotPhases.push('decode');
              remaining[i]--;
              activeDecodes++;
              activeSlotCycles += 1;
              decodeItlSamples.push(stepDurationMs / acceptedTokensPerStep);
              if (remaining[i] === 0) {
                completedRequests++;
                if (spawnedReqs < totalTargetReqs) {
                  remaining[i] = shortSteps;
                  spawnedReqs++;
                }
              }
            } else {
              slotPhases.push('idle');
            }
          }
        }
      } else {
        for (let i = 0; i < slotsCount; i++) {
          if (remaining[i] > 0) {
            slotPhases.push('decode');
            remaining[i]--;
            activeDecodes++;
            activeSlotCycles += 1;
            decodeItlSamples.push(stepDurationMs / acceptedTokensPerStep);
            if (remaining[i] === 0) {
              completedRequests++;
              if (spawnedReqs < totalTargetReqs) {
                remaining[i] = shortSteps;
                spawnedReqs++;
              }
            }
          } else {
            slotPhases.push('idle');
          }
        }
      }

      totalSlotCycles += slotsCount;
      totalTimeMs += stepDurationMs;
      totalDecodeTokens += activeDecodes * acceptedTokensPerStep;

      if (steps.length < 28) {
        steps.push({
          stepIndex: s,
          durationMs: stepDurationMs,
          prefillTokens: prefillTokensThisStep,
          activeDecodeCount: activeDecodes,
          bubbleCount: slotPhases.filter((p) => p === 'bubble').length,
          hasHolSpike,
          slots: slotPhases,
        });
      }

      if (
        longPrefillRemaining === 0 &&
        spawnedReqs >= totalTargetReqs &&
        remaining.every((r) => r === 0)
      ) {
        break;
      }
    }
  }

  const sortedItl = [...decodeItlSamples].sort((a, b) => a - b);
  const avgItlMs =
    sortedItl.length > 0
      ? sortedItl.reduce((acc, v) => acc + v, 0) / sortedItl.length
      : effectiveDecodeMs;
  const p99ItlMs = percentile(sortedItl, 99);

  const throughputTokPerSec =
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
    totalDecodeTokens: Math.round(totalDecodeTokens),
    throughputTokPerSec,
    avgItlMs,
    p99ItlMs,
    holBlockingSpikeMs,
    gpuComputeUtilizationPct,
    bubbleWastePct,
    completedRequests,
  };
}
