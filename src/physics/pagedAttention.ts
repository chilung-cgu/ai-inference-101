export interface PagedAttentionInput {
  blockSizeTokens: number;
  maxModelLen: number;
  kvPoolTokensCapacity: number;
  kvBytesPerToken: number;
  activeRequests: number;
  avgPromptTokens: number;
  avgGenTokens: number;
  sharedSystemPromptTokens: number;
  enablePrefixCaching: boolean;
}

export interface PagedSlotSample {
  slotIndex: number;
  totalTokens: number;
  sharedTokens: number;
  uniqueTokens: number;
  contiguousReservedTokens: number;
  pagedBlocksCount: number;
  sharedBlocksCount: number;
  tailWasteTokens: number;
}

export interface PagedAttentionResult {
  blockSizeTokens: number;
  maxModelLen: number;
  activeRequests: number;
  totalActualTokens: number;
  physicalUsedTokens: number;
  logicalToPhysicalRatio: number;
  contiguousReservedTokens: number;
  contiguousInternalWasteTokens: number;
  contiguousUtilizationPct: number;
  contiguousMaxConcurrency: number;
  pagedAllocatedBlocks: number;
  pagedAllocatedTokens: number;
  pagedTailWasteTokens: number;
  pagedPhysicalUtilizationPct: number;
  pagedMemorySavedVsContiguousPct: number;
  pagedMaxConcurrency: number;
  sharedPrefixBlocks: number;
  prefixSavedTokens: number;
  effectiveConcurrencyGain: number;
  contiguousGiB: number;
  pagedGiB: number;
  fitsInPool: boolean;
  sampleSlots: PagedSlotSample[];
}

const REQUEST_VARIANCE_FACTORS = [0.55, 0.72, 0.88, 1.0, 1.12, 1.24, 1.38, 1.11];
const GIB_BYTES = 1024 ** 3;

export function simulatePagedAttention(input: PagedAttentionInput): PagedAttentionResult {
  const blockSize = Math.max(4, Math.round(input.blockSizeTokens));
  const maxModelLen = Math.max(512, Math.round(input.maxModelLen));
  const activeRequests = Math.max(1, Math.round(input.activeRequests));
  const avgPrompt = Math.max(32, Math.round(input.avgPromptTokens));
  const avgGen = Math.max(16, Math.round(input.avgGenTokens));
  const sharedPrompt = Math.min(avgPrompt, Math.max(0, Math.round(input.sharedSystemPromptTokens)));

  const prefixBlocks =
    input.enablePrefixCaching && sharedPrompt >= blockSize
      ? Math.floor(sharedPrompt / blockSize)
      : 0;
  const sharedPrefixTokensAligned = prefixBlocks * blockSize;

  let totalActualTokens = 0;
  let totalUniqueTokens = 0;
  let unsharedPagedBlocks = 0;
  let totalTailWasteTokens = 0;
  const sampleSlots: PagedSlotSample[] = [];

  for (let i = 0; i < activeRequests; i++) {
    const factor = REQUEST_VARIANCE_FACTORS[i % REQUEST_VARIANCE_FACTORS.length];
    const uniqueBase = Math.max(16, Math.round((avgPrompt - sharedPrompt + avgGen) * factor));
    const reqTotalTokens = Math.min(maxModelLen, sharedPrompt + uniqueBase);
    const uniqueTokens = Math.max(0, reqTotalTokens - sharedPrefixTokensAligned);

    const reqUniqueBlocks = Math.ceil(uniqueTokens / blockSize);
    const reqAllocatedTokens = sharedPrefixTokensAligned + reqUniqueBlocks * blockSize;
    const tailWaste = Math.max(0, reqAllocatedTokens - reqTotalTokens);

    totalActualTokens += reqTotalTokens;
    totalUniqueTokens += uniqueTokens;
    unsharedPagedBlocks += reqUniqueBlocks;
    totalTailWasteTokens += tailWaste;

    if (i < 6) {
      sampleSlots.push({
        slotIndex: i + 1,
        totalTokens: reqTotalTokens,
        sharedTokens: sharedPrefixTokensAligned,
        uniqueTokens,
        contiguousReservedTokens: maxModelLen,
        pagedBlocksCount: prefixBlocks + reqUniqueBlocks,
        sharedBlocksCount: prefixBlocks,
        tailWasteTokens: tailWaste,
      });
    }
  }

  const contiguousReservedTokens = activeRequests * maxModelLen;
  const contiguousInternalWasteTokens = Math.max(0, contiguousReservedTokens - totalActualTokens);
  const contiguousUtilizationPct =
    contiguousReservedTokens > 0 ? (totalActualTokens / contiguousReservedTokens) * 100 : 0;

  const pagedAllocatedBlocks = prefixBlocks + unsharedPagedBlocks;
  const pagedAllocatedTokens = pagedAllocatedBlocks * blockSize;

  // Honest physical utilization counts shared prefix tokens ONCE (exact identity: physicalUsedTokens + totalTailWasteTokens === pagedAllocatedTokens)
  const physicalUsedTokens = sharedPrefixTokensAligned + totalUniqueTokens;
  const pagedPhysicalUtilizationPct =
    pagedAllocatedTokens > 0 ? (physicalUsedTokens / pagedAllocatedTokens) * 100 : 0;
  const logicalToPhysicalRatio =
    pagedAllocatedTokens > 0 ? totalActualTokens / pagedAllocatedTokens : 1;

  const pagedMemorySavedVsContiguousPct =
    contiguousReservedTokens > 0
      ? Math.max(0, ((contiguousReservedTokens - pagedAllocatedTokens) / contiguousReservedTokens) * 100)
      : 0;

  const withoutPrefixBlocks = (() => {
    let sum = 0;
    for (let i = 0; i < activeRequests; i++) {
      const factor = REQUEST_VARIANCE_FACTORS[i % REQUEST_VARIANCE_FACTORS.length];
      const uniqueBase = Math.max(16, Math.round((avgPrompt - sharedPrompt + avgGen) * factor));
      const reqTotal = Math.min(maxModelLen, sharedPrompt + uniqueBase);
      sum += Math.ceil(reqTotal / blockSize);
    }
    return sum;
  })();

  const prefixSavedTokens = Math.max(0, (withoutPrefixBlocks - pagedAllocatedBlocks) * blockSize);

  const avgPagedPerExtraReqTokens =
    activeRequests > 0 ? (unsharedPagedBlocks * blockSize) / activeRequests : blockSize;

  const contiguousMaxConcurrency = Math.floor(input.kvPoolTokensCapacity / maxModelLen);
  const pagedMaxConcurrency =
    avgPagedPerExtraReqTokens > 0
      ? Math.max(
          0,
          Math.floor(
            Math.max(0, input.kvPoolTokensCapacity - sharedPrefixTokensAligned) /
              avgPagedPerExtraReqTokens,
          ),
        )
      : 0;

  const effectiveConcurrencyGain =
    contiguousMaxConcurrency > 0
      ? pagedMaxConcurrency / contiguousMaxConcurrency
      : pagedMaxConcurrency > 0
        ? pagedMaxConcurrency
        : 1;

  return {
    blockSizeTokens: blockSize,
    maxModelLen,
    activeRequests,
    totalActualTokens,
    physicalUsedTokens,
    logicalToPhysicalRatio,
    contiguousReservedTokens,
    contiguousInternalWasteTokens,
    contiguousUtilizationPct,
    contiguousMaxConcurrency,
    pagedAllocatedBlocks,
    pagedAllocatedTokens,
    pagedTailWasteTokens: totalTailWasteTokens,
    pagedPhysicalUtilizationPct,
    pagedMemorySavedVsContiguousPct,
    pagedMaxConcurrency,
    sharedPrefixBlocks: prefixBlocks,
    prefixSavedTokens,
    effectiveConcurrencyGain,
    contiguousGiB: (contiguousReservedTokens * input.kvBytesPerToken) / GIB_BYTES,
    pagedGiB: (pagedAllocatedTokens * input.kvBytesPerToken) / GIB_BYTES,
    fitsInPool: pagedAllocatedTokens <= input.kvPoolTokensCapacity,
    sampleSlots,
  };
}
