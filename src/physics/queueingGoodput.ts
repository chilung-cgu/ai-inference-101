export interface QueueingGoodputInput {
  arrivalRateRps: number;
  serviceCapacityRps: number;
  cvSquared: number;
  ttftSloMs: number;
  tpotSloMs: number;
  avgOutputTokens: number;
  closedLoopConcurrency: number;
}

export interface GoodputCurvePoint {
  arrivalRateRps: number;
  rho: number;
  rawThroughputRps: number;
  goodputRps: number;
  ttftTrueP95Ms: number;
  ttftOmittedP95Ms: number;
}

export interface QueueingGoodputResult {
  arrivalRateRps: number;
  serviceCapacityRps: number;
  rho: number;
  isSaturated: boolean;
  meanServiceTimeMs: number;
  queueWaitMs: number;
  ttftTrueP95Ms: number;
  ttftOmittedP95Ms: number;
  tpotP95Ms: number;
  littlesLawConcurrency: number;
  rawThroughputRps: number;
  sloPassRatePct: number;
  goodputRps: number;
  kneeRps: number;
  curve: GoodputCurvePoint[];
}

function evalPoint(
  lambda: number,
  mu: number,
  cvSquared: number,
  ttftSloMs: number,
  tpotSloMs: number,
  avgOutputTokens: number,
  closedLoopConcurrency: number,
): Omit<GoodputCurvePoint, never> & {
  queueWaitMs: number;
  tpotP95Ms: number;
  littlesLawConcurrency: number;
  sloPassRatePct: number;
  meanServiceTimeMs: number;
} {
  const safeMu = Math.max(0.5, mu);
  const safeLambda = Math.max(0.05, lambda);
  const rho = safeLambda / safeMu;
  const meanServiceTimeMs = 1000 / safeMu;
  const basePrefillMs = Math.min(180, meanServiceTimeMs * 0.25);
  const baseTpotMs = Math.max(8, (meanServiceTimeMs * 0.75) / Math.max(16, avgOutputTokens / 6));

  // Pollaczek-Khinchine / Kingman M/G/1 queue wait approximation
  const effectiveRho = Math.min(0.975, Math.max(0.01, rho));
  const overloadExcessMs = rho > 0.975 ? (rho - 0.975) * 9500 : 0;
  const queueWaitMs =
    (effectiveRho / (1 - effectiveRho)) *
      ((1 + Math.max(0, cvSquared)) / 2) *
      meanServiceTimeMs +
    overloadExcessMs;

  const ttftTrueP95Ms = basePrefillMs + queueWaitMs * 2.15;

  // Closed-loop (Coordinated Omission) benchmark caps outstanding requests to N threads,
  // silently pushing backlog outside the measured timer!
  const maxClosedWaitMs =
    Math.max(0, (closedLoopConcurrency - 1) * 0.35) * basePrefillMs;
  const ttftOmittedP95Ms = Math.min(ttftTrueP95Ms, basePrefillMs + maxClosedWaitMs);

  const tpotP95Ms = baseTpotMs * (1 + 0.45 * Math.min(1.6, rho) + Math.max(0, rho - 0.9) * 1.4);

  const totalResidencySec = (queueWaitMs + meanServiceTimeMs) / 1000;
  const littlesLawConcurrency = safeLambda * totalResidencySec;

  const ttftMargin = (ttftSloMs - ttftTrueP95Ms) / Math.max(80, ttftSloMs * 0.32);
  const tpotMargin = (tpotSloMs - tpotP95Ms) / Math.max(5, tpotSloMs * 0.25);
  const ttftPass = 1 / (1 + Math.exp(-ttftMargin * 2.2));
  const tpotPass = 1 / (1 + Math.exp(-tpotMargin * 2.5));
  const sloPassRatePct = Math.min(100, Math.max(0, ttftPass * tpotPass * 100));

  const rawThroughputRps = Math.min(safeLambda, safeMu);
  const goodputRps = rawThroughputRps * (sloPassRatePct / 100);

  return {
    arrivalRateRps: safeLambda,
    rho,
    rawThroughputRps,
    goodputRps,
    ttftTrueP95Ms,
    ttftOmittedP95Ms,
    queueWaitMs,
    tpotP95Ms,
    littlesLawConcurrency,
    sloPassRatePct,
    meanServiceTimeMs,
  };
}

export function simulateQueueingGoodput(
  input: QueueingGoodputInput,
): QueueingGoodputResult {
  const mu = Math.max(1, input.serviceCapacityRps);
  const lambda = Math.max(0.2, input.arrivalRateRps);
  const cv2 = Math.max(0, input.cvSquared);
  const closedN = Math.max(1, Math.round(input.closedLoopConcurrency));

  const current = evalPoint(
    lambda,
    mu,
    cv2,
    input.ttftSloMs,
    input.tpotSloMs,
    input.avgOutputTokens,
    closedN,
  );

  const curve: GoodputCurvePoint[] = [];
  let maxGoodput = -1;
  let kneeRps = mu * 0.7;

  const maxSweepLambda = mu * 1.3;
  const steps = 26;
  for (let i = 1; i <= steps; i++) {
    const l = (maxSweepLambda * i) / steps;
    const pt = evalPoint(
      l,
      mu,
      cv2,
      input.ttftSloMs,
      input.tpotSloMs,
      input.avgOutputTokens,
      closedN,
    );
    if (pt.goodputRps > maxGoodput) {
      maxGoodput = pt.goodputRps;
      kneeRps = l;
    }
    curve.push({
      arrivalRateRps: pt.arrivalRateRps,
      rho: pt.rho,
      rawThroughputRps: pt.rawThroughputRps,
      goodputRps: pt.goodputRps,
      ttftTrueP95Ms: pt.ttftTrueP95Ms,
      ttftOmittedP95Ms: pt.ttftOmittedP95Ms,
    });
  }

  return {
    arrivalRateRps: lambda,
    serviceCapacityRps: mu,
    rho: current.rho,
    isSaturated: current.rho >= 0.95,
    meanServiceTimeMs: current.meanServiceTimeMs,
    queueWaitMs: current.queueWaitMs,
    ttftTrueP95Ms: current.ttftTrueP95Ms,
    ttftOmittedP95Ms: current.ttftOmittedP95Ms,
    tpotP95Ms: current.tpotP95Ms,
    littlesLawConcurrency: current.littlesLawConcurrency,
    rawThroughputRps: current.rawThroughputRps,
    sloPassRatePct: current.sloPassRatePct,
    goodputRps: current.goodputRps,
    kneeRps,
    curve,
  };
}
