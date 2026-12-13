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
  serviceCvSquared: number;
  rho: number;
  hasSteadyState: boolean;
  isSaturated: boolean;
  backlogGrowthRps: number;
  meanServiceTimeMs: number;
  queueWaitMs: number | null;
  transientWaitAt30sMs: number;
  ttftTrueP95Ms: number;
  ttftOmittedP95Ms: number;
  tpotP95Ms: number;
  littlesLawConcurrency: number | null;
  rawThroughputRps: number;
  sloPassRatePct: number;
  goodputRps: number;
  kneeRps: number;
  curve: GoodputCurvePoint[];
}

const SERVICE_CV_SQUARED = 1.0; // Exponential-like output length variability (Cs^2 = 1)
const TRANSIENT_WINDOW_SEC = 30;

function evalPoint(
  lambda: number,
  mu: number,
  arrivalCvSquared: number,
  ttftSloMs: number,
  tpotSloMs: number,
  avgOutputTokens: number,
  closedLoopConcurrency: number,
): Omit<GoodputCurvePoint, never> & {
  hasSteadyState: boolean;
  backlogGrowthRps: number;
  queueWaitMs: number | null;
  transientWaitAt30sMs: number;
  tpotP95Ms: number;
  littlesLawConcurrency: number | null;
  sloPassRatePct: number;
  meanServiceTimeMs: number;
} {
  const safeMu = Math.max(0.5, mu);
  const safeLambda = Math.max(0.05, lambda);
  const safeCa2 = Math.max(0, arrivalCvSquared);
  const rho = safeLambda / safeMu;
  const hasSteadyState = rho < 0.98;
  const backlogGrowthRps = Math.max(0, safeLambda - safeMu);
  const meanServiceTimeMs = 1000 / safeMu;
  const basePrefillMs = Math.min(180, meanServiceTimeMs * 0.25);
  const baseTpotMs = Math.max(8, (meanServiceTimeMs * 0.75) / Math.max(16, avgOutputTokens / 6));

  // Kingman G/G/1 steady-state wait approximation: Wq ≈ (rho / (1 - rho)) * ((Ca^2 + Cs^2) / 2) * E[S]
  const kingmanFactor = (safeCa2 + SERVICE_CV_SQUARED) / 2;
  const steadyQueueWaitMs = hasSteadyState
    ? (rho / (1 - rho)) * kingmanFactor * meanServiceTimeMs
    : null;

  // For rho >= 0.98 (non-stationary overload), compute a bounded 30s transient fluid + burst delay for chart plotting
  const edge98WaitMs = (0.98 / 0.02) * kingmanFactor * meanServiceTimeMs;
  const overloadRateDiff = Math.max(0, safeLambda - 0.98 * safeMu);
  const transientFluidWaitMs =
    ((overloadRateDiff * (TRANSIENT_WINDOW_SEC * 0.5)) / safeMu) * 1000;
  const transientWaitAt30sMs =
    steadyQueueWaitMs !== null ? steadyQueueWaitMs : edge98WaitMs + transientFluidWaitMs;

  const ttftTrueP95Ms = basePrefillMs + transientWaitAt30sMs * 2.15;

  // Closed-loop (Coordinated Omission) benchmark caps outstanding requests to N threads,
  // silently pushing backlog outside the measured timer!
  const maxClosedWaitMs =
    Math.max(0, (closedLoopConcurrency - 1) * 0.35) * basePrefillMs;
  const ttftOmittedP95Ms = Math.min(ttftTrueP95Ms, basePrefillMs + maxClosedWaitMs);

  const tpotP95Ms = baseTpotMs * (1 + 0.45 * Math.min(1.6, rho) + Math.max(0, rho - 0.9) * 1.4);

  // Little's Law L = lambda * W applies ONLY when steady state exists (lambda < mu)
  const littlesLawConcurrency =
    steadyQueueWaitMs !== null
      ? safeLambda * ((steadyQueueWaitMs + meanServiceTimeMs) / 1000)
      : null;

  const ttftPass =
    rho >= 1.0
      ? 0
      : 1 / (1 + Math.exp((ttftTrueP95Ms / Math.max(50, ttftSloMs) - 1.35) * 6.5));
  const tpotPass =
    rho >= 1.0
      ? 0
      : 1 / (1 + Math.exp((tpotP95Ms / Math.max(5, tpotSloMs) - 1.35) * 6.5));
  const sloPassRatePct = Math.min(100, Math.max(0, ttftPass * tpotPass * 100));

  const rawThroughputRps = Math.min(safeLambda, safeMu);
  const goodputRps = rawThroughputRps * (sloPassRatePct / 100);

  return {
    arrivalRateRps: safeLambda,
    rho,
    hasSteadyState,
    backlogGrowthRps,
    rawThroughputRps,
    goodputRps,
    ttftTrueP95Ms,
    ttftOmittedP95Ms,
    queueWaitMs: steadyQueueWaitMs,
    transientWaitAt30sMs,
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
  const ca2 = Math.max(0, input.cvSquared);
  const closedN = Math.max(1, Math.round(input.closedLoopConcurrency));

  const current = evalPoint(
    lambda,
    mu,
    ca2,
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
      ca2,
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
    serviceCvSquared: SERVICE_CV_SQUARED,
    rho: current.rho,
    hasSteadyState: current.hasSteadyState,
    isSaturated: current.rho >= 0.95,
    backlogGrowthRps: current.backlogGrowthRps,
    meanServiceTimeMs: current.meanServiceTimeMs,
    queueWaitMs: current.queueWaitMs,
    transientWaitAt30sMs: current.transientWaitAt30sMs,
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
