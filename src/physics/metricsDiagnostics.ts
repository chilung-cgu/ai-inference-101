export type FaultScenarioId =
  | 'healthy'
  | 'kv-thrash'
  | 'prefill-spike'
  | 'backend-throttle';

export interface MetricsTelemetryInput {
  scenario: FaultScenarioId;
  trafficLoadPct: number;
  kvHeadroomPct: number;
  chunkedPrefillEnabled: boolean;
}

export interface MetricsSamplePoint {
  timeSec: number;
  requestsWaiting: number;
  kvCacheUsagePct: number;
  ttftP95Ms: number;
  tpotP95Ms: number;
  preemptionsTotal: number;
}

export interface MetricsDiagnosticsResult {
  scenario: FaultScenarioId;
  series: MetricsSamplePoint[];
  peakWaiting: number;
  peakKvPct: number;
  peakTtftMs: number;
  peakTpotMs: number;
  totalPreemptions: number;
  primarySignature: string;
  recommendedAction: string;
}

export interface FaultScenarioPreset {
  id: FaultScenarioId;
  label: string;
  shortLabel: string;
  trafficLoadPct: number;
  kvHeadroomPct: number;
  chunkedPrefillEnabled: boolean;
  symptomSummary: string;
  rootCause: string;
  mitigation: string;
}

export const FAULT_SCENARIO_PRESETS: FaultScenarioPreset[] = [
  {
    id: 'healthy',
    label: '正常穩態流量',
    shortLabel: '正常穩態',
    trafficLoadPct: 55,
    kvHeadroomPct: 45,
    chunkedPrefillEnabled: true,
    symptomSummary: 'waiting 維持 0–1、KV 使用率約 50%、TTFT 與 TPOT 平穩，preemption 為 0。',
    rootCause: '排程與 KV pool 餘裕充足，decode 穩定吃滿記憶體頻寬。',
    mitigation: '維持目前設定，持續觀察尖峰 P99 SLO 即可。',
  },
  {
    id: 'kv-thrash',
    label: 'KV Cache 飽和 + Preemption 雪崩',
    shortLabel: 'KV 雪崩',
    trafficLoadPct: 92,
    kvHeadroomPct: 8,
    chunkedPrefillEnabled: true,
    symptomSummary:
      'gpu_cache_usage_perc 頂到 98–100%，preemptions_total 階梯上升，waiting 與 TPOT 同時飆高。',
    rootCause:
      '並發請求累積的 KV blocks 耗盡 GPU pool，排程器被迫驅逐（swap/recompute）舊請求以騰出空間，導致重算雪崩。',
    mitigation:
      '調高 --gpu-memory-utilization、開啟 FP8 KV Cache、限制 max_num_seqs 或增加機台做負載分散。',
  },
  {
    id: 'prefill-spike',
    label: '長 Prompt Prefill HoL 阻塞',
    shortLabel: '長 Prefill 阻塞',
    trafficLoadPct: 72,
    kvHeadroomPct: 38,
    chunkedPrefillEnabled: false,
    symptomSummary:
      'KV 使用率尚可（約 60%）且 preemption 為 0，但 t = 12–18s 出現 waiting 小波峰，TTFT 與 TPOT 同步尖刺。',
    rootCause:
      '未啟用 Chunked Prefill 時，突發長 prompt 一次性佔滿計算單元，把正在 decode 的請求卡在半路（Head-of-Line Blocking）。',
    mitigation:
      '開啟 --enable-chunked-prefill 並把 --max-num-batched-tokens 壓到 512–1024。',
  },
  {
    id: 'backend-throttle',
    label: '硬體降頻／頻寬受限（非 KV 問題）',
    shortLabel: '硬體降頻',
    trafficLoadPct: 45,
    kvHeadroomPct: 55,
    chunkedPrefillEnabled: true,
    symptomSummary:
      'waiting 幾乎為 0、KV 使用率僅 ~25%、preemption 為 0，但所有時刻的 TPOT 都比基準高 2.2 倍以上。',
    rootCause:
      '問題不在排隊或 KV，而是 GPU clock 降頻（電源／溫控上限）或模型與驅動路徑頻寬未打滿。',
    mitigation:
      '檢查 nvidia-smi 功耗牆與溫度、確認 CUDA Graph 與 kernel 沒有掉回未最佳化路徑，而非盲目擴容 KV。',
  },
];

export const BLIND_TRIAGE_QUIZ: {
  id: string;
  hiddenScenario: FaultScenarioId;
  prompt: string;
  choices: { id: FaultScenarioId; label: string }[];
}[] = [
  {
    id: 'triage-1',
    hiddenScenario: 'kv-thrash',
    prompt:
      '觀察上方 4 條曲線（waiting 爬升、KV 貼近 100%、preemptions 累加上升、TPOT 惡化），最可能的根因是什麼？',
    choices: [
      { id: 'kv-thrash', label: 'KV Cache Pool 耗盡觸發 Preemption 重算雪崩' },
      { id: 'prefill-spike', label: '單純長 Prompt 未切 Chunk 造成的短暫 HoL' },
      { id: 'backend-throttle', label: 'GPU 硬體溫控降頻' },
    ],
  },
  {
    id: 'triage-2',
    hiddenScenario: 'prefill-spike',
    prompt:
      'KV 使用率僅約 58% 且 preemptions = 0，但在 t = 12–18s TTFT 與 TPOT 同時出現尖刺，根因是？',
    choices: [
      { id: 'kv-thrash', label: 'KV Pool 滿載發生 Swap' },
      { id: 'prefill-spike', label: '大 Prompt 未啟用 Chunked Prefill 造成 Head-of-Line 阻塞' },
      { id: 'healthy', label: '系統處於健康穩態，無需處置' },
    ],
  },
  {
    id: 'triage-3',
    hiddenScenario: 'backend-throttle',
    prompt:
      'waiting ≈ 0、KV 使用率僅 28%、preemptions = 0，但全程 TPOT 固定偏高 ~52 ms，怎麼判讀？',
    choices: [
      { id: 'kv-thrash', label: '應該馬上開大 --gpu-memory-utilization' },
      { id: 'prefill-spike', label: '有大量排隊請求等待進入批次' },
      { id: 'backend-throttle', label: '非排隊/KV 問題，應排查 GPU 時脈降頻、功耗牆或通訊瓶頸' },
    ],
  },
];

export function simulateMetricsTelemetry(
  input: MetricsTelemetryInput,
): MetricsDiagnosticsResult {
  const load = Math.min(120, Math.max(15, input.trafficLoadPct)) / 100;
  const headroom = Math.min(80, Math.max(4, input.kvHeadroomPct)) / 100;

  const series: MetricsSamplePoint[] = [];
  let cumulativePreemptions = 0;

  for (let t = 0; t < 30; t++) {
    const wave = Math.sin(t * 0.45) * 0.06;
    const isBurstWindow = t >= 11 && t <= 18;
    const burstScale = isBurstWindow ? 1.0 : 0.0;

    let waiting = 0;
    let kvPct = 42;
    let ttftMs = 175;
    let tpotMs = 21;

    if (input.scenario === 'healthy') {
      kvPct = Math.min(82, (1 - headroom) * 70 * (0.75 + 0.3 * load) + wave * 25);
      waiting = Math.max(0, Math.round(load * 1.4 - 0.5 + (isBurstWindow ? 1 : 0)));
      ttftMs = 140 + load * 65 + (isBurstWindow ? 25 : 0) + wave * 35;
      tpotMs = 18 + load * 6 + wave * 3;
    } else if (input.scenario === 'kv-thrash') {
      const pressure = Math.max(0.75, load * (1.25 - headroom * 0.7));
      const ramp = t >= 6 ? Math.min(1, (t - 5) / 10) : t / 12;
      kvPct = Math.min(99.6, 62 + ramp * 37.5 * pressure + wave * 6);
      if (kvPct > 94) {
        const deltaPreempt = Math.round(((kvPct - 93) * 0.65 + (isBurstWindow ? 2 : 0)) * load);
        cumulativePreemptions += Math.max(1, deltaPreempt);
      }
      waiting = Math.round(2 + ramp * 22 * pressure + (isBurstWindow ? 8 : 0));
      ttftMs = 210 + ramp * 1150 * pressure + wave * 90;
      tpotMs = 24 + (kvPct > 92 ? (kvPct - 90) * 8.5 * load : ramp * 14);
    } else if (input.scenario === 'prefill-spike') {
      const unchunkedTpotMultiplier = input.chunkedPrefillEnabled ? 0.17 : 1.0;
      kvPct = Math.min(78, 42 + load * 22 + burstScale * 12 + wave * 15);
      waiting = Math.round(load * 1.8 + burstScale * (input.chunkedPrefillEnabled ? 3 : 9));
      ttftMs =
        165 +
        load * 70 +
        burstScale * (input.chunkedPrefillEnabled ? 720 : 1280) +
        wave * 30;
      tpotMs = 20 + load * 5 + burstScale * 70 * unchunkedTpotMultiplier;
    } else {
      // backend-throttle
      kvPct = Math.min(48, 22 + load * 14 + wave * 12);
      waiting = Math.max(0, Math.round(load * 1.1 - 0.3));
      ttftMs = 310 + load * 90 + wave * 25;
      tpotMs = 46 + load * 9 + wave * 4;
    }

    series.push({
      timeSec: t,
      requestsWaiting: Math.max(0, waiting),
      kvCacheUsagePct: Math.max(5, Math.min(100, Number(kvPct.toFixed(1)))),
      ttftP95Ms: Math.round(Math.max(40, ttftMs)),
      tpotP95Ms: Number(Math.max(8, tpotMs).toFixed(1)),
      preemptionsTotal: cumulativePreemptions,
    });
  }

  const peakWaiting = Math.max(...series.map((s) => s.requestsWaiting));
  const peakKvPct = Math.max(...series.map((s) => s.kvCacheUsagePct));
  const peakTtftMs = Math.max(...series.map((s) => s.ttftP95Ms));
  const peakTpotMs = Math.max(...series.map((s) => s.tpotP95Ms));
  const totalPreemptions = series[series.length - 1]?.preemptionsTotal ?? 0;

  const preset =
    FAULT_SCENARIO_PRESETS.find((p) => p.id === input.scenario) ??
    FAULT_SCENARIO_PRESETS[0];

  return {
    scenario: input.scenario,
    series,
    peakWaiting,
    peakKvPct,
    peakTtftMs,
    peakTpotMs,
    totalPreemptions,
    primarySignature: preset.symptomSummary,
    recommendedAction:
      input.scenario === 'prefill-spike' && input.chunkedPrefillEnabled
        ? '已啟用 Chunked Prefill：突發尖刺明顯被削平，Decode TPOT 維持平穩。'
        : preset.mitigation,
  };
}
