import { useEffect, useState } from 'react';
import { ArrowRight, Boxes, Database, Play, RotateCcw, Truck } from 'lucide-react';
import { computeModelWeightsGiB, getModelSpec, type ModelId } from '../../physics/models';
import { getGpuSpec } from '../../physics/hardware';
import { GlossaryTerm } from '../controls/GlossaryTerm';
import { SegmentedControl } from '../controls/SegmentedControl';
import { GuidedStoryCard } from '../panels/GuidedStoryCard';

interface TokenPreset {
  id: 'hello' | 'why-slow' | 'long-prompt';
  label: string;
  inputText: string;
  tokens: string[];
}

const TOKEN_PRESETS: readonly TokenPreset[] = [
  {
    id: 'hello',
    label: '短句：Hello AI',
    inputText: 'Hello AI, explain GPU!',
    tokens: ['Hello', ' AI', ',', ' explain', ' GPU', '!'],
  },
  {
    id: 'why-slow',
    label: '問題：為何卡在頻寬？',
    inputText: '為什麼推論常卡在頻寬？',
    tokens: ['為', '什麼', '推', '論', '常', '卡', '在', '頻', '寬', '？'],
  },
  {
    id: 'long-prompt',
    label: '長 Prompt：檔案摘要',
    inputText: 'System: 你是系統工程師...\nUser: 請分析這份 200 行 log...',
    tokens: ['System', ':', ' 你', '是', '系統', '工程', '師', '...', 'User', ':', ' 請', '分析', ' log', '...'],
  },
];

interface BasicsWarmupInstrumentProps {
  onFinishToPrefill: () => void;
}

export function BasicsWarmupInstrument({ onFinishToPrefill }: BasicsWarmupInstrumentProps) {
  const [stepIndex, setStepIndex] = useState<number>(0);

  // Step 1 state: Tokenization
  const [tokenPresetId, setTokenPresetId] = useState<TokenPreset['id']>('hello');
  const [revealedCount, setRevealedCount] = useState<number>(6);
  const [hasSwitchedTokenPreset, setHasSwitchedTokenPreset] = useState<boolean>(false);

  // Step 2 state: Model Weights & VRAM Tank
  const [modelId, setModelId] = useState<ModelId>('llama3-8b');
  const [precisionKey, setPrecisionKey] = useState<'bf16' | 'int4'>('bf16');
  const [hasTestedVramChange, setHasTestedVramChange] = useState<boolean>(false);

  // Step 3 state: Compute Factory vs Bandwidth Truck
  const [factoryScenario, setFactoryScenario] = useState<'single' | 'batch'>('single');
  const [hasTriedBatchScenario, setHasTriedBatchScenario] = useState<boolean>(false);
  const [truckPhase, setTruckPhase] = useState<number>(0);

  const activePreset = TOKEN_PRESETS.find((p) => p.id === tokenPresetId) ?? TOKEN_PRESETS[0];

  // Sequential token reveal animation for Step 1
  useEffect(() => {
    if (stepIndex !== 0) return;
    if (revealedCount >= activePreset.tokens.length) return;
    const timer = window.setTimeout(() => {
      setRevealedCount((prev) => Math.min(activePreset.tokens.length, prev + 1));
    }, 220);
    return () => window.clearTimeout(timer);
  }, [stepIndex, revealedCount, activePreset.tokens.length]);

  // Smooth truck lane animation for Step 3
  useEffect(() => {
    if (stepIndex !== 2) return;
    let rafId = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      setTruckPhase((prev) => (prev + dt * 0.85) % 1);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [stepIndex]);

  const l4 = getGpuSpec('l4');
  const modelSpec = getModelSpec(modelId);
  const bytesPerWeight = precisionKey === 'bf16' ? 2 : 0.55;
  const weightsGiB = computeModelWeightsGiB(modelSpec, bytesPerWeight);
  const vramFillPct = Math.min(100, (weightsGiB / l4.usableVramGiB) * 100);
  const isOom = weightsGiB > l4.usableVramGiB;

  const isBatchScenario = factoryScenario === 'batch';
  const litTiles = isBatchScenario ? 16 : 1;

  const renderVisualStage = () => {
    if (stepIndex === 0) {
      return (
        <div className="lab-mat">
          <div className="stage-header-row">
            <span className="stage-eyebrow">
              <Boxes size={14} />
              00 · Step 1 / 3 · 文字切塊成 Token
            </span>
            <span className="status-badge compute mono-num">
              共 {activePreset.tokens.length} Tokens
            </span>
          </div>

          <div className="hw-box" style={{ gap: 10 }}>
            <div className="hw-box-title">
              <span>原始輸入文字</span>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setRevealedCount(1)}
                  aria-label="重播 Token 逐字生成動畫"
                >
                  {revealedCount < activePreset.tokens.length ? (
                    <Play size={12} />
                  ) : (
                    <RotateCcw size={12} />
                  )}
                  <span>逐字生成動畫</span>
                </button>
              </div>
            </div>
            <div
              className="formula-pill mono-num"
              style={{ fontSize: 13, whiteSpace: 'pre-wrap' }}
            >
              {activePreset.inputText}
            </div>

            <div className="hw-box-title" style={{ marginTop: 4 }}>
              <span>GPU 真正看到的 Token 積木（一次接龍算 1 顆）</span>
              <span className="mono-num">
                已跳出 {revealedCount} / {activePreset.tokens.length}
              </span>
            </div>
            <div className="warmup-token-grid">
              {activePreset.tokens.map((tok, idx) => {
                const visible = idx < revealedCount;
                const isLatest = idx === revealedCount - 1;
                return (
                  <div
                    key={`${activePreset.id}-${idx}`}
                    className={`warmup-token-block${visible ? ' visible' : ''}${isLatest ? ' latest' : ''}`}
                  >
                    <span className="warmup-token-idx mono-num">#{idx + 1}</span>
                    <span className="mono-num">{tok}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      );
    }

    if (stepIndex === 1) {
      return (
        <div className="lab-mat">
          <div className="stage-header-row">
            <span className="stage-eyebrow">
              <Database size={14} />
              00 · Step 2 / 3 · 模型權重與 VRAM 倉庫水位
            </span>
            {isOom ? (
              <span className="status-badge alert mono-num">
                VRAM 爆倉 OOM ({weightsGiB.toFixed(1)} / {l4.usableVramGiB} GiB)
              </span>
            ) : (
              <span className="status-badge balanced mono-num">
                可裝入 L4 ({weightsGiB.toFixed(2)} / {l4.usableVramGiB} GiB)
              </span>
            )}
          </div>

          <div className="warmup-tank-layout">
            <div className={`warmup-tank${isOom ? ' oom' : ''}`} aria-label="NVIDIA L4 VRAM 水位槽">
              <div
                className="warmup-tank-fill"
                style={{
                  height: `${vramFillPct}%`,
                  background: isOom ? 'var(--accent-alert)' : 'var(--accent-memory)',
                }}
              />
              <div className="warmup-tank-label mono-num">
                <strong>{weightsGiB.toFixed(2)} GiB</strong>
                <span>L4 可用上限 {l4.usableVramGiB} GiB</span>
              </div>
            </div>

            <div className="hw-box" style={{ flex: 1 }}>
              <div className="hw-box-title">
                <span>手算公式拆解</span>
              </div>
              <div className="formula-pill mono-num">
                {modelSpec.paramsB}B 參數 × {bytesPerWeight} Bytes ≈ {weightsGiB.toFixed(2)} GiB
              </div>
              <div style={{ fontSize: 13, color: 'var(--ink-secondary)' }}>
                {isOom ? (
                  <strong style={{ color: 'var(--accent-alert)' }}>
                    單卡完全塞不下！必須改用量化，或拆到多張 GPU 才跑得起來。
                  </strong>
                ) : (
                  <>
                    L4 還剩{' '}
                    <strong className="mono-num" style={{ color: 'var(--accent-compute)' }}>
                      {(l4.usableVramGiB - weightsGiB).toFixed(2)} GiB
                    </strong>{' '}
                    空間可以放對話記憶（KV Cache）與同時服務多個使用者。
                  </>
                )}
              </div>
            </div>
          </div>
        </div>
      );
    }

    return (
      <div className="lab-mat">
        <div className="stage-header-row">
          <span className="stage-eyebrow">
            <Truck size={14} />
            00 · Step 3 / 3 · 超快工廠 vs 有限貨車
          </span>
          <span className={`status-badge ${isBatchScenario ? 'compute' : 'memory'}`}>
            {isBatchScenario
              ? '100% 工廠滿載（Prefill / 大批次）'
              : '工廠空轉 99.7%（單字 Decode 卡在貨車）'}
          </span>
        </div>

        <div className="schematic-grid">
          <div className="hw-box">
            <div className="hw-box-title">
              <span>VRAM 倉庫</span>
              <span className="mono-num">15 GiB</span>
            </div>
            <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
              不管算 1 個字還是一次算 512 個字，都要把這 15 GiB 權重全部運進晶片。
            </div>
          </div>

          <div className="hw-box" style={{ alignItems: 'center', textAlign: 'center' }}>
            <div className="hw-box-title" style={{ width: '100%', justifyContent: 'center' }}>
              <span>貨車車道 300 GB/s</span>
            </div>
            <svg viewBox="0 0 120 28" style={{ width: '100%', height: 28 }} aria-hidden="true">
              <line
                x1="6"
                y1="14"
                x2="114"
                y2="14"
                stroke="var(--accent-memory)"
                strokeWidth="4"
                strokeLinecap="round"
              />
              {[0, 0.33, 0.66].map((offset) => {
                const x = 10 + (((truckPhase + offset) % 1) * 100);
                return <circle key={offset} cx={x} cy="14" r="4.2" fill="var(--accent-memory)" />;
              })}
            </svg>
            <div className="mono-num" style={{ fontSize: 11, fontWeight: 700, color: 'var(--accent-memory)' }}>
              單趟固定耗時 ~50 ms
            </div>
          </div>

          <div className="hw-box">
            <div className="hw-box-title">
              <span>算力工廠</span>
              <span className="mono-num" style={{ color: 'var(--accent-compute)' }}>
                {isBatchScenario ? '16 / 16 滿載' : '1 / 16 怠速'}
              </span>
            </div>
            <div className="sm-grid" aria-hidden="true">
              {Array.from({ length: 16 }).map((_, idx) => (
                <div key={idx} className={`sm-tile${idx < litTiles ? ' lit' : ''}`} />
              ))}
            </div>
            <div className="mono-num" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
              L4 峰值 121 TFLOPS
            </div>
          </div>
        </div>

        {/* Dual Micro-Stopwatch Comparison */}
        <div className="stopwatch-pair" aria-label="貨車搬運與工廠計算耗時對比">
          <div className="meter-card">
            <div className="hw-box-title">
              <span>貨車搬運耗時（讀 15 GiB 權重）</span>
              <span className="mono-num" style={{ color: 'var(--accent-memory)' }}>
                50.0 ms
              </span>
            </div>
            <div className="meter-bar-bg">
              <div style={{ width: '74%', background: 'var(--accent-memory)' }} />
            </div>
          </div>
          <div className="meter-card">
            <div className="hw-box-title">
              <span>工廠計算耗時（算 {isBatchScenario ? '512 個字' : '1 個字'}）</span>
              <span className="mono-num" style={{ color: 'var(--accent-compute)' }}>
                {isBatchScenario ? '68.0 ms' : '0.13 ms'}
              </span>
            </div>
            <div className="meter-bar-bg">
              <div
                style={{
                  width: isBatchScenario ? '100%' : '2%',
                  background: 'var(--accent-compute)',
                }}
              />
            </div>
          </div>
        </div>
      </div>
    );
  };

  const renderStepCard = () => {
    if (stepIndex === 0) {
      return (
        <GuidedStoryCard
          stepIndex={0}
          totalSteps={3}
          stepTitle="文字怎麼變成 GPU 算的 Token？"
          narrative={
            <>
              AI 不是一次生出整篇文章，而是把輸入切碎成一顆顆{' '}
              <GlossaryTerm id="token">Token</GlossaryTerm> 積木，讀完你的問題後，像文字接龍一樣每次只算出下一個 Token。
            </>
          }
          actionPrompt="點選下方不同的句子範例，觀察中英文被切出的 Token 數量差異。"
          actionDone={hasSwitchedTokenPreset}
          liveFeedback="看到了嗎？中文往往每個字就會拆成 1 顆 Token，輸入越長，模型第一步要消化的積木就越多。"
          stepControl={
            <SegmentedControl
              label="切換輸入句子範例"
              value={tokenPresetId}
              options={TOKEN_PRESETS.map((p) => ({ value: p.id, label: p.label }))}
              onChange={(next) => {
                setTokenPresetId(next);
                setRevealedCount(1);
                setHasSwitchedTokenPreset(true);
              }}
            />
          }
          onSelectStep={setStepIndex}
          onPrev={() => setStepIndex(0)}
          onNext={() => setStepIndex(1)}
        />
      );
    }

    if (stepIndex === 1) {
      return (
        <GuidedStoryCard
          stepIndex={1}
          totalSteps={3}
          stepTitle="模型有多重？為什麼會撞爆 VRAM？"
          narrative={
            <>
              訓練好的模型是一包幾十億個數字（<GlossaryTerm id="weights">模型權重</GlossaryTerm>），必須整個搬進 GPU 的{' '}
              <GlossaryTerm id="vram">VRAM</GlossaryTerm>（L4 因開啟{' '}
              <GlossaryTerm id="ecc">ECC</GlossaryTerm>，24 GB 實測可用 22.5 GiB），滿了就會{' '}
              <GlossaryTerm id="oom">OOM</GlossaryTerm>。用{' '}
              <GlossaryTerm id="quantization">量化</GlossaryTerm> 把數字縮水，是單卡救命關鍵。
            </>
          }
          actionPrompt="把精度從 BF16 切換成 INT4，或試試點選 Llama-3-70B 看 L4 22.5 GiB 水槽發生什麼事。"
          actionDone={hasTestedVramChange}
          liveFeedback={
            isOom
              ? '70B BF16 需要超過 130 GiB，直接把單張 L4 撐爆（OOM）！這就是為何大於 24 GB 的模型常需要量化或多卡。'
              : '切換精度後權重體積直接縮水近 4 倍，立刻幫 L4 騰出寶貴的並發空間！'
          }
          stepControl={
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <SegmentedControl
                label="模型規模"
                value={modelId}
                options={[
                  { value: 'smollm2-135m', label: '135M (極小)' },
                  { value: 'llama3-8b', label: 'Llama-3-8B' },
                  { value: 'llama3-70b', label: 'Llama-3-70B' },
                ]}
                onChange={(next) => {
                  setModelId(next);
                  setHasTestedVramChange(true);
                }}
              />
              <SegmentedControl
                label="每個數字佔幾 Bytes（精度）"
                value={precisionKey}
                options={[
                  { value: 'bf16', label: 'BF16 (2 Bytes)' },
                  { value: 'int4', label: 'INT4 量化 (~0.55B)' },
                ]}
                onChange={(next) => {
                  setPrecisionKey(next);
                  setHasTestedVramChange(true);
                }}
              />
            </div>
          }
          onSelectStep={setStepIndex}
          onPrev={() => setStepIndex(0)}
          onNext={() => setStepIndex(2)}
        />
      );
    }

    return (
      <GuidedStoryCard
        stepIndex={2}
        totalSteps={3}
        stepTitle="GPU 的兩個靈魂：超快工廠 vs 有限貨車"
        narrative={
          <>
            GPU 裡面有超快算力工廠（<GlossaryTerm id="tensor-core">Tensor Core</GlossaryTerm>），但資料得靠有限速度的貨車（
            <GlossaryTerm id="bandwidth">記憶體頻寬</GlossaryTerm>）從 VRAM 搬過去。貨車跑一趟都要搬完整包 15 GiB 權重！
          </>
        }
        actionPrompt="切換「情境 B：一次送進 512 個字」，觀察右邊算力工廠的瓷磚變化。"
        actionDone={hasTriedBatchScenario}
        liveFeedback="就是這個畫面！貨車一樣只跑一趟，但工廠一次算出 512 個字、16 塊核心全部亮起來——這正是下一站 Prefill 與 Decode 的全部秘密！"
        stepControl={
          <SegmentedControl
            label="每次貨車運完 15 GiB 要算幾個字？"
            value={factoryScenario}
            options={[
              { value: 'single', label: '情境 A：只算 1 個字 (Decode)' },
              { value: 'batch', label: '情境 B：一次算 512 字 (Prefill)' },
            ]}
            onChange={(next) => {
              setFactoryScenario(next);
              if (next === 'batch') setHasTriedBatchScenario(true);
            }}
          />
        }
        onSelectStep={setStepIndex}
        onPrev={() => setStepIndex(1)}
        onNext={onFinishToPrefill}
        finalCtaLabel="我懂地基了！進入 01 Prefill vs Decode"
      />
    );
  };

  return (
    <>
      <section className="instrument-column">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            flexWrap: 'wrap',
          }}
        >
          <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-secondary)' }}>
            00 · 零基礎 3 分鐘暖身儀（建立直覺地基）
          </span>
          <button
            type="button"
            className="btn-secondary"
            onClick={onFinishToPrefill}
          >
            <span>已有基礎？直接前往 01</span>
            <ArrowRight size={13} />
          </button>
        </div>

        <div className="mobile-sticky-stage">{renderVisualStage()}</div>
      </section>

      {renderStepCard()}
    </>
  );
}
