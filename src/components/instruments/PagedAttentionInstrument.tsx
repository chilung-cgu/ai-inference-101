import { useEffect, useMemo, useState } from 'react';
import { Grid } from 'lucide-react';
import type { InstrumentSpec } from '../../data/curriculum';
import { simulatePagedAttention } from '../../physics/pagedAttention';
import { GlossaryTerm } from '../controls/GlossaryTerm';
import { LabSlider } from '../controls/LabSlider';
import { ModeSwitchBar } from '../controls/ModeSwitchBar';
import { SegmentedControl } from '../controls/SegmentedControl';
import { ColabRecipeBox } from '../panels/ColabRecipeBox';
import { GuidedReadingPane } from '../panels/GuidedReadingPane';
import { GuidedStoryCard } from '../panels/GuidedStoryCard';

interface Props {
  instrument: InstrumentSpec;
  completedIds: Record<string, boolean>;
  guidedCompleted: boolean;
  onCompleteGuided: () => void;
  onMarkCompleted: (experimentId: string) => void;
}

const BLOCK_SIZE_OPTIONS = [
  { value: '16', label: '16 tok (vLLM 預設)' },
  { value: '32', label: '32 tok' },
  { value: '64', label: '64 tok' },
] as const;

const PREFIX_CACHE_OPTIONS = [
  { value: 'off', label: '關閉 Prefix Caching' },
  { value: 'on', label: '開啟 Prefix Caching' },
] as const;

export function PagedAttentionInstrument({
  instrument,
  completedIds,
  guidedCompleted,
  onCompleteGuided,
  onMarkCompleted,
}: Props) {
  const [mode, setMode] = useState<'guided' | 'sandbox'>('guided');
  const [stepIndex, setStepIndex] = useState(0);

  const [blockSize, setBlockSize] = useState(16);
  const [maxModelLen, setMaxModelLen] = useState(8192);
  const [activeRequests, setActiveRequests] = useState(8);
  const [avgPrompt, setAvgPrompt] = useState(640);
  const [avgGen, setAvgGen] = useState(256);
  const [sharedPrompt, setSharedPrompt] = useState(512);
  const [enablePrefixCaching, setEnablePrefixCaching] = useState(false);

  const sim = useMemo(
    () =>
      simulatePagedAttention({
        blockSizeTokens: blockSize,
        maxModelLen,
        kvPoolTokensCapacity: 65536,
        kvBytesPerToken: 128 * 1024,
        activeRequests,
        avgPromptTokens: avgPrompt,
        avgGenTokens: avgGen,
        sharedSystemPromptTokens: sharedPrompt,
        enablePrefixCaching,
      }),
    [blockSize, maxModelLen, activeRequests, avgPrompt, avgGen, sharedPrompt, enablePrefixCaching],
  );

  useEffect(() => {
    if (maxModelLen >= 16384 && sim.pagedMemorySavedVsContiguousPct >= 75) {
      onMarkCompleted('paged-elim-waste');
    }
    if (enablePrefixCaching && sharedPrompt >= 1024 && sim.sharedPrefixBlocks >= 16) {
      onMarkCompleted('paged-prefix-sharing');
    }
  }, [maxModelLen, sim.pagedMemorySavedVsContiguousPct, enablePrefixCaching, sharedPrompt, sim.sharedPrefixBlocks, onMarkCompleted]);

  const showGainKpi = mode === 'sandbox' || stepIndex >= 1;
  const showPrefixKpi = mode === 'sandbox' || stepIndex >= 2;
  const visibleKpiCount = 2 + (showGainKpi ? 1 : 0) + (showPrefixKpi ? 1 : 0);
  const kpiColClass =
    visibleKpiCount === 2 ? ' two-col' : visibleKpiCount === 3 ? ' three-col' : '';

  const stepConfigs = useMemo(() => {
    const step0Done = maxModelLen >= 16384;
    const step1Done = blockSize !== 16;
    const step2Done = enablePrefixCaching && sim.prefixSavedTokens > 0;
    const step3Done = avgGen !== 256;

    return [
      {
        title: '步驟 1／4：傳統連續預留有多浪費？按最大長度先圈地',
        narrative: (
          <p>
            早期推理引擎要求每條請求在 <GlossaryTerm id="vram">VRAM</GlossaryTerm> 佔一塊連續位址，因此必須照{' '}
            <GlossaryTerm id="max-model-len">--max-model-len</GlossaryTerm> 預先保留最壞長度。結果客人只寫 800 字，
            後面幾千格全變成不能借給別人用的「內部 <GlossaryTerm id="fragmentation">碎片空洞</GlossaryTerm>」。
          </p>
        ),
        actionPrompt: '把 --max-model-len 調高到 >= 16384，觀察左側傳統預留灰色的巨量空洞！',
        actionDone: step0Done,
        liveFeedback: `以目前平均總長 ${avgPrompt + avgGen} tokens 對上 max_model_len=${maxModelLen}：傳統連續配置浪費了 ${sim.contiguousInternalWasteTokens.toLocaleString()} tokens 空間，有效利用率僅 ${sim.contiguousUtilizationPct.toFixed(1)}%！`,
        control: (
          <div className="guided-controls-stack">
            <LabSlider
              id="pg-guided-maxlen"
              label="--max-model-len"
              value={maxModelLen}
              min={2048}
              max={32768}
              scale="log2"
              unit="tok"
              onChange={setMaxModelLen}
            />
            <LabSlider
              id="pg-guided-reqs"
              label="並發請求條數"
              value={activeRequests}
              min={2}
              max={24}
              step={1}
              unit="req"
              onChange={setActiveRequests}
            />
          </div>
        ),
      },
      {
        title: '步驟 2／4：OS 虛擬分頁上線 — 用固定小 Block 消滅空洞',
        narrative: (
          <p>
            <GlossaryTerm id="paged-attention">PagedAttention</GlossaryTerm> 把實體 KV Pool 切成小塊{' '}
            <code>Block</code>（預設每塊 16 tokens），再用 Page Table 把零散區塊串成邏輯序列。
            浪費只剩下每條請求「最後一塊沒裝滿的零頭」。
          </p>
        ),
        actionPrompt: '切換不同的 Block Size（如 32 或 64 tok），比較尾端碎片與實體利用率差異。',
        actionDone: step1Done,
        liveFeedback: `採用 PagedAttention（block=${blockSize}）後，只需配置 ${sim.pagedAllocatedBlocks} 個 Blocks（${sim.pagedGiB.toFixed(2)} GiB），比連續預留（${sim.contiguousGiB.toFixed(2)} GiB）直接省下 ${sim.pagedMemorySavedVsContiguousPct.toFixed(1)}% 記憶體！`,
        control: (
          <SegmentedControl
            label="KV Block Size"
            value={String(blockSize)}
            options={[...BLOCK_SIZE_OPTIONS]}
            onChange={(v) => setBlockSize(Number(v))}
          />
        ),
      },
      {
        title: '步驟 3／4：多人共用同段開場白？開啟 Prefix Caching 一份共用',
        narrative: (
          <p>
            客服機器人或 RAG 經常讓幾十位用戶共用完全相同的長{' '}
            <code>System Prompt</code>。開啟 <GlossaryTerm id="prefix-caching">Prefix Caching</GlossaryTerm>{' '}
            後，這些前綴 Blocks 在實體 VRAM 只留「一份」唯讀共享，後方各自回答時再用 Copy-on-Write 分岔。
          </p>
        ),
        actionPrompt: '打開「開啟 Prefix Caching」並調整共用 System Prompt，看紫色共用區塊摺疊！',
        actionDone: step2Done,
        liveFeedback: enablePrefixCaching
          ? `已共享 ${sim.sharedPrefixBlocks} 個前綴 Blocks，直接額外省下 ${sim.prefixSavedTokens.toLocaleString()} tokens 的重複 KV 配置！`
          : '目前關閉 Prefix Caching：即使 System Prompt 一模一樣，每條請求仍各自重複佔用一份前綴空間。',
        control: (
          <div className="guided-controls-stack">
            <SegmentedControl
              label="Prefix Caching (APC)"
              value={enablePrefixCaching ? 'on' : 'off'}
              options={[...PREFIX_CACHE_OPTIONS]}
              onChange={(v) => setEnablePrefixCaching(v === 'on')}
            />
            <LabSlider
              id="pg-guided-sys"
              label="共用 System Prompt 長度"
              value={sharedPrompt}
              min={0}
              max={2048}
              step={128}
              unit="tok"
              onChange={(v) => {
                setSharedPrompt(v);
                if (v > avgPrompt) setAvgPrompt(v + 256);
              }}
            />
          </div>
        ),
      },
      {
        title: '步驟 4／4：容量變大的真正價值 — 把併發上限一口氣翻倍',
        narrative: (
          <p>
            省下碎片空間不只是帳面漂亮，而是同一座 <span className="mono-num">65k tokens</span> KV 池裡，
            現在可以同時擠進原本的好幾倍請求，把 GPU 的併發吞吐拉滿！
          </p>
        ),
        actionPrompt: '拖動「平均輸出長度」觀察在固定 65k KV 池容量下，兩種分配方式分別能撐起幾位並發客人。',
        actionDone: step3Done,
        liveFeedback: `同一張卡的 65k KV Pool：傳統連續預留最多容納 ${sim.contiguousMaxConcurrency} 筆併發，PagedAttention 輕鬆容納 ${sim.pagedMaxConcurrency} 筆（併發倍增 ${sim.effectiveConcurrencyGain.toFixed(1)}x）！`,
        control: (
          <div className="guided-controls-stack">
            <LabSlider
              id="pg-guided-gen"
              label="平均輸出長度"
              value={avgGen}
              min={64}
              max={1024}
              step={64}
              unit="tok"
              onChange={setAvgGen}
            />
          </div>
        ),
      },
    ];
  }, [
    sim,
    maxModelLen,
    avgPrompt,
    avgGen,
    activeRequests,
    blockSize,
    enablePrefixCaching,
    sharedPrompt,
  ]);

  const activeStep = stepConfigs[stepIndex] ?? stepConfigs[0];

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
          <ModeSwitchBar
            mode={mode}
            onChange={setMode}
            guidedStepLabel={`${stepIndex + 1} / ${stepConfigs.length}${guidedCompleted ? ' ✓' : ''}`}
          />
          <span className="mono-num" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
            Block={blockSize} tok · 省下 {sim.pagedMemorySavedVsContiguousPct.toFixed(1)}%
          </span>
        </div>

        <div className="mobile-sticky-stage">
          <div className="lab-mat">
            <div className="stage-header-row">
              <span className="stage-eyebrow">
                <Grid size={14} />
                04 · 實體 KV Pool 配置對照（前 6 條請求代表槽位）
              </span>
              <span className="status-badge balanced mono-num">
                實體利用率 {sim.pagedPhysicalUtilizationPct.toFixed(1)}%
                {enablePrefixCaching && sim.logicalToPhysicalRatio > 1.05
                  ? ` · 邏輯放大 ${sim.logicalToPhysicalRatio.toFixed(2)}x`
                  : ''}
              </span>
            </div>

            <div className="paged-compare-grid">
              {/* Contiguous Pre-allocation */}
              <div className="paged-panel">
                <div className="paged-panel-head">
                  <strong>傳統連續預留（max_model_len = {maxModelLen}）</strong>
                  <span className="mono-num text-danger">
                    利用率 {sim.contiguousUtilizationPct.toFixed(1)}%
                  </span>
                </div>
                <div className="slot-bars-list">
                  {sim.sampleSlots.map((slot) => {
                    const usedPct = (slot.totalTokens / slot.contiguousReservedTokens) * 100;
                    return (
                      <div key={`c-${slot.slotIndex}`} className="slot-bar-row">
                        <span className="slot-id mono-num">Req #{slot.slotIndex}</span>
                        <div className="slot-track slot-track--contiguous">
                          <div
                            className="slot-fill slot-fill--actual"
                            style={{ width: `${Math.min(100, usedPct)}%` }}
                          />
                          <div
                            className="slot-fill slot-fill--waste"
                            style={{ width: `${Math.max(0, 100 - usedPct)}%` }}
                          />
                        </div>
                        <span className="slot-num mono-num">{slot.totalTokens} tok</span>
                      </div>
                    );
                  })}
                </div>
                <p className="paged-panel-foot mono-num">
                  共預留 {sim.contiguousReservedTokens.toLocaleString()} tok · 浪費{' '}
                  {sim.contiguousInternalWasteTokens.toLocaleString()} tok 空洞
                </p>
              </div>

              {/* PagedAttention */}
              <div className="paged-panel">
                <div className="paged-panel-head">
                  <strong>
                    PagedAttention（Block = {blockSize} tok
                    {enablePrefixCaching ? ' + APC' : ''}）
                  </strong>
                  <span className="mono-num text-ok">
                    利用率 {sim.pagedPhysicalUtilizationPct.toFixed(1)}%
                  </span>
                </div>

                {enablePrefixCaching && sim.sharedPrefixBlocks > 0 && (
                  <div className="shared-prefix-banner mono-num">
                    共用前綴實體池：{sim.sharedPrefixBlocks} 塊 Blocks（實體僅存 1 份，邏輯放大{' '}
                    {sim.logicalToPhysicalRatio.toFixed(2)}x 由 {sim.activeRequests} 請求共用）
                  </div>
                )}

                <div className="slot-blocks-list">
                  {sim.sampleSlots.map((slot) => {
                    const uniqueBlocks = Math.max(1, slot.pagedBlocksCount - slot.sharedBlocksCount);
                    const visibleBlocks = Math.min(28, uniqueBlocks);
                    return (
                      <div key={`p-${slot.slotIndex}`} className="slot-bar-row">
                        <span className="slot-id mono-num">Req #{slot.slotIndex}</span>
                        <div className="block-cells-wrap">
                          {slot.sharedBlocksCount > 0 && (
                            <span
                              className="block-pill block-pill--shared mono-num"
                              title={`透過 Block Table 指向共用的 ${slot.sharedBlocksCount} 個前綴塊`}
                            >
                              +{slot.sharedBlocksCount} 共用
                            </span>
                          )}
                          {Array.from({ length: visibleBlocks }).map((_, bIdx) => {
                            const isTail = bIdx === visibleBlocks - 1 && slot.tailWasteTokens > 0;
                            return (
                              <span
                                key={bIdx}
                                className={`block-cell ${isTail ? 'block-cell--tail' : ''}`}
                                title={
                                  isTail
                                    ? `尾塊內部碎片：浪費 ${slot.tailWasteTokens} tok`
                                    : `${blockSize}-tok 實體 KV Block`
                                }
                              />
                            );
                          })}
                          {uniqueBlocks > visibleBlocks && (
                            <span className="block-more mono-num">+{uniqueBlocks - visibleBlocks}</span>
                          )}
                        </div>
                        <span className="slot-num mono-num">{slot.pagedBlocksCount} 塊</span>
                      </div>
                    );
                  })}
                </div>
                <p className="paged-panel-foot mono-num">
                  實存 {sim.physicalUsedTokens.toLocaleString()} / 配置 {sim.pagedAllocatedTokens.toLocaleString()} tok（{sim.pagedAllocatedBlocks} Blocks）· 尾塊碎片{' '}
                  {sim.pagedTailWasteTokens} tok
                </p>
              </div>
            </div>

            <div className={`kpi-strip${kpiColClass}`}>
              <div className="kpi-tile">
                <span className="kpi-label">傳統預留佔用</span>
                <span className="kpi-value mono-num">{sim.contiguousGiB.toFixed(2)} GiB</span>
                <span className="kpi-sub mono-num">上限僅 {sim.contiguousMaxConcurrency} 併發</span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-label">Paged 實際配置</span>
                <span className="kpi-value mono-num text-ok">{sim.pagedGiB.toFixed(2)} GiB</span>
                <span className="kpi-sub mono-num">上限達 {sim.pagedMaxConcurrency} 併發</span>
              </div>
              {showGainKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">最大併發擴張倍率</span>
                  <span className="kpi-value mono-num">{sim.effectiveConcurrencyGain.toFixed(1)}x</span>
                  <span className="kpi-sub mono-num">65k KV Pool 下對照</span>
                </div>
              )}
              {showPrefixKpi && (
                <div className="kpi-tile">
                  <span className="kpi-label">Prefix 共享省下</span>
                  <span className="kpi-value mono-num">
                    {sim.prefixSavedTokens.toLocaleString()} tok
                  </span>
                  <span className="kpi-sub mono-num">共用 {sim.sharedPrefixBlocks} Blocks</span>
                </div>
              )}
            </div>
          </div>
        </div>

        {mode === 'sandbox' && (
          <div className="control-deck" aria-label="PagedAttention 實驗控制">
            <div className="preset-grid">
              <SegmentedControl
                label="Block Size"
                value={String(blockSize)}
                options={[...BLOCK_SIZE_OPTIONS]}
                onChange={(v) => setBlockSize(Number(v))}
              />
              <SegmentedControl
                label="Automatic Prefix Caching"
                value={enablePrefixCaching ? 'on' : 'off'}
                options={[...PREFIX_CACHE_OPTIONS]}
                onChange={(v) => setEnablePrefixCaching(v === 'on')}
              />
            </div>
            <div className="slider-grid">
              <LabSlider
                id="pg-maxlen"
                label="--max-model-len"
                value={maxModelLen}
                min={2048}
                max={32768}
                scale="log2"
                unit="tok"
                onChange={setMaxModelLen}
              />
              <LabSlider
                id="pg-reqs"
                label="同時活躍請求數"
                value={activeRequests}
                min={2}
                max={32}
                step={1}
                unit="req"
                onChange={setActiveRequests}
              />
              <LabSlider
                id="pg-prompt"
                label="平均輸入 Prompt"
                value={avgPrompt}
                min={128}
                max={4096}
                step={64}
                unit="tok"
                onChange={setAvgPrompt}
              />
              <LabSlider
                id="pg-shared"
                label="共用 System Prompt"
                value={sharedPrompt}
                min={0}
                max={2048}
                step={128}
                unit="tok"
                onChange={(v) => {
                  setSharedPrompt(v);
                  if (v > avgPrompt) setAvgPrompt(v + 256);
                }}
              />
            </div>
          </div>
        )}
      </section>

      {mode === 'guided' ? (
        <GuidedStoryCard
          stepIndex={stepIndex}
          totalSteps={stepConfigs.length}
          stepTitle={activeStep.title}
          narrative={activeStep.narrative}
          actionPrompt={activeStep.actionPrompt}
          actionDone={activeStep.actionDone}
          liveFeedback={activeStep.liveFeedback}
          stepControl={activeStep.control}
          onSelectStep={setStepIndex}
          onPrev={() => setStepIndex((i) => Math.max(0, i - 1))}
          onNext={() => {
            if (stepIndex < stepConfigs.length - 1) {
              setStepIndex((i) => i + 1);
            } else {
              onCompleteGuided();
              setMode('sandbox');
            }
          }}
          finalCtaLabel="完成導覽，進入自由實驗室"
        />
      ) : (
        <GuidedReadingPane
          instrument={instrument}
          completedExperimentIds={completedIds}
          calibrationPanel={
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 4 }}>
              <ColabRecipeBox instrument="paged-attention" />
            </div>
          }
        />
      )}
    </>
  );
}
