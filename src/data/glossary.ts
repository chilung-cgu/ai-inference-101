export type GlossaryCategory = 'basics' | 'latency' | 'hardware' | 'memory-quant';

export const GLOSSARY_CATEGORIES: ReadonlyArray<{ id: GlossaryCategory; label: string }> = [
  { id: 'basics', label: '基礎概念' },
  { id: 'latency', label: '延遲與排程' },
  { id: 'hardware', label: '硬體與算力' },
  { id: 'memory-quant', label: '記憶體與量化' },
];

export type GlossaryId =
  | 'token'
  | 'weights'
  | 'vram'
  | 'bandwidth'
  | 'tensor-core'
  | 'kv-cache'
  | 'ttft'
  | 'tpot'
  | 'quantization'
  | 'gqa'
  | 'ai'
  | 'ridge'
  | 'log-log'
  | 'prefill'
  | 'decode'
  | 'flops'
  | 'oom'
  | 'batch-size'
  | 'prompt-vs-context'
  | 'ecc'
  | 'cuda-kernel'
  | 'continuous-batching'
  | 'l2-cache'
  | 'effective-roof';

export interface GlossaryEntry {
  id: GlossaryId;
  category: GlossaryCategory;
  title: string;
  enTerm: string;
  plainDef: string;
  concreteExample: string;
  commonlyConfusedWith: string;
}

export const GLOSSARY_TERMS: Record<GlossaryId, GlossaryEntry> = {
  token: {
    id: 'token',
    category: 'basics',
    title: 'Token（詞元）',
    enTerm: 'Token',
    plainDef:
      'LLM 讀寫文字的最小積木，通常對應一個英文單字片段或 1～2 個中文字。模型不是整句一次吐出來，而是一顆接一顆算出下一個 Token。',
    concreteExample: '「你好 AI」大約切成 3～4 個 Tokens；生成 100 個中文字大約是 150～200 Tokens。',
    commonlyConfusedWith: '別跟「中文字數 / 單字數」畫等號：1 個英文長字常拆成 2～3 個 Tokens，繁體中文也常一字 1～2 個 Tokens。',
  },
  weights: {
    id: 'weights',
    category: 'basics',
    title: '模型權重（Weights）',
    enTerm: 'Model Weights / Parameters',
    plainDef:
      '模型訓練完成後存下來的幾十億個神經網路數字。每次吐出新字時，GPU 都必須把這份數字從記憶體讀出來做矩陣乘法。',
    concreteExample: 'Llama-3-8B 有 80.3 億個權重；BF16 每個數字佔 2 Bytes，整包權重約 15 GiB。',
    commonlyConfusedWith: '別跟「KV Cache」混為一談：權重大小固定不變，KV Cache 則會隨對話變長與併發增加不斷膨脹。',
  },
  'prompt-vs-context': {
    id: 'prompt-vs-context',
    category: 'basics',
    title: 'Prompt 長度 vs Context 長度',
    enTerm: 'Prompt Length (P) vs Context Length (S)',
    plainDef:
      'Prompt 是「使用者送進來的問題有多長」，決定一開始 Prefill 要吃掉多少運算；Context 是「當下整個對話總長度（Prompt + 已生成輸出）」，決定每步 Decode 要讀取多少 KV Cache。',
    concreteExample: '送入 512 字問題後再生成 512 字回答，一開始 P = 512，到了最後一字時 S = 1,024。',
    commonlyConfusedWith: '別以為兩個是同一個數字：高併發長對話（Context 大）即使 Prompt 不長，照樣會被 KV Cache 拖垮頻寬。',
  },
  'log-log': {
    id: 'log-log',
    category: 'basics',
    title: '雙對數座標（Log-Log Scale）',
    enTerm: 'Logarithmic X & Y Axes',
    plainDef:
      'X 軸與 Y 軸每一格不是固定加 10，而是固定乘以倍數（例如 1 → 4 → 16 → 64），這樣才放得下從 1 到幾千的巨大尺度，而且「AI × 頻寬」在圖上會剛好變成一條直線斜坡。',
    concreteExample: '從 Batch 1 拉到 Batch 256，在雙對數圖上就是穩穩沿著斜坡往上爬。',
    commonlyConfusedWith: '別用線性刻度直覺去目測圖上距離：圖上向右移動一格，實際算術強度已經翻了 4 倍！',
  },
  prefill: {
    id: 'prefill',
    category: 'latency',
    title: 'Prefill（預填充／讀題階段）',
    enTerm: 'Prefill Phase',
    plainDef:
      '收到使用者的整段 Prompt 後，GPU 把所有輸入 Token 一次性平行算完並產出第 1 個字的階段。因為一次處理幾百到幾千個 Token，可以吃滿算力核心。',
    concreteExample: '輸入 4,096 tokens 時，Prefill 算力利用率接近 100%，直接決定使用者的 TTFT。',
    commonlyConfusedWith: '別以為 Prefill 也是逐字讀進來：Prompt 內的所有字早就在手上，因此能一次做大型矩陣乘法平行消化。',
  },
  decode: {
    id: 'decode',
    category: 'latency',
    title: 'Decode（解碼／逐字生成階段）',
    enTerm: 'Decode Phase',
    plainDef:
      '第一個字出來之後，模型必須「算出第 k 個字，再把它接回輸入算第 k+1 個字」。因為無法預知後面要寫什麼，單筆請求每步只能算 1 個 Token。',
    concreteExample: '單筆 Decode 每步只算 1 個字，卻要重搬整包 15 GiB 權重，算力工廠 99% 在等貨車。',
    commonlyConfusedWith: '別跟「Prefill」混看：提高單筆算力（TFLOPS）救不了單筆 Decode，提高頻寬或拉大 Batch Size 才救得了。',
  },
  ttft: {
    id: 'ttft',
    category: 'latency',
    title: 'TTFT（首字等待時間）',
    enTerm: 'Time To First Token',
    plainDef:
      '你按下送出鍵，到螢幕跳出第一個字為止的總等待毫秒數。包含在佇列排隊的時間，以及 GPU 一口氣讀完你整個 Prompt 的 Prefill 時間。',
    concreteExample: '聊天機器人通常要求 TTFT 低於 300–500 ms，體感才覺得有即時回應。',
    commonlyConfusedWith: '別跟「E2E 總延遲」搞混：TTFT 只算到第一個字跳出來；整段回答寫完才叫 E2E 總延遲。',
  },
  tpot: {
    id: 'tpot',
    category: 'latency',
    title: 'TPOT（逐字生成間隔）',
    enTerm: 'Time Per Output Token',
    plainDef:
      '第一個字出現之後，後面每個字平均隔幾毫秒跳出來（又稱 ITL）。決定文字串流像不像打字機一樣流暢。',
    concreteExample: '第 1 個字在 120 ms，第 4 個字在 180 ms，中間 3 段間隔，TPOT = (180 - 120) / 3 = 20 ms/token。',
    commonlyConfusedWith: '別犯面試最常見的分母錯：4 個輸出 token 之間只有 (4 - 1) = 3 段間隔，若只有 1 個 token 則無從定義 TPOT！',
  },
  'batch-size': {
    id: 'batch-size',
    category: 'latency',
    title: 'Batch Size（批次併發數）',
    enTerm: 'Batch Size (B)',
    plainDef:
      'GPU 在同一個解碼步驟裡，同時幫多少位使用者的請求各算 1 個新字。多筆請求可以共用同一次從 VRAM 讀取的模型權重，把搬運成本攤平。',
    concreteExample: 'Batch 從 1 拉到 64，貨車一樣跑一趟搬 15 GiB 權重，但一次交出 64 個字，系統吞吐量幾乎翻幾十倍。',
    commonlyConfusedWith: '別以為 Batch 越大單人就越快：Batch 變大能讓「全體總吞吐」暴增，但單一使用者的 TPOT 反而會微幅變慢。',
  },
  'continuous-batching': {
    id: 'continuous-batching',
    category: 'latency',
    title: 'Continuous Batching（連續動態批次）',
    enTerm: 'Iteration-Level Scheduling',
    plainDef:
      '以每生成 1 個 Token 的步幅為單位，只要某一筆短請求寫完了就立刻讓出位置，馬上把排隊中的新請求插進同一個批次一起算。',
    concreteExample: 'vLLM 預設開啟此排程，避免傳統 Static Batching 讓已經寫完的請求乾等最長那句結束。',
    commonlyConfusedWith: '別跟「Static Batching」搞混：Static 要整批全部寫完才放行下一批，GPU 大量時間在空轉浪費。',
  },
  'cuda-kernel': {
    id: 'cuda-kernel',
    category: 'latency',
    title: 'CUDA Kernel 與排程固定開銷',
    enTerm: 'Kernel Launch & Scheduler Overhead',
    plainDef:
      'CPU 通知 GPU 啟動每一步計算、Python 排程迴圈與串流打包所花的固定微秒到毫秒時間。當模型極小或步數很多時，這段固定時間會比搬資料還久。',
    concreteExample: 'SmolLM2-135M 在 T4 搬一次權重理論只需 ~0.3 ms，但實測 TPOT 約 2.59 ms，多出來的幾乎都是啟動與排程開銷。',
    commonlyConfusedWith: '別把所有延遲都怪給 GPU 算太慢：小模型與低延遲場景常先卡在 CPU 排程和 Kernel Launch（這也是 vLLM 用 CUDA Graph 的原因）。',
  },
  'tensor-core': {
    id: 'tensor-core',
    category: 'hardware',
    title: 'Tensor Core（張量算力核心）',
    enTerm: 'Tensor Cores (TFLOPS)',
    plainDef:
      'GPU 裡專門做大規模矩陣乘加的「超級工廠」。一口氣算整段 Prompt 時火力全開，但只算 1 個字時往往在等貨車送資料。',
    concreteExample: 'L4 的 Dense BF16 峰值算力為 121 TFLOPS（每秒 121 兆次浮點運算）。',
    commonlyConfusedWith: '別只看規格表 TFLOPS 買卡：如果業務是低併發即時吐字，記憶體頻寬（GB/s）比算力峰值更重要。',
  },
  flops: {
    id: 'flops',
    category: 'hardware',
    title: 'FLOPs 與 TFLOPS（運算量與算力）',
    enTerm: 'FLOPs vs FLOP/s (TFLOPS)',
    plainDef:
      'FLOPs（複數 s 小寫）是指這件事總共要做幾次浮點運算；TFLOPS（每秒兆次運算）則是這顆晶片每秒能幹完多少運算的速度上限。',
    concreteExample: '一次算 1 個 token 的線性層約需 2 * N FLOPs；L4 每秒可執行 121 * 10^12 次 BF16 運算（121 TFLOPS）。',
    commonlyConfusedWith: '別把總工作量（FLOPs）跟處理速度（FLOP/s = TFLOPS）搞混：就像「總公里數」跟「時速」的差別。',
  },
  bandwidth: {
    id: 'bandwidth',
    category: 'hardware',
    title: '記憶體頻寬（Memory Bandwidth）',
    enTerm: 'Memory Bandwidth (GB/s)',
    plainDef:
      '把資料從 VRAM 倉庫搬進 GPU 計算核心的「貨車速度」。Decode 逐字生成之所以慢，九成都是被這條搬運速度卡住。',
    concreteExample: 'L4 頻寬是 300 GB/s，而 H100 用 HBM3 達到 3,350 GB/s，貨車快了 11 倍。',
    commonlyConfusedWith: '別跟 PCIe 頻寬搞混：推論看的是「卡內 VRAM 到計算核心」的頻寬（300–3,350 GB/s），不是 CPU 走 PCIe 進卡的 ~32 GB/s！',
  },
  ai: {
    id: 'ai',
    category: 'hardware',
    title: '算術強度（Arithmetic Intensity）',
    enTerm: 'AI = FLOPs / Bytes',
    plainDef:
      '從 VRAM 每搬運 1 Byte 資料進晶片，順便做了幾次數學運算。數字越大代表資料被重複利用得越徹底，越不會讓算力工廠空轉。',
    concreteExample: 'Batch=1 Decode AI 約 1 FLOP/Byte；Prefill 512 tokens 的 AI 高達數百 FLOPs/Byte。',
    commonlyConfusedWith: '別跟「Artificial Intelligence (AI)」縮寫搞混：在 Roofline 效能分析裡，AI 一律指 Arithmetic Intensity！',
  },
  ridge: {
    id: 'ridge',
    category: 'hardware',
    title: 'Ridge Point（硬體轉折點）',
    enTerm: 'Ridge Point = Peak TFLOPS / Bandwidth',
    plainDef:
      '這張 GPU 從「卡記憶體頻寬」切換到「卡算力極限」的臨界算術強度。任務的 AI 必須跨過這條線，才能真正吃滿規格表上的最高 TFLOPS。',
    concreteExample: 'L4 BF16 為 121,000 / 300 ≈ 403 FLOPs/Byte；H100 BF16 為 989,000 / 3,350 ≈ 295 FLOPs/Byte。',
    commonlyConfusedWith: '別以為貴的卡 Ridge Point 一定比較高：H100 頻寬放大倍數極大，Ridge Point（295）反而比 L4（403）更低！',
  },
  'l2-cache': {
    id: 'l2-cache',
    category: 'hardware',
    title: 'L2 Cache（GPU 晶片內快取）',
    enTerm: 'On-Chip L2 Cache',
    plainDef:
      '位於 GPU 晶片內部的超高速小倉庫（例如 NVIDIA L4 有 48 MB），頻寬比外部 VRAM 快好幾倍。如果微基準測試的權重小於 L2 容量，資料就不會真的走外部顯存，測出來的頻寬會虛高。',
    concreteExample: '單顆 4096 × 4096 FP16 權重只有 32 MiB，整個塞得進 L4 的 48 MB L2 Cache，導致 Batch=1 測出假性 ~780 GB/s（遠高於顯存真實的 225 GB/s）。',
    commonlyConfusedWith: '別把「小矩陣跑在 L2 Cache」誤當成真實 8B 模型速度：完整 8B 模型權重達 15 GiB，遠超 48 MB L2，每步 Decode 必定撞上外部 VRAM 頻寬牆。',
  },
  'effective-roof': {
    id: 'effective-roof',
    category: 'hardware',
    title: '有效屋頂 vs 理論規格屋頂',
    enTerm: 'Effective Measured Roof vs Datasheet Peak',
    plainDef:
      'GPU 規格表標示的 300 GB/s 或 121 TFLOPS 是實驗室理論極限；真實機器受限於 ECC、72W 功耗牆、記憶體控制器開銷與矩陣分塊，實測有效上限通常落在規格表的 60%–80%。',
    concreteExample: 'NVIDIA L4 實測 GDDR6 有效頻寬約 225 GB/s（規格 300 GB/s 的 75%），實測 FP16 持續算力依矩陣形狀與功耗牆常落在 65–100 TFLOPS。',
    commonlyConfusedWith: '別看到實測只到規格 75% 就以為程式寫壞了：系統效能工程師看的是「離有效屋頂還差多少」，而不是幻想跑出 100% 紙面數字。',
  },
  vram: {
    id: 'vram',
    category: 'memory-quant',
    title: 'VRAM / HBM（顯示卡記憶體）',
    enTerm: 'Video RAM / High Bandwidth Memory',
    plainDef:
      'GPU 自己的高速倉庫，模型權重與對話記憶（KV Cache）都要先放進這裡才能算。容量一滿就會直接當機報錯（OOM）。',
    concreteExample: 'L4 用 GDDR6 頻寬 300 GB/s；A100 / H100 用昂貴堆疊的 HBM2e / HBM3，頻寬飆破 2,000–3,350 GB/s。',
    commonlyConfusedWith: '別拿電腦系統主記憶體（CPU RAM）來算：模型沒進 GPU 自己的 VRAM 而靠主記憶體交換，速度會直接掉到無法使用。',
  },
  ecc: {
    id: 'ecc',
    category: 'memory-quant',
    title: 'ECC（錯誤校驗記憶體預留）',
    enTerm: 'Error-Correcting Code Overhead',
    plainDef:
      '資料中心 GPU（如 L4、T4）為了防止位元翻轉算錯，會切出一小塊 VRAM 存校驗碼，因此實際給程式用的空間比規格表標稱少一點。',
    concreteExample: 'NVIDIA L4 標稱 24 GB，開啟 ECC 後 `nvidia-smi` 實測可用約 23,034 MiB（約 22.5 GiB）。',
    commonlyConfusedWith: '別照規格表 24 GB 算得剛剛好：忽略 ECC 預留與 CUDA Context 基礎佔用（約 0.5–1 GiB），上線照樣 OOM。',
  },
  oom: {
    id: 'oom',
    category: 'memory-quant',
    title: 'OOM（顯存爆倉 Out Of Memory）',
    enTerm: 'CUDA Out Of Memory',
    plainDef:
      '當「模型權重 + KV Cache + 啟動暫存區」加起來超過 GPU 可用 VRAM 時，引擎直接配置記憶體失敗而崩潰。',
    concreteExample: '把 Llama-3-70B BF16（約 131 GiB 權重）強行放進單張 L4（22.5 GiB）會瞬間 OOM。',
    commonlyConfusedWith: '別以為只有大模型才會 OOM：8B 模型若把 `--max-model-len` 開太大或同時湧入過多長請求，KV Cache 一樣能把 24 GB 撐爆。',
  },
  'kv-cache': {
    id: 'kv-cache',
    category: 'memory-quant',
    title: 'KV Cache（歷史快取記憶）',
    enTerm: 'Key-Value Cache',
    plainDef:
      '為了不讓模型每吐 1 個新字就重讀一次前面所有對話，GPU 會把算過的 Key 與 Value 向量暫存在 VRAM 裡。對話越長、同時在線人數越多，這塊記憶體就越膨脹。',
    concreteExample: 'Llama-3-8B BF16 每個 token 的 KV Cache 佔 128 KiB；4,096 tokens 就吃掉 512 MiB。',
    commonlyConfusedWith: '別把 KV Cache 當成只佔空間的靜態資料：每次 Decode 還要把它整塊「搬進晶片重讀一遍」，是長序列頻寬殺手！',
  },
  quantization: {
    id: 'quantization',
    category: 'memory-quant',
    title: '量化（Quantization）',
    enTerm: 'BF16 / FP8 / INT4 AWQ',
    plainDef:
      '把每個模型權重原本用 16 位元（2 Bytes）存的小數，改用 8 位元（1 Byte）或 4 位元（約 0.55 Byte）來裝，用極微小的精準度換取體積與搬運時間大減。',
    concreteExample: 'Llama-3-8B 從 BF16 壓成 INT4 AWQ 後，權重從 15 GiB 縮到約 4.1 GiB，L4 讀一次權重快上 3 倍多。',
    commonlyConfusedWith: '別以為權重量化成 INT4 連 KV Cache 也自動變 4-bit：常見 AWQ 只是權重 INT4，KV Cache 預設仍用 FP16/BF16 存！',
  },
  gqa: {
    id: 'gqa',
    category: 'memory-quant',
    title: 'GQA（分組查詢注意力）',
    enTerm: 'Grouped-Query Attention',
    plainDef:
      '讓多組 Query 共用少數幾組 Key / Value 頭的設計，直接把要存進 VRAM 的 KV Cache 體積砍成好幾分之一。',
    concreteExample: 'Llama-3-8B 有 32 個 Q heads，但只配 8 個 KV heads（8:1），KV Cache 比傳統 MHA 省下 4 倍空間。',
    commonlyConfusedWith: '別只看總參數量（7B vs 8B）猜 KV Cache 大小：Qwen2.5-7B 只有 4 個 KV heads（56 KiB/tok），比 Llama-3-8B（128 KiB/tok）省一半以上！',
  },
};

export const GLOSSARY_LIST: readonly GlossaryEntry[] = Object.values(GLOSSARY_TERMS);
