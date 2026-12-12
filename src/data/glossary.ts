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
  | 'log-log';

export interface GlossaryEntry {
  id: GlossaryId;
  title: string;
  enTerm: string;
  plainDef: string;
  concreteExample: string;
}

export const GLOSSARY_TERMS: Record<GlossaryId, GlossaryEntry> = {
  token: {
    id: 'token',
    title: 'Token（詞元）',
    enTerm: 'Token',
    plainDef:
      'LLM 讀寫文字的最小積木，通常對應一個英文單字片段或 1～2 個中文字。模型不是整句一次吐出來，而是一顆接一顆算出下一個 Token。',
    concreteExample: '「你好 AI」大約切成 3～4 個 Tokens；生成 100 個中文字大約是 150～200 Tokens。',
  },
  weights: {
    id: 'weights',
    title: '模型權重（Weights）',
    enTerm: 'Model Weights / Parameters',
    plainDef:
      '模型訓練完成後存下來的幾十億個神經網路數字。每次吐出新字時，GPU 都必須把這份數字從記憶體讀出來做矩陣乘法。',
    concreteExample: 'Llama-3-8B 有 80.3 億個權重；BF16 每個數字佔 2 Bytes，整包權重約 15 GiB。',
  },
  vram: {
    id: 'vram',
    title: 'VRAM / HBM（顯示卡記憶體）',
    enTerm: 'Video RAM / High Bandwidth Memory',
    plainDef:
      'GPU 自己的高速倉庫，模型權重與對話記憶（KV Cache）都要先放進這裡才能算。容量一滿就會直接當機報錯（OOM）。',
    concreteExample: 'Colab L4 標稱 24 GB，開啟 ECC 校驗後實際可用約 22.5 GiB。',
  },
  bandwidth: {
    id: 'bandwidth',
    title: '記憶體頻寬（Memory Bandwidth）',
    enTerm: 'Memory Bandwidth (GB/s)',
    plainDef:
      '把資料從 VRAM 倉庫搬進 GPU 計算核心的「貨車速度」。Decode 逐字生成之所以慢，九成都是被這條搬運速度卡住。',
    concreteExample: 'L4 頻寬是 300 GB/s，而 H100 用 HBM3 達到 3,350 GB/s，貨車快了 11 倍。',
  },
  'tensor-core': {
    id: 'tensor-core',
    title: 'Tensor Core（張量算力核心）',
    enTerm: 'Tensor Cores (TFLOPS)',
    plainDef:
      'GPU 裡專門做大規模矩陣乘加的「超級工廠」。一口氣算整段 Prompt 時火力全開，但只算 1 個字時往往在等貨車送資料。',
    concreteExample: 'L4 的 BF16 峰值算力為 121 TFLOPS（每秒 121 兆次浮點運算）。',
  },
  'kv-cache': {
    id: 'kv-cache',
    title: 'KV Cache（歷史快取記憶）',
    enTerm: 'Key-Value Cache',
    plainDef:
      '為了不讓模型每吐 1 個新字就重讀一次前面所有對話，GPU 會把算過的 Key 與 Value 向量暫存在 VRAM 裡。對話越長、同時在線人數越多，這塊記憶體就越膨脹。',
    concreteExample: 'Llama-3-8B BF16 每個 token 的 KV Cache 佔 128 KiB；4,096 tokens 就吃掉 512 MiB。',
  },
  ttft: {
    id: 'ttft',
    title: 'TTFT（首字等待時間）',
    enTerm: 'Time To First Token',
    plainDef:
      '你按下送出鍵，到螢幕跳出第一個字為止的總等待毫秒數。包含在佇列排隊的時間，以及 GPU 一口氣讀完你整個 Prompt 的 Prefill 時間。',
    concreteExample: '聊天機器人通常要求 TTFT 低於 300–500 ms，體感才覺得有即時回應。',
  },
  tpot: {
    id: 'tpot',
    title: 'TPOT（逐字生成間隔）',
    enTerm: 'Time Per Output Token',
    plainDef:
      '第一個字出現之後，後面每個字平均隔幾毫秒跳出來（又稱 ITL）。決定文字串流像不像打字機一樣流暢。',
    concreteExample: '第 1 個字在 120 ms，第 4 個字在 180 ms，中間 3 段間隔，TPOT = (180 - 120) / 3 = 20 ms/token。',
  },
  quantization: {
    id: 'quantization',
    title: '量化（Quantization）',
    enTerm: 'BF16 / FP8 / INT4 AWQ',
    plainDef:
      '把每個模型權重原本用 16 位元（2 Bytes）存的小數，改用 8 位元（1 Byte）或 4 位元（約 0.55 Byte）來裝，用極微小的精準度換取體積與搬運時間大減。',
    concreteExample: 'Llama-3-8B 從 BF16 壓成 INT4 AWQ 後，權重從 15 GiB 縮到約 4.1 GiB，L4 讀一次權重快上 3 倍多。',
  },
  gqa: {
    id: 'gqa',
    title: 'GQA（分組查詢注意力）',
    enTerm: 'Grouped-Query Attention',
    plainDef:
      '讓多組 Query 共用少數幾組 Key / Value 頭的設計，直接把要存進 VRAM 的 KV Cache 體積砍成好幾分之一。',
    concreteExample: 'Llama-3-8B 有 32 個 Q heads，但只配 8 個 KV heads（8:1），KV Cache 比傳統 MHA 省下 4 倍空間。',
  },
  ai: {
    id: 'ai',
    title: '算術強度（Arithmetic Intensity）',
    enTerm: 'AI = FLOPs / Bytes',
    plainDef:
      '從 VRAM 每搬運 1 Byte 資料進晶片，順便做了幾次數學運算。數字越大代表資料被重複利用得越徹底，越不會讓算力工廠空轉。',
    concreteExample: 'Batch=1 Decode AI 約 1 FLOP/Byte；Prefill 512 tokens 的 AI 高達數百 FLOPs/Byte。',
  },
  ridge: {
    id: 'ridge',
    title: 'Ridge Point（硬體轉折點）',
    enTerm: 'Ridge Point = Peak TFLOPS / Bandwidth',
    plainDef:
      '這張 GPU 從「卡記憶體頻寬」切換到「卡算力極限」的臨界算術強度。任務的 AI 必須跨過這條線，才能真正吃滿規格表上的最高 TFLOPS。',
    concreteExample: 'L4 BF16 為 121,000 / 300 ≈ 403 FLOPs/Byte；H100 BF16 為 989,000 / 3,350 ≈ 295 FLOPs/Byte。',
  },
  'log-log': {
    id: 'log-log',
    title: '雙對數座標（Log-Log Scale）',
    enTerm: 'Logarithmic X & Y Axes',
    plainDef:
      'X 軸與 Y 軸每一格不是固定加 10，而是固定乘以倍數（例如 1 → 4 → 16 → 64），這樣才放得下從 1 到幾千的巨大尺度，而且「AI × 頻寬」在圖上會剛好變成一條直線斜坡。',
    concreteExample: '從 Batch 1 拉到 Batch 256，在雙對數圖上就是穩穩沿著 45 度斜坡往上爬。',
  },
};
