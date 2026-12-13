export type InstrumentId =
  | 'basics-warmup'
  | 'prefill-decode'
  | 'roofline'
  | 'kv-cache-vram'
  | 'paged-attention'
  | 'continuous-batching'
  | 'poisson-goodput'
  | 'metrics-diagnostics'
  | 'multi-gpu-tp-pp';

export interface MicroExperimentSpec {
  id: string;
  title: string;
  actionHint: string;
  observeHint: string;
}

export interface InterviewQaSpec {
  question: string;
  answerSteps: string[];
  formulaLine?: string;
}

export interface InstrumentSpec {
  id: InstrumentId;
  order: number;
  code: string;
  title: string;
  shortTitle: string;
  stageTag: string;
  status: 'ready' | 'phase2';
  oneLineIntition: string;
  analogy: string;
  keyTakeaways: string[];
  deepMathNote?: string;
  microExperiments: MicroExperimentSpec[];
  interviewQa: InterviewQaSpec;
}

export const INSTRUMENTS: readonly InstrumentSpec[] = [
  {
    id: 'basics-warmup',
    order: 0,
    code: '00',
    title: '零基礎 3 分鐘熱身：LLM 推論地基',
    shortTitle: '0 基礎熱身',
    stageTag: '0 基礎熱身',
    status: 'ready',
    oneLineIntition:
      '先看懂「文字切 Token → 權重放進 VRAM → 算力工廠等貨車」三個積木，後面所有曲線就會瞬間有畫面。',
    analogy:
      '做一道現煮料理前，先把食材大小（Token）、冰箱空間（VRAM）與廚師跟補貨推車（算力與頻寬）對齊，看儀表板才不會霧煞煞。',
    keyTakeaways: [
      'LLM 是接龍機：每算出 1 個 Token，都要把這個字接回輸入再算下一個。',
      '模型權重與對話記憶都要住進 GPU 的 VRAM，量化可以把數字壓小避免 OOM。',
      '單筆吐字只算 1 個 Token 卻要搬整包權重，才會讓超級算力工廠都在等貨車。',
    ],
    microExperiments: [],
    interviewQa: {
      question: '為什麼同樣一張 GPU，跑大語言模型時常常不是算力不夠，而是卡在記憶體？',
      answerSteps: [
        '因為生成階段（Decode）每一步只產出 1 個 Token，卻必須把幾十億個權重從 VRAM 重新讀取一次，資料搬運時間遠大於實際算術運算時間。',
      ],
    },
  },
  {
    id: 'prefill-decode',
    order: 1,
    code: '01',
    title: 'Prefill vs Decode 串流時間軸儀',
    shortTitle: 'Prefill vs Decode',
    stageTag: 'Stage 5 / 6',
    status: 'ready',
    oneLineIntition:
      'TTFT 決定「第一個字等多久」（主要吃算力與排隊），TPOT 決定「吐字有多順」（主要被記憶體頻寬卡住）。',
    analogy:
      '把推論想像成點現做手搖飲：Prefill 是店員一口氣掃完整張長訂單（大量平行運算）；Decode 是每搖出一口都要回倉庫重新搬一整套茶桶權重（反覆搬運記憶體、算力大多在等門）。',
    keyTakeaways: [
      'Prefill 一次處理所有 Prompt tokens，矩陣乘法可以滿載 Tensor Core；Prompt 拉長時注意 Attention 含有平方級增長項目。',
      '單筆 Decode 每次只產出 1 個 token，卻要把整份模型權重與全部歷史 KV Cache 從 HBM 重新掃進晶片一次。',
      '極小模型（如 135M）的理論權重搬運只需不到 1 ms，實測多出來的 TPOT 幾乎都花在 Kernel 啟動與 Python/HTTP 排程開銷。',
    ],
    deepMathNote:
      'Prefill FLOPs ≈ 2 * N * P + 4 * L * d * P^2；單步 Decode FLOPs ≈ 2 * N + 4 * L * d * ctx，但搬運量 ≈ Weights + KV_per_token * ctx。當 Output 只有 1 個 token 時無法計算間隔，TPOT 為未定義（N/A）。',
    microExperiments: [
      {
        id: 'pd-long-prompt',
        title: '觀察長 Prompt 對 TTFT 與 TPOT 的不對稱衝擊',
        actionHint: '將 Prompt 長度拉到 4,096 tokens 以上（建議先選 L4 + Llama-3-8B）。',
        observeHint: '觀察藍色 Prefill 條與 TTFT 暴增，但每個 Decode 小格的間隔（TPOT）幾乎沒有變慢。',
      },
      {
        id: 'pd-quant-speedup',
        title: '在 L4 上用量化直接壓低單步搬運牆',
        actionHint: '選定 NVIDIA L4 + Llama-3-8B，把精度從 BF16 切換到 INT4 (AWQ) 或 FP8。',
        observeHint: '看記憶體匯流排搬運量大幅下降、TPOT 明顯縮短，且可用 VRAM 壓力瞬間釋放。',
      },
    ],
    interviewQa: {
      question:
        '第一個 token 在 120 ms 到達，最後一個在 180 ms 到達，共收到 4 個 token，TTFT 與 TPOT 各是多少？如果系統總吞吐提高但 TTFT 變長，怎麼判斷？',
      formulaLine: 'TTFT = 120 ms；TPOT = (180 - 120) / (4 - 1) = 20 ms/token',
      answerSteps: [
        'TTFT 是從送出請求到收到第一個含 token 串流事件的總等待，包含排隊與 Prefill，所以是 120 ms。',
        '4 個 token 之間只有 3 段間隔（第 1→2、2→3、3→4），所以 TPOT = (180 - 120) / 3 = 20 ms/token；若只有 1 個 token 則無從定義 TPOT。',
        '當吞吐上升卻拉長 TTFT，代表多筆請求排隊或批次搶佔了 Prefill 算力。工程上要先確認產品 SLA 能接受的 TTFT 與失敗率上限，再在達標區間內挑最高吞吐的設定。',
      ],
    },
  },
  {
    id: 'roofline',
    order: 2,
    code: '02',
    title: 'GPU Roofline 算術強度儀',
    shortTitle: 'Roofline 算術強度',
    stageTag: 'Stage 6',
    status: 'ready',
    oneLineIntition:
      '決定 GPU 跑得慢的不是規格表最大 TFLOPS，而是你的任務「每搬 1 Byte 資料做幾次計算（Arithmetic Intensity）」。',
    analogy:
      '工廠（Tensor Core）每分鐘能組裝 121 萬顆螺絲，但貨車（VRAM 頻寬）每秒只能運 300 箱原料。如果每箱原料只組裝 1 顆就退貨（Batch = 1 Decode），工廠 99.7% 的機台都只能站在那裡等貨車。',
    keyTakeaways: [
      '硬體轉折點（Ridge Point）= 峰值算力 / 記憶體頻寬。NVIDIA L4 BF16 為 121,000 / 300 ≈ 403 FLOPs/Byte；H100 BF16 反而是 989,000 / 3,350 ≈ 295 FLOPs/Byte。',
      'Batch = 1 Decode 每搬 2 Bytes 權重只做約 2 次乘加（AI ≈ 1 FLOP/Byte），遠低於 403，因此完全卡在頻寬斜坡上。',
      '拉大 Batch Size 能讓多筆請求分攤同一份權重搬運，把 Decode 往右推；但 Context 太長時 KV Cache 讀寫量跟著膨脹，會把算術強度再拉回左側頻寬區。',
    ],
    deepMathNote:
      'Decode 算術強度 AI(B, S) = B * (2 * N + 4 * L * d * S) / (Weights + B * KV_per_token * S)。可達效能 Attainable TFLOPS = min(Peak TFLOPS, AI * Bandwidth / 1000)。',
    microExperiments: [
      {
        id: 'rf-push-batch',
        title: '把 L4 上的 Decode 往 Ridge Point（403）推過去',
        actionHint: '選定 NVIDIA L4 + Llama-3-8B，在圖上直接往右拖曳橘色 Decode 圓點（或將 Batch Size 拉到 256 以上）。',
        observeHint: '看 Decode 點沿著頻寬斜坡一路往上爬，整批 tokens/s 隨之倍增，計算機台利用率也跟著亮起來。',
      },
      {
        id: 'rf-long-context-pullback',
        title: '見證長 Context 如何把高 Batch 拉回頻寬牆',
        actionHint: '保持 Batch Size >= 128，把 Context 長度拉到 8,192 tokens 以上。',
        observeHint: '注意下方「記憶體搬運佔比條」中 KV Cache 讀取快速吞噬權重比例，讓總算術強度停滯甚至往左退縮。',
      },
    ],
    interviewQa: {
      question:
        '為什麼單筆 Decode 受限於記憶體頻寬（Memory-bound）？怎麼用 Roofline 與 Arithmetic Intensity 向面試官證明？',
      formulaLine:
        'L4 Ridge Point = 121 TFLOPS / 300 GB/s = 403.3 FLOPs/Byte；Batch = 1 Decode AI ≈ 1 FLOP/Byte',
      answerSteps: [
        '先定義算術強度：AI = 運算量 FLOPs / 記憶體搬運量 Bytes。以 NVIDIA L4 BF16 為例，峰值算力 121 TFLOPS、GDDR6 頻寬 300 GB/s，兩條上限交會的 Ridge Point 約 403 FLOPs/Byte。',
        '接著代入 Batch = 1 的 Decode：每生成 1 個 token，每個權重元素約做 2 次乘加（2 FLOPs），卻必須從 VRAM 搬出 2 Bytes（BF16），所以 AI 只有約 1 FLOP/Byte。',
        '因為 1 << 403，實際可達算力被鎖在 AI * Bandwidth = 0.3 TFLOPS（不到峰值 0.3%），Tensor Core 幾乎全空轉；提高併發 Batch Size 才能讓一份權重被多個請求重複使用，把 AI 往右推。',
      ],
    },
  },
  {
    id: 'kv-cache-vram',
    order: 3,
    code: '03',
    title: 'VRAM 水位與 KV Cache 膨脹儀',
    shortTitle: 'KV Cache 與量化',
    stageTag: 'Stage 6',
    status: 'ready',
    oneLineIntition:
      '24 GB 顯卡跑大模型會 OOM，通常不是權重裝不下，而是高併發長上下文時 KV Cache 像氣球一樣撐爆剩餘顯存。',
    analogy: '就像買完固定大小的餐車（模型權重）後，真正決定能同時接幾桌客人的，是車上剩下的備餐檯面（KV Cache Pool）。',
    keyTakeaways: [
      '熟記 2 * layers * kv_heads * head_dim * bytes，並看懂 GQA 如何把 Llama-3-8B（128 KiB/tok）與 Qwen2.5-7B（56 KiB/tok）拉出兩倍差距。',
      '體會權重量化（BF16 -> FP8 / INT4）與 KV Dtype 量化（FP16 -> FP8）各自釋放哪一塊顯存空間。',
      '算出固定顯存預算下「併發請求數」與「最大 Context 長度」的零和天平。',
    ],
    deepMathNote:
      '以 Llama-3-8B 為例：32 層、8 個 KV heads、head_dim = 128、FP16（2 Bytes），單一 token 佔 2 * 32 * 8 * 128 * 2 = 131,072 Bytes = 128 KiB；若服務 16 筆各 4,096 tokens 的請求，光 KV 就佔 16 * 4096 * 128 KiB = 8.0 GiB！',
    microExperiments: [
      {
        id: 'kv-quant-unlock',
        title: '微實驗 1：觀察從 BF16 切換為 FP8 / INT4 時，最大安全併發如何倍增',
        actionHint: '在 NVIDIA L4 上選 Llama-3-8B、Context 4096、併發 32，將權重精度從 BF16 切換到 INT4 AWQ',
        observeHint: 'BF16（權重 15 GiB）只能撐有限併發就 OOM；切到 INT4（約 4.1 GiB）後直接釋放出約 11 GiB 給 KV Pool，安全併發立即飆升。',
      },
      {
        id: 'kv-length-squeeze',
        title: '微實驗 2：體會長上下文（>= 16k）如何把 KV 水位推爆紅線',
        actionHint: '切回 BF16 並把 Context Length 拉高到 16384 或把併發調高到讓 KV 超過紅線（OOM）',
        observeHint: '觀察單筆 KV 佔用突破 2 GiB，僅極少數請求就能打穿剩餘 VRAM 預算並觸發 OOM 警報。',
      },
    ],
    interviewQa: {
      question: '怎麼手算 Llama-3-8B FP16 每個 token 的 KV Cache 大小？為什麼生產環境常用 GQA 與 FP8 KV Cache？',
      formulaLine: 'KV_per_token = 2 * L * H_kv * D_head * bytes_per_element',
      answerSteps: [
        '代入 Llama-3-8B：2（K 與 V）* 32 層 * 8 KV heads * 128 head_dim * 2 Bytes = 131,072 Bytes = 128 KiB/token。',
        '若採 GQA（把 KV heads 從 32 壓成 8 或 Qwen2.5-7B 的 4），單 token 空間與每次 Decode 重讀的頻寬雙雙砍半甚至只剩四分之一。',
        '再搭配 FP8 KV Cache（bytes_per_element 從 2 降為 1），同一張顯卡的 KV Pool 可直接容納兩倍長序列或兩倍併發，且避免觸發 Preemption。',
      ],
    },
  },
  {
    id: 'paged-attention',
    order: 4,
    code: '04',
    title: 'PagedAttention 虛擬分頁實驗台',
    shortTitle: 'PagedAttention 分頁',
    stageTag: 'Stage 6',
    status: 'ready',
    oneLineIntition:
      '借鏡 OS 虛擬記憶體分頁：PagedAttention 用固定小 Block + Page Table 把傳統連續預留浪費掉的 60%–80% 內部碎片幾乎歸零。',
    analogy: '訂飯店不再整棟包給只住兩晚的客人，而是住一晚開一間房，再用櫃檯門牌表把分散房間串成同一筆帳單。',
    keyTakeaways: [
      '左右實測「傳統連續預留（按 max_model_len 圈地）」vs「PagedAttention 按需配置」的實體空間利用率差距。',
      '切換 Block Size（16 / 32 / 64），體會為什麼最後一塊的尾端碎片遠比預留浪費小得多。',
      '開啟 Prefix Caching（APC），看懂多請求共享 System Prompt 時 Block 引用計數（Copy-on-Write）如何把重複前綴減為單份。',
    ],
    deepMathNote:
      '傳統預留每條請求直接鎖死 max_model_len（例如 8192 tokens），實際平均只用到 1,000 tokens 就等於浪費 87.8%。PagedAttention 以 block_size = B（預設 16）按需配塊，每條請求最大內部碎片僅發生在最後一塊（平均 (B-1)/2 ≈ 7.5 tokens）。',
    microExperiments: [
      {
        id: 'paged-elim-waste',
        title: '微實驗 1：把 max_model_len 拉大，觀察連續預留如何崩盤而 Paged 依然從容',
        actionHint: '將 max_model_len 調至 >= 16384，保持平均長度約 1000 tokens 以內並觀察左右容量對比',
        observeHint: '傳統預留併發上限瞬間跌到只剩個位數（大量灰色預留空洞），PagedAttention 依然保持極高實體利用率。',
      },
      {
        id: 'paged-prefix-sharing',
        title: '微實驗 2：開啟共用系統提示詞，驗證 Prefix Caching 的複用倍率',
        actionHint: '將「共用 System Prompt」調高至 >= 1024 tokens，並打開「啟用 Prefix Caching」開關',
        observeHint: '紫色共用前綴區塊從 N 份合併為 1 份，已配置區塊數大幅下降、最大併發再次攀升。',
      },
    ],
    interviewQa: {
      question: 'PagedAttention 與 Prefix Caching 各自用什麼資源交換什麼效益？',
      formulaLine: 'Waste_paged ≈ (B - 1) / 2 tokens per seq << Waste_contiguous = max_model_len - len',
      answerSteps: [
        'PagedAttention 用額外的 Block Table 間接尋址邏輯（與微小的尾端不滿塊碎片），換取近乎零外部與內部碎片，讓同張 GPU 可並發塞進 2–4 倍請求。',
        'Prefix Caching（APC）則保留已完成的前綴 KV Blocks 與雜湊索引，用一點額外區塊管理與記憶體佔用，換取相同系統提示詞免重算 Prefill、直接極速拉低 TTFT。',
      ],
    },
  },
  {
    id: 'continuous-batching',
    order: 5,
    code: '05',
    title: 'Continuous Batching 與 Chunked Prefill 排程儀',
    shortTitle: '排程與 Chunked Prefill',
    stageTag: 'Stage 7',
    status: 'ready',
    oneLineIntition:
      'Static Batching 讓短請求陪長請求發呆；Continuous Batching 以步（Iteration）為單位隨出隨補，Chunked Prefill 再把巨無霸 Prompt 切碎消除 ITL 卡頓。',
    analogy: '公車發車改為每一站都能即時有人下車、下一位立刻補上；且大貨車拆成標準小箱分趟過橋，不把所有小客車卡死在橋頭。',
    keyTakeaways: [
      '看懂 Static Batching 尾部「綠色結束後的大量空泡浪費（Bubble）」如何拖垮 GPU 利用率。',
      '重現 Continuous Batching 下突發長 Prompt 插隊時造成的 Head-of-Line（HoL）Decoding 凍住尖刺。',
      '開啟 Chunked Prefill（調整 chunk_size），驗證 P99 ITL 抖動從百毫秒級瞬間掉回滑順範圍。',
    ],
    deepMathNote:
      'Iteration-level scheduling 每次只推進 1 步 Decode（~18 ms），任一請求遇見 EOS 即刻釋放槽位。若長 Prompt L_p 一次灌入，Prefill 耗時約 L_p * c 毫秒，直接把同時在跑的 Decode ITL 推成尖刺；拆成 Chunk C 後，單步上限被鎖在 C * c + Decode，消除長尾卡頓。',
    microExperiments: [
      {
        id: 'batch-kill-bubble',
        title: '微實驗 1：從 Static 切換至 Continuous Batching，消滅排程尾部空泡',
        actionHint: '先點選「Static Batching」看長短混跑的空泡浪費，再切換至「Continuous（未切塊）」',
        observeHint: '完成後的灰白 Bubble 槽位立刻被等待中的短請求補滿，有效吞吐（tok/s）與 GPU 計算忙碌度同步上升。',
      },
      {
        id: 'batch-chunked-rescue',
        title: '微實驗 2：啟用 Chunked Prefill 削平 ITL P99 隊頭阻塞尖刺',
        actionHint: '將突發長 Prompt 調至 >= 4096 tokens，切換「Chunked Prefill」並設定 Chunk <= 512',
        observeHint: '時間軸上原本寬大的紫色整段暫停消失，被切為細碎穩定步伐，P99 ITL 尖刺劇降。',
      },
    ],
    interviewQa: {
      question: 'Chunked Prefill 解決了哪個痛點？在實務上開啟它會有什麼副作用？',
      formulaLine: 'Step_max_latency ≈ T_decode + Chunk_size * T_prefill_per_token',
      answerSteps: [
        '未開啟時，一個數千 tokens 的新請求會一口氣搶佔算力完成整段 Prefill，讓已經在線穩定收字的 Decode 使用者出現數百毫秒的畫面卡頓（HoL Blocking）。',
        '開啟 Chunked Prefill（搭配 --max-num-batched-tokens）把長 Prefill 分批與 Decode 混排，大幅拉低系統 P99 ITL / TPOT。',
        '副作用：該筆長 Prompt 自己因為必須分多次輪轉等待，本身的 TTFT 會略為拉長；且每一批重讀權重使純吞吐微幅折損一點點。',
      ],
    },
  },
  {
    id: 'poisson-goodput',
    order: 6,
    code: '06',
    title: 'Poisson 到達、Coordinated Omission 與 Goodput 曲線',
    shortTitle: 'Poisson 與 Goodput',
    stageTag: 'Stage 7',
    status: 'ready',
    oneLineIntition:
      'Closed-loop 壓測會在伺服器變慢時自動減速而隱瞞排隊崩盤；只有 Open-loop Poisson 到達率配對 SLA Goodput 才能找出真實可用承載上限。',
    analogy: '高速公路收費站塞車時，後面車輛不會因為前面沒過關就自動從地球消失；只顧塞車還硬衝，通過率看似沒跌，但每個駕駛都超時抓狂。',
    keyTakeaways: [
      '親眼看到利用率 rho 靠近 0.85–1.0 時，Kingman G/G/1 排隊延遲呈現「曲棍球桿（Hockey-Stick）」指數暴衝。',
      '對比真實 Open-loop 曲線與隱藏排隊時間的 Closed-loop 假安全曲線（Coordinated Omission）。',
      '用 Little’s Law（L = lambda * W，限 lambda < mu 穩態）反推尖峰期在途請求數；超載後佇列發散「無穩態」。',
    ],
    deepMathNote:
      'Kingman G/G/1 排隊近似式：Wq ≈ (rho / (1 - rho)) * ((Ca^2 + Cs^2) / 2) * E[S]（其中 Ca^2 為到達間隔變異、Cs^2 為服務時間變異）。當 rho -> 1 時沒有穩態，必須在有限時間視窗內觀察暫態積壓。',
    microExperiments: [
      {
        id: 'goodput-collapse',
        title: '微實驗 1：把到達率推過膝蓋轉折點，直擊 Goodput 雪崩歸零',
        actionHint: '提高請求到達率（lambda）使系統利用率 rho >= 0.90（高過 SLA Knee）',
        observeHint: '圖上藍色 Raw Throughput 仍貼著上限天花板看似漂亮，但橘色 SLA Goodput 已暴跌歸零，因為所有請求都在排隊等待 TTFT 超時。',
      },
      {
        id: 'goodput-burst-omission',
        title: '微實驗 2：拉高到達間隔突發度（Ca^2），見證同平均 QPS 仍提早爆倉',
        actionHint: '把到達間隔變異（Ca^2）調高至 >= 2.0，對比 Open-loop 真 P95 與 Closed-loop 假安全線',
        observeHint: '即使平均 RPS 相同，到達波峰群聚依然把排隊時間推倍翻；而 Closed-loop 測法幾乎完全察覺不到這場延遲災難。',
      },
    ],
    interviewQa: {
      question: '什麼是壓測中的 Coordinated Omission？怎麼用 Little’s Law 快速估算在線並發水位？',
      formulaLine: 'L = lambda * W (lambda < mu)  |  Wq ≈ [rho / (1 - rho)] * [(Ca^2 + Cs^2) / 2] * E[S]',
      answerSteps: [
        'Coordinated Omission 指使用固定執行緒迴圈（Closed-loop）發壓：伺服器一變慢、發請求頻率就同步慢下來，排隊積壓完全沒進入客戶端計時器，造成 P99 假像。',
        '真實生產環境必須用 Open-loop（獨立按 Poisson 到達間隔發送）測量，並定義同時符合 TTFT 與 TPOT 門檻的 Goodput 為唯一準則。',
        '在穩定系統（lambda < mu）下可用 Little’s Law：L = lambda * W（W 必須包含排隊等待）估算佔用的 KV Cache 槽位；若 lambda >= mu 則系統無穩態，佇列會持續淨增長。',
      ],
    },
  },
  {
    id: 'metrics-diagnostics',
    order: 7,
    code: '07',
    title: '/metrics × GPU 遙測 瓶頸診斷台',
    shortTitle: '/metrics 瓶頸診斷',
    stageTag: 'Stage 8',
    status: 'ready',
    oneLineIntition:
      '把 vLLM 的 waiting queue / KV usage / preemption 與 TTFT / TPOT 四條波形對齊看，10 秒內就能區分 KV 爆倉、長文阻塞還是硬體降頻。',
    analogy: '就像修車看四連表：轉速沒上來但水溫爆表、或是油門到底卻吃不進油，症狀截然不同，絕不能所有毛病都拿同一把扳手亂轉。',
    keyTakeaways: [
      '同步游標檢視 `vllm:num_requests_waiting`、`gpu_cache_usage_perc`、`ttft_p95`、`tpot_p95` 與 `num_preemptions_total` 的連動關係。',
      '分辨「KV 飽和 Preemption 雪崩」vs「Prefill HoL 尖刺（Preemption = 0）」vs「硬體降頻／通訊牆」。',
      '完成 Blind Fault Triage 盲測排錯任務，模擬真實 On-call 判讀儀表板找出唯一正解。',
    ],
    deepMathNote:
      '排查鐵律先看兩條線索：1) gpu_cache_usage_perc 頂到 ~100% 且 preemptions_total 跳升 -> 必是 KV 容量不足觸發驅逐重算；2) KV 尚餘裕且 preemptions = 0，卻每隔一段出現 TPOT 同步尖刺 -> 通常是長 Prefill 隊頭阻塞（未切 chunk）；3) 等待數為零、KV 不滿卻全程慢 2 倍 -> 硬體 clock 降頻或跨卡通訊卡住。',
    microExperiments: [
      {
        id: 'metrics-kv-vs-prefill',
        title: '微實驗 1：切換 KV 雪崩 vs 長 Prefill 阻塞波形，抓出唯一關鍵指標差異',
        actionHint: '依序注入「KV 雪崩」與「長 Prefill 阻塞」故障場景，並注意右下角 Preemptions 累加計數與 Chunked 開關',
        observeHint: 'KV 雪崩會讓 KV 使用率貼近 100% 且 Preemptions 不斷跳增；Prefill 阻塞則在 KV ~60% 時只打出同步尖刺，開啟 Chunked Prefill 即刻消除。',
      },
      {
        id: 'metrics-blind-triage',
        title: '微實驗 2：完成一次「盲測故障判讀（Blind Fault Triage）」實戰小考',
        actionHint: '在故障排查練習區選擇一道隱藏考題、對照四軌同步曲線並選出正確根因處置',
        observeHint: '透過先看 waiting / KV / preemption 排除錯誤治療（如硬體降頻時調大 KV util 完全沒用），建立 SRE 診斷肌肉記憶。',
      },
    ],
    interviewQa: {
      question: '線上推論服務 P99 突然飆高，怎麼透過 vLLM `/metrics` 與 GPU 監控 10 秒定位瓶頸？',
      formulaLine: 'preemptions > 0 -> KV OOM | waiting=0 & KV<50% & slow TPOT -> Hardware/Kernel/Comm',
      answerSteps: [
        '先看 `vllm:gpu_cache_usage_perc` 與 `vllm:num_preemptions_total`：兩者同時衝高代表 KV pool 擠爆引發驅逐重算雪崩，應控並發、開 FP8 KV 或加機器。',
        '若 Preemption 為 0、KV < 80%，但 TTFT 與 TPOT 在大請求進來時同步尖刺，檢查是否漏開 `--enable-chunked-prefill`。',
        '若 `num_requests_waiting` 與 KV 都很低，單純 Decode TPOT 全面偏高，立刻用 `nvidia-smi` 查 GPU 功耗牆／溫控降頻或 CUDA Graph／通訊瓶頸。',
      ],
    },
  },
  {
    id: 'multi-gpu-tp-pp',
    order: 8,
    code: '08',
    title: '多卡並行策略（TP vs PP）與通訊牆',
    shortTitle: '多卡 TP vs PP',
    stageTag: '進階多卡',
    status: 'ready',
    oneLineIntition:
      '單機內有 NVLink 用 Tensor Parallelism 加速單筆並拆顯存；缺高速互連時強開 TP 會掉進每層兩次 AllReduce 的 PCIe 延遲地獄。',
    analogy: '4 個人一起扛同張桌子上樓（每階都得同時喊一二三對齊步伐）vs 拆成 4 樓層接力傳箱子（省下對齊，但最前面起步與換班會有空泡）。',
    keyTakeaways: [
      '實算 70B BF16（~130 GiB）在單張 24 GB 卡絕對裝不下，必須靠多卡分擔或量化才能啟動。',
      '體驗 NVLink（~6 us 延遲）vs PCIe Gen4（~45 us 延遲）在 160 次 AllReduce/token 下的通訊佔比懸殊落差。',
      '分辨單卡裝得下的 8B 模型何時該選 Data Parallel（DP 多副本，零通訊線性倍增吞吐）而非硬拆 TP。',
    ],
    deepMathNote:
      '在 Tensor Parallelism 下，每個 Transformer Block 裡的 Attention 輸出投影與 MLP 下投影各有 1 次 AllReduce（每層 2 次）。80 層模型每吐 1 顆 token 必須執行 160 次阻斷式同步通訊：即便每次只傳幾十 KB，乘上 PCIe 延遲就會變成效能殺手。',
    microExperiments: [
      {
        id: 'mgpu-pcie-cliff',
        title: '微實驗 1：把 70B TP=4 從 NVLink 切換到 PCIe Gen4，目擊通訊牆接管一切',
        actionHint: '選 Llama-3-70B、策略 TP、卡數 4 或 8，將互連環境從 NVLink 切換為 PCIe Gen4',
        observeHint: '每顆 token 要跑 160 次 AllReduce，通訊開銷佔比瞬間飆升，把原本多卡並行的低延遲優勢吃掉大半。',
      },
      {
        id: 'mgpu-dp-vs-pp',
        title: '微實驗 2：對比單卡裝得下的 8B 用 DP 多副本，與無 NVLink 跑 PP 的取捨',
        actionHint: '先切到 Llama-3-8B 開 4 卡對比 DP vs TP；或維持 70B 無 NVLink 時改切換為 PP',
        observeHint: '單卡可裝載時 DP 完全零通訊、總吞吐近線性放大；無 NVLink 又必須裝 70B 時，PP 通訊佔比大幅低於 TP，代價是單筆延遲較慢與 Bubble 損耗。',
      },
    ],
    interviewQa: {
      question: '單卡放不下 70B 模型時，Tensor Parallelism（TP）、Pipeline Parallelism（PP）與 Data Parallelism（DP）該怎麼選？',
      formulaLine: 'TP_AllReduce_calls = 2 * Layers per token | PP_bubble ≈ (P - 1) / (M + P - 1)',
      answerSteps: [
        'TP 把權重與計算在同層橫切並同時啟動，能顯著縮短單請求 TTFT/TPOT，但每層需做 2 次同步 AllReduce（80 層即 160 次/token），必須仰賴機內高速 NVLink。',
        'PP 把不同連續層放到不同卡，只在階段交界傳 1 次單向 Activation，通訊量極低適合無 NVLink 的跨機部署，但單筆延遲不會加速且在低併發下承受 Pipeline Bubble。',
        '只要單卡（搭配合理量化）已經裝得下模型，多卡應優先跑多個獨立副本做 Data Parallelism（DP），完全免除卡間通訊損耗並線性放大總吞吐。',
      ],
    },
  },
] as const;

export function getInstrumentSpec(id: InstrumentId): InstrumentSpec {
  const found = INSTRUMENTS.find((item) => item.id === id);
  return found ?? INSTRUMENTS[0];
}
