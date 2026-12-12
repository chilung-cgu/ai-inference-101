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
    status: 'phase2',
    oneLineIntition:
      '7B/8B 模型跑在 24 GB 卡上會 OOM，通常不是權重放不下，而是高併發長序列時 KV Cache 像氣球一樣撐爆剩餘 VRAM。',
    analogy: '就像買完餐車（模型權重）後，剩下的空間才是能擺給客人放餐盤的桌子（KV Cache）。',
    keyTakeaways: [
      '精準計算 2 * layers * kv_heads * head_dim * bytes（Llama-3-8B BF16 = 128 KiB/token）。',
      '實測對比 BF16 vs FP8 vs INT4 AWQ 下，L4 22.5 GiB 可用空間的最大併發數差異。',
      '直觀體驗 --max-model-len 設太長會如何直接鎖死併發槽位。',
    ],
    microExperiments: [],
    interviewQa: {
      question: '怎麼手算 Llama-3-8B FP16 每個 token 的 KV Cache 大小？',
      answerSteps: [
        '2 * 32 層 * 8 KV heads * 128 head_dim * 2 Bytes = 131,072 Bytes = 128 KiB/token。',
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
    status: 'phase2',
    oneLineIntition:
      '就像作業系統把連續虛擬位址切成實體 Page，PagedAttention 用 16-token Block Table 消滅 60%–80% 的記憶體內部碎片。',
    analogy: '訂飯店不再整棟包給只有 3 個人的旅客，而是隨到隨開單間房並用門牌表映射。',
    keyTakeaways: [
      '左右對照傳統連續預留（Contiguous Pre-allocation）與 16-token Block Table 分頁配置。',
      '互動切換共用系統提示詞，觀察 Prefix Caching / Copy-on-Write 如何共享 Block。',
    ],
    microExperiments: [],
    interviewQa: {
      question: 'PagedAttention 與 Prefix Caching 各自用什麼換什麼？',
      answerSteps: [
        'PagedAttention 用額外 Block Table 索引查找，換取幾乎零記憶體碎片與高併發；Prefix Caching 用 VRAM 留存前綴區塊，換取重複 Prompt 免重算與極低 TTFT。',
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
    status: 'phase2',
    oneLineIntition:
      'Static Batching 讓短請求陪最長請求乾等；Continuous Batching 以 iteration 為單位插隊釋放，Chunked Prefill 再救回長 Prompt 造成的 ITL 卡頓。',
    analogy: '公車發車改為每一站都能即時上下客，而且大貨車拆成小包裹分批過橋，不把小轎車卡死在橋頭。',
    keyTakeaways: [
      '比較 Static Batching、Iteration-level Continuous Batching 與 Chunked Prefill 甘特圖。',
      '觀察 `--max-num-batched-tokens` 如何平衡 ITL 尾延遲抖動與長 Prompt 本身的 TTFT。',
    ],
    microExperiments: [],
    interviewQa: {
      question: 'Chunked Prefill 解決了什麼問題？何時會有副作用？',
      answerSteps: [
        '把長 Prompt 切塊與 Decode 交錯執行，避免正在生成的使用者 ITL 突然卡頓；代價是長 Prompt 本身的 TTFT 略微增加。',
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
    status: 'phase2',
    oneLineIntition:
      'Closed-loop 壓測會在服務變慢時自動減速而隱瞞排隊崩盤；只有 Open-loop Poisson 到達率＋SLA Goodput 才能測出真正的系統上限。',
    analogy: '高速公路收費站塞車時，車流不會因為前車沒過就停止從交流道開上來。',
    keyTakeaways: [
      '同場對比 Closed-loop（假安全）vs Open-loop Poisson QPS 粒子流與 Little’s Law（L = lambda * W）。',
      '設定 TTFT / TPOT SLA 門檻，親眼看到 QPS 超過轉折點後總吞吐還在升、Goodput 卻瞬間歸零的曲線。',
    ],
    microExperiments: [],
    interviewQa: {
      question: '什麼是 Coordinated Omission？怎麼用 Little’s Law 檢查容量？',
      answerSteps: [
        '客戶端等上一筆完成才送下一筆，導致服務變慢時到達率下降、尾延遲被嚴重低估。用 L = lambda * W 可預估在途請求數是否撐爆 VRAM。',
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
    status: 'phase2',
    oneLineIntition:
      '把 vLLM 的 waiting queue / KV usage / preemption 與 GPU 的 SM 利用率 / HBM 頻寬對齊看，就能在 10 秒內抓出真兇。',
    analogy: '就像把引擎轉速表與油溫表並排：轉速低但油管滿壓，問題一定不在馬力不夠。',
    keyTakeaways: [
      '四軌同步波形儀：SM 利用率、HBM 頻寬、Waiting Queue 與 KV 使用率、TTFT/TPOT。',
      '一鍵注入 4 種真實故障（KV Preemption、Prefill 隊頭阻塞、頻寬牆、CPU 排程瓶頸）。',
    ],
    microExperiments: [],
    interviewQa: {
      question: '看到延遲飆高時，怎麼對照 vLLM `/metrics` 與 GPU 遙測定位瓶頸？',
      answerSteps: [
        '看 `num_requests_waiting` 與 `kv_cache_usage_perc` 是否雙雙見頂、再對照 SM 與記憶體頻寬飽和度區分 KV 容量、Prefill 算力或 Decode 頻寬瓶頸。',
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
    status: 'phase2',
    oneLineIntition:
      '單機內有 NVLink 用 Tensor Parallelism 降單筆延遲；跨機沒高速互連改用 Pipeline Parallelism 降通訊量並承受 Bubble 氣泡。',
    analogy: '8 個人一起抬一張桌子（每步都要喊一二三同步），還是拆成接力流水線（前面有人慢就產生空檔）。',
    keyTakeaways: [
      '模擬每層兩次 AllReduce 在 NVLink vs PCIe Gen4 下的時間佔比斷崖。',
      '計算 PP micro-batch 數量對 Pipeline Bubble 比例的影響。',
    ],
    microExperiments: [],
    interviewQa: {
      question: '單卡放不下 70B 模型時，Tensor Parallelism 與 Pipeline Parallelism 怎麼選？',
      answerSteps: [
        'TP 可降單筆延遲但每層需兩次 AllReduce，依賴機內高頻寬 NVLink；PP 通訊量低適合跨機但有 Bubble 且不降單筆延遲。',
      ],
    },
  },
] as const;

export function getInstrumentSpec(id: InstrumentId): InstrumentSpec {
  const found = INSTRUMENTS.find((item) => item.id === id);
  return found ?? INSTRUMENTS[0];
}
