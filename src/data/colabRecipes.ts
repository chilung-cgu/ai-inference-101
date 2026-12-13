export type ColabRecipeTarget =
  | 'prefill-decode'
  | 'roofline'
  | 'kv-cache-vram'
  | 'paged-attention'
  | 'continuous-batching'
  | 'poisson-goodput'
  | 'metrics-diagnostics'
  | 'multi-gpu-tp-pp';

export interface ColabTrackSpec {
  id: 'pytorch' | 'vllm';
  label: string;
  summary: string;
  code: string;
  mapToInputsHint: string;
}

export interface ColabRecipeGroup {
  title: string;
  tracks: readonly [ColabTrackSpec, ColabTrackSpec];
}

const PYTORCH_PROBE_CODE = `import time, torch
assert torch.cuda.is_available(), "請切換到 Colab GPU (建議 L4)"
dev = torch.cuda.get_device_name(0)
free_b, total_b = torch.cuda.mem_get_info()
print(f"GPU: {dev} | PyTorch 可用 VRAM: {free_b/1024**3:.2f} / {total_b/1024**3:.2f} GiB")

# 1. 量測真實外部顯存頻寬 (256 MiB 讀+寫 = 512 MiB，擊穿 L4 48 MB L2 Cache)
buf = torch.empty(128 * 1024 * 1024, dtype=torch.float16, device="cuda")
dst = torch.empty_like(buf)
for _ in range(5): dst.copy_(buf)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(30): dst.copy_(buf)
torch.cuda.synchronize()
bw_gbs = (30 * 2 * buf.numel() * 2) / (time.perf_counter() - t0) / 1e9

# 2. 用 16 組獨立 4096x4096 FP16 權重 (512 MiB >> 48 MB L2) 對比 Prefill vs Decode
num_layers = 16
weights = [torch.randn(4096, 4096, dtype=torch.float16, device="cuda") for _ in range(num_layers)]
total_w_bytes = num_layers * 4096 * 4096 * 2
x_pre = torch.randn(512, 4096, dtype=torch.float16, device="cuda")
x_dec = torch.randn(1, 4096, dtype=torch.float16, device="cuda")
for w in weights: _ = x_pre @ w; _ = x_dec @ w
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(10):
    for w in weights: _ = x_pre @ w
torch.cuda.synchronize()
pre_ms = (time.perf_counter() - t0) / 10 * 1000

t0 = time.perf_counter()
for _ in range(20):
    for w in weights: _ = x_dec @ w
torch.cuda.synchronize()
dec_ms = (time.perf_counter() - t0) / 20 * 1000
dec_eff_bw = total_w_bytes / (dec_ms / 1000) / 1e9
print(f"實測拷貝頻寬: {bw_gbs:.1f} GB/s")
print(f"16 層 (512 MiB) Prefill(512): {pre_ms:.2f} ms | Decode(1): {dec_ms:.2f} ms (有效頻寬 {dec_eff_bw:.1f} GB/s)")`;

const PYTORCH_ROOFLINE_CODE = `import time, torch
assert torch.cuda.is_available(), "請切換到 Colab GPU (建議 L4)"
dev = torch.cuda.get_device_name(0)
free_b, total_b = torch.cuda.mem_get_info()
print(f"GPU: {dev} | PyTorch 可用 VRAM: {free_b/1024**3:.2f} / {total_b/1024**3:.2f} GiB")

# 1. 實測外部顯存有效頻寬 (512 MiB 讀寫，擊穿 L2 Cache)
buf = torch.empty(128 * 1024 * 1024, dtype=torch.float16, device="cuda")
dst = torch.empty_like(buf)
for _ in range(5): dst.copy_(buf)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(30): dst.copy_(buf)
torch.cuda.synchronize()
bw_gbs = (30 * 2 * buf.numel() * 2) / (time.perf_counter() - t0) / 1e9

# 2. 實測大矩陣持續算力屋頂 (4096x4096 GEMM 吃滿 Tensor Core)
a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
for _ in range(5): _ = a @ b
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(30): _ = a @ b
torch.cuda.synchronize()
peak_tflops = (30 * 2 * 4096**3) / (time.perf_counter() - t0) / 1e12

# 3. 用 16 組獨立矩陣 (512 MiB >> 48 MB L2) 驗證 Batch 爬坡
num_layers = 16
weights = [torch.randn(4096, 4096, dtype=torch.float16, device="cuda") for _ in range(num_layers)]
total_w_bytes = num_layers * 4096 * 4096 * 2
for batch in [1, 8, 64, 256]:
    x = torch.randn(batch, 4096, dtype=torch.float16, device="cuda")
    for w in weights: _ = x @ w
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(15):
        for w in weights: _ = x @ w
    torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / 15
    tflops = (num_layers * 2 * batch * 4096 * 4096) / sec / 1e12
    eff_bw = total_w_bytes / sec / 1e9
    print(f"Batch={batch:3d} -> 16層耗時={sec*1000:5.2f} ms | 有效頻寬={eff_bw:5.1f} GB/s | 算力={tflops:5.2f} TFLOPS")

print(f"填入 02「實機有效屋頂」-> 實測頻寬: {bw_gbs:.1f} GB/s | 實測算力屋頂: {peak_tflops:.1f} TFLOPS")`;

export const COLAB_RECIPES: Record<ColabRecipeTarget, ColabRecipeGroup> = {
  'prefill-decode': {
    title: 'Colab L4 實測食譜（擊穿 L2 Cache 版）',
    tracks: [
      {
        id: 'pytorch',
        label: '2 分鐘 PyTorch 探針',
        summary: '免安裝 vLLM：以 16 組獨立矩陣（512 MiB）擊穿 L4 的 48 MB L2 Cache，量出真實顯存頻寬與 Prefill vs Decode 耗時對比。',
        code: PYTORCH_PROBE_CODE,
        mapToInputsHint:
          'PyTorch 探針用來驗證顯卡真實頻寬（GB/s）與 16 層代理耗時比例；要填進上方完整 8B 模型的 TTFT / TPOT 對照框，請用隔壁「vLLM Stage 6 指令」跑真模型。',
      },
      {
        id: 'vllm',
        label: 'vLLM Stage 6 指令',
        summary: '標準線上推論引擎實戰指令：先背景啟動 vLLM Server，再用 vllm bench serve 收集真實 TTFT 與 TPOT。',
        code: `pip install -q vllm
# 終端機 1（背景啟動 7B 模型）
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype auto --max-model-len 4096 --port 8000 &

# 終端機 2（固定 1 條請求暖機並壓測）
vllm bench serve --backend vllm --model Qwen/Qwen2.5-7B-Instruct \\
  --dataset-name random --random-input-len 512 --random-output-len 64 \\
  --max-concurrency 1 --num-prompts 20`,
        mapToInputsHint: '把終端印出的 Median TTFT (ms) 與 Median TPOT (ms) 直接填入上方實測輸入框！',
      },
    ],
  },
  roofline: {
    title: 'Colab L4 實測食譜（實機有效屋頂 ＋ vLLM）',
    tracks: [
      {
        id: 'pytorch',
        label: '2 分鐘 PyTorch 探針',
        summary: '免裝 vLLM：以 512 MiB 串流擊穿 L2 Cache，一次量出你手邊 GPU 的真實有效頻寬（GB/s）、持續算力屋頂（TFLOPS）與 Batch 爬坡。',
        code: PYTORCH_ROOFLINE_CODE,
        mapToInputsHint:
          '把最後一行印出的「實測頻寬 (GB/s)」與「實測算力屋頂 (TFLOPS)」填入上方「實機有效屋頂 (PyTorch)」模式，即可在圖上畫出你的紫色實機屋頂線！',
      },
      {
        id: 'vllm',
        label: 'vLLM Stage 6 指令',
        summary: '比較 vLLM 在不同併發度（max-concurrency）下的真實 7B/8B 總輸出 tokens/s，直接對標 Roofline 併發擴展。',
        code: `pip install -q vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype auto --max-model-len 4096 --port 8000 &

# 依序換 --max-concurrency 1 / 16 / 64 觀察輸出吞吐
vllm bench serve --backend vllm --model Qwen/Qwen2.5-7B-Instruct \\
  --dataset-name random --random-input-len 512 --random-output-len 128 \\
  --max-concurrency 16 --num-prompts 64`,
        mapToInputsHint:
          '切到上方「vLLM 真模型點 (tok/s)」模式，把 Output token throughput (tok/s) 與對應 concurrency 填入即可畫出 7B/8B 紫色實測菱形！',
      },
    ],
  },
  'kv-cache-vram': {
    title: 'Colab L4 實測：KV Pool 剩餘空間與 VRAM 壓力測試',
    tracks: [
      {
        id: 'pytorch',
        label: '純 PyTorch 顯存預算探針',
        summary: '在 L4 上先配出 15 GiB 模擬權重，直接量測實際留給 KV Cache 的可用 GiB 與每個 128 KiB token 可容納上限。',
        code: `import torch
assert torch.cuda.is_available()
free0, total0 = torch.cuda.mem_get_info()
print(f"初始可用 VRAM: {free0/1024**3:.2f} / {total0/1024**3:.2f} GiB")

# 模擬 BF16 8B 權重 (~15 GiB) + 預留 ~1.2 GiB 激活緩衝
w = torch.empty(int(15 * 1024**3 // 2), dtype=torch.float16, device="cuda")
free_after, _ = torch.cuda.mem_get_info()
usable_for_kv_gib = free_after / 1024**3 - 1.2
kv_tokens = int((usable_for_kv_gib * 1024**3) // (128 * 1024))
print(f"扣除權重後可用: {free_after/1024**3:.2f} GiB -> 安全 KV Pool ≈ {usable_for_kv_gib:.2f} GiB (~{kv_tokens:,} tokens)")`,
        mapToInputsHint:
          'L4 實測 PyTorch 可見 22.03 GiB，放入 15 GiB 權重後僅剩 6.84 GiB！把儀器權重精度從 BF16 切到 INT4 體會為什麼量化能解鎖高併發。',
      },
      {
        id: 'vllm',
        label: 'vLLM 開機 KV Blocks 實測',
        summary: '觀察 vLLM 啟動日誌自動計算並印出的 # GPU blocks、最大併發倍數與不同 --kv-cache-dtype 差異。',
        code: `pip install -q vllm
# 觀察開機 LOG 印出的 "GPU KV cache size" 與 "Maximum concurrency"
vllm serve Qwen/Qwen2.5-7B-Instruct \\
  --gpu-memory-utilization 0.90 \\
  --max-model-len 8192 \\
  --kv-cache-dtype fp8`,
        mapToInputsHint:
          '對照日誌裡的「Maximum concurrency for 8192 tokens request」是否與左側模擬器算出的最大併發高度一致。',
      },
    ],
  },
  'paged-attention': {
    title: 'Colab L4 實測：Prefix Caching 與長短混合併發',
    tracks: [
      {
        id: 'pytorch',
        label: '純 PyTorch Page Table 記憶體比對',
        summary: '不依賴引擎，直接比較 16 位長短不一請求在連續預留 vs 16-token Block 配置下實際配置的張量大小。',
        code: `import torch, math
lengths = [320, 512, 780, 1024, 1450, 2100, 480, 910] * 2
max_len, block = 8192, 16
bytes_per_tok = 128 * 1024  # Llama-3-8B FP16 KV

contig_bytes = len(lengths) * max_len * bytes_per_tok
paged_blocks = sum(math.ceil(l / block) for l in lengths)
paged_bytes = paged_blocks * block * bytes_per_tok
print(f"連續預留: {contig_bytes/1024**3:.2f} GiB | Paged(B=16): {paged_bytes/1024**3:.2f} GiB (節省 {(1-paged_bytes/contig_bytes)*100:.1f}%)")`,
        mapToInputsHint:
          '把儀器的 Block Size 調成 16、平均長度約 1k、max_model_len 設 8192，確認左側計算的節省比例與腳本輸出一致。',
      },
      {
        id: 'vllm',
        label: 'vLLM Prefix Caching A/B 實測',
        summary: '在共用 2,000-token System Prompt 時比對啟用 APC 前後的 TTFT 與 KV Hit Rate。',
        code: `pip install -q vllm
vllm serve Qwen/Qwen2.5-7B-Instruct \\
  --enable-prefix-caching \\
  --block-size 16 --max-model-len 4096 --port 8000`,
        mapToInputsHint:
          '開啟左側「啟用 Prefix Caching」並拉高共用 System Prompt，觀察共用區塊只算 1 份所換來的併發倍率。',
      },
    ],
  },
  'continuous-batching': {
    title: 'Colab L4 實測：Chunked Prefill 對 P99 ITL 的救贖',
    tracks: [
      {
        id: 'pytorch',
        label: '純 PyTorch HoL 阻塞感受探針',
        summary: '用 512 MiB 權重實測小 batch Decode (B=1) vs 突然插入 B=256 Prefill 的單步時間衝擊。',
        code: `import time, torch
weights = [torch.randn(4096, 4096, dtype=torch.float16, device="cuda") for _ in range(16)]
def bench(batch):
    x = torch.randn(batch, 4096, dtype=torch.float16, device="cuda")
    for w in weights: _ = x @ w
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        for w in weights: _ = x @ w
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 10 * 1000
print(f"Decode step(B=8): {bench(8):.2f} ms | Unchunked Prefill(B=256): {bench(256):.2f} ms | Chunked(B=64): {bench(64):.2f} ms")`,
        mapToInputsHint:
          '從輸出可看見把一次 B=256（或更大長 Prompt）拆成 B=64 小塊後，單步耗時立刻回落並停止拖累同時在線的其他請求。',
      },
      {
        id: 'vllm',
        label: 'vLLM --enable-chunked-prefill 壓測',
        summary: '開關 --enable-chunked-prefill 並限縮 --max-num-batched-tokens 512，對比混跑長短請求時的 ITL P99。',
        code: `pip install -q vllm
vllm serve Qwen/Qwen2.5-7B-Instruct \\
  --enable-chunked-prefill \\
  --max-num-batched-tokens 512 --max-model-len 4096`,
        mapToInputsHint:
          '切換左側 Chunked Prefill 與 Chunk Size 512，觀察長 Prompt 紫色塊被切碎後 P99 ITL 的大幅下滑。',
      },
    ],
  },
  'poisson-goodput': {
    title: 'Colab 實測：Open-Loop Poisson vs Coordinated Omission',
    tracks: [
      {
        id: 'pytorch',
        label: '純 Python M/G/1 與 Little’s Law 檢查',
        summary: '在免 GPU 環境直接模擬 Poisson 指數到達間隔與閉環限流壓測的 P95 巨大落差。',
        code: `import random, statistics
random.seed(42)
mu, lam = 12.0, 10.8  # 90% 負載 (rho=0.90)
now, free_at, waits = 0.0, 0.0, []
for _ in range(5000):
    now += random.expovariate(lam)
    svc = random.expovariate(mu)
    start = max(now, free_at)
    waits.append((start - now) * 1000)
    free_at = start + svc
waits.sort()
p95 = waits[int(0.95 * len(waits))]
print(f"Open-loop 排隊 P95: {p95:.0f} ms (rho={lam/mu:.2f}) -> Closed-loop 常漏計這段排隊時間!")`,
        mapToInputsHint:
          '把左側到達率推到容量 90% 左右，觀察 True P95 曲棍球桿暴衝與 Omitted P95 假安全曲線的剪刀差。',
      },
      {
        id: 'vllm',
        label: 'vLLM Benchmark --request-rate (Open-loop)',
        summary: '使用 vllm bench serve 的 --request-rate 以真實 Poisson 速率發壓，而非不設上限的固定併發。',
        code: `vllm bench serve --backend vllm --model Qwen/Qwen2.5-7B-Instruct \\
  --dataset-name random --random-input-len 512 --random-output-len 128 \\
  --request-rate 6.0 --num-prompts 120`,
        mapToInputsHint:
          '逐步調高 --request-rate 直到 P95 TTFT 衝破 500 ms SLO，那個臨界點就是系統真實的 Goodput 上限。',
      },
    ],
  },
  'metrics-diagnostics': {
    title: 'Colab 實戰：抓取 vLLM `/metrics` 關鍵遙測並核對診斷',
    tracks: [
      {
        id: 'pytorch',
        label: 'GPU 降頻與功耗牆檢查指令 (nvidia-smi)',
        summary: '當 waiting=0 且 KV 不高卻全程慢吞吞時，用 nvidia-smi 立即排除溫控降頻或功耗鎖死。',
        code: `nvidia-smi --query-gpu=name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu --format=csv`,
        mapToInputsHint:
          '對應左側「硬體降頻／頻寬受限」情境：看到 waiting 接近 0 但 TPOT 全程倍增時，不要調 KV，先查時脈與功耗！',
      },
      {
        id: 'vllm',
        label: 'Prometheus `/metrics` 關鍵指標濾波',
        summary: '在 vLLM 運行中直接用 curl 撈取診斷核心 5 大指標，10 秒判別瓶頸歸屬。',
        code: `curl -s http://localhost:8000/metrics | grep -E \\
  "vllm:(num_requests_waiting|gpu_cache_usage_perc|num_preemptions_total|time_to_first_token_seconds|time_per_output_token_seconds)"`,
        mapToInputsHint:
          '對照儀器裡的四軌同期波形，驗證真實指標與四種故障模式的對應指紋。',
      },
    ],
  },
  'multi-gpu-tp-pp': {
    title: 'Colab / 多卡思維：實測 160 次小張量 AllReduce 的延遲上限',
    tracks: [
      {
        id: 'pytorch',
        label: '單卡模擬 160 次小同步延遲開銷體感',
        summary: '單卡環境也可計算「80 層 * 2 次 = 160 次阻斷同步」光乘上單次 NCCL/PCIe 延遲就會消耗多少 ms/token。',
        code: `layers = 80  # 70B 層數
allreduces_per_tok = 2 * layers
for name, lat_us in [("NVLink (約 6 us)", 6), ("PCIe Gen4 (約 45 us)", 45)]:
    comm_ms = allreduces_per_tok * lat_us / 1000
    print(f"{name:22s}: {allreduces_per_tok} 次同步/token -> 光延遲就消耗 {comm_ms:.2f} ms/token")`,
        mapToInputsHint:
          '對照左側 70B 模型 TP vs PP 儀器：PCIe 上光是小同步延遲疊加 160 次就能直接壓垮低延遲表現。',
      },
      {
        id: 'vllm',
        label: 'vLLM 啟動 TP / PP 多卡檢核指令',
        summary: '於多卡節點透過 `-tp` 與 `-pp` 控制並行策略，單卡裝得下時優先跑多副本 DP。',
        code: `# 機內有 NVLink 的 4 卡跑 70B：優先 Tensor Parallel
vllm serve meta-llama/Meta-Llama-3-70B-Instruct -tp 4 --max-model-len 8192

# 無 NVLink 或跨節點：改用 Pipeline Parallel 減少 AllReduce
vllm serve meta-llama/Meta-Llama-3-70B-Instruct -pp 4 --max-model-len 8192`,
        mapToInputsHint:
          '在模擬器分別切換 TP / PP / DP 與 NVLink / PCIe，確認「何時選 TP、何時換 PP、何時用 DP」的完整決策樹。',
      },
    ],
  },
};
