export type ColabRecipeTarget = 'prefill-decode' | 'roofline';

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
};
