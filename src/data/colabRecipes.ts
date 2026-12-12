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
print(f"GPU: {dev} | 可用 VRAM: {free_b/1024**3:.2f} / {total_b/1024**3:.2f} GiB")

# 1. 量測 HBM/GDDR6 實測記憶體頻寬 (GB/s)
buf = torch.empty(128 * 1024 * 1024, dtype=torch.float16, device="cuda")
dst = torch.empty_like(buf)
for _ in range(5): dst.copy_(buf)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(30): dst.copy_(buf)
torch.cuda.synchronize()
bw_gbs = (30 * 2 * buf.numel() * 2) / (time.perf_counter() - t0) / 1e9

# 2. 量測 Prefill (P=512 GEMM) vs Decode (B=1 GEMV) 單層代理耗時
w = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
x_pre = torch.randn(512, 4096, dtype=torch.float16, device="cuda")
x_dec = torch.randn(1, 4096, dtype=torch.float16, device="cuda")
for _ in range(5): _ = x_pre @ w; _ = x_dec @ w
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(30): _ = x_pre @ w
torch.cuda.synchronize()
pre_ms = (time.perf_counter() - t0) / 30 * 1000

t0 = time.perf_counter()
for _ in range(100): _ = x_dec @ w
torch.cuda.synchronize()
dec_ms = (time.perf_counter() - t0) / 100 * 1000
print(f"實測頻寬: {bw_gbs:.1f} GB/s | Prefill(512x4K): {pre_ms:.3f} ms | Decode(1x4K): {dec_ms:.3f} ms")`;

const PYTORCH_ROOFLINE_CODE = `import time, torch
assert torch.cuda.is_available(), "請切換到 Colab GPU (建議 L4)"
w = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
for batch in [1, 8, 64, 256]:
    x = torch.randn(batch, 4096, dtype=torch.float16, device="cuda")
    for _ in range(5): _ = x @ w
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50): _ = x @ w
    torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / 50
    flops = 2 * batch * 4096 * 4096
    tflops = flops / sec / 1e12
    print(f"Batch={batch:3d} -> Step={sec*1000:.3f} ms | TFLOPS={tflops:.2f} | 模擬 tok/s={batch/sec:,.0f}")`;

export const COLAB_RECIPES: Record<ColabRecipeTarget, ColabRecipeGroup> = {
  'prefill-decode': {
    title: 'Colab L4 實測食譜（跑完即可填回上方欄位）',
    tracks: [
      {
        id: 'pytorch',
        label: '2 分鐘 PyTorch 探針',
        summary: '免安裝 vLLM，直接貼進 Colab L4 Notebook 或存成 probe.py 用 CLI 執行，2 分鐘量出真實頻寬與 Prefill/Decode 時間差。',
        code: PYTORCH_PROBE_CODE,
        mapToInputsHint: '執行後對照印出的 Prefill 與 Decode 毫秒比例，檢查與 L4 理論頻寬牆是否吻合。',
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
    title: 'Colab L4 實測食譜（把實測點釘上 Roofline）',
    tracks: [
      {
        id: 'pytorch',
        label: '2 分鐘 PyTorch 探針',
        summary: '免裝 vLLM，直接測出同一張 L4 在 Batch=1, 8, 64, 256 下的算力爬坡曲線（觀察 TFLOPS 如何隨 Batch 往上爬）。',
        code: PYTORCH_ROOFLINE_CODE,
        mapToInputsHint: '把 Batch=1 到 Batch=256 的實測 tok/s 填入上方對照框，即可看到紫色實測點離屋頂上限幾 %。',
      },
      {
        id: 'vllm',
        label: 'vLLM Stage 6 指令',
        summary: '比較 vLLM 在不同併發度（max-concurrency）下的總輸出 tokens/s，直接對標 Roofline 併發擴展。',
        code: `pip install -q vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype auto --max-model-len 4096 --port 8000 &

# 依序換 --max-concurrency 1 / 16 / 64 觀察輸出吞吐
vllm bench serve --backend vllm --model Qwen/Qwen2.5-7B-Instruct \\
  --dataset-name random --random-input-len 512 --random-output-len 128 \\
  --max-concurrency 16 --num-prompts 64`,
        mapToInputsHint: '把 Output token throughput (tok/s) 與對應 concurrency 填入上方即可算出實測 TFLOPS 效率！',
      },
    ],
  },
};
