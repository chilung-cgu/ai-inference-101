# AI Inference 101 — LLM 推論系統效能物理實驗室

以互動實驗為核心的純前端 LLM 推論系統效能學習網站，結合 **「新手導覽（漸進式畫布＋單步劇本）⇄ 自由實驗（完整儀器台）」** 雙模式、**`00` 零基礎 3 分鐘熱身儀**、**37 詞名詞速查字典（附「別搞混」對比）**，以及**擊穿 L2 Cache 的雙軌公開 Colab L4 實測食譜**，支援桌機 65/35 雙欄與手機置頂畫布雙棲操作。

- 線上網站（GitHub Pages）：`https://chilung-cgu.github.io/ai-inference-101/`
- 專案品質與開發契約：[AGENTS.md](AGENTS.md)

## v1.0.0 儀器清單（00–08 全線開放）

- **00 · 零基礎 3 分鐘熱身儀**：互動拆解「文字切 Token → 模型權重與 L4 VRAM 水位／量化／ECC／OOM → 算力工廠 vs 頻寬貨車雙碼錶對比」，也可一鍵跳過直達 `01`。
- **01 · Prefill vs Decode 串流時間軸儀**：雙區段慢動作時間軸、動態物理回饋與 BF16 量化對比，附 `512 MiB` 擊穿 L2 Cache 的 Colab L4 探針與 `vLLM` 指令。
- **02 · GPU Roofline 算術強度儀**：從單一頻寬斜坡逐步長出算力屋頂、Ridge Point、可拖曳橘色 Decode 圓點、Weights vs KV Cache 搬運佔比條，並支援疊加「**實機有效屋頂紫線（PyTorch 頻寬＋算力，L4 實測 247.7 GB/s · 58.4 TFLOPS）**」與「**真模型實測菱形（llama.cpp / vLLM）**」。
- **03 · VRAM 水位與 KV Cache 膨脹儀**：堆疊式 VRAM 水位條即時顯示權重、CUDA 緩衝與 KV Cache 佔比，實作 BF16 / FP8 / INT4 AWQ、FP8 KV Cache 與 GQA 併發權衡。
- **04 · PagedAttention 虛擬分頁實驗台**：對照傳統連續預留（Contiguous Pre-allocation）與 16-token Block Table 動態分頁配置，互動切換 Automatic Prefix Caching 共享共用系統提示詞區塊。
- **05 · Continuous Batching 與 Chunked Prefill 排程儀**：步進甘特圖對比 Static Batching 空泡、Unchunked Continuous Batching 的 HoL 阻塞尖刺，以及 `--max-num-batched-tokens` 與 Speculative Decoding 對 P99 ITL 的影響。
- **06 · Poisson 到達、Coordinated Omission 與 Goodput 曲線**：雙 SVG 曲線同場揭露 Closed-loop 假安全報告 vs Open-loop 排隊曲棍球桿、SLA Goodput 雪崩歸零點，以及 Little’s Law（`L = lambda * W`）。
- **07 · `/metrics` × GPU 遙測 瓶頸診斷台**：四軌同步波形游標檢視（waiting queue、KV 使用率、TTFT、TPOT 與 Preemptions），一鍵注入 4 種生產故障指紋並附互動式「盲測故障判讀（Blind Fault Triage）」。
- **08 · 多卡並行策略（TP vs PP）與通訊牆**：對比 70B 與 8B 在 NVLink vs PCIe Gen4 下 TP（每層 2 次 AllReduce）、PP（Pipeline Bubble）與 DP（零通訊多副本）的延遲拆解與決策建議。

## 本機開發與驗證指令

```bash
npm install
npm run dev          # 本機開發伺服器 (127.0.0.1:5173)
npx tsc --noEmit     # TypeScript 型別檢查
npm test -- --run    # 物理公式、SVG 防碰撞幾何與新手導覽／名詞字典／Colab UI 測試
npm run build        # 建置 dist/
npm run build:single # 打包含嚴格 CSP SHA-256 的離線單檔 dist-single/index.html
npm run preview      # 本機預覽 dist/ (127.0.0.1:4173)
```
