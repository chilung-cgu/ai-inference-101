# AI Inference 101 — LLM 推論系統效能物理實驗室

以互動實驗為核心的純前端 LLM 推論系統效能學習網站，採溫暖紙感實驗室設計（附一鍵深色示波器模式），支援桌機 65/35 雙欄與手機置頂畫布雙棲操作。

線上網站（GitHub Pages）：`https://chilung-cgu.github.io/ai-inference-101/`

## Phase 1 儀器清單

- **01 · Prefill vs Decode 串流時間軸儀**：即時模擬 HBM 頻寬匯流排、Tensor Core SM 陣列利用率、Token 吐字時間帶與 TTFT / TPOT 拆解。
- **02 · GPU Roofline 算術強度儀**：支援直接在雙對數圖上拖曳橘色 Decode 工作點調整 Batch Size、對照第二張 GPU Ridge Point，並即時監測 Weights vs KV Cache 記憶體搬運佔比。
- **03–08（Phase 2 預留）**：KV Cache 與量化 VRAM 水位、PagedAttention 分頁、Continuous Batching / Chunked Prefill、Poisson / Goodput、`/metrics` × GPU 遙測診斷、多卡 TP vs PP。

## 本機開發與驗證指令

```bash
npm install
npm run dev          # 本機開發伺服器 (127.0.0.1:5173)
npx tsc --noEmit     # TypeScript 型別檢查
npm test -- --run    # 物理公式、SVG 防碰撞幾何與 UI 整合測試
npm run build        # 建置 dist/
npm run build:single # 打包含嚴格 CSP SHA-256 的離線單檔 dist-single/index.html
npm run preview      # 本機預覽 dist/ (127.0.0.1:4173)
```
