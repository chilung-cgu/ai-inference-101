# AI Inference 101 — LLM 推論系統效能物理實驗室

以互動實驗為核心的純前端 LLM 推論系統效能學習網站，結合 **「新手導覽（漸進式畫布＋單步劇本）⇄ 自由實驗（完整儀器台）」** 雙模式、**`00` 零基礎 3 分鐘熱身儀**、以及**全站名詞一點即看白話卡**，支援桌機 65/35 雙欄與手機置頂畫布雙棲操作。

線上網站（GitHub Pages）：`https://chilung-cgu.github.io/ai-inference-101/`

## Phase 1.5 儀器清單

- **00 · 零基礎 3 分鐘熱身儀**：互動拆解「文字切 Token → 模型權重與 L4 VRAM 水位／量化／OOM → 算力工廠 vs 頻寬貨車」，也可一鍵跳過直達 `01`。
- **01 · Prefill vs Decode 串流時間軸儀**：預設 4 步漸進式導覽，解鎖完整模式後可自由調整 GPU / Model / 量化 / Queue Wait 與排程開銷，並載入 Stage 5 T4 實測對照。
- **02 · GPU Roofline 算術強度儀**：從單一頻寬斜坡逐步長出算力屋頂、Ridge Point、可拖曳橘色 Decode 圓點與 Weights vs KV Cache 搬運佔比條。
- **03–08（Phase 2 預留）**：KV Cache 與量化 VRAM 水位、PagedAttention 分頁、Continuous Batching / Chunked Prefill、Poisson / Goodput、`/metrics` × GPU 遙測診斷、多卡 TP vs PP。

## 本機開發與驗證指令

```bash
npm install
npm run dev          # 本機開發伺服器 (127.0.0.1:5173)
npx tsc --noEmit     # TypeScript 型別檢查
npm test -- --run    # 物理公式、SVG 防碰撞幾何與新手導覽／自由實驗 UI 測試
npm run build        # 建置 dist/
npm run build:single # 打包含嚴格 CSP SHA-256 的離線單檔 dist-single/index.html
npm run preview      # 本機預覽 dist/ (127.0.0.1:4173)
```
