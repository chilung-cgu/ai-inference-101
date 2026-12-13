# AI Inference 101 — Project Quality Contract (`AGENTS.md`)

> 本檔鎖定 `ai-inference-101` 所有互動儀器（現行 `00–02` 與後續 Phase 2 `03–08`）的教學體驗、物理真實性、安全與驗收標準。任何在此專案目錄運作的 AI 代理必須嚴格遵守。

## 1. 單台儀器五件套標準（Phase 2 `03–08` 強制比照）

1. **雙模式切換（新手導覽 ⇄ 自由實驗）**：
   - 每台正式儀器（`01–08`）必須配備 `ModeSwitchBar`，首次進入預設開啟 **3–4 步漸進式「新手導覽」**；完成後記錄於 `localStorage`（`ai_inf_101_guided_done_v1`），下次造訪預設進入「自由實驗」。
   - **漸進式畫布揭露**：新手導覽每一步只能顯示該步教學需要的圖層、KPI 磚與 **1–2 個專屬控制項**，不可一次攤平完整駕駛艙。
   - **溫柔回饋不鎖死**：達成互動提示時立即顯示綠色動態回饋，但「下一步」按鈕永遠不可 disabled。
2. **自由實驗模式標配**：
   - 完整控制面板、2 個自動偵測完成的 30 秒微實驗、3 點核心物理結論、預設收合的「30 秒面試追問（附白話公式答法）」，以及預設收合的「實測數據對照槽（Calibration）」。

## 2. 物理真實性與微基準防雷紅線

- **純函式物理引擎**：所有公式集中於 `src/physics/`，不依賴 React，並附 Vitest 邊界與單調性測試。
- **嚴禁寫死回饋數字或型號**：導覽步驟中的 `liveFeedback` 必須即時代入模擬結果（如真實 `TTFT`、`TPOT`、實際選定的對照 GPU 與 `Ridge Point`），禁止出現「維持在十幾毫秒」或固定品牌型號等與畫面矛盾的寫死文字。
- **區分「規格表理論屋頂」與「實機有效屋頂」**：真實 GPU 受 ECC、功耗牆與記憶體控制器開銷影響，有效頻寬與算力通常落在規格表的 60%–85%，教學與對照卡必須明確區分。
- **PyTorch GPU 探針防 L2 Cache 陷阱**：
  - 凡量測外部顯存頻寬或 Decode 記憶體牆的微基準腳本，權重／緩衝總量必須 **大於等於 256 MiB（建議 512 MiB 多組獨立矩陣串流）**，以擊穿現代 GPU（如 L4 48 MB、H100 50 MB）的 L2 Cache。
  - **嚴禁將單層小矩陣速度換算成「整模型 tok/s」** 填入全模型實測對照框；硬體探針用來對照「實機有效屋頂（GB/s 與 TFLOPS）」，全模型 `tok/s` 與 TTFT/TPOT 一律以真實 `vLLM` 壓測數據為準。

## 3. 名詞白話字典同步義務

- 每新增一台儀器，只要畫面或敘事引入新縮寫或底層名詞，必須同步收錄進 `src/data/glossary.ts`（含分類、一句白話定義、具體數字例子與 **「別搞混」** 對比），並在文章中以 `<GlossaryTerm id="..." />` 連結。
- 頂部 `名詞表`（`GlossaryDrawer`）自動反映全站最新詞庫，供使用者隨時分類或關鍵字搜尋。

## 4. 視覺、排版與手機緊湊度規範

- **雙主題**：預設溫暖紙感點陣實驗墊（`light`）＋ 一鍵深色示波器模式（`dark`）。
- **數值防抖動**：所有即時跳動數字、滑桿讀值與公式一律套用 `.mono-num`（`font-variant-numeric: tabular-nums`）。
- **純文字公式**：全站介面文字、白話卡與文件嚴禁使用 LaTeX 或以美元符號包住數學式。
- **手機雙棲緊湊度（`< 1024px`）**：置頂畫布保持精簡垂直高度，長條 Token 或橫向列表在手機改單行橫捲（`flex-wrap: nowrap; overflow-x: auto`），確保下方劇本卡與滑桿不擁擠。
- **SVG 零重疊**：凡在圖表上繪製動態標籤膠囊，必須經過幾何防碰撞演算法（如 `resolveLabelPositions`）並覆蓋極端參數組合測試。

## 5. 公開隱私紅線與交付驗收閘門

- **公開倉庫零隱私**：本專案部署於公開 GitHub Pages，嚴禁在程式碼、腳本、文件或設定檔寫入任何個人本機路徑、帳號、Email、公司代號或內部環境設定。
- **每次部署前必過 5 項檢查**：
  1. `npx tsc --noEmit`（0 錯誤）
  2. `npm test -- --run`（物理、幾何防碰撞與 UI 整合測試全過）
  3. `VITE_BASE_PATH=/ai-inference-101/ npm run build`（產出乾淨 `dist/`）
  4. `npm run build:single`（產出離線單檔並驗證內嵌 `<script>` 與 CSP `sha256-...` 雜湊一致）
  5. 推送後確認 GitHub Actions Pages 部署綠燈，且線上首頁與 JS/CSS 資源皆回傳 `HTTP 200 OK`。

## 6. 物理守恆與定義域契約（Physics Invariant Contract）

- **跨欄位守恆必測**：所有純物理模擬器必須在 Vitest 驗證定量守恆式而非只測大小趨勢，例如：
  - `clusterThroughputTokPerSec === perRequestTokPerSec * effectiveBatchInFlight`（同一時間模型下 TP／PP／DP 不得各自拼公式）。
  - `physicalUsedTokens + pagedTailWasteTokens === pagedAllocatedTokens`（共用前綴在實體空間只能計入一次）。
- **無定義域禁靜默夾斷（No Silent Clamping）**：當發生 OOM（`!fitsInVram`）、無穩態超載（`rho >= 0.98`）或分母為零時，物理層必須明確回傳 `null` 或 `hasSteadyState = false`，UI 必須誠實渲染 `N/A` 或 `無穩態`，嚴禁用 `Math.min(100, ...)` 或硬編數字掩蓋無解狀態。
- **公平比較基準（Shared Workload Trace）**：凡比較排程／分頁演算法優劣的儀器（如 `05 Batching`），所有策略必須執行同一份包含相同 `requestId`、到達時間與總 token 量的追蹤清單，不得為各策略寫死不同工作量。
