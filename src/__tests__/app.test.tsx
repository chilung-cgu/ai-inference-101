import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import App from '../App';

describe('AI Inference 101 v0.2.1 Guided + Glossary + Colab Integration', () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.location.hash = '';
  });

  it('opens 00 Warm-up on first visit, checks dual stopwatch bars, and opens 22-term Glossary Drawer', () => {
    render(<App />);

    expect(screen.getByText('AI Inference 101')).toBeInTheDocument();
    expect(screen.getByText(/00 · Step 1 \/ 3/)).toBeInTheDocument();

    // Open top-bar 37-term Glossary Drawer, search "L2 Cache", verify 32 MiB & Escape close
    fireEvent.click(screen.getByRole('button', { name: '開啟名詞速查表' }));
    expect(screen.getByText(/AI 推論名詞速查字典 \(37 詞\)/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('搜尋名詞'), { target: { value: 'L2 Cache' } });
    expect(screen.getByText(/L2 Cache（GPU 晶片內快取）/)).toBeInTheDocument();
    expect(screen.getByText(/32 MiB/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: '名詞速查表' })).not.toBeInTheDocument();

    // Step through 00 warm-up: Step 1 -> Step 2 (VRAM tank) -> Step 3 (dual stopwatch) -> 01
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText(/00 · Step 2 \/ 3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Llama-3-70B' }));
    expect(screen.getByText(/VRAM 爆倉 OOM/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText(/00 · Step 3 \/ 3/)).toBeInTheDocument();
    expect(screen.getByText('50.0 ms')).toBeInTheDocument();
    expect(screen.getByText('0.13 ms')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /情境 B：一次算 512 字/ }));
    expect(screen.getByText('68.0 ms')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /我懂地基了！進入 01/ }));
    expect(window.location.hash).toBe('#instrument=prefill-decode');
  });

  it('opens 01 in Guided Mode with dynamic TPOT feedback, unlocks Sandbox, and renders Colab recipes', () => {
    window.location.hash = '#instrument=prefill-decode';
    render(<App />);

    expect(screen.getByText('Step 1 / 4')).toBeInTheDocument();
    expect(screen.queryByLabelText('推論參數控制面板')).not.toBeInTheDocument();

    // Step 1 action: inspect Decode
    fireEvent.click(screen.getByRole('button', { name: /定格看 Decode/ }));
    expect(screen.getByText('觀察完成')).toBeInTheDocument();

    // Step 2: Prompt >= 4096 shows real computed TPOT (never hardcoded "十幾毫秒")
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    const promptSlider = screen.getByLabelText('Prompt 長度 (P)');
    fireEvent.change(promptSlider, { target: { value: '12' } });
    expect(screen.getByText(/但每顆字的 TPOT 仍維持/)).toBeInTheDocument();
    expect(screen.queryByText(/十幾毫秒/)).not.toBeInTheDocument();

    // Step 3 -> Step 4 -> Unlock Sandbox
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    fireEvent.click(screen.getByRole('button', { name: /解鎖完整自由實驗台/ }));

    // Calibration + Colab Dual-Track Recipe tabs
    expect(screen.getByLabelText('推論參數控制面板')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /填入我的實測數據/ }));
    expect(screen.getByRole('tab', { name: '2 分鐘 PyTorch 探針' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: 'vLLM Stage 6 指令' }));
    expect(screen.getByText(/--random-input-len 512/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /載入範例：llama\.cpp · T4 · C=1/ }));
    expect(screen.getByText(/實測對照（llama\.cpp · T4 · SmolLM2-135M · C=1/)).toBeInTheDocument();
  });

  it('progressively reveals KPIs and SVG layers in 02 Roofline Guided Mode with dynamic compare text', () => {
    window.location.hash = '#instrument=roofline';
    render(<App />);

    // Step 1: Ridge KPI tile is hidden until Step 2
    expect(screen.getByText('Step 1 / 4')).toBeInTheDocument();
    expect(screen.queryByText('硬體轉折點 Ridge')).not.toBeInTheDocument();
    expect(screen.queryByText(/Prefill \(/)).not.toBeInTheDocument();

    // Step 2: Ridge KPI & Prefill appear; selecting T4 dynamically cites T4's Ridge (203)
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText('硬體轉折點 Ridge')).toBeInTheDocument();
    expect(screen.getByText(/Prefill \(/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'T4' }));
    expect(screen.getByText(/對照卡 T4 的 Ridge Point 是 203/)).toBeInTheDocument();

    // Step 3 -> Step 4 -> Sandbox
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByLabelText('併發 Batch Size (B)')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByLabelText('Context 長度 (S)')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '自由實驗' }));
    expect(screen.getByLabelText('Roofline 實驗參數控制')).toBeInTheDocument();

    // Open Calibration drawer -> load L4 measured hardware roofline overlay (247.7 GB/s, 58.4 TFLOPS)
    fireEvent.click(screen.getByRole('button', { name: /填入我的實測數據/ }));
    expect(screen.getByText(/num_layers = 16/)).toBeInTheDocument();
    expect(screen.queryByText(/模擬 tok\/s/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /載入 L4 實測範例/ }));
    expect(screen.getByText(/實機屋頂 236/)).toBeInTheDocument();
    expect(screen.getByText(/規格 82\.6%/)).toBeInTheDocument();

    // Switch to real-model point calibration mode and verify Stage 5 llama.cpp label
    fireEvent.click(screen.getByRole('button', { name: '真模型實測點 (tok/s)' }));
    const loadRealBtn = screen.getByRole('button', {
      name: /載入範例：llama\.cpp · T4 · C=4 \(861\.15 tok\/s\)/,
    });
    expect(loadRealBtn).toBeInTheDocument();
    expect(screen.getByLabelText('客戶端並發 C（近似 Batch）')).toBeInTheDocument();
    fireEvent.click(loadRealBtn);
    expect(screen.getByText(/實測紫色菱形（llama\.cpp · T4 · C=4 · 861\.15 tok\/s）/)).toBeInTheDocument();
    expect(screen.getByText(/以並發 C=4 近似 Batch 估算 AI/)).toBeInTheDocument();
  });

  it('supports Guided + Sandbox transitions across Phase 2 instruments 03 through 08', () => {
    const cases: Array<{ hash: string; step1Match: RegExp; sandboxLabel: string }> = [
      {
        hash: '#instrument=kv-cache-vram',
        step1Match: /步驟 1／4：看懂餐車與備餐檯/,
        sandboxLabel: 'KV Cache 實驗參數控制',
      },
      {
        hash: '#instrument=paged-attention',
        step1Match: /步驟 1／4：傳統連續預留有多浪費/,
        sandboxLabel: 'PagedAttention 實驗控制',
      },
      {
        hash: '#instrument=continuous-batching',
        step1Match: /步驟 1／4：Static Batching 的痛/,
        sandboxLabel: '排程實驗控制',
      },
      {
        hash: '#instrument=poisson-goodput',
        step1Match: /步驟 1／4：為什麼到達率才 80%/,
        sandboxLabel: 'Goodput 實驗控制',
      },
      {
        hash: '#instrument=metrics-diagnostics',
        step1Match: /步驟 1／4：看懂四軌同步診斷法/,
        sandboxLabel: '/metrics 故障注入與盲測',
      },
      {
        hash: '#instrument=multi-gpu-tp-pp',
        step1Match: /步驟 1／4：為什麼 70B 非得多卡不可/,
        sandboxLabel: '多卡策略控制',
      },
    ];

    for (const c of cases) {
      window.location.hash = c.hash;
      const { container, unmount } = render(<App />);
      expect(screen.getByText(c.step1Match)).toBeInTheDocument();

      // Verify canonical 65/35 stage structure without broken workbench-grid wrapper
      expect(container.querySelector('.workbench-grid')).toBeNull();
      expect(container.querySelector('section.instrument-column')).not.toBeNull();
      expect(container.querySelector('.mobile-sticky-stage > .lab-mat')).not.toBeNull();
      expect(container.querySelector('.lab-mat .kpi-strip')).not.toBeNull();

      fireEvent.click(screen.getByRole('button', { name: '自由實驗' }));
      expect(screen.getByLabelText(c.sandboxLabel)).toBeInTheDocument();
      expect(container.querySelector('.control-deck .slider-grid')).not.toBeNull();

      fireEvent.click(screen.getByRole('button', { name: /填入我的實測數據/ }));
      expect(container.querySelector('.colab-recipe-box')).not.toBeNull();
      expect(container.querySelector('.calibration-details')).toBeNull();
      unmount();
    }
  });

  it('marks Blind Fault Triage complete in 07 metrics-diagnostics when root cause is selected', () => {
    window.location.hash = '#instrument=metrics-diagnostics';
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: '自由實驗' }));
    fireEvent.click(screen.getByRole('button', { name: '考題 #1' }));
    expect(screen.getByText(/盲測模式・答案隱藏/)).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole('button', { name: 'KV Cache Pool 耗盡觸發 Preemption 重算雪崩' }),
    );
    expect(screen.getByText(/判讀正確/)).toBeInTheDocument();
    expect(screen.getByText(/1 \/ 16/)).toBeInTheDocument();
  });

  it('displays N/A on 08 Multi-GPU OOM and 無穩態 on 06 overload instead of fake numbers', () => {
    // 08 default: 1x L4 + Llama-3-70B BF16 -> VRAM OOM must show N/A (not fake tok/s)
    window.location.hash = '#instrument=multi-gpu-tp-pp';
    const { unmount } = render(<App />);
    fireEvent.click(screen.getByRole('button', { name: '自由實驗' }));
    expect(screen.getAllByText('N/A').length).toBeGreaterThanOrEqual(2);
    unmount();

    // 06 overload: push lambda = 15 > mu = 12 -> Little's Law must show 無穩態
    window.location.hash = '#instrument=poisson-goodput';
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: '自由實驗' }));
    fireEvent.change(screen.getByLabelText('到達率 lambda (req/s)'), {
      target: { value: '15' },
    });
    expect(screen.getByText('無穩態')).toBeInTheDocument();
    expect(screen.getByText(/佇列每秒淨增 \+3\.0 req/)).toBeInTheDocument();
  });
});
