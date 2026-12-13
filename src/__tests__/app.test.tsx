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

    // Open top-bar 24-term Glossary Drawer, search "L2 Cache", verify 48 MB & Escape close
    fireEvent.click(screen.getByRole('button', { name: '開啟名詞速查表' }));
    expect(screen.getByText(/AI 推論名詞速查字典 \(24 詞\)/)).toBeInTheDocument();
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

    fireEvent.click(screen.getByRole('button', { name: /載入 Stage 5 T4 實測/ }));
    expect(screen.getByText(/實測對照（Stage 5 T4/)).toBeInTheDocument();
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

    // Open Calibration drawer -> load L4 measured hardware roofline overlay (225.2 GB/s)
    fireEvent.click(screen.getByRole('button', { name: /填入我的實測數據/ }));
    expect(screen.getByText(/num_layers = 16/)).toBeInTheDocument();
    expect(screen.queryByText(/模擬 tok\/s/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /載入 L4 實測範例/ }));
    expect(screen.getByText(/實機屋頂 296/)).toBeInTheDocument();
    expect(screen.getByText(/規格 75\.1%/)).toBeInTheDocument();

    // Switch to vLLM point calibration mode
    fireEvent.click(screen.getByRole('button', { name: 'vLLM 真模型點 (tok/s)' }));
    expect(screen.getByRole('button', { name: /載入 Stage 5 T4 C=4 實測/ })).toBeInTheDocument();
  });
});
