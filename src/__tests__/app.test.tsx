import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import App from '../App';

describe('AI Inference 101 v0.2 Guided + Sandbox Integration', () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.location.hash = '';
  });

  it('opens 00 Warm-up on first visit, supports inline glossary Escape close, and jumps to 01', () => {
    render(<App />);

    expect(screen.getByText('AI Inference 101')).toBeInTheDocument();
    expect(screen.getByText(/00 · Step 1 \/ 3/)).toBeInTheDocument();

    // Open inline glossary term "Token" and close with Escape
    const tokenTermBtn = screen.getByRole('button', { name: 'Token' });
    fireEvent.click(tokenTermBtn);
    expect(screen.getByRole('region', { name: /Token（詞元）/ })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('region', { name: /Token（詞元）/ })).not.toBeInTheDocument();

    // Step through 00 warm-up: Step 1 -> Step 2 (VRAM tank) -> Step 3 -> Jump to 01
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText(/00 · Step 2 \/ 3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Llama-3-70B' }));
    expect(screen.getByText(/VRAM 爆倉 OOM/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText(/00 · Step 3 \/ 3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /我懂地基了！進入 01/ }));
    expect(window.location.hash).toBe('#instrument=prefill-decode');
  });

  it('opens 01 in Guided Mode, walks through Steps 1-4, unlocks Sandbox Mode, and persists completion', () => {
    window.location.hash = '#instrument=prefill-decode';
    render(<App />);

    // First visit opens in Guided Mode (Step 1 / 4)
    expect(screen.getByText('Step 1 / 4')).toBeInTheDocument();
    expect(screen.queryByLabelText('推論參數控制面板')).not.toBeInTheDocument();

    // Step 1 action: inspect Decode
    fireEvent.click(screen.getByRole('button', { name: /定格看 Decode/ }));
    expect(screen.getByText('觀察完成')).toBeInTheDocument();

    // Step 2: Prompt >= 4096
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    const promptSlider = screen.getByLabelText('Prompt 長度 (P)');
    fireEvent.change(promptSlider, { target: { value: '12' } });
    expect(screen.getByText('實驗探索 1 / 4')).toBeInTheDocument();

    // Step 3 -> Step 4 -> Unlock Sandbox
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText('Step 4 / 4')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /解鎖完整自由實驗台/ }));

    // Now in Sandbox Mode with full controls & Stage 5 T4 calibration
    expect(screen.getByLabelText('推論參數控制面板')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /填入我的實測數據/ }));
    fireEvent.click(screen.getByRole('button', { name: /載入 Stage 5 T4 實測/ }));
    expect(screen.getByText(/實測對照（Stage 5 T4/)).toBeInTheDocument();

    // Saved in localStorage
    const saved = JSON.parse(window.localStorage.getItem('ai_inf_101_guided_done_v1') || '{}');
    expect(saved['prefill-decode']).toBe(true);
  });

  it('progressively reveals SVG layers in 02 Roofline Guided Mode and supports Sandbox switch', () => {
    window.location.hash = '#instrument=roofline';
    render(<App />);

    expect(screen.getByText('Step 1 / 4')).toBeInTheDocument();
    // In Step 1, Prefill & Ridge pills are hidden until Step 2
    expect(screen.queryByText(/Prefill \(/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Ridge /)).not.toBeInTheDocument();

    // Advance to Step 2 -> Ridge & Prefill appear
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByText(/Prefill \(/)).toBeInTheDocument();
    expect(screen.getByText(/Ridge 403/)).toBeInTheDocument();

    // Advance to Step 3 -> Batch slider unlocked
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByLabelText('併發 Batch Size (B)')).toBeInTheDocument();

    // Advance to Step 4 -> auto-bumps Batch >= 128 if needed and unlocks Context Length
    fireEvent.click(screen.getByRole('button', { name: '下一步' }));
    expect(screen.getByLabelText('Context 長度 (S)')).toBeInTheDocument();

    // Switch via top ModeSwitchBar straight to Sandbox
    fireEvent.click(screen.getByRole('button', { name: '自由實驗' }));
    expect(screen.getByLabelText('Roofline 實驗參數控制')).toBeInTheDocument();
  });
});
