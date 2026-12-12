import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import App from '../App';

describe('AI Inference 101 App Integration', () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.location.hash = '';
  });

  it('renders Instrument 01, toggles dark theme, triggers micro-experiments, and loads Stage 5 calibration', () => {
    render(<App />);

    expect(screen.getByText('AI Inference 101')).toBeInTheDocument();
    expect(screen.getByText(/01 · Prefill vs Decode/)).toBeInTheDocument();

    // Toggle dark oscilloscope mode
    const themeBtn = screen.getByRole('button', { name: /切換至深色示波器模式/ });
    fireEvent.click(themeBtn);
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');

    // Trigger prompt >= 4096 challenge
    const promptSlider = screen.getByLabelText('Prompt 長度 (P)');
    fireEvent.change(promptSlider, { target: { value: '12' } }); // log2(4096) = 12
    expect(screen.getByText('實驗探索 1 / 4')).toBeInTheDocument();

    // Expand Interview Q&A
    const qaBtn = screen.getByRole('button', { name: /30 秒面試追問/ });
    fireEvent.click(qaBtn);
    expect(screen.getByText(/TPOT = \(180 - 120\) \/ \(4 - 1\)/)).toBeInTheDocument();

    // Expand Calibration drawer and load Stage 5 T4 demo
    const calBtn = screen.getByRole('button', { name: /填入我的實測數據/ });
    fireEvent.click(calBtn);
    const loadStage5Btn = screen.getByRole('button', { name: /載入 Stage 5 T4 實測/ });
    fireEvent.click(loadStage5Btn);
    expect(screen.getByText(/實測對照（Stage 5 T4/)).toBeInTheDocument();
  });

  it('switches to Instrument 02 Roofline and Phase 2 preview via drawer', () => {
    render(<App />);

    const pickerBtn = screen.getByRole('button', { name: '切換實驗儀器' });
    fireEvent.click(pickerBtn);

    const rooflineItem = screen.getByRole('button', { name: /02\s+GPU Roofline 算術強度儀/ });
    fireEvent.click(rooflineItem);
    expect(window.location.hash).toBe('#instrument=roofline');
    expect(screen.getByRole('img', { name: /GPU Roofline 雙對數互動圖/ })).toBeInTheDocument();

    // Verify Phase 2 preview card works cleanly
    fireEvent.click(screen.getByRole('button', { name: '切換實驗儀器' }));
    const kvItem = screen.getByRole('button', { name: /03\s+VRAM 水位與 KV Cache 膨脹儀/ });
    fireEvent.click(kvItem);
    expect(screen.getByText('Phase 2 預留儀器台')).toBeInTheDocument();
  });
});
