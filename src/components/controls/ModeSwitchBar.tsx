import { Compass, Sliders } from 'lucide-react';

export type InstrumentMode = 'guided' | 'sandbox';

interface ModeSwitchBarProps {
  mode: InstrumentMode;
  onChange: (mode: InstrumentMode) => void;
  guidedStepLabel?: string;
}

export function ModeSwitchBar({ mode, onChange, guidedStepLabel }: ModeSwitchBarProps) {
  return (
    <div className="mode-switch-bar" role="group" aria-label="學習模式切換">
      <button
        type="button"
        className={`mode-pill${mode === 'guided' ? ' active' : ''}`}
        aria-pressed={mode === 'guided'}
        onClick={() => onChange('guided')}
      >
        <Compass size={14} />
        <span>新手導覽{guidedStepLabel && mode === 'guided' ? ` (${guidedStepLabel})` : ''}</span>
      </button>
      <button
        type="button"
        className={`mode-pill${mode === 'sandbox' ? ' active' : ''}`}
        aria-pressed={mode === 'sandbox'}
        onClick={() => onChange('sandbox')}
      >
        <Sliders size={14} />
        <span>自由實驗</span>
      </button>
    </div>
  );
}
