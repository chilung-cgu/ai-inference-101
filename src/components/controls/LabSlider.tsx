interface LabSliderProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  scale?: 'linear' | 'log2';
  unit?: string;
  formatValue?: (val: number) => string;
  hint?: string;
  onChange: (value: number) => void;
}

export function LabSlider({
  id,
  label,
  value,
  min,
  max,
  step = 1,
  scale = 'linear',
  unit = '',
  formatValue,
  hint,
  onChange,
}: LabSliderProps) {
  const isLog = scale === 'log2';
  const sliderMin = isLog ? Math.log2(min) : min;
  const sliderMax = isLog ? Math.log2(max) : max;
  const sliderStep = isLog ? 0.05 : step;
  const sliderValue = isLog ? Math.log2(Math.max(min, Math.min(max, value))) : value;

  const displayStr = formatValue ? formatValue(value) : `${value}${unit ? ` ${unit}` : ''}`;

  return (
    <div className="lab-slider">
      <div className="lab-slider-head">
        <label htmlFor={id} className="lab-slider-title">
          {label}
        </label>
        <span className="lab-slider-value mono-num">{displayStr}</span>
      </div>
      <input
        id={id}
        type="range"
        className="lab-slider-input"
        min={sliderMin}
        max={sliderMax}
        step={sliderStep}
        value={sliderValue}
        onChange={(e) => {
          const raw = Number(e.target.value);
          if (isLog) {
            const converted = Math.round(2 ** raw);
            onChange(Math.max(min, Math.min(max, converted)));
          } else {
            onChange(raw);
          }
        }}
      />
      {hint && <div className="lab-slider-hint">{hint}</div>}
    </div>
  );
}
