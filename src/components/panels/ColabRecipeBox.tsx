import { useState } from 'react';
import { Check, Copy, Terminal } from 'lucide-react';
import { COLAB_RECIPES, type ColabRecipeTarget } from '../../data/colabRecipes';
import { GlossaryTerm } from '../controls/GlossaryTerm';

interface ColabRecipeBoxProps {
  instrument: ColabRecipeTarget;
}

export function ColabRecipeBox({ instrument }: ColabRecipeBoxProps) {
  const recipe = COLAB_RECIPES[instrument];
  const [activeTrack, setActiveTrack] = useState<'pytorch' | 'vllm'>('pytorch');
  const [copied, setCopied] = useState(false);

  const track =
    recipe.tracks.find((item) => item.id === activeTrack) ?? recipe.tracks[0];

  const handleCopy = async () => {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(track.code);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      }
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
  };

  return (
    <div className="colab-recipe-box">
      <div className="hw-box-title" style={{ marginBottom: 4 }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <Terminal size={13} color="var(--accent-compute)" />
          <span>{recipe.title}</span>
        </span>
      </div>

      <div className="seg-track" role="tablist" aria-label="Colab 實測食譜軌道">
        {recipe.tracks.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={item.id === activeTrack}
            className={`seg-btn${item.id === activeTrack ? ' active' : ''}`}
            onClick={() => {
              setActiveTrack(item.id);
              setCopied(false);
            }}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>{track.summary}</div>

      {activeTrack === 'pytorch' && (
        <div style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>
          為什麼用 16 組矩陣（512 MiB）？避免單顆 32 MiB 矩陣整個塞進 GPU 的{' '}
          <GlossaryTerm id="l2-cache">L2 Cache</GlossaryTerm> 測出虛高頻寬。
        </div>
      )}

      <div style={{ position: 'relative' }}>
        <button
          type="button"
          className="colab-copy-btn"
          aria-label="複製實測程式碼"
          onClick={handleCopy}
        >
          {copied ? <Check size={12} color="var(--accent-ok)" /> : <Copy size={12} />}
          <span>{copied ? '已複製' : '複製'}</span>
        </button>
        <pre className="colab-code-pre mono-num">
          <code>{track.code}</code>
        </pre>
      </div>

      <div style={{ fontSize: 11.5, color: 'var(--accent-cal)', fontWeight: 600 }}>
        填數對應：{track.mapToInputsHint}
      </div>
    </div>
  );
}
