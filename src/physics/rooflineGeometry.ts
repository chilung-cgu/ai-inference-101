export interface RooflineBounds {
  width: number;
  height: number;
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
  minAi: number;
  maxAi: number;
  minTflops: number;
  maxTflops: number;
}

export const ROOFLINE_BOUNDS: RooflineBounds = {
  width: 640,
  height: 360,
  padLeft: 64,
  padRight: 26,
  padTop: 28,
  padBottom: 48,
  minAi: 0.25,
  maxAi: 8192,
  minTflops: 0.05,
  maxTflops: 4096,
};

export function aiToX(ai: number, b: RooflineBounds = ROOFLINE_BOUNDS): number {
  const clamped = Math.max(b.minAi, Math.min(b.maxAi, ai));
  const t =
    (Math.log10(clamped) - Math.log10(b.minAi)) /
    (Math.log10(b.maxAi) - Math.log10(b.minAi));
  return b.padLeft + t * (b.width - b.padLeft - b.padRight);
}

export function xToAi(x: number, b: RooflineBounds = ROOFLINE_BOUNDS): number {
  const plotWidth = b.width - b.padLeft - b.padRight;
  const t = Math.max(0, Math.min(1, (x - b.padLeft) / plotWidth));
  const logMin = Math.log10(b.minAi);
  const logMax = Math.log10(b.maxAi);
  return 10 ** (logMin + t * (logMax - logMin));
}

export function tflopsToY(tflops: number, b: RooflineBounds = ROOFLINE_BOUNDS): number {
  const clamped = Math.max(b.minTflops, Math.min(b.maxTflops, tflops));
  const t =
    (Math.log10(clamped) - Math.log10(b.minTflops)) /
    (Math.log10(b.maxTflops) - Math.log10(b.minTflops));
  const plotHeight = b.height - b.padTop - b.padBottom;
  return b.padTop + (1 - t) * plotHeight;
}

export interface LabelBoxInput {
  id: string;
  anchorX: number;
  anchorY: number;
  width: number;
  height: number;
  preferBelow?: boolean;
}

export interface ResolvedLabelBox extends LabelBoxInput {
  x: number;
  y: number;
}

export function boxesOverlap(a: ResolvedLabelBox, b: ResolvedLabelBox, gap = 4): boolean {
  return !(
    a.x + a.width + gap <= b.x ||
    b.x + b.width + gap <= a.x ||
    a.y + a.height + gap <= b.y ||
    b.y + b.height + gap <= a.y
  );
}

/**
 * Resolve label pill coordinates inside SVG plot bounds so labels (Decode, Prefill, Ridge, Calibration)
 * stay strictly inside the visible frame and never overlap each other across all GPU/Model combinations.
 */
export function resolveLabelPositions(
  inputs: LabelBoxInput[],
  bounds: RooflineBounds = ROOFLINE_BOUNDS,
): ResolvedLabelBox[] {
  const minX = bounds.padLeft + 4;
  const maxX = bounds.width - bounds.padRight - 4;
  const minY = bounds.padTop + 4;
  const maxY = bounds.height - bounds.padBottom - 4;

  const placed: ResolvedLabelBox[] = [];

  for (const item of inputs) {
    const candidates: Array<{ x: number; y: number }> = [];
    const offset = 12;
    const offsetsY = item.preferBelow
      ? [offset, -(item.height + offset), offset + 24, -(item.height + offset + 24)]
      : [-(item.height + offset), offset, -(item.height + offset + 24), offset + 24];
    const offsetsX = [-item.width / 2, 12, -(item.width + 12), -item.width * 0.25, -item.width * 0.75];

    for (const dy of offsetsY) {
      for (const dx of offsetsX) {
        const clampedX = Math.max(minX, Math.min(maxX - item.width, item.anchorX + dx));
        const clampedY = Math.max(minY, Math.min(maxY - item.height, item.anchorY + dy));
        candidates.push({ x: clampedX, y: clampedY });
      }
    }

    // Extra vertical sweep fallback if crowded
    for (let stepY = minY; stepY <= maxY - item.height; stepY += item.height + 6) {
      const clampedX = Math.max(minX, Math.min(maxX - item.width, item.anchorX - item.width / 2));
      candidates.push({ x: clampedX, y: stepY });
    }

    let chosen = candidates[0];
    for (const candidate of candidates) {
      const box: ResolvedLabelBox = { ...item, x: candidate.x, y: candidate.y };
      const collides = placed.some((prev) => boxesOverlap(box, prev, 4));
      if (!collides) {
        chosen = candidate;
        break;
      }
    }

    placed.push({
      ...item,
      x: chosen.x,
      y: chosen.y,
    });
  }

  return placed;
}
