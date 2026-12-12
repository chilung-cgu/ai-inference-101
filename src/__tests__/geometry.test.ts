import { describe, expect, it } from 'vitest';
import { GPU_PRESETS, PRECISION_PRESETS } from '../physics/hardware';
import { MODEL_PRESETS } from '../physics/models';
import { simulateRoofline } from '../physics/roofline';
import {
  ROOFLINE_BOUNDS,
  aiToX,
  boxesOverlap,
  resolveLabelPositions,
  tflopsToY,
} from '../physics/rooflineGeometry';

describe('Roofline SVG Geometry & Non-Overlapping Labels', () => {
  it('keeps all plotted points and resolved label boxes inside bounds with zero overlaps across extreme configs', () => {
    const batches = [1, 16, 256, 1024];
    const contexts = [128, 16384];

    for (const gpu of GPU_PRESETS) {
      for (const model of MODEL_PRESETS) {
        for (const precision of PRECISION_PRESETS) {
          for (const batchSize of batches) {
            for (const contextLen of contexts) {
              const sim = simulateRoofline({
                gpuId: gpu.id,
                compareGpuId: null,
                modelId: model.id,
                precisionId: precision.id,
                batchSize,
                contextLen,
                promptLen: 512,
              });

              const ridgeX = aiToX(sim.primaryCurve.ridgePoint);
              const ridgeY = tflopsToY(sim.primaryCurve.peakTflops);
              const decodeX = aiToX(sim.decodePoint.ai);
              const decodeY = tflopsToY(sim.decodePoint.attainableTflops);
              const prefillX = aiToX(sim.prefillPoint.ai);
              const prefillY = tflopsToY(sim.prefillPoint.attainableTflops);

              for (const val of [ridgeX, ridgeY, decodeX, decodeY, prefillX, prefillY]) {
                expect(Number.isFinite(val)).toBe(true);
              }

              const placed = resolveLabelPositions(
                [
                  { id: 'ridge', anchorX: ridgeX, anchorY: ridgeY, width: 118, height: 22 },
                  { id: 'decode', anchorX: decodeX, anchorY: decodeY, width: 124, height: 22, preferBelow: true },
                  { id: 'prefill', anchorX: prefillX, anchorY: prefillY, width: 112, height: 22, preferBelow: true },
                  { id: 'cal', anchorX: decodeX, anchorY: decodeY + 28, width: 118, height: 22, preferBelow: true },
                ],
                ROOFLINE_BOUNDS,
              );

              for (const box of placed) {
                expect(box.x).toBeGreaterThanOrEqual(ROOFLINE_BOUNDS.padLeft);
                expect(box.x + box.width).toBeLessThanOrEqual(
                  ROOFLINE_BOUNDS.width - ROOFLINE_BOUNDS.padRight,
                );
                expect(box.y).toBeGreaterThanOrEqual(ROOFLINE_BOUNDS.padTop);
                expect(box.y + box.height).toBeLessThanOrEqual(
                  ROOFLINE_BOUNDS.height - ROOFLINE_BOUNDS.padBottom,
                );
              }

              for (let i = 0; i < placed.length; i += 1) {
                for (let j = i + 1; j < placed.length; j += 1) {
                  expect(boxesOverlap(placed[i], placed[j], 2)).toBe(false);
                }
              }
            }
          }
        }
      }
    }
  });
});
