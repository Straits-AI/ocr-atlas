import { useRef, useEffect, useState, useCallback } from 'react';
import type { ImageRecord, OcrResult, OcrRegion } from '../types';

type OcrPreviewProps = {
  image: ImageRecord;
  ocrResult: OcrResult;
  highlightRegion?: number;
};

/** Determine overlay colour based on OCR confidence. */
function confidenceColor(confidence: number): string {
  if (confidence > 0.9) return 'rgba(34, 197, 94, 0.4)';
  if (confidence >= 0.7) return 'rgba(234, 179, 8, 0.4)';
  return 'rgba(239, 68, 68, 0.4)';
}

/** Determine border colour (fully opaque variant). */
function confidenceBorderColor(confidence: number): string {
  if (confidence > 0.9) return 'rgba(34, 197, 94, 0.8)';
  if (confidence >= 0.7) return 'rgba(234, 179, 8, 0.8)';
  return 'rgba(239, 68, 68, 0.8)';
}

/** Draw a single region polygon onto the canvas context. */
function drawRegion(
  ctx: CanvasRenderingContext2D,
  region: OcrRegion,
  scale: number,
  isHighlighted: boolean,
) {
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = region.bbox;

  ctx.beginPath();
  ctx.moveTo(x0 * scale, y0 * scale);
  ctx.lineTo(x1 * scale, y1 * scale);
  ctx.lineTo(x2 * scale, y2 * scale);
  ctx.lineTo(x3 * scale, y3 * scale);
  ctx.closePath();

  // Fill
  ctx.fillStyle = confidenceColor(region.confidence);
  ctx.fill();

  // Stroke
  ctx.strokeStyle = confidenceBorderColor(region.confidence);
  ctx.lineWidth = isHighlighted ? 3 : 1;
  ctx.stroke();

  // Label for highlighted region
  if (isHighlighted && region.text) {
    const labelX = Math.min(x0, x1, x2, x3) * scale;
    const labelY = Math.min(y0, y1, y2, y3) * scale - 6;

    ctx.font = `12px var(--font-body, 'IBM Plex Sans', system-ui, sans-serif)`;
    const metrics = ctx.measureText(region.text);
    const textWidth = metrics.width;
    const textHeight = 16;

    // Background for label
    ctx.fillStyle = 'rgba(0, 0, 0, 0.75)';
    ctx.fillRect(labelX - 2, labelY - textHeight, textWidth + 8, textHeight + 4);

    // Text
    ctx.fillStyle = '#ffffff';
    ctx.fillText(region.text, labelX + 2, labelY - 2);
  }
}

export default function OcrPreview({
  image,
  ocrResult,
  highlightRegion,
}: OcrPreviewProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const objectUrl = URL.createObjectURL(image.blob);
    const img = new Image();

    img.onload = () => {
      setError(false);

      // Compute scale to fit within the container while keeping aspect ratio.
      const containerWidth = container.clientWidth;
      const containerHeight = container.clientHeight || containerWidth; // fallback
      const scaleX = containerWidth / img.naturalWidth;
      const scaleY = containerHeight / img.naturalHeight;
      const scale = Math.min(scaleX, scaleY, 1); // never upscale

      const drawWidth = img.naturalWidth * scale;
      const drawHeight = img.naturalHeight * scale;

      // Set canvas logical size
      canvas.width = drawWidth;
      canvas.height = drawHeight;

      // Draw the source image
      ctx.clearRect(0, 0, drawWidth, drawHeight);
      ctx.drawImage(img, 0, 0, drawWidth, drawHeight);

      // Draw region overlays
      for (let i = 0; i < ocrResult.regions.length; i++) {
        const region = ocrResult.regions[i];
        const isHighlighted = highlightRegion === i;
        drawRegion(ctx, region, scale, isHighlighted);
      }

      URL.revokeObjectURL(objectUrl);
    };

    img.onerror = () => {
      setError(true);
      URL.revokeObjectURL(objectUrl);
    };

    img.src = objectUrl;

    // Cleanup in case the effect re-runs before the image loads.
    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [image.blob, ocrResult.regions, highlightRegion]);

  // Redraw when inputs change.
  useEffect(() => {
    const cleanup = draw();
    return () => cleanup?.();
  }, [draw]);

  // Redraw on container resize so the canvas stays responsive.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const observer = new ResizeObserver(() => {
      draw();
    });
    observer.observe(container);

    return () => observer.disconnect();
  }, [draw]);

  if (error) {
    return (
      <div
        style={{
          padding: 16,
          color: '#b91c1c',
          border: '1px solid var(--line, #eadcc8)',
          borderRadius: 'var(--radius-sm, 8px)',
          fontFamily: "var(--font-body, 'IBM Plex Sans', system-ui, sans-serif)",
        }}
      >
        Failed to load image.
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      style={{
        width: '100%',
        height: '100%',
        display: 'flex',
        alignItems: 'flex-start',
        justifyContent: 'center',
        overflow: 'hidden',
        borderRadius: 'var(--radius-sm, 8px)',
        boxShadow: 'var(--shadow-sm, 0 2px 8px rgba(31, 42, 51, 0.08))',
        border: '1px solid var(--line, #eadcc8)',
      }}
    >
      <canvas
        ref={canvasRef}
        style={{
          display: 'block',
          maxWidth: '100%',
          maxHeight: '100%',
        }}
      />
    </div>
  );
}
