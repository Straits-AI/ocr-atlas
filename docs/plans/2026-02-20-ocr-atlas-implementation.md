# ocr-atlas Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a privacy-first, browser-based document intelligence tool that extracts text from images via OCR and clusters documents into an interactive topic map — all running locally via WebGPU/WASM.

**Architecture:** Two-phase UI (ingest → dashboard). A single monolithic Web Worker handles ALL heavy processing: OCR (PP-OCRv4 via raw ONNX Runtime Web + OffscreenCanvas), embeddings (MiniLM-L6-v2 via @xenova/transformers), clustering, and labeling. Main thread only handles UI rendering and sends image Blobs to the worker. WebGPU preferred, WASM fallback. Text and image inputs merge into a unified `DocumentRecord[]` corpus before clustering.

**Tech Stack:** React 18, TypeScript, Vite 5, onnxruntime-web, @xenova/transformers, echarts, papaparse, umap-js

---

## Task 1: Project Scaffolding

**Files:**
- Create: `package.json`
- Create: `tsconfig.json`
- Create: `tsconfig.node.json`
- Create: `vite.config.ts`
- Create: `index.html`
- Create: `src/main.tsx`
- Create: `src/App.tsx` (minimal shell)
- Create: `src/index.css` (design tokens)

**Step 1: Initialize project with Vite**

Run:
```bash
cd /Users/sohweimeng/Documents/projects/ocr-atlas
npm create vite@latest . -- --template react-ts
```

If directory not empty, choose to overwrite scaffold files. Keep existing `docs/` and `.git/`.

**Step 2: Install dependencies**

```bash
npm install onnxruntime-web @xenova/transformers echarts echarts-for-react papaparse umap-js
npm install -D @types/papaparse
```

Note: No `@gutenye/ocr-browser` — we use `onnxruntime-web` directly inside the worker with `OffscreenCanvas` + `createImageBitmap()` to avoid DOM dependencies.

**Step 3: Configure Vite for ONNX Runtime + Workers**

Replace `vite.config.ts`:

```typescript
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    exclude: ['@xenova/transformers', 'onnxruntime-web'],
  },
  worker: {
    format: 'es',
  },
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
});
```

Note: COOP/COEP headers enable `SharedArrayBuffer` for ONNX Runtime multi-threading.

**Step 4: Set up index.html**

Replace `index.html`:

```html
<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>ocr-atlas</title>
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet" />
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

**Step 5: Set up design tokens in index.css**

Replace `src/index.css`:

```css
:root {
  --font-display: 'Space Grotesk', system-ui, sans-serif;
  --font-body: 'IBM Plex Sans', system-ui, sans-serif;
  --font-mono: 'IBM Plex Mono', monospace;

  --bg: #f6efe5;
  --text: #1f2a33;
  --text-muted: #6b7a88;
  --accent: #ff7a59;
  --accent-2: #1b998b;
  --panel: rgba(255, 255, 255, 0.88);
  --panel-solid: #ffffff;
  --line: #eadcc8;
  --shadow: 0 24px 50px rgba(31, 42, 51, 0.14);
  --shadow-sm: 0 2px 8px rgba(31, 42, 51, 0.08);
  --radius: 16px;
  --radius-sm: 8px;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: var(--font-body);
  background: var(--bg);
  color: var(--text);
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}

.app {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
  padding: 32px clamp(16px, 4vw, 48px) 48px;
  max-width: 1400px;
  margin: 0 auto;
}

h1, h2, h3 { font-family: var(--font-display); font-weight: 600; }
code, pre { font-family: var(--font-mono); }
```

**Step 6: Set up entry point**

Replace `src/main.tsx`:

```typescript
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
```

Replace `src/App.tsx`:

```typescript
function App() {
  return (
    <div className="app">
      <h1>ocr-atlas</h1>
      <p>Document intelligence from images — running locally in your browser.</p>
    </div>
  );
}

export default App;
```

**Step 7: Verify dev server starts**

```bash
npm run dev
```

Expected: Dev server starts at `http://localhost:5173`, page shows "ocr-atlas" heading.

**Step 8: Commit**

```bash
git add -A
git commit -m "feat: scaffold project with Vite + React + TS + dependencies"
```

---

## Task 2: Types and Shared Constants

**Files:**
- Create: `src/types.ts`

**Step 1: Define all shared types**

Create `src/types.ts`:

```typescript
/* ── Image & OCR ── */

export type ImageRecord = {
  id: string;
  blob: Blob;
  thumbnail: string; // data URL
  width: number;
  height: number;
  name: string;
};

export type OcrRegion = {
  text: string;
  confidence: number;
  bbox: [[number, number], [number, number], [number, number], [number, number]];
};

export type OcrResult = {
  imageId: string;
  regions: OcrRegion[];
  fullText: string;
  elapsed: number;
};

/* ── Documents ── */

export type DocumentRecord = {
  id: string;
  title?: string;
  text: string;
  source?: string; // 'ocr' | 'file' | 'paste' | 'dataset'
  meta?: Record<string, string | number>;
};

/* ── Pipeline ── */

export type PipelineOptions = {
  vocabSize: number;
  clusterCount: number;
  clusteringMethod: 'kmeans' | 'dbscan';
  dbscanEps: number;
  dbscanMinPts: number;
  embeddingModel: string;
  domainStopwords: string[];
  preferWebGPU: boolean;
};

export type ClusterSummary = {
  id: number;
  size: number;
  keywords: string[];
  ctfidfLabels: string[];
  hybridLabels: string[];
  exemplarIndices: number[];
  neighborIds: number[];
  outlierCount: number;
};

export type PipelineSummary = {
  coords: [number, number][];
  assignments: number[];
  clusters: ClusterSummary[];
  docCount: number;
  embeddingDim: number;
  clusteringMethod: string;
  noiseCount: number;
};

export type AssignmentResult = {
  clusterId: number;
  similarity: number;
  label: string;
};

export type EvidenceResult = {
  keyword: string;
  docs: { index: number; score: number }[];
};

export type RationaleResult = {
  docIndex: number;
  clusterId: number;
  cohesion: number;
  nearestInCluster: number[];
  nearestOutside: { clusterId: number; docIndex: number; similarity: number }[];
};

/* ── Taxonomy ── */

export type TaxonomySubgroup = {
  name: string;
  clusterIds: number[];
};

export type TaxonomyGroup = {
  name: string;
  subgroups: TaxonomySubgroup[];
};

/* ── UI State ── */

export type ProgressState = {
  step: string;
  percent: number;
  detail?: string;
};

export type OcrProgressState = {
  imageId: string;
  step: string;
  percent: number;
};

export type AppPhase = 'ingest' | 'dashboard';
```

**Step 2: Commit**

```bash
git add src/types.ts
git commit -m "feat: define shared TypeScript types for OCR, pipeline, and UI"
```

---

## Task 3: Text Ingest Library

Ported from topic-atlas's `src/lib/ingest.ts` — handles CSV, JSON, JSONL, and plain text.

**Files:**
- Create: `src/lib/ingest.ts`

**Step 1: Implement text parsers**

Create `src/lib/ingest.ts` — port from topic-atlas with these functions:
- `buildId(prefix: string, index: number): string`
- `toDocumentFromObject(obj: Record<string, unknown>, prefix: string, index: number): DocumentRecord | null`
- `parseJsonl(text: string): DocumentRecord[]`
- `parseJson(text: string): DocumentRecord[]`
- `parseCsv(text: string): DocumentRecord[]`
- `parsePlainText(text: string, prefix?: string): DocumentRecord[]`
- `parseFile(file: File): Promise<DocumentRecord[]>`
- `parsePastedText(text: string): DocumentRecord[]`
- `applyPreprocessing(docs: DocumentRecord[], opts: { dedupe: boolean; chunking: boolean; chunkSize: number; chunkOverlap: number }): DocumentRecord[]`
- `detectLanguage(docs: DocumentRecord[]): string`

Reference topic-atlas's `src/lib/ingest.ts` (301 lines) for exact logic. Key patterns:
- Text field candidates: `text`, `content`, `body`, `message`, `description`, `details`, `summary`, `note`, `ticket`
- Title field candidates: `title`, `subject`, `headline`, `name`, `topic`
- Fallback: longest string value in object
- CSV via PapaParse `Papa.parse(text, { header: true, skipEmptyLines: true })`
- Dedup: normalize whitespace + lowercase, use `Set<string>`
- Chunking: word-aligned breaks at `chunkSize` with `chunkOverlap`

**Step 2: Verify build compiles**

```bash
npx tsc --noEmit
```

Expected: No errors.

**Step 3: Commit**

```bash
git add src/lib/ingest.ts
git commit -m "feat: add text ingest parsers (CSV, JSON, JSONL, plain text)"
```

---

## Task 4: Image Handling Library

**Files:**
- Create: `src/lib/images.ts`

**Step 1: Implement image utilities**

Create `src/lib/images.ts`:

```typescript
import type { ImageRecord } from '../types';

let counter = 0;

const buildImageId = (prefix: string): string =>
  `${prefix}-${counter++}-${Math.random().toString(36).slice(2, 8)}`;

const THUMB_MAX = 256;

export const createThumbnail = (blob: Blob): Promise<string> =>
  new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(THUMB_MAX / img.width, THUMB_MAX / img.height, 1);
      const w = Math.round(img.width * scale);
      const h = Math.round(img.height * scale);
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d')!;
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      resolve(canvas.toDataURL('image/jpeg', 0.8));
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to load image'));
    };
    img.src = url;
  });

export const getImageDimensions = (blob: Blob): Promise<{ width: number; height: number }> =>
  new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to load image'));
    };
    img.src = url;
  });

export const fileToImageRecord = async (file: File): Promise<ImageRecord> => {
  const [thumbnail, dims] = await Promise.all([
    createThumbnail(file),
    getImageDimensions(file),
  ]);
  return {
    id: buildImageId('img'),
    blob: file,
    thumbnail,
    width: dims.width,
    height: dims.height,
    name: file.name,
  };
};

export const blobToImageRecord = async (
  blob: Blob,
  name: string
): Promise<ImageRecord> => {
  const [thumbnail, dims] = await Promise.all([
    createThumbnail(blob),
    getImageDimensions(blob),
  ]);
  return {
    id: buildImageId('clip'),
    blob,
    thumbnail,
    width: dims.width,
    height: dims.height,
    name,
  };
};

const IMAGE_EXTENSIONS = new Set([
  'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tiff', 'tif',
]);

export const isImageFile = (file: File): boolean => {
  if (file.type.startsWith('image/')) return true;
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  return IMAGE_EXTENSIONS.has(ext);
};
```

**Step 2: Commit**

```bash
git add src/lib/images.ts
git commit -m "feat: add image handling utilities (thumbnails, dimensions, record creation)"
```

---

## Task 5: OCR Engine (Inside Worker)

The OCR engine runs inside the monolithic Web Worker using `onnxruntime-web` directly + `OffscreenCanvas` (available in workers). No DOM dependency, no `@gutenye/ocr-browser`.

**Files:**
- Create: `src/workers/ocr.ts` (imported by pipelineWorker.ts)

**Step 1: Implement OCR engine for worker context**

Create `src/workers/ocr.ts`:

```typescript
import * as ort from 'onnxruntime-web';

// ── Types ──

export type OcrRegion = {
  text: string;
  confidence: number;
  bbox: [[number, number], [number, number], [number, number], [number, number]];
};

export type OcrResult = {
  imageId: string;
  regions: OcrRegion[];
  fullText: string;
  elapsed: number;
};

// ── State ──

let detSession: ort.InferenceSession | null = null;
let recSession: ort.InferenceSession | null = null;
let dictionary: string[] = [];

const DET_MODEL_PATH = '/models/ppocr-v4/ch_PP-OCRv4_det_infer.onnx';
const REC_MODEL_PATH = '/models/ppocr-v4/ch_PP-OCRv4_rec_infer.onnx';
const DICT_PATH = '/models/ppocr-v4/ppocr_keys_v1.txt';

// ── Initialization ──

export const initOcr = async (useWebGPU: boolean): Promise<void> => {
  if (detSession && recSession) return;

  const eps: ort.InferenceSession.ExecutionProviderConfig[] = useWebGPU
    ? ['webgpu', 'wasm']
    : ['wasm'];

  const sessionOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: eps,
  };

  // Load models and dictionary in parallel
  const [det, rec, dictText] = await Promise.all([
    ort.InferenceSession.create(DET_MODEL_PATH, sessionOptions),
    ort.InferenceSession.create(REC_MODEL_PATH, sessionOptions),
    fetch(DICT_PATH).then((r) => r.text()),
  ]);

  detSession = det;
  recSession = rec;
  // Dictionary: one character per line, prepend blank for CTC
  dictionary = ['', ...dictText.split('\n').filter((l) => l.length > 0), ' '];
};

// ── Image preprocessing (OffscreenCanvas in worker) ──

const blobToImageData = async (blob: Blob): Promise<ImageData> => {
  const bitmap = await createImageBitmap(blob);
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
};

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const preprocessForDetection = (
  imageData: ImageData
): { tensor: ort.Tensor; resizedW: number; resizedH: number } => {
  const { width, height, data } = imageData;

  // Resize so both dims are multiples of 32, min side >= 736
  const scale = Math.max(736 / Math.min(width, height), 1);
  let resizedW = Math.round(width * scale);
  let resizedH = Math.round(height * scale);
  resizedW = Math.ceil(resizedW / 32) * 32;
  resizedH = Math.ceil(resizedH / 32) * 32;

  // Resize using OffscreenCanvas
  const canvas = new OffscreenCanvas(resizedW, resizedH);
  const ctx = canvas.getContext('2d')!;
  const bitmap = new OffscreenCanvas(width, height);
  const bmpCtx = bitmap.getContext('2d')!;
  bmpCtx.putImageData(imageData, 0, 0);
  ctx.drawImage(bitmap, 0, 0, resizedW, resizedH);
  const resized = ctx.getImageData(0, 0, resizedW, resizedH);

  // Convert to NCHW float32, normalize
  const float32 = new Float32Array(3 * resizedH * resizedW);
  for (let i = 0; i < resizedH * resizedW; i++) {
    for (let c = 0; c < 3; c++) {
      float32[c * resizedH * resizedW + i] =
        (resized.data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }

  return {
    tensor: new ort.Tensor('float32', float32, [1, 3, resizedH, resizedW]),
    resizedW,
    resizedH,
  };
};

// ── Detection post-processing ──
// Threshold probability map → find connected components → bounding boxes

const findBoxes = (
  probMap: Float32Array,
  mapW: number,
  mapH: number,
  origW: number,
  origH: number,
  threshold = 0.3,
  minArea = 50
): [number, number, number, number][][] => {
  // Binary threshold
  const binary = new Uint8Array(mapH * mapW);
  for (let i = 0; i < binary.length; i++) {
    binary[i] = probMap[i] > threshold ? 1 : 0;
  }

  // Connected component labeling (simple flood fill)
  const labels = new Int32Array(mapH * mapW);
  let nextLabel = 1;
  const stack: number[] = [];

  for (let y = 0; y < mapH; y++) {
    for (let x = 0; x < mapW; x++) {
      const idx = y * mapW + x;
      if (binary[idx] === 1 && labels[idx] === 0) {
        const label = nextLabel++;
        stack.push(idx);
        while (stack.length > 0) {
          const cur = stack.pop()!;
          if (labels[cur] !== 0) continue;
          labels[cur] = label;
          const cy = Math.floor(cur / mapW);
          const cx = cur % mapW;
          if (cx > 0 && binary[cur - 1] === 1 && labels[cur - 1] === 0) stack.push(cur - 1);
          if (cx < mapW - 1 && binary[cur + 1] === 1 && labels[cur + 1] === 0) stack.push(cur + 1);
          if (cy > 0 && binary[cur - mapW] === 1 && labels[cur - mapW] === 0) stack.push(cur - mapW);
          if (cy < mapH - 1 && binary[cur + mapW] === 1 && labels[cur + mapW] === 0) stack.push(cur + mapW);
        }
      }
    }
  }

  // Extract bounding boxes per component
  const scaleX = origW / mapW;
  const scaleY = origH / mapH;
  const boxes: [number, number, number, number][][] = [];

  for (let l = 1; l < nextLabel; l++) {
    let minX = mapW, minY = mapH, maxX = 0, maxY = 0;
    let area = 0;
    for (let y = 0; y < mapH; y++) {
      for (let x = 0; x < mapW; x++) {
        if (labels[y * mapW + x] === l) {
          area++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (area < minArea) continue;

    // Scale back to original image coordinates, as 4-point polygon
    const x1 = Math.round(minX * scaleX);
    const y1 = Math.round(minY * scaleY);
    const x2 = Math.round(maxX * scaleX);
    const y2 = Math.round(maxY * scaleY);
    boxes.push([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]);
  }

  // Sort top-to-bottom, left-to-right
  boxes.sort((a, b) => a[0][1] - b[0][1] || a[0][0] - b[0][0]);
  return boxes;
};

// ── Recognition ──

const REC_HEIGHT = 48;
const REC_MAX_WIDTH = 320;

const cropAndResize = (
  imageData: ImageData,
  box: [number, number, number, number][]
): Float32Array => {
  const [tl, tr, br, bl] = box;
  const cropW = Math.max(tr[0] - tl[0], br[0] - bl[0]);
  const cropH = Math.max(bl[1] - tl[1], br[1] - tr[1]);
  const x = Math.max(0, tl[0]);
  const y = Math.max(0, tl[1]);

  // Crop from original image
  const srcCanvas = new OffscreenCanvas(imageData.width, imageData.height);
  const srcCtx = srcCanvas.getContext('2d')!;
  srcCtx.putImageData(imageData, 0, 0);

  // Resize to recognition input size
  const aspect = cropW / Math.max(cropH, 1);
  const recW = Math.min(Math.round(REC_HEIGHT * aspect), REC_MAX_WIDTH);
  const recH = REC_HEIGHT;

  const recCanvas = new OffscreenCanvas(recW, recH);
  const recCtx = recCanvas.getContext('2d')!;
  recCtx.drawImage(srcCanvas, x, y, cropW, cropH, 0, 0, recW, recH);
  const recData = recCtx.getImageData(0, 0, recW, recH);

  // Normalize to NCHW float32
  const float32 = new Float32Array(3 * recH * recW);
  for (let i = 0; i < recH * recW; i++) {
    for (let c = 0; c < 3; c++) {
      float32[c * recH * recW + i] =
        (recData.data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return float32;
};

const ctcDecode = (logits: Float32Array, seqLen: number, vocabSize: number): { text: string; confidence: number } => {
  let text = '';
  let totalConf = 0;
  let count = 0;
  let prevIdx = 0; // blank

  for (let t = 0; t < seqLen; t++) {
    let maxIdx = 0;
    let maxVal = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      const val = logits[t * vocabSize + v];
      if (val > maxVal) {
        maxVal = val;
        maxIdx = v;
      }
    }

    if (maxIdx !== 0 && maxIdx !== prevIdx) {
      // Softmax for confidence
      let expSum = 0;
      for (let v = 0; v < vocabSize; v++) {
        expSum += Math.exp(logits[t * vocabSize + v] - maxVal);
      }
      const conf = 1 / expSum; // exp(0) / expSum since maxVal - maxVal = 0
      totalConf += conf;
      count++;

      if (maxIdx < dictionary.length) {
        text += dictionary[maxIdx];
      }
    }
    prevIdx = maxIdx;
  }

  return { text, confidence: count > 0 ? totalConf / count : 0 };
};

// ── Public API ──

export const runOcrOnBlob = async (
  imageId: string,
  blob: Blob,
  onProgress?: (percent: number) => void
): Promise<OcrResult> => {
  const start = performance.now();

  // 1. Blob → ImageData (OffscreenCanvas)
  onProgress?.(10);
  const imageData = await blobToImageData(blob);

  // 2. Detection
  onProgress?.(25);
  const { tensor: detInput, resizedW, resizedH } = preprocessForDetection(imageData);
  const detResults = await detSession!.run({ x: detInput });
  const probMap = detResults[Object.keys(detResults)[0]].data as Float32Array;
  const boxes = findBoxes(probMap, resizedW, resizedH, imageData.width, imageData.height);

  // 3. Recognition per box
  onProgress?.(50);
  const regions: OcrRegion[] = [];

  for (let i = 0; i < boxes.length; i++) {
    const box = boxes[i];
    const [tl, tr, br, bl] = box;
    const cropW = Math.max(tr[0] - tl[0], br[0] - bl[0]);
    const cropH = Math.max(bl[1] - tl[1], br[1] - tr[1]);
    if (cropW < 2 || cropH < 2) continue;

    const aspect = cropW / Math.max(cropH, 1);
    const recW = Math.min(Math.round(REC_HEIGHT * aspect), REC_MAX_WIDTH);

    const pixels = cropAndResize(imageData, box);
    const recInput = new ort.Tensor('float32', pixels, [1, 3, REC_HEIGHT, recW]);
    const recResults = await recSession!.run({ x: recInput });
    const output = recResults[Object.keys(recResults)[0]];
    const logits = output.data as Float32Array;
    const seqLen = output.dims[1];
    const vocabSize = output.dims[2];

    const { text, confidence } = ctcDecode(logits, seqLen, vocabSize);

    if (text.trim().length > 0) {
      regions.push({
        text: text.trim(),
        confidence,
        bbox: box as OcrRegion['bbox'],
      });
    }

    onProgress?.(50 + Math.round((i / boxes.length) * 45));
  }

  const fullText = regions.map((r) => r.text).join('\n');
  onProgress?.(100);

  return {
    imageId,
    regions,
    fullText,
    elapsed: Math.round(performance.now() - start),
  };
};
```

This runs entirely inside the Web Worker using:
- `createImageBitmap()` — available in workers
- `OffscreenCanvas` — available in workers
- `onnxruntime-web` `InferenceSession` — works in workers with WebGPU or WASM
- Custom connected-component labeling instead of OpenCV.js for box detection
- CTC greedy decode with PaddleOCR's dictionary

**Step 2: Commit**

```bash
git add src/workers/ocr.ts
git commit -m "feat: add in-worker OCR engine using ONNX Runtime Web + OffscreenCanvas"
```

---

## Task 6: Download Models Script

**Files:**
- Create: `scripts/download_models.mjs`
- Create: `public/models/ppocr-v4/.gitkeep`
- Create: `public/models/Xenova/all-MiniLM-L6-v2/.gitkeep`

**Step 1: Write model download script**

Create `scripts/download_models.mjs`:

```javascript
import { mkdirSync, createWriteStream, existsSync } from 'fs';
import { join } from 'path';
import { get } from 'https';

const MODELS = [
  // PP-OCRv4 detection model
  {
    url: 'https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx',
    dest: 'public/models/ppocr-v4/ch_PP-OCRv4_det_infer.onnx',
  },
  // PP-OCRv4 recognition model
  {
    url: 'https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx',
    dest: 'public/models/ppocr-v4/ch_PP-OCRv4_rec_infer.onnx',
  },
  // Dictionary
  {
    url: 'https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ppocr_keys_v1.txt',
    dest: 'public/models/ppocr-v4/ppocr_keys_v1.txt',
  },
  // MiniLM-L6-v2 embedding model
  {
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx',
    dest: 'public/models/Xenova/all-MiniLM-L6-v2/onnx/model.onnx',
  },
  {
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/config.json',
    dest: 'public/models/Xenova/all-MiniLM-L6-v2/config.json',
  },
  {
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json',
    dest: 'public/models/Xenova/all-MiniLM-L6-v2/tokenizer.json',
  },
  {
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer_config.json',
    dest: 'public/models/Xenova/all-MiniLM-L6-v2/tokenizer_config.json',
  },
  {
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/special_tokens_map.json',
    dest: 'public/models/Xenova/all-MiniLM-L6-v2/special_tokens_map.json',
  },
  {
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/vocab.txt',
    dest: 'public/models/Xenova/all-MiniLM-L6-v2/vocab.txt',
  },
];

function download(url, dest) {
  return new Promise((resolve, reject) => {
    const dir = join(process.cwd(), dest.split('/').slice(0, -1).join('/'));
    mkdirSync(dir, { recursive: true });
    const fullDest = join(process.cwd(), dest);

    if (existsSync(fullDest)) {
      console.log(`  SKIP ${dest} (exists)`);
      return resolve();
    }

    console.log(`  GET  ${dest}`);
    const file = createWriteStream(fullDest);
    const request = (targetUrl) => {
      get(targetUrl, (res) => {
        if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
          return request(res.headers.location);
        }
        if (res.statusCode !== 200) {
          reject(new Error(`HTTP ${res.statusCode} for ${targetUrl}`));
          return;
        }
        res.pipe(file);
        file.on('finish', () => { file.close(); resolve(); });
      }).on('error', reject);
    };
    request(url);
  });
}

async function main() {
  console.log('Downloading models...\n');
  for (const m of MODELS) {
    await download(m.url, m.dest);
  }
  console.log('\nDone.');
}

main().catch((e) => { console.error(e); process.exit(1); });
```

**Step 2: Add script to package.json**

Add to `package.json` scripts:
```json
"download:models": "node scripts/download_models.mjs"
```

**Step 3: Add models to .gitignore**

Create `.gitignore` (or append):
```
node_modules/
dist/
public/models/**/*.onnx
public/models/**/*.txt
public/models/**/vocab.txt
public/models/**/config.json
public/models/**/tokenizer.json
public/models/**/tokenizer_config.json
public/models/**/special_tokens_map.json
```

**Step 4: Commit**

```bash
git add scripts/download_models.mjs .gitignore package.json
git commit -m "feat: add model download script for PP-OCRv4 + MiniLM-L6-v2"
```

**Step 5: Download models**

```bash
npm run download:models
```

Expected: Models downloaded to `public/models/ppocr-v4/` and `public/models/Xenova/all-MiniLM-L6-v2/`.

---

## Task 7: Pipeline Worker (OCR + Embeddings + Clustering + Labeling)

Port topic-atlas's `pipelineWorker.ts` and integrate the OCR engine from Task 5. This is the largest task — the single monolithic worker that does ALL heavy processing.

**Files:**
- Create: `src/workers/pipelineWorker.ts`

**Step 1: Implement pipeline worker with OCR integration**

Create `src/workers/pipelineWorker.ts` — port from topic-atlas's worker (1200+ lines) and add OCR message handling. The worker handles:

1. **Message types**: `capabilities`, `ocr` (NEW), `run`, `evidence`, `assign`, `relabel`, `merge`, `split`, `rationale`
2. **OCR** (NEW): imports `initOcr` and `runOcrOnBlob` from `./ocr.ts`, processes image Blobs sent from main thread
3. **Model loading**: `@xenova/transformers` pipeline with WebGPU/WASM fallback chain
4. **Embedding**: MiniLM-L6-v2, batched (16 docs), mean pooling, normalize
5. **UMAP**: `umap-js` with `nComponents: 2, nNeighbors: 15, minDist: 0.15`
6. **Clustering**: K-Means (kmeans++ init, cosine distance, 40 iterations) + DBSCAN
7. **Labeling**: c-TF-IDF → hybrid KeyBERT re-rank → MMR diversity

**OCR message handler** (new, added to the worker's `onmessage`):

```typescript
import { initOcr, runOcrOnBlob } from './ocr';

// In onmessage handler:
case 'ocr': {
  const { images, useWebGPU } = msg; // images: { id: string, blob: Blob }[]
  await initOcr(useWebGPU);
  const results = [];
  for (let i = 0; i < images.length; i++) {
    const { id, blob } = images[i];
    const result = await runOcrOnBlob(id, blob, (pct) => {
      self.postMessage({ type: 'ocr-progress', imageId: id, percent: pct });
    });
    results.push(result);
  }
  self.postMessage({ type: 'ocr-result', results });
  break;
}
```

Reference topic-atlas's `src/workers/pipelineWorker.ts` for the exact implementations of:
- `configureExecutionProviders()` — mutates `executionProviders` array
- `getEmbedder()` — lazy singleton with fallback chain
- `embedDocuments()` — batched embedding with progress
- `buildCoords()` — UMAP with random fallback
- `runKmeans()` / `runDbscan()` — clustering algorithms
- `buildLabelVocab()` / `computeCtfidfScores()` — c-TF-IDF
- `embedTerms()` / `applyMmr()` — hybrid labeling
- All interactive operations: merge, split, relabel, evidence, assign, rationale

Key config:
- `env.localModelPath = '/models/'` (same as topic-atlas)
- `env.allowRemoteModels = false` (same as topic-atlas)

**Step 2: Verify TypeScript compilation**

```bash
npx tsc --noEmit
```

**Step 3: Commit**

```bash
git add src/workers/pipelineWorker.ts
git commit -m "feat: add pipeline worker (embed, cluster, UMAP, label)"
```

---

## Task 8: Utility Libraries

**Files:**
- Create: `src/lib/colors.ts`
- Create: `src/lib/taxonomy.ts`
- Create: `src/lib/exports.ts`

**Step 1: Port color utility from topic-atlas**

Create `src/lib/colors.ts`:

```typescript
export const getClusterColor = (id: number, total: number): string => {
  const hue = (id * 360) / Math.max(total, 1);
  return `hsl(${hue}, 72%, 58%)`;
};

export const getClusterColorMuted = (id: number, total: number): string => {
  const hue = (id * 360) / Math.max(total, 1);
  return `hsl(${hue}, 40%, 75%)`;
};
```

**Step 2: Port taxonomy utility from topic-atlas**

Create `src/lib/taxonomy.ts` — port topic-atlas's auto-grouping logic:
- `buildTaxonomy(clusters, centroids, k)` — K-Means on centroids to create groups
- Returns `TaxonomyGroup[]`

**Step 3: Port export utility from topic-atlas**

Create `src/lib/exports.ts`:
- `exportJson(docs, assignments, clusters, taxonomy)` — download JSON
- `exportCsv(docs, assignments, clusters)` — download CSV

**Step 4: Commit**

```bash
git add src/lib/colors.ts src/lib/taxonomy.ts src/lib/exports.ts
git commit -m "feat: add utility libraries (colors, taxonomy, exports)"
```

---

## Task 9: ImageInput Component

**Files:**
- Create: `src/components/ImageInput.tsx`

**Step 1: Implement multi-source image input**

Create `src/components/ImageInput.tsx` — supports:

1. **Drag & drop** — `onDragOver`, `onDragLeave`, `onDrop` handlers
2. **File picker** — `<input type="file" multiple accept="image/*,.csv,.json,.jsonl,.ndjson,.txt">`
3. **Clipboard paste** — `navigator.clipboard.read()` for images
4. **Camera capture** — `navigator.mediaDevices.getUserMedia({ video: true })` → capture frame → `canvas.toBlob()`

Component shows:
- Dropzone area with visual feedback on drag
- Thumbnails grid of added images
- File type badges (image vs text file)
- Remove button per item
- Count summary: "14 files · 11 images · 3 text files"

Props:
```typescript
type ImageInputProps = {
  images: ImageRecord[];
  textFiles: File[];
  onImagesChange: (images: ImageRecord[]) => void;
  onTextFilesChange: (files: File[]) => void;
};
```

**Step 2: Commit**

```bash
git add src/components/ImageInput.tsx
git commit -m "feat: add ImageInput component (drag-drop, file picker, clipboard, camera)"
```

---

## Task 10: OcrPreview Component

**Files:**
- Create: `src/components/OcrPreview.tsx`

**Step 1: Implement OCR result preview with bounding box overlay**

Create `src/components/OcrPreview.tsx`:

Shows an image with bounding box overlay for detected text regions. Used in the Document Detail panel of the dashboard.

Props:
```typescript
type OcrPreviewProps = {
  image: ImageRecord;
  ocrResult: OcrResult;
  highlightRegion?: number; // index of region to highlight
};
```

Renders:
- `<canvas>` with the original image drawn
- Overlay rectangles for each `OcrRegion.bbox` (4-point polygon)
- Confidence-based color: green (>0.9), yellow (0.7-0.9), red (<0.7)
- Highlighted region gets thicker border + label tooltip

**Step 2: Commit**

```bash
git add src/components/OcrPreview.tsx
git commit -m "feat: add OcrPreview component with bounding box overlay"
```

---

## Task 11: MapChart Component

**Files:**
- Create: `src/components/MapChart.tsx`

**Step 1: Port ECharts scatter visualization from topic-atlas**

Create `src/components/MapChart.tsx` — port from topic-atlas's `MapChart.tsx`:

Props:
```typescript
type MapChartProps = {
  coords: [number, number][];
  assignments: number[];
  clusterNames: Record<number, string>;
  selectedClusterId: number | null;
  onSelectCluster: (id: number | null) => void;
  onHover: (docIndex: number | null) => void;
};
```

Features:
- Each cluster is a separate ECharts `scatter` series with HSL color
- Cluster name labels rendered at visual centroid
- Selected cluster at full opacity, others dim to 0.4
- `dataZoom` for mouse-wheel zoom + pan
- Click → `onSelectCluster`, mouseover → `onHover`

**Step 2: Commit**

```bash
git add src/components/MapChart.tsx
git commit -m "feat: add MapChart component (ECharts scatter topic visualization)"
```

---

## Task 12: Dashboard Components

**Files:**
- Create: `src/components/CorpusOverview.tsx`
- Create: `src/components/TopicBreakdown.tsx`
- Create: `src/components/TopicDetail.tsx`
- Create: `src/components/DocumentDetail.tsx`

**Step 1: Corpus Overview panel**

Create `src/components/CorpusOverview.tsx`:

Shows: total doc count, source breakdown (OCR vs text), detected language, average OCR confidence, average text length.

```typescript
type CorpusOverviewProps = {
  docs: DocumentRecord[];
  ocrResults: Map<string, OcrResult>;
  language: string;
};
```

**Step 2: Topic Breakdown panel**

Create `src/components/TopicBreakdown.tsx`:

Horizontal bar chart showing cluster sizes and percentages. Uses inline SVG (no extra charting lib needed — simple horizontal bars).

```typescript
type TopicBreakdownProps = {
  clusters: ClusterSummary[];
  clusterNames: Record<number, string>;
  selectedClusterId: number | null;
  onSelectCluster: (id: number) => void;
  totalDocs: number;
};
```

**Step 3: Topic Detail panel**

Create `src/components/TopicDetail.tsx`:

Shows for the selected cluster: keywords, exemplar excerpts, source breakdown (how many OCR vs text docs), merge/split/rename controls.

```typescript
type TopicDetailProps = {
  cluster: ClusterSummary;
  clusterName: string;
  docs: DocumentRecord[];
  assignments: number[];
  ocrResults: Map<string, OcrResult>;
  onRename: (name: string) => void;
  onMerge: () => void;
  onSplit: (k: number) => void;
};
```

**Step 4: Document Detail panel**

Create `src/components/DocumentDetail.tsx`:

For OCR docs: side-by-side original image (with bbox overlay via `OcrPreview`) + extracted text. For text docs: just the text with metadata.

```typescript
type DocumentDetailProps = {
  doc: DocumentRecord;
  image?: ImageRecord;
  ocrResult?: OcrResult;
};
```

**Step 5: Commit**

```bash
git add src/components/CorpusOverview.tsx src/components/TopicBreakdown.tsx src/components/TopicDetail.tsx src/components/DocumentDetail.tsx
git commit -m "feat: add dashboard components (overview, breakdown, detail panels)"
```

---

## Task 13: App.tsx — Wire Everything Together

**Files:**
- Modify: `src/App.tsx`

**Step 1: Implement the full App component**

Replace `src/App.tsx` with the complete application. This is the largest file — all state management lives here (same pattern as topic-atlas).

**State categories:**
```typescript
// Phase
const [phase, setPhase] = useState<AppPhase>('ingest');

// Ingest
const [images, setImages] = useState<ImageRecord[]>([]);
const [textFiles, setTextFiles] = useState<File[]>([]);
const [textDocs, setTextDocs] = useState<DocumentRecord[]>([]);
const [ocrResults, setOcrResults] = useState<Map<string, OcrResult>>(new Map());
const [ocrProgress, setOcrProgress] = useState<Map<string, number>>(new Map());
const [isOcrRunning, setIsOcrRunning] = useState(false);

// Pipeline
const [pipelineSummary, setPipelineSummary] = useState<PipelineSummary | null>(null);
const [pipelineProgress, setPipelineProgress] = useState<ProgressState | null>(null);
const [pipelineError, setPipelineError] = useState<string | null>(null);

// Config
const [clusterCount, setClusterCount] = useState(0); // 0 = auto
const [clusteringMethod, setClusteringMethod] = useState<'kmeans' | 'dbscan'>('kmeans');
const [preferWebGPU, setPreferWebGPU] = useState(true);
const [webgpuAvailable, setWebgpuAvailable] = useState(false);

// Dashboard interaction
const [selectedClusterId, setSelectedClusterId] = useState<number | null>(null);
const [selectedDocIndex, setSelectedDocIndex] = useState<number | null>(null);
const [clusterOverrides, setClusterOverrides] = useState<Record<number, string>>({});
```

**Key flows:**

1. **Ingest phase**: User adds images/files → thumbnails shown → click "Analyze"
2. **OCR**: Post `{ type: 'ocr', images: [{id, blob}] }` to worker → worker runs OCR via OffscreenCanvas + ONNX → returns `OcrResult[]`
3. **Merge**: OCR results converted to `DocumentRecord[]` + text file docs → unified `allDocs`
4. **Pipeline**: Post `{ type: 'run', docs: allDocs, options }` to worker (same worker, already loaded)
5. **Dashboard**: Worker returns `PipelineSummary` → render all dashboard panels
6. **Interaction**: Click cluster/doc → update selection state → panels react

**Layout (Phase: dashboard):**
```tsx
<div className="dashboard">
  <div className="dashboard-left">
    <MapChart ... />
    <TopicBreakdown ... />
  </div>
  <div className="dashboard-right">
    <CorpusOverview ... />
    {selectedClusterId != null && <TopicDetail ... />}
    {selectedDocIndex != null && <DocumentDetail ... />}
  </div>
</div>
```

**Step 2: Add dashboard CSS to index.css**

Append to `src/index.css`:
```css
.dashboard {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
  flex: 1;
}

.dashboard-left, .dashboard-right {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.panel {
  background: var(--panel);
  border-radius: var(--radius);
  padding: 24px;
  box-shadow: var(--shadow-sm);
  border: 1px solid var(--line);
}

.panel h2 {
  font-size: 14px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  margin-bottom: 16px;
}

/* Ingest phase */
.ingest-container {
  max-width: 720px;
  margin: 0 auto;
  width: 100%;
}

.dropzone {
  border: 2px dashed var(--line);
  border-radius: var(--radius);
  padding: 48px 24px;
  text-align: center;
  transition: border-color 0.2s, background 0.2s;
  cursor: pointer;
}

.dropzone.drag-active {
  border-color: var(--accent);
  background: rgba(255, 122, 89, 0.06);
}

.thumbnail-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(80px, 1fr));
  gap: 8px;
  margin-top: 16px;
}

.thumbnail-grid img {
  width: 100%;
  aspect-ratio: 1;
  object-fit: cover;
  border-radius: var(--radius-sm);
  border: 1px solid var(--line);
}

.analyze-btn {
  display: block;
  margin: 24px auto 0;
  padding: 14px 48px;
  background: var(--accent);
  color: white;
  border: none;
  border-radius: var(--radius-sm);
  font-family: var(--font-display);
  font-size: 16px;
  font-weight: 600;
  cursor: pointer;
  transition: opacity 0.2s;
}

.analyze-btn:hover { opacity: 0.9; }
.analyze-btn:disabled { opacity: 0.5; cursor: not-allowed; }

/* Progress bar */
.progress-bar {
  height: 4px;
  background: var(--line);
  border-radius: 2px;
  overflow: hidden;
  margin-top: 12px;
}

.progress-bar-fill {
  height: 100%;
  background: var(--accent);
  transition: width 0.3s ease;
}

/* Responsive */
@media (max-width: 900px) {
  .dashboard {
    grid-template-columns: 1fr;
  }
}
```

**Step 3: Verify everything compiles and renders**

```bash
npx tsc --noEmit && npm run dev
```

Expected: App shows ingest screen, no errors.

**Step 4: Commit**

```bash
git add src/App.tsx src/index.css
git commit -m "feat: wire up App with ingest flow + dashboard layout"
```

---

## Task 14: End-to-End Integration Test

**Step 1: Download models if not already done**

```bash
npm run download:models
```

**Step 2: Start dev server and test manually**

```bash
npm run dev
```

Test flow:
1. Open `http://localhost:5173`
2. Drop an image with text → verify thumbnail appears
3. Drop a CSV/text file → verify it shows as text file
4. Click "Analyze" → verify OCR progress shows for images
5. Verify pipeline progress (embedding, clustering)
6. Dashboard appears with topic map, corpus overview, topic breakdown
7. Click a cluster → topic detail shows keywords and exemplars
8. Click a document → document detail shows (with image overlay for OCR docs)

**Step 3: Fix any issues found during testing**

**Step 4: Commit any fixes**

```bash
git add -A
git commit -m "fix: integration fixes from end-to-end testing"
```

---

## Task 15: README and Final Cleanup

**Files:**
- Create/Update: `README.md`

**Step 1: Write README**

```markdown
# ocr-atlas

Privacy-first document intelligence from images — running entirely in your browser.

Upload images (photos, scans, screenshots) and text files. ocr-atlas extracts text via OCR, clusters documents by topic, and presents an interactive intelligence dashboard. Everything runs locally using WebGPU/WASM — no data leaves your device.

## Features

- **OCR**: PP-OCRv4 text detection + recognition (100+ languages, ~16MB models)
- **Topic Modeling**: MiniLM-L6-v2 embeddings → K-Means/DBSCAN clustering → c-TF-IDF labeling
- **Dashboard**: Interactive topic map, corpus overview, topic breakdown, document detail with OCR overlay
- **Input**: Drag & drop, file picker, clipboard paste, camera capture
- **Export**: JSON/CSV with OCR text + cluster assignments

## Quick Start

\`\`\`bash
npm install
npm run download:models
npm run dev
\`\`\`

## Models

Models are downloaded to `public/models/` and served as static assets:

| Model | Size | Purpose |
|---|---|---|
| PP-OCRv4 detection | ~4.7 MB | Text region detection |
| PP-OCRv4 recognition | ~10.9 MB | Character recognition |
| MiniLM-L6-v2 | ~90 MB | Text embeddings (384d) |

## Architecture

- **Single Web Worker** handles all heavy processing (OCR + embeddings + clustering + labeling)
- **OCR**: PP-OCRv4 via raw ONNX Runtime Web + OffscreenCanvas (in worker)
- **Embeddings**: MiniLM-L6-v2 via @xenova/transformers (in worker)
- **Execution**: WebGPU preferred, WASM fallback — 100% browser-local
- **UI**: React 18 + TypeScript + Vite + ECharts (main thread only handles rendering)
```

**Step 2: Final commit**

```bash
git add README.md
git commit -m "docs: add README with setup instructions and architecture overview"
```

---

## Summary

| Task | Description | Est. Files |
|---|---|---|
| 1 | Project scaffolding | 7 files |
| 2 | Types and constants | 1 file |
| 3 | Text ingest library | 1 file |
| 4 | Image handling library | 1 file |
| 5 | OCR engine (in worker) | 1 file |
| 6 | Model download script | 2 files |
| 7 | Pipeline worker (OCR + embed + cluster) | 1 file (large) |
| 8 | Utility libraries | 3 files |
| 9 | ImageInput component | 1 file |
| 10 | OcrPreview component | 1 file |
| 11 | MapChart component | 1 file |
| 12 | Dashboard components | 4 files |
| 13 | App.tsx wiring | 2 files |
| 14 | Integration test | 0 files |
| 15 | README | 1 file |

**Total: ~27 files, 15 tasks**

Dependencies: Task 7 (pipeline worker) is the largest and can be worked on in parallel with Tasks 9-12 (UI components). Task 13 (App.tsx) depends on all others.
