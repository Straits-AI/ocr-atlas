# ocr-atlas Design Document

**Date:** 2026-02-20
**Status:** Approved

## Overview

ocr-atlas is a privacy-first, browser-based document intelligence tool that extends the topic-atlas pattern with OCR input. Users upload images (photos, scans, screenshots) and/or text files, and the app extracts text via OCR, then clusters and visualizes topics — all running locally in the browser via WebGPU/WASM.

## Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Relationship to topic-atlas | Standalone new project | Borrows patterns, independent codebase |
| OCR model | PP-OCRv5 (~30MB ONNX) | Tiny, fast, 100+ languages, proven browser NPM packages |
| Embedding model | MiniLM-L6-v2 (384d, ~90MB) | Proven in topic-atlas |
| Worker architecture | Single monolithic worker | OCR + topic pipeline share one worker, simplest approach |
| ML execution | Client-side only | WebGPU preferred, WASM fallback. No server-side ML. |
| Input methods | File upload (single + batch), clipboard paste, camera capture | Maximum flexibility |
| MVP scope | Full pipeline: OCR + embed + cluster + visualize | Not OCR-only |
| VQA | Not included | Will be a separate layer on top of RAG later |
| OCR runtime | Raw onnxruntime-web + OffscreenCanvas | Runs directly in Web Worker, no DOM dependencies, custom pre/post-processing |

## Architecture

### High-Level Flow

```
Image Input → [Worker: PP-OCRv5 OCR] → DocumentRecord[] ─┐
Text  Input → [Main: parseFile()]     → DocumentRecord[] ─┼→ [Worker: Embed → Cluster → UMAP → Label] → Dashboard
                                                           │
                                              Merged corpus
```

### Single Worker (Monolithic)

One Web Worker handles all ML:

1. **OCR Stage** — PP-OCRv5 text detection (~7MB) + recognition (~10MB) via ONNX Runtime Web
2. **Topic Pipeline** — Tokenize → Embed (MiniLM-L6-v2) → UMAP → Cluster (K-Means/DBSCAN) → Label (c-TF-IDF + KeyBERT + MMR)

The worker holds all state in memory after pipeline completion. Subsequent operations (merge, split, relabel, evidence, assign) reuse in-memory vectors without re-embedding.

### Execution Strategy

- **WebGPU preferred** for both OCR and embedding inference
- **WASM fallback** when WebGPU unavailable
- Fallback chain: WebGPU → WASM → WASM (no cache, clear corrupted entries)
- Capability check at startup via `capabilities` message

## Data Types

```typescript
type ImageRecord = {
  id: string;
  blob: Blob;
  thumbnail: string;       // data URL for UI preview
  width: number;
  height: number;
  name: string;
};

type OcrRegion = {
  text: string;
  confidence: number;
  bbox: [number, number, number, number]; // x, y, w, h
};

type OcrResult = {
  imageId: string;
  regions: OcrRegion[];
  fullText: string;        // all regions joined
  elapsed: number;         // ms
};

type DocumentRecord = {
  id: string;
  title?: string;
  text: string;
  source?: string;         // 'ocr' | 'file' | 'paste' | 'dataset'
  meta?: Record<string, string | number>;
};
```

## Worker Message Protocol

| Direction | Message | Purpose |
|---|---|---|
| App → Worker | `{ type: 'capabilities' }` | Check WebGPU support |
| App → Worker | `{ type: 'ocr', images: Blob[] }` | Run OCR on images |
| Worker → App | `{ type: 'ocr-progress', imageId, step, percent }` | Per-image OCR progress |
| Worker → App | `{ type: 'ocr-result', results: OcrResult[] }` | All OCR results |
| App → Worker | `{ type: 'run', docs, options }` | Run topic pipeline |
| Worker → App | `{ type: 'progress', step, percent, detail }` | Pipeline progress |
| Worker → App | `{ type: 'result', summary }` | Pipeline complete |
| App → Worker | `{ type: 'evidence' \| 'assign' \| 'merge' \| 'split' \| 'relabel' }` | Interactive operations |

## Project Structure

```
ocr-atlas/
├── src/
│   ├── main.tsx
│   ├── App.tsx                      # Root component, all state
│   ├── index.css
│   ├── types.ts
│   ├── components/
│   │   ├── MapChart.tsx             # ECharts topic scatter
│   │   ├── ImageInput.tsx           # Drop zone, file picker, clipboard, camera
│   │   └── OcrPreview.tsx           # Image thumbnails + OCR bbox overlay
│   ├── lib/
│   │   ├── ingest.ts                # Text format parsers (CSV/JSON/JSONL/text)
│   │   ├── images.ts                # Image loading, thumbnail gen, blob handling
│   │   ├── colors.ts                # HSL cluster colors
│   │   ├── taxonomy.ts              # Auto-grouping clusters
│   │   └── exports.ts               # JSON/CSV download
│   └── workers/
│       └── pipelineWorker.ts        # OCR (PP-OCRv5) + Embed + Cluster + Label
├── public/
│   ├── models/
│   │   ├── ppocr-v5/
│   │   │   ├── det.onnx             # Text detection (~7MB)
│   │   │   └── rec.onnx             # Text recognition (~10MB)
│   │   └── Xenova/all-MiniLM-L6-v2/ # Embedding model (~90MB)
│   └── datasets/
├── scripts/
│   ├── download_models.mjs
│   └── verify_models.mjs
├── package.json
├── vite.config.ts
├── tsconfig.json
└── README.md
```

## UI Design: Document Intelligence Dashboard

Two-phase UI: quick ingest, then a rich interconnected dashboard.

### Phase 1: Ingest

Minimal dropzone accepting images + text files. Shows thumbnails with OCR progress. One "Analyze" button to proceed.

### Phase 2: Dashboard

Single-page layout with interconnected panels:

| Panel | Content | Interaction |
|---|---|---|
| **Topic Map** | ECharts scatter plot of clustered documents | Click cluster → highlights everywhere, hover → doc preview |
| **Corpus Overview** | Doc count, source breakdown (OCR vs text), language detection, avg OCR confidence | Static stats |
| **Topic Breakdown** | Horizontal bar chart of cluster sizes + percentages | Click bar → selects topic |
| **Selected Topic** | Keywords (c-TF-IDF + KeyBERT), exemplar excerpts, source breakdown, merge/split/rename | Appears on topic selection |
| **Document Detail** | For OCR docs: original image with bbox overlay + extracted text. For text docs: text + metadata | Click any doc |

### What Makes It Impactful

1. **Source attribution** — every topic shows OCR vs text doc breakdown
2. **Confidence visibility** — OCR confidence per document and averaged per topic
3. **Image-text connection** — click a doc to see original image side-by-side with extracted text, bboxes overlaid
4. **Topic distribution** — immediate bar chart of what's in the corpus
5. **Mixed-source insight** — images and text files clustering together by meaning is the "aha moment"

## Tech Stack

| Concern | Choice |
|---|---|
| Framework | React 18 + TypeScript |
| Build | Vite |
| OCR | PP-OCRv5 ONNX via @gutenye/ocr-browser |
| Embeddings | MiniLM-L6-v2 via @xenova/transformers |
| Clustering | K-Means + DBSCAN (custom) |
| Dimensionality reduction | umap-js |
| Visualization | ECharts |
| CSV parsing | PapaParse |
| Camera | MediaDevices API (native) |
| All ML | Client-side, WebGPU preferred, WASM fallback |

## Model Benchmarks (Reference)

### PP-OCRv5 (chosen for OCR)
- 70M params, ~30MB total pipeline
- #1 on OmniDocBench edit distance (EN: 0.145, CN: 0.206)
- Beats GPT-4o (0.233) and Qwen2.5-VL-72B (0.214) on English OCR
- 100+ languages, 300-1500ms per image
- Text detection F-score: 0.827 average across 13 scenarios

### Future Expansion Options
- Granite-Docling-258M for table/formula/code extraction (has WebGPU browser demo)
- GOT-OCR 2.0 for scene text + diverse formats
- SmolVLM-500M for document VQA (separate RAG layer)
