# ocr-atlas

Privacy-first document intelligence from images -- running entirely in your browser.

Upload images (photos, scans, screenshots) and text files. ocr-atlas extracts text via OCR, clusters documents by topic, and presents an interactive intelligence dashboard. Everything runs locally using WebGPU/WASM -- no data leaves your device.

## Features

- **OCR**: PP-OCRv4 text detection + recognition (100+ languages, ~16MB models)
- **Topic Modeling**: MiniLM-L6-v2 embeddings -> K-Means/DBSCAN clustering -> c-TF-IDF labeling
- **Dashboard**: Interactive topic map, corpus overview, topic breakdown, document detail with OCR overlay
- **Input**: Drag & drop, file picker, clipboard paste, camera capture
- **Export**: JSON/CSV with OCR text + cluster assignments

## Quick Start

```bash
npm install
npm run download:models
npm run dev
```

## Models

Models are downloaded to `public/models/` and served as static assets:

| Model | Size | Purpose |
|---|---|---|
| PP-OCRv4 detection | ~4.7 MB | Text region detection |
| PP-OCRv4 recognition | ~10.9 MB | Character recognition |
| MiniLM-L6-v2 | ~90 MB | Text embeddings (384d) |

## Architecture

### High-Level Flow

```
Image Input -> [Worker: PP-OCRv4 OCR] -> DocumentRecord[] --+
Text  Input -> [Main: parseFile()]     -> DocumentRecord[] --+--> [Worker: Embed -> Cluster -> UMAP -> Label] -> Dashboard
                                                             |
                                                  Merged corpus
```

### Single Web Worker (Monolithic)

One Web Worker (`src/workers/pipelineWorker.ts`) handles ALL heavy processing:

1. **OCR Stage** -- PP-OCRv4 text detection + recognition via ONNX Runtime Web + OffscreenCanvas (imports from `src/workers/ocr.ts`)
2. **Embedding** -- MiniLM-L6-v2 via `@xenova/transformers`, batched (16 docs), mean pooling, L2 normalized
3. **UMAP** -- `umap-js` dimensionality reduction to 2D (15 neighbors, 0.15 min distance), random projection fallback
4. **Clustering** -- K-Means (kmeans++ init, cosine distance, 40 iterations) or DBSCAN
5. **Labeling** -- c-TF-IDF scoring + KeyBERT re-rank (0.65 TF-IDF + 0.35 embedding similarity) + MMR diversity
6. **Interactive Operations** -- merge, split, relabel, evidence, assign, rationale (all reuse in-memory vectors without re-embedding)

### Execution Strategy

- **WebGPU preferred** for both OCR and embedding inference
- **WASM fallback** when WebGPU unavailable
- Fallback chain: WebGPU -> WASM -> WASM (no cache, clear corrupted entries)
- Capability check at startup via `capabilities` message

### Worker Message Protocol

| Direction | Message | Purpose |
|---|---|---|
| App -> Worker | `{ type: 'capabilities' }` | Check WebGPU support |
| App -> Worker | `{ type: 'ocr', images, useWebGPU }` | Run OCR on images |
| Worker -> App | `{ type: 'ocr-progress', imageId, percent }` | Per-image OCR progress |
| Worker -> App | `{ type: 'ocr-result', results }` | All OCR results |
| App -> Worker | `{ type: 'run', docs, options }` | Run topic pipeline |
| Worker -> App | `{ type: 'progress', step, percent, detail }` | Pipeline progress |
| Worker -> App | `{ type: 'result', summary }` | Pipeline complete |
| Worker -> App | `{ type: 'error', message }` | Error |
| App -> Worker | `{ type: 'evidence', clusterId, keyword, requestId }` | Find keyword evidence |
| App -> Worker | `{ type: 'assign', text, requestId }` | Assign text to cluster |
| App -> Worker | `{ type: 'relabel', domainStopwords }` | Re-label with new stopwords |
| App -> Worker | `{ type: 'merge', clusterIds }` | Merge clusters |
| App -> Worker | `{ type: 'split', clusterId, parts }` | Split cluster |
| App -> Worker | `{ type: 'rationale', clusterId, requestId }` | Explain cluster rationale |

### Pipeline Defaults (Hardcoded)

| Parameter | Value |
|---|---|
| Embedding batch size | 16 |
| Max token length | 256 |
| Label vocabulary size | 5000 |
| Max keywords per cluster | 15 |
| Max labels per cluster | 5 |
| UMAP neighbors | 15 |
| UMAP min distance | 0.15 |
| Outlier percentile | 0.1 |
| RNG seed | 42 |

## Project Structure

```
ocr-atlas/
├── src/
│   ├── main.tsx
│   ├── App.tsx                      # Root component, all state
│   ├── index.css
│   ├── types.ts                     # Shared TypeScript types
│   ├── lib/
│   │   ├── ingest.ts                # Text format parsers (CSV/JSON/JSONL/text)
│   │   ├── images.ts                # Image loading, thumbnail gen, blob handling
│   │   ├── colors.ts                # HSL cluster colors
│   │   ├── taxonomy.ts              # Auto-grouping clusters
│   │   └── exports.ts               # JSON/CSV download
│   └── workers/
│       ├── ocr.ts                   # OCR engine (PP-OCRv4 via ONNX Runtime Web)
│       └── pipelineWorker.ts        # Monolithic worker: OCR + Embed + Cluster + Label
├── public/
│   └── models/
│       ├── ppocr-v4/                # Text detection + recognition ONNX models
│       └── Xenova/all-MiniLM-L6-v2/ # Embedding model
├── scripts/
│   └── download_models.mjs
├── docs/
│   └── plans/
│       ├── 2026-02-20-ocr-atlas-design.md
│       └── 2026-02-20-ocr-atlas-implementation.md
├── package.json
├── vite.config.ts
├── tsconfig.json
└── README.md
```

## Tech Stack

| Concern | Choice |
|---|---|
| Framework | React 19 + TypeScript |
| Build | Vite 7 |
| OCR | PP-OCRv4 ONNX via onnxruntime-web |
| Embeddings | MiniLM-L6-v2 via @xenova/transformers |
| Clustering | K-Means + DBSCAN (custom implementation) |
| Dimensionality reduction | umap-js |
| Visualization | ECharts |
| CSV parsing | PapaParse |
| All ML | Client-side, WebGPU preferred, WASM fallback |
