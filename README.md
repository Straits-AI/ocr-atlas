# ocr-atlas

Privacy-first document intelligence from images -- running entirely in your browser.

Upload images (photos, scans, screenshots), PDFs, and text files. ocr-atlas extracts text via OCR, clusters documents by topic, and presents an interactive intelligence dashboard with semantic search, summarisation, entity extraction, compliance monitoring, and trend analytics. Everything runs locally using WebGPU/WASM -- no data leaves your device.

**Live:** https://ocr-atlas.swmengappdev.workers.dev

## Features

### Core Pipeline
- **OCR**: PP-OCRv4 text detection + recognition (100+ languages, ~16MB models)
- **PDF Support**: Hybrid PDF processing — extracts embedded text via pdf.js for native PDFs, automatically renders scanned pages to images and OCRs them via PP-OCRv4. Mixed PDFs (some text pages, some scanned) are handled per-page.
- **Topic Modeling**: MiniLM-L6-v2 embeddings -> K-Means/DBSCAN clustering -> c-TF-IDF labeling
- **Dashboard**: Interactive topic map, corpus overview, topic breakdown, document detail with OCR overlay

### Intelligence Layer
- **Semantic Search**: Embed a query and rank all documents by cosine similarity to the query vector. Results shown as score percentages with snippets.
- **Document Summarisation**: Extractive summarisation using sentence embeddings. Splits text into sentences, embeds them, and selects the top-k most relevant sentences by similarity to the document or cluster centroid vector.
- **Entity Extraction**: Regex-based extraction of dates, emails, phone numbers, monetary values, and percentages. Entities shown as color-coded chips grouped by kind.
- **Compliance Monitoring**: Two-pass rule checking. Pass 1: keyword match (sync). Pass 2: semantic similarity for keyword misses (threshold 0.55). Results displayed as a pass/fail matrix per document per rule. Ships with 3 default rules (signature, expiry, approval).
- **Trend Analytics**: Cluster cohesion (avg/median doc-centroid similarity), inter-cluster similarity (centroid pairwise dot products), temporal distribution (quarterly buckets if date metadata exists), and keyword overlap between clusters. Visualised with ECharts bar charts and tables.

### Input & Export
- **Input**: Drag & drop, file picker, clipboard paste, camera capture
- **Formats**: Images, PDF, CSV, JSON, JSONL, NDJSON, TXT
- **Export**: JSON/CSV with OCR text + cluster assignments

## Quick Start

### Local Development

```bash
npm install
npm run download:models
npm run dev
```

Open http://localhost:5173. The Vite dev server sets `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers automatically (required for SharedArrayBuffer / WebGPU).

### Production Build

```bash
npm run build
npm run preview
```

### Deploy to Cloudflare Workers

```bash
npm run build
npx wrangler deploy
```

The app is deployed as a Cloudflare Worker with static assets. The worker (`worker/index.ts`) injects required COOP/COEP headers on HTML responses for SharedArrayBuffer support.

## Models

Models are downloaded to `public/models/` and served as static assets:

| Model | Size | Purpose |
|---|---|---|
| PP-OCRv4 detection | ~4.7 MB | Text region detection |
| PP-OCRv4 recognition | ~10.9 MB | Character recognition |
| MiniLM-L6-v2 | ~90 MB | Text embeddings (384d) |

ONNX Runtime Web files (`ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm`) are also served from `public/` in production builds.

## Architecture

### High-Level Flow

```
Image Input -> [Worker: PP-OCRv4 OCR] ---------> DocumentRecord[] --+
PDF   Input -> [Main: pdf.js text extract] ----> DocumentRecord[] --+
            -> [Main: render scanned pages] --+                     |
            -> [Worker: PP-OCRv4 OCR] ---------> DocumentRecord[] --+
Text  Input -> [Main: parseFile()] ------------> DocumentRecord[] --+--> [Worker: Embed -> Cluster -> UMAP -> Label] -> Dashboard
                                                             |
                                                  Merged corpus
                                                             |
                                              Intelligence Layer (post-pipeline):
                                              Search, Summarise, Entities,
                                              Compliance, Analytics
```

### Single Web Worker (Monolithic)

One Web Worker (`src/workers/pipelineWorker.ts`) handles ALL heavy processing:

1. **OCR Stage** -- PP-OCRv4 text detection + recognition via ONNX Runtime Web + OffscreenCanvas (imports from `src/workers/ocr.ts`)
2. **Embedding** -- MiniLM-L6-v2 via `@xenova/transformers`, batched (16 docs), mean pooling, L2 normalized
3. **UMAP** -- `umap-js` dimensionality reduction to 2D (15 neighbors, 0.15 min distance), random projection fallback
4. **Clustering** -- K-Means (kmeans++ init, cosine distance, 40 iterations) or DBSCAN
5. **Labeling** -- c-TF-IDF scoring + KeyBERT re-rank (0.65 TF-IDF + 0.35 embedding similarity) + MMR diversity
6. **Interactive Operations** -- merge, split, relabel, evidence, assign, rationale (all reuse in-memory vectors without re-embedding)
7. **Intelligence Handlers** -- search, summarise, entities, compliance, analytics (all reuse in-memory vectors and embedder)

### Request/Response Pattern

The App uses a `pendingRequests` map to correlate async worker requests with Promise resolvers. Each intelligence request generates a unique `requestId`, posts it to the worker, and the worker echoes the `requestId` in its response. The App's `onmessage` handler resolves the matching Promise. Requests time out after 30 seconds.

### Execution Strategy

- **WebGPU preferred** for both OCR and embedding inference
- **WASM fallback** when WebGPU unavailable
- Fallback chain: WebGPU -> WASM -> WASM (no cache, clear corrupted entries)
- Capability check at startup via `capabilities` message

### Production Worker Architecture

The production build uses a **blob-URL wrapper** for module workers. Direct `new Worker(url, { type: 'module' })` fails on some CDNs (including Cloudflare Workers) because the host doesn't serve assets with the headers/MIME required for ES module workers. The Vite build plugin (`workerBlobWrapperPlugin` in `vite.config.ts`) transforms the output to wrap worker creation in a blob that dynamically imports the actual bundled module:

```
Source:  new Worker(new URL('./workers/pipelineWorker.ts', import.meta.url), { type: 'module' })
Output:  (() => { const b = new Blob(["import " + url + ";"], { type: "application/javascript" }); return new Worker(URL.createObjectURL(b), { type: "module" }) })()
```

This preserves Vite's worker detection and bundling (source code unchanged) while fixing production compatibility.

**Blob worker URL resolution:** Because blob workers have a `blob:` origin, all `fetch()` calls inside the worker use full URLs constructed with `self.location.origin` (which returns the page's origin even from blob workers) rather than absolute paths like `/models/...`. Similarly, production detection uses `self.location.origin.startsWith('https:')` instead of `location.protocol === 'https:'` since blob workers report `blob:` as their protocol.

### Vite Plugins

| Plugin | Phase | Purpose |
|---|---|---|
| `onnxruntimeWasmPlugin` | Dev server | Serves ONNX Runtime `.mjs` and `.wasm` files from `node_modules/onnxruntime-web/dist/` to bypass Vite's import transform |
| `workerBlobWrapperPlugin` | Build | Wraps module worker creation with blob-URL wrapper for CDN compatibility |

### Worker Message Protocol

| Direction | Message | Purpose |
|---|---|---|
| App -> Worker | `{ type: 'capabilities' }` | Check WebGPU support |
| App -> Worker | `{ type: 'ocr', images, useWebGPU }` | Run OCR on images |
| Worker -> App | `{ type: 'ocr-progress', imageId, percent }` | Per-image OCR progress (0-100) |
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
| App -> Worker | `{ type: 'search', query, topK, requestId }` | Semantic search across documents |
| App -> Worker | `{ type: 'summarise', docIndex/clusterId, topK, requestId }` | Extractive summarisation |
| App -> Worker | `{ type: 'entities', docIndex, requestId }` | Extract entities from document |
| App -> Worker | `{ type: 'compliance', rules, scope, requestId }` | Run compliance checks |
| App -> Worker | `{ type: 'analytics', requestId }` | Compute trend analytics |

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

### Dashboard Layout

```
Left Column                    Right Column
----                           -----
[ Topic Map ]                  [ Semantic Search ]
[ Topic Breakdown ]            [ Corpus Overview ]
[ Trend Analytics ]            [ Compliance Monitor ]
                               [ Topic Detail + Summarise ]
                               [ Document Detail + Summarise + Entities ]
```

## Project Structure

```
ocr-atlas/
├── src/
│   ├── main.tsx
│   ├── App.tsx                      # Root component, all state, pendingRequests
│   ├── env.d.ts                     # Type declarations
│   ├── index.css
│   ├── types.ts                     # Shared TypeScript types
│   ├── components/
│   │   ├── ImageInput.tsx           # Drag & drop, file picker, paste, camera
│   │   ├── OcrPreview.tsx           # OCR bounding box overlay on images
│   │   ├── MapChart.tsx             # Interactive 2D topic map (ECharts)
│   │   ├── CorpusOverview.tsx       # Corpus-level statistics
│   │   ├── TopicBreakdown.tsx       # Topic list with keyword pills
│   │   ├── TopicDetail.tsx          # Single topic detail + summarise
│   │   ├── DocumentDetail.tsx       # Document detail + summarise + entities
│   │   ├── SearchPanel.tsx          # Semantic search bar + results
│   │   ├── CompliancePanel.tsx      # Rule builder + pass/fail matrix
│   │   └── AnalyticsPanel.tsx       # Cohesion charts, similarity, temporal, overlap
│   ├── lib/
│   │   ├── ingest.ts                # Format parsers (PDF/CSV/JSON/JSONL/text)
│   │   ├── images.ts                # Image loading, thumbnail gen, blob handling
│   │   ├── colors.ts                # HSL cluster colors
│   │   ├── taxonomy.ts              # Auto-grouping clusters
│   │   └── exports.ts               # JSON/CSV download
│   └── workers/
│       ├── ocr.ts                   # OCR engine (PP-OCRv4 via ONNX Runtime Web)
│       └── pipelineWorker.ts        # Monolithic worker: OCR + Embed + Cluster + Label + Intelligence
├── worker/
│   └── index.ts                     # Cloudflare Worker entry (COOP/COEP headers)
├── public/
│   ├── models/
│   │   └── ppocr-v4/                # Text detection + recognition ONNX models + dictionary
│   ├── ort.wasm.min.mjs             # ONNX Runtime main module
│   ├── ort-wasm-simd-threaded.mjs   # ONNX Runtime WASM glue
│   └── ort-wasm-simd-threaded.wasm  # ONNX Runtime WASM binary
├── scripts/
│   └── download_models.mjs
├── docs/
│   └── plans/
│       ├── 2026-02-20-ocr-atlas-design.md
│       └── 2026-02-20-ocr-atlas-implementation.md
├── package.json
├── vite.config.ts                   # Custom plugins for ORT serving + blob worker wrapper
├── wrangler.toml                    # Cloudflare Workers deployment config
├── tsconfig.json
└── README.md
```

## Deployment

### Cloudflare Workers

The app is deployed to Cloudflare Workers as a static asset worker. Configuration is in `wrangler.toml`:

- **Worker** (`worker/index.ts`): Minimal edge worker that serves static assets from the Vite build output (`dist/`). It injects `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` headers on HTML responses, which are required for SharedArrayBuffer (used by ONNX Runtime's threading).
- **SPA routing**: `not_found_handling = "single-page-application"` ensures all routes serve `index.html`.
- **Asset size**: Total deployment is ~2.4 MB (JS + CSS + HTML), plus ~16 MB of OCR models and ~3 MB of ONNX Runtime WASM files served as static assets.

### Required Headers

Both dev and production must serve HTML with these headers for ONNX Runtime threading:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

- **Dev**: Set in `vite.config.ts` -> `server.headers`
- **Production**: Set in `worker/index.ts` on HTML responses

### Embedding Model

The MiniLM-L6-v2 embedding model (~90 MB) is loaded at runtime by `@xenova/transformers` from the Hugging Face CDN. It is **not** included in the deployment bundle. The model is cached in the browser's Cache Storage after first download.

## Tech Stack

| Concern | Choice |
|---|---|
| Framework | React 19 + TypeScript |
| Build | Vite 7 |
| Hosting | Cloudflare Workers |
| OCR | PP-OCRv4 ONNX via onnxruntime-web |
| PDF | pdfjs-dist (client-side text extraction) |
| Embeddings | MiniLM-L6-v2 via @xenova/transformers |
| Clustering | K-Means + DBSCAN (custom implementation) |
| Dimensionality reduction | umap-js |
| Visualization | ECharts |
| CSV parsing | PapaParse |
| All ML | Client-side, WebGPU preferred, WASM fallback |
