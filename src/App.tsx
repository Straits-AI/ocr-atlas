import { useState, useRef, useEffect, useMemo, useCallback } from 'react';

import ImageInput from './components/ImageInput';
import OcrPreview from './components/OcrPreview';
import MapChart from './components/MapChart';
import CorpusOverview from './components/CorpusOverview';
import TopicBreakdown from './components/TopicBreakdown';
import TopicDetail from './components/TopicDetail';
import DocumentDetail from './components/DocumentDetail';
import SearchPanel from './components/SearchPanel';
import CompliancePanel from './components/CompliancePanel';
import AnalyticsPanel from './components/AnalyticsPanel';

import { parseFile, detectLanguage } from './lib/ingest';
import type { PdfOcrBlob } from './lib/ingest';
import { exportJson, exportCsv } from './lib/exports';

import type {
  ImageRecord,
  OcrResult,
  DocumentRecord,
  PipelineOptions,
  PipelineSummary,
  AppPhase,
  ProgressState,
  SearchResult,
  SummariseResult,
  Entity,
  ComplianceRule,
  ComplianceResult,
  AnalyticsResult,
} from './types';

/* ── Default pipeline options ── */

const DEFAULT_EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';

function App() {
  /* ── Phase ── */
  const [phase, setPhase] = useState<AppPhase>('ingest');

  /* ── Ingest state ── */
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [textFiles, setTextFiles] = useState<File[]>([]);
  const [allDocs, setAllDocs] = useState<DocumentRecord[]>([]);
  const [ocrResults, setOcrResults] = useState<Map<string, OcrResult>>(new Map());
  const [ocrProgress, setOcrProgress] = useState<Map<string, number>>(new Map());
  const [isProcessing, setIsProcessing] = useState(false);

  /* ── Pipeline state ── */
  const [pipelineSummary, setPipelineSummary] = useState<PipelineSummary | null>(null);
  const [pipelineProgress, setPipelineProgress] = useState<ProgressState | null>(null);
  const [pipelineError, setPipelineError] = useState<string | null>(null);

  /* ── Config ── */
  const [clusterCount, setClusterCount] = useState(0); // 0 = auto (sqrt(n/2))
  const [clusteringMethod, setClusteringMethod] = useState<'kmeans' | 'dbscan'>('kmeans');
  const [preferWebGPU, setPreferWebGPU] = useState(true);
  const [webgpuAvailable, setWebgpuAvailable] = useState(false);

  /* ── Dashboard interaction ── */
  const [selectedClusterId, setSelectedClusterId] = useState<number | null>(null);
  const [selectedDocIndex, setSelectedDocIndex] = useState<number | null>(null);
  const [clusterOverrides, setClusterOverrides] = useState<Record<number, string>>({});

  /* ── Refs ── */
  const workerRef = useRef<Worker | null>(null);
  const pendingTextDocsRef = useRef<DocumentRecord[]>([]);
  const pendingRequestsRef = useRef<Map<string, (result: unknown) => void>>(new Map());

  /* ── Worker request helper ── */

  const sendRequest = useCallback(<T,>(msg: Record<string, unknown>): Promise<T> => {
    return new Promise<T>((resolve, reject) => {
      const requestId = crypto.randomUUID();
      const timeout = setTimeout(() => {
        pendingRequestsRef.current.delete(requestId);
        reject(new Error('Request timed out'));
      }, 30000);

      pendingRequestsRef.current.set(requestId, (result: unknown) => {
        clearTimeout(timeout);
        pendingRequestsRef.current.delete(requestId);
        resolve(result as T);
      });

      workerRef.current?.postMessage({ ...msg, requestId });
    });
  }, []);

  /* ── Derived values ── */

  const clusterNames = useMemo(() => {
    if (!pipelineSummary) return {};
    const names: Record<number, string> = {};
    pipelineSummary.clusters.forEach((c) => {
      names[c.id] =
        clusterOverrides[c.id] ??
        c.hybridLabels[0] ??
        c.ctfidfLabels[0] ??
        `Cluster ${c.id + 1}`;
    });
    return names;
  }, [pipelineSummary, clusterOverrides]);

  const language = useMemo(() => detectLanguage(allDocs), [allDocs]);

  /* ── Pipeline runner (reusable) ── */

  const runPipeline = useCallback(
    (docs: DocumentRecord[]) => {
      const effectiveClusterCount =
        clusterCount > 0 ? clusterCount : Math.max(2, Math.round(Math.sqrt(docs.length / 2)));

      const options: PipelineOptions = {
        vocabSize: 5000,
        clusterCount: effectiveClusterCount,
        clusteringMethod,
        dbscanEps: 0.3,
        dbscanMinPts: 3,
        embeddingModel: DEFAULT_EMBEDDING_MODEL,
        domainStopwords: [],
        preferWebGPU: preferWebGPU && webgpuAvailable,
      };

      workerRef.current?.postMessage({ type: 'run', docs, options });
    },
    [clusterCount, clusteringMethod, preferWebGPU, webgpuAvailable],
  );

  /* ── Worker lifecycle ── */

  useEffect(() => {
    const w = new Worker(
      new URL('./workers/pipelineWorker.ts', import.meta.url),
      { type: 'module' },
    );
    workerRef.current = w;

    w.onmessage = (e: MessageEvent) => {
      const msg = e.data;
      switch (msg.type) {
        case 'capabilities':
          setWebgpuAvailable(msg.webgpuSupported);
          break;

        case 'ocr-progress':
          setOcrProgress((prev) => {
            const next = new Map(prev);
            next.set(msg.imageId, msg.percent / 100);
            return next;
          });
          break;

        case 'ocr-result': {
          const results: OcrResult[] = msg.results;
          setOcrResults((prev) => {
            const next = new Map(prev);
            results.forEach((r) => next.set(r.imageId, r));
            return next;
          });

          // Convert OCR results to DocumentRecords
          const ocrDocs: DocumentRecord[] = results
            .filter((r) => r.fullText.trim().length > 0)
            .map((r) => ({
              id: `ocr-${r.imageId}`,
              text: r.fullText,
              source: 'ocr',
              meta: {
                imageId: r.imageId,
                confidence:
                  r.regions.length > 0
                    ? r.regions.reduce((sum, reg) => sum + reg.confidence, 0) /
                      r.regions.length
                    : 0,
                elapsed: r.elapsed,
              },
            }));

          // Merge with previously parsed text docs
          const merged = [...pendingTextDocsRef.current, ...ocrDocs];
          setAllDocs(merged);

          if (merged.length >= 3) {
            // Only run topic clustering pipeline when there are enough docs
            const k = merged.length;
            const effectiveClusterCount = Math.max(2, Math.round(Math.sqrt(k / 2)));
            const options: PipelineOptions = {
              vocabSize: 5000,
              clusterCount: effectiveClusterCount,
              clusteringMethod: 'kmeans',
              dbscanEps: 0.3,
              dbscanMinPts: 3,
              embeddingModel: DEFAULT_EMBEDDING_MODEL,
              domainStopwords: [],
              preferWebGPU: false, // will be resolved by worker
            };
            w.postMessage({ type: 'run', docs: merged, options });
          } else {
            // Too few docs for clustering — just show OCR results
            setIsProcessing(false);
          }
          break;
        }

        case 'progress':
          setPipelineProgress({
            step: msg.step,
            percent: msg.percent,
            detail: msg.detail,
          });
          break;

        case 'result':
          setPipelineSummary(msg.summary as PipelineSummary);
          setIsProcessing(false);
          setPipelineProgress(null);
          setPhase('dashboard');
          break;

        case 'error':
          setPipelineError(msg.message);
          setIsProcessing(false);
          setPipelineProgress(null);
          break;

        case 'evidence':
        case 'assign':
        case 'rationale':
        case 'search':
        case 'summarise':
        case 'entities':
        case 'compliance':
        case 'analytics': {
          const resolver = pendingRequestsRef.current.get(msg.requestId);
          if (resolver) {
            resolver(msg.result);
          }
          break;
        }

        case 'log':
          console.log('[Worker]', msg.message);
          break;
      }
    };

    w.onerror = (e) => {
      console.error('[Worker Error]', e.message, e);
      setPipelineError('Worker error: ' + e.message);
      setIsProcessing(false);
    };

    w.postMessage({ type: 'capabilities' });

    return () => w.terminate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ── Analyze handler ── */

  const handleAnalyze = useCallback(async () => {
    if (images.length === 0 && textFiles.length === 0) return;

    setIsProcessing(true);
    setPipelineError(null);
    setPipelineProgress(null);

    // 1. Parse text files (PDFs may also produce image blobs for scanned pages)
    const textDocs: DocumentRecord[] = [];
    const pdfOcrBlobs: PdfOcrBlob[] = [];
    for (const f of textFiles) {
      const { docs, ocrBlobs } = await parseFile(f);
      textDocs.push(...docs);
      pdfOcrBlobs.push(...ocrBlobs);
    }

    // Store text docs so the OCR result handler can access them
    pendingTextDocsRef.current = textDocs;

    // 2. Combine user images + scanned PDF page blobs for OCR
    const allOcrItems = [
      ...images.map((img) => ({ id: img.id, blob: img.blob })),
      ...pdfOcrBlobs.map((p) => ({ id: p.id, blob: p.blob })),
    ];

    if (allOcrItems.length > 0) {
      workerRef.current?.postMessage({
        type: 'ocr',
        images: allOcrItems,
        useWebGPU: preferWebGPU && webgpuAvailable,
      });
      // Worker will send ocr-result -> merge -> run pipeline
    } else {
      // No images or scanned pages, go straight to pipeline
      setAllDocs(textDocs);
      if (textDocs.length > 0) {
        runPipeline(textDocs);
      } else {
        setIsProcessing(false);
        setPipelineError('No documents found in the provided files.');
      }
    }
  }, [images, textFiles, preferWebGPU, webgpuAvailable, runPipeline]);

  /* ── Dashboard handlers ── */

  const handleRenameCluster = useCallback(
    (clusterId: number, name: string) => {
      setClusterOverrides((prev) => ({ ...prev, [clusterId]: name }));
    },
    [],
  );

  const handleMergeCluster = useCallback(() => {
    if (selectedClusterId === null || !pipelineSummary) return;
    // Find neighboring cluster to merge with
    const cluster = pipelineSummary.clusters.find((c) => c.id === selectedClusterId);
    if (!cluster || cluster.neighborIds.length === 0) return;
    const targetId = cluster.neighborIds[0];
    workerRef.current?.postMessage({
      type: 'merge',
      clusterIds: [selectedClusterId, targetId],
    });
    setSelectedClusterId(null);
    setIsProcessing(true);
  }, [selectedClusterId, pipelineSummary]);

  const handleSplitCluster = useCallback(
    (k: number) => {
      if (selectedClusterId === null) return;
      workerRef.current?.postMessage({
        type: 'split',
        clusterId: selectedClusterId,
        parts: k,
      });
      setSelectedClusterId(null);
      setIsProcessing(true);
    },
    [selectedClusterId],
  );

  const handleBackToIngest = useCallback(() => {
    setPhase('ingest');
    setPipelineSummary(null);
    setPipelineProgress(null);
    setPipelineError(null);
    setSelectedClusterId(null);
    setSelectedDocIndex(null);
    setClusterOverrides({});
    setAllDocs([]);
    setOcrResults(new Map());
    setOcrProgress(new Map());
    setImages([]);
    setTextFiles([]);
  }, []);

  const handleExportJson = useCallback(() => {
    if (!pipelineSummary) return;
    const exportData = {
      summary: pipelineSummary,
      docs: allDocs.map((d) => ({ id: d.id, title: d.title, source: d.source })),
      clusterNames,
    };
    exportJson(exportData, 'ocr-atlas-export.json');
  }, [pipelineSummary, allDocs, clusterNames]);

  const handleExportCsv = useCallback(() => {
    if (!pipelineSummary) return;
    const rows = allDocs.map((doc, i) => ({
      id: doc.id,
      title: doc.title ?? '',
      source: doc.source ?? '',
      cluster: pipelineSummary.assignments[i] ?? -1,
      clusterName: clusterNames[pipelineSummary.assignments[i]] ?? '',
      textPreview: doc.text.slice(0, 200),
    }));
    exportCsv(rows, 'ocr-atlas-export.csv');
  }, [pipelineSummary, allDocs, clusterNames]);

  /* ── Intelligence callbacks ── */

  const handleSemanticSearch = useCallback(
    async (query: string, topK: number): Promise<SearchResult[]> => {
      return sendRequest<SearchResult[]>({ type: 'search', query, topK });
    },
    [sendRequest],
  );

  const handleSummariseDoc = useCallback(
    async (docIndex: number): Promise<SummariseResult> => {
      return sendRequest<SummariseResult>({ type: 'summarise', docIndex, topK: 3 });
    },
    [sendRequest],
  );

  const handleSummariseCluster = useCallback(
    async (clusterId: number): Promise<SummariseResult> => {
      return sendRequest<SummariseResult>({ type: 'summarise', clusterId, topK: 3 });
    },
    [sendRequest],
  );

  const handleExtractEntities = useCallback(
    async (docIndex: number): Promise<Entity[]> => {
      const result = await sendRequest<{ entities: Entity[] }>({ type: 'entities', docIndex });
      return result.entities;
    },
    [sendRequest],
  );

  const handleRunCompliance = useCallback(
    async (rules: ComplianceRule[], scope: 'all' | number): Promise<ComplianceResult> => {
      return sendRequest<ComplianceResult>({ type: 'compliance', rules, scope });
    },
    [sendRequest],
  );

  const handleRunAnalytics = useCallback(
    async (): Promise<AnalyticsResult> => {
      return sendRequest<AnalyticsResult>({ type: 'analytics' });
    },
    [sendRequest],
  );

  /* ── Selected cluster / doc helpers ── */

  const selectedCluster = useMemo(() => {
    if (selectedClusterId === null || !pipelineSummary) return null;
    return pipelineSummary.clusters.find((c) => c.id === selectedClusterId) ?? null;
  }, [selectedClusterId, pipelineSummary]);

  const selectedDoc = useMemo(() => {
    if (selectedDocIndex === null || selectedDocIndex >= allDocs.length) return null;
    return allDocs[selectedDocIndex] ?? null;
  }, [selectedDocIndex, allDocs]);

  const selectedDocImage = useMemo(() => {
    if (!selectedDoc) return undefined;
    const imageId = selectedDoc.meta?.imageId;
    if (typeof imageId !== 'string') return undefined;
    return images.find((img) => img.id === imageId);
  }, [selectedDoc, images]);

  const selectedDocOcrResult = useMemo(() => {
    if (!selectedDoc) return undefined;
    const imageId = selectedDoc.meta?.imageId;
    if (typeof imageId !== 'string') return undefined;
    return ocrResults.get(imageId);
  }, [selectedDoc, ocrResults]);

  /* ── Suppress unused variable warnings for config state ── */
  void setClusterCount;
  void setClusteringMethod;
  void setPreferWebGPU;

  /* ── Render: Ingest phase ── */

  if (phase === 'ingest') {
    return (
      <div className="app">
        <header style={{ textAlign: 'center', marginBottom: 32 }}>
          <h1 style={{ fontSize: 28, marginBottom: 8 }}>ocr-atlas</h1>
          <p
            style={{
              color: 'var(--text-muted)',
              fontSize: 15,
              maxWidth: 480,
              margin: '0 auto',
            }}
          >
            Document intelligence from images — running locally in your browser.
          </p>
        </header>

        <div className="ingest-container">
          <ImageInput
            images={images}
            textFiles={textFiles}
            onImagesChange={setImages}
            onTextFilesChange={setTextFiles}
          />

          {/* OCR progress per image */}
          {ocrProgress.size > 0 && (
            <div style={{ marginTop: 16 }}>
              {images.map((img) => {
                const progress = ocrProgress.get(img.id);
                if (progress === undefined) return null;
                return (
                  <div key={img.id} style={{ marginBottom: 8 }}>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        fontSize: 12,
                        fontFamily: 'var(--font-mono)',
                        color: 'var(--text-muted)',
                        marginBottom: 4,
                      }}
                    >
                      <span>{img.name}</span>
                      <span>{Math.round(progress * 100)}%</span>
                    </div>
                    <div className="progress-bar">
                      <div
                        className="progress-bar-fill"
                        style={{ width: `${progress * 100}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Pipeline progress */}
          {pipelineProgress && (
            <div style={{ marginTop: 16 }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: 13,
                  fontFamily: 'var(--font-body)',
                  color: 'var(--text-muted)',
                  marginBottom: 4,
                }}
              >
                <span>{pipelineProgress.step}</span>
                <span>{Math.round(pipelineProgress.percent * 100)}%</span>
              </div>
              {pipelineProgress.detail && (
                <p
                  style={{
                    fontSize: 12,
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--text-muted)',
                    marginBottom: 4,
                  }}
                >
                  {pipelineProgress.detail}
                </p>
              )}
              <div className="progress-bar">
                <div
                  className="progress-bar-fill"
                  style={{ width: `${pipelineProgress.percent * 100}%` }}
                />
              </div>
            </div>
          )}

          {/* Error message */}
          {pipelineError && (
            <p
              style={{
                color: '#c0392b',
                fontSize: 13,
                marginTop: 16,
                fontFamily: 'var(--font-body)',
                textAlign: 'center',
              }}
            >
              {pipelineError}
            </p>
          )}

          {/* OCR previews */}
          {ocrResults.size > 0 && (
            <div style={{ marginTop: 24 }}>
              <h2
                style={{
                  fontSize: 14,
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  color: 'var(--text-muted)',
                  marginBottom: 12,
                }}
              >
                OCR Results
              </h2>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                {images.map((img) => {
                  const result = ocrResults.get(img.id);
                  if (!result) return null;
                  return (
                    <div
                      key={img.id}
                      style={{
                        background: 'var(--panel)',
                        borderRadius: 'var(--radius)',
                        padding: 16,
                        border: '1px solid var(--line)',
                      }}
                    >
                      <p
                        style={{
                          fontSize: 13,
                          fontWeight: 600,
                          marginBottom: 8,
                          fontFamily: 'var(--font-body)',
                        }}
                      >
                        {img.name}
                      </p>
                      <div style={{ maxHeight: 300 }}>
                        <OcrPreview image={img} ocrResult={result} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Analyze button */}
          <button
            className="analyze-btn"
            type="button"
            disabled={isProcessing || (images.length === 0 && textFiles.length === 0)}
            onClick={() => void handleAnalyze()}
          >
            {isProcessing ? 'Processing...' : 'Analyze'}
          </button>

          {/* WebGPU indicator */}
          <p
            style={{
              fontSize: 11,
              fontFamily: 'var(--font-mono)',
              color: 'var(--text-muted)',
              textAlign: 'center',
              marginTop: 12,
              opacity: 0.7,
            }}
          >
            {webgpuAvailable
              ? 'WebGPU available — hardware acceleration enabled'
              : 'WebGPU not available — using WASM backend'}
          </p>
        </div>
      </div>
    );
  }

  /* ── Render: Dashboard phase ── */

  return (
    <div className="app">
      <header
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: 24,
          flexWrap: 'wrap',
          gap: 12,
        }}
      >
        <div>
          <h1 style={{ fontSize: 22 }}>ocr-atlas</h1>
          <p style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            {allDocs.length} documents &middot; {pipelineSummary?.clusters.length ?? 0} topics
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={handleExportJson}
            style={{
              padding: '6px 14px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--line)',
              background: 'var(--panel-solid)',
              color: 'var(--text)',
              fontSize: 13,
              fontFamily: 'var(--font-body)',
              cursor: 'pointer',
            }}
          >
            Export JSON
          </button>
          <button
            type="button"
            onClick={handleExportCsv}
            style={{
              padding: '6px 14px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--line)',
              background: 'var(--panel-solid)',
              color: 'var(--text)',
              fontSize: 13,
              fontFamily: 'var(--font-body)',
              cursor: 'pointer',
            }}
          >
            Export CSV
          </button>
          <button
            type="button"
            onClick={handleBackToIngest}
            style={{
              padding: '6px 14px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--accent)',
              background: 'transparent',
              color: 'var(--accent)',
              fontSize: 13,
              fontFamily: 'var(--font-body)',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            New Analysis
          </button>
        </div>
      </header>

      {/* Loading overlay for merge/split */}
      {isProcessing && pipelineProgress && (
        <div
          style={{
            padding: 16,
            marginBottom: 16,
            background: 'var(--panel)',
            borderRadius: 'var(--radius)',
            border: '1px solid var(--line)',
          }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              fontSize: 13,
              color: 'var(--text-muted)',
              marginBottom: 4,
            }}
          >
            <span>{pipelineProgress.step}</span>
            <span>{Math.round(pipelineProgress.percent * 100)}%</span>
          </div>
          <div className="progress-bar">
            <div
              className="progress-bar-fill"
              style={{ width: `${pipelineProgress.percent * 100}%` }}
            />
          </div>
        </div>
      )}

      {pipelineSummary && (
        <div className="dashboard">
          {/* Left column */}
          <div className="dashboard-left">
            <div className="panel">
              <h2>Topic Map</h2>
              <div className="map-canvas">
                <MapChart
                  coords={pipelineSummary.coords}
                  assignments={pipelineSummary.assignments}
                  clusterNames={clusterNames}
                  selectedClusterId={selectedClusterId}
                  onSelectCluster={setSelectedClusterId}
                  onHover={setSelectedDocIndex}
                />
              </div>
            </div>

            <TopicBreakdown
              clusters={pipelineSummary.clusters}
              clusterNames={clusterNames}
              selectedClusterId={selectedClusterId}
              onSelectCluster={setSelectedClusterId}
              totalDocs={allDocs.length}
            />

            <AnalyticsPanel
              clusterNames={clusterNames}
              onRunAnalytics={handleRunAnalytics}
            />
          </div>

          {/* Right column */}
          <div className="dashboard-right">
            <SearchPanel
              onSearch={handleSemanticSearch}
              onSelectDoc={setSelectedDocIndex}
            />

            <CorpusOverview
              docs={allDocs}
              ocrResults={ocrResults}
              language={language}
            />

            <CompliancePanel
              docs={allDocs}
              clusterCount={pipelineSummary.clusters.length}
              onRunCompliance={handleRunCompliance}
            />

            {selectedCluster && (
              <TopicDetail
                cluster={selectedCluster}
                clusterName={clusterNames[selectedCluster.id] ?? `Cluster ${selectedCluster.id + 1}`}
                docs={allDocs}
                assignments={pipelineSummary.assignments}
                ocrResults={ocrResults}
                onRename={(name) => handleRenameCluster(selectedCluster.id, name)}
                onMerge={handleMergeCluster}
                onSplit={handleSplitCluster}
                onSummarise={handleSummariseCluster}
              />
            )}

            {selectedDoc && (
              <DocumentDetail
                doc={selectedDoc}
                image={selectedDocImage}
                ocrResult={selectedDocOcrResult}
                docIndex={selectedDocIndex ?? undefined}
                onSummarise={handleSummariseDoc}
                onExtractEntities={handleExtractEntities}
              />
            )}

            {!selectedCluster && !selectedDoc && (
              <div className="panel">
                <p
                  style={{
                    color: 'var(--text-muted)',
                    fontSize: 14,
                    fontFamily: 'var(--font-body)',
                    textAlign: 'center',
                    padding: '32px 0',
                  }}
                >
                  Click a cluster on the map or topic list to explore its documents.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
