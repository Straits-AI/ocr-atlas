/* ── Image & OCR ── */

export type ImageRecord = {
  id: string;
  blob: Blob;
  thumbnail: string;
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
  source?: string;
  meta?: Record<string, string | number>;
};

export type PreprocessOptions = {
  dedupe: boolean;
  chunking: boolean;
  chunkSize: number;
  chunkOverlap: number;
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
