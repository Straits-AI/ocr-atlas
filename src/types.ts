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

/* ── Search ── */

export type SearchResult = {
  docIndex: number;
  score: number;
  snippet: string;
  title: string;
};

/* ── Summarisation ── */

export type SummariseResult = {
  sentences: string[];
  reference: 'document' | 'cluster';
};

/* ── Entity Extraction ── */

export type Entity = {
  kind: 'date' | 'email' | 'phone' | 'money' | 'percentage';
  text: string;
  start: number;
};

export type EntitiesResult = {
  entities: Entity[];
};

/* ── Compliance ── */

export type ComplianceRule = {
  label: string;
  keywords: string[];
};

export type ComplianceDocResult = {
  docIndex: number;
  passed: boolean;
  matchType: 'keyword' | 'semantic' | 'none';
};

export type ComplianceRuleResult = {
  rule: ComplianceRule;
  docs: ComplianceDocResult[];
};

export type ComplianceResult = {
  rules: ComplianceRuleResult[];
};

/* ── Analytics ── */

export type ClusterCohesion = {
  clusterId: number;
  avg: number;
  median: number;
};

export type ClusterPairSimilarity = {
  clusterA: number;
  clusterB: number;
  similarity: number;
};

export type TemporalBucket = {
  label: string;
  counts: Record<number, number>;
};

export type KeywordOverlap = {
  clusterA: number;
  clusterB: number;
  shared: string[];
};

export type AnalyticsResult = {
  cohesion: ClusterCohesion[];
  interCluster: ClusterPairSimilarity[];
  temporal: TemporalBucket[];
  keywordOverlap: KeywordOverlap[];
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
