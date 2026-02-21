/// <reference lib="webworker" />
import { UMAP } from 'umap-js';
import { env, pipeline } from '@xenova/transformers';
import { executionProviders } from '@xenova/transformers/src/backends/onnx.js';
import type { OcrResult } from './ocr';
import type {
  AnalyticsResult,
  AssignmentResult,
  ClusterCohesion,
  ClusterPairSimilarity,
  ClusterSummary,
  ComplianceDocResult,
  ComplianceResult,
  ComplianceRule,
  ComplianceRuleResult,
  DocumentRecord,
  EntitiesResult,
  Entity,
  EvidenceResult,
  KeywordOverlap,
  PipelineOptions,
  PipelineSummary,
  RationaleResult,
  SearchResult,
  SummariseResult,
  TemporalBucket,
} from '../types';

/* ── Hardcoded defaults (simplified from topic-atlas options) ── */

const BATCH_SIZE = 16;
const MAX_LENGTH = 256;
const VOCAB_SIZE = 5000;
const MAX_KEYWORDS = 15;
const MAX_LABELS = 5;
const UMAP_NEIGHBORS = 15;
const UMAP_MIN_DIST = 0.15;
const OUTLIER_PERCENTILE = 0.1;
const SEED = 42;

/* ── Message types ── */

type RunMessage = {
  type: 'run';
  docs: DocumentRecord[];
  options: PipelineOptions;
};

type OcrMessage = {
  type: 'ocr';
  images: { id: string; blob: Blob }[];
  useWebGPU: boolean;
};

type EvidenceMessage = {
  type: 'evidence';
  clusterId: number;
  keyword: string;
  requestId: string;
};

type AssignMessage = {
  type: 'assign';
  text: string;
  requestId: string;
};

type RelabelMessage = {
  type: 'relabel';
  domainStopwords: string[];
};

type MergeMessage = {
  type: 'merge';
  clusterIds: number[];
};

type SplitMessage = {
  type: 'split';
  clusterId: number;
  parts: number;
};

type RationaleMessage = {
  type: 'rationale';
  clusterId: number;
  requestId: string;
};

type CapabilitiesMessage = {
  type: 'capabilities';
};

type SearchMessage = {
  type: 'search';
  query: string;
  topK: number;
  requestId: string;
};

type SummariseMessage = {
  type: 'summarise';
  docIndex?: number;
  clusterId?: number;
  topK: number;
  requestId: string;
};

type EntitiesMessage = {
  type: 'entities';
  docIndex: number;
  requestId: string;
};

type ComplianceMessage = {
  type: 'compliance';
  rules: ComplianceRule[];
  scope: 'all' | number; // 'all' or cluster id
  requestId: string;
};

type AnalyticsMessage = {
  type: 'analytics';
  requestId: string;
};

type IncomingMessage =
  | RunMessage
  | OcrMessage
  | EvidenceMessage
  | AssignMessage
  | RelabelMessage
  | MergeMessage
  | SplitMessage
  | RationaleMessage
  | CapabilitiesMessage
  | SearchMessage
  | SummariseMessage
  | EntitiesMessage
  | ComplianceMessage
  | AnalyticsMessage;

type ProgressMessage = {
  type: 'progress';
  step: string;
  percent: number;
  detail?: string;
};

type ResultMessage = {
  type: 'result';
  summary: PipelineSummary;
};

type EvidenceResponse = {
  type: 'evidence';
  requestId: string;
  result: EvidenceResult;
};

type AssignResponse = {
  type: 'assign';
  requestId: string;
  result: AssignmentResult;
};

type RationaleResponse = {
  type: 'rationale';
  requestId: string;
  result: RationaleResult;
};

type SearchResponse = {
  type: 'search';
  requestId: string;
  result: SearchResult[];
};

type SummariseResponse = {
  type: 'summarise';
  requestId: string;
  result: SummariseResult;
};

type EntitiesResponse = {
  type: 'entities';
  requestId: string;
  result: EntitiesResult;
};

type ComplianceResponse = {
  type: 'compliance';
  requestId: string;
  result: ComplianceResult;
};

type AnalyticsResponse = {
  type: 'analytics';
  requestId: string;
  result: AnalyticsResult;
};

type CapabilitiesResponse = {
  type: 'capabilities';
  webgpuSupported: boolean;
};

type ErrorMessage = {
  type: 'error';
  message: string;
};

type OcrProgressMessage = {
  type: 'ocr-progress';
  imageId: string;
  percent: number;
};

type OcrResultMessage = {
  type: 'ocr-result';
  results: OcrResult[];
};

type RankedTerm = {
  term: string;
  score: number;
};

/* ── Analysis state ── */

type AnalysisState = {
  docs: DocumentRecord[];
  tokens: string[][];
  vectors: Float32Array[];
  coords: [number, number][];
  labelVocab: string[];
  labelIndex: Map<string, number>;
  docLabelMaps: Map<number, number>[];
  docLabelTotals: number[];
  assignments: number[];
  centroids: number[][];
  clusterDocIndices: number[][];
  config: PipelineOptions;
  noiseCount: number;
};

const ctx: DedicatedWorkerGlobalScope = self as DedicatedWorkerGlobalScope;

/* ── Embedder types ── */

type EmbedderOutput = {
  data: Float32Array;
  dims: number[];
};

type Embedder = (
  input: string[] | string,
  options?: Record<string, unknown>
) => Promise<EmbedderOutput>;

let embedderPromise: Promise<Embedder> | null = null;
let embedderModel: string | null = null;
let embedderBackend: 'webgpu' | 'wasm' = 'wasm';

const ORT_SUPPORTS_WEBGPU = executionProviders.includes('webgpu');

const isWebGPUAvailable = () =>
  typeof navigator !== 'undefined' && 'gpu' in navigator;

const supportsWebGPU = () => ORT_SUPPORTS_WEBGPU && isWebGPUAvailable();

/* ── Execution provider configuration ── */

const configureExecutionProviders = (useWebGPU: boolean) => {
  const baseProviders = executionProviders.filter(
    (provider: string) => provider !== 'webgpu'
  );
  if (!baseProviders.length) {
    baseProviders.push('wasm');
  }

  const enableWebGPU = supportsWebGPU() && useWebGPU;
  executionProviders.length = 0;
  if (enableWebGPU) {
    executionProviders.push('webgpu', ...baseProviders);
    return 'webgpu';
  }
  executionProviders.push(...baseProviders);
  return baseProviders[0] === 'webgpu' ? 'webgpu' : 'wasm';
};

const clearTransformersCache = async () => {
  if (typeof caches === 'undefined') {
    return;
  }
  try {
    await caches.delete('transformers-cache');
  } catch (err) {
    console.warn('Unable to clear transformers cache', err);
  }
};

const isProtobufError = (err: unknown) =>
  String(err).toLowerCase().includes('protobuf');

/* ── Embedder lazy singleton ── */

const getEmbedder = async (
  modelId: string,
  useWebGPU = false
): Promise<Embedder> => {
  const requestedBackend = useWebGPU && supportsWebGPU() ? 'webgpu' : 'wasm';
  if (
    !embedderPromise ||
    embedderModel !== modelId ||
    embedderBackend !== requestedBackend
  ) {
    embedderModel = modelId;
    // In production, allow remote models from HuggingFace CDN
    // (embedding model is too large for static asset hosting)
    // In blob workers (production), location.protocol is 'blob:' not 'https:',
    // so check self.location.origin which preserves the page origin.
    const isProduction = typeof self !== 'undefined' && self.location?.origin?.startsWith('https:');
    env.allowRemoteModels = isProduction;
    env.allowLocalModels = true;
    env.localModelPath = '/models/';

    const attemptLoad = async (
      backend: 'webgpu' | 'wasm',
      useCache: boolean
    ) => {
      embedderBackend = backend;
      env.useBrowserCache = useCache;
      configureExecutionProviders(backend === 'webgpu');
      embedderPromise = pipeline('feature-extraction', modelId, {
        quantized: false,
        local_files_only: !isProduction,
      }) as Promise<Embedder>;
      await embedderPromise;
    };

    try {
      await attemptLoad(requestedBackend, true);
    } catch (err) {
      let lastError = err;
      if (requestedBackend === 'webgpu') {
        try {
          await attemptLoad('wasm', true);
          return embedderPromise!;
        } catch (innerErr) {
          lastError = innerErr;
        }
      }

      if (isProtobufError(lastError)) {
        await clearTransformersCache();
        await attemptLoad('wasm', false);
      } else {
        throw lastError;
      }
    }
  }
  if (!embedderPromise) {
    throw new Error('Failed to initialize embedder');
  }
  return embedderPromise;
};

/* ── Stopwords ── */

const STOPWORDS = new Set([
  'a',
  'about',
  'above',
  'after',
  'again',
  'against',
  'all',
  'am',
  'an',
  'and',
  'any',
  'are',
  'as',
  'at',
  'be',
  'because',
  'been',
  'before',
  'being',
  'below',
  'between',
  'both',
  'but',
  'by',
  'could',
  'did',
  'do',
  'does',
  'doing',
  'down',
  'during',
  'each',
  'few',
  'for',
  'from',
  'further',
  'had',
  'has',
  'have',
  'having',
  'he',
  'her',
  'here',
  'hers',
  'herself',
  'him',
  'himself',
  'his',
  'how',
  'i',
  'if',
  'in',
  'into',
  'is',
  'it',
  'its',
  'itself',
  'just',
  'me',
  'more',
  'most',
  'my',
  'myself',
  'no',
  'nor',
  'not',
  'now',
  'of',
  'off',
  'on',
  'once',
  'only',
  'or',
  'other',
  'our',
  'ours',
  'ourselves',
  'out',
  'over',
  'own',
  'same',
  'she',
  'should',
  'so',
  'some',
  'such',
  'than',
  'that',
  'the',
  'their',
  'theirs',
  'them',
  'themselves',
  'then',
  'there',
  'these',
  'they',
  'this',
  'those',
  'through',
  'to',
  'too',
  'under',
  'until',
  'up',
  'very',
  'was',
  'we',
  'were',
  'what',
  'when',
  'where',
  'which',
  'while',
  'who',
  'whom',
  'why',
  'with',
  'would',
  'you',
  'your',
  'yours',
  'yourself',
  'yourselves',
]);

const CLEAN_RE = /[^a-z0-9\s]/g;

/* ── State ── */

let analysis: AnalysisState | null = null;

/* ── Progress / Error helpers ── */

const postProgress = (step: string, percent: number, detail?: string) => {
  const message: ProgressMessage = { type: 'progress', step, percent, detail };
  ctx.postMessage(message);
};

const postError = (message: string) => {
  const errorMessage: ErrorMessage = { type: 'error', message };
  ctx.postMessage(errorMessage);
};

const postLog = (message: string) => {
  ctx.postMessage({ type: 'log', message });
};

const formatDuration = (seconds: number) => {
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return '0:00';
  }
  const rounded = Math.max(0, Math.round(seconds));
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const secs = rounded % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${minutes}:${String(secs).padStart(2, '0')}`;
};

/* ── Tokenization ── */

const buildStopwordSet = (domainStopwords: string[] = []) => {
  const set = new Set(STOPWORDS);
  domainStopwords
    .map((term) => term.toLowerCase().trim())
    .filter(Boolean)
    .forEach((term) => set.add(term));
  return set;
};

const tokenize = (text: string, stopwords: Set<string>) => {
  return text
    .toLowerCase()
    .replace(CLEAN_RE, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 2 && !stopwords.has(token));
};

const buildBigrams = (tokens: string[]) => {
  const bigrams: string[] = [];
  for (let i = 0; i < tokens.length - 1; i += 1) {
    bigrams.push(`${tokens[i]} ${tokens[i + 1]}`);
  }
  return bigrams;
};

/* ── Math utilities ── */

const mulberry32 = (seed: number) => {
  return () => {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
};

const normalize = (vector: Float32Array) => {
  const magnitude = Math.sqrt(dot(vector, vector)) || 1;
  for (let i = 0; i < vector.length; i += 1) {
    vector[i] /= magnitude;
  }
  return vector;
};

const vectorToArray = (vector: Float32Array) => Array.from(vector);

const tensorToVectors = (output: EmbedderOutput) => {
  const { data, dims } = output;
  const embeddingSize = dims[dims.length - 1] ?? data.length;
  const batchSize = dims.length > 1 ? dims[0] : 1;
  const vectors: Float32Array[] = [];

  for (let i = 0; i < batchSize; i += 1) {
    const start = i * embeddingSize;
    const end = start + embeddingSize;
    vectors.push(data.slice(start, end));
  }

  return vectors;
};

/* ── Embedding functions ── */

const embedDocuments = async (docs: DocumentRecord[], options: PipelineOptions) => {
  if (!docs.length) {
    return [] as Float32Array[];
  }

  const embedder = await getEmbedder(options.embeddingModel, options.preferWebGPU);
  const batchSize = BATCH_SIZE;
  const maxChars = Math.max(200, MAX_LENGTH * 8);
  const vectors: Float32Array[] = [];
  const embedStart = 0.18;
  const embedSpan = 0.32;
  const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();

  for (let start = 0; start < docs.length; start += batchSize) {
    const batchDocs = docs.slice(start, start + batchSize);
    const texts = batchDocs.map((doc) => doc.text.slice(0, maxChars));
    const output = await embedder(texts, {
      pooling: 'mean',
      normalize: true,
      truncation: true,
      max_length: MAX_LENGTH,
    });
    vectors.push(...tensorToVectors(output));

    const completed = Math.min(start + batchSize, docs.length);
    const remaining = Math.max(docs.length - completed, 0);
    const ratio = completed / docs.length;
    const elapsedMs =
      (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startedAt;
    const elapsedSeconds = Math.max(elapsedMs / 1000, 0.01);
    const rate = completed / elapsedSeconds;
    const remainingSeconds = rate > 0 ? remaining / rate : 0;
    const etaLabel = formatDuration(remainingSeconds);
    postProgress(
      'Embedding documents',
      embedStart + embedSpan * ratio,
      `${completed} / ${docs.length} · ${remaining} remaining · ETA ${etaLabel}`
    );
  }

  return vectors;
};

const embedTerms = async (terms: string[], options: PipelineOptions) => {
  if (!terms.length) {
    return new Map<string, Float32Array>();
  }

  const embedder = await getEmbedder(options.embeddingModel, options.preferWebGPU);
  const batchSize = Math.min(16, BATCH_SIZE);
  const maxLength = Math.min(32, MAX_LENGTH);
  const termEmbeddings = new Map<string, Float32Array>();

  for (let start = 0; start < terms.length; start += batchSize) {
    const batch = terms.slice(start, start + batchSize);
    const output = await embedder(batch, {
      pooling: 'mean',
      normalize: true,
      truncation: true,
      max_length: maxLength,
    });
    const vectors = tensorToVectors(output);
    vectors.forEach((vector, index) => {
      termEmbeddings.set(batch[index], normalize(vector));
    });
  }

  return termEmbeddings;
};

const embedText = async (text: string, options: PipelineOptions) => {
  const embedder = await getEmbedder(options.embeddingModel, options.preferWebGPU);
  const maxChars = Math.max(200, MAX_LENGTH * 8);
  const output = await embedder(text.slice(0, maxChars), {
    pooling: 'mean',
    normalize: true,
    truncation: true,
    max_length: MAX_LENGTH,
  });
  return tensorToVectors(output)[0] ?? new Float32Array();
};

/* ── UMAP (buildCoords) ── */

const buildCoords = (
  vectors: Float32Array[],
  rng: () => number
): [number, number][] => {
  if (vectors.length === 0) {
    return [];
  }

  const data = vectors.map((vector) => vectorToArray(vector));
  const neighborCount = Math.min(
    UMAP_NEIGHBORS,
    Math.max(2, vectors.length - 1)
  );

  const umap = new UMAP({
    nComponents: 2,
    nNeighbors: neighborCount,
    minDist: UMAP_MIN_DIST,
  });

  try {
    const embedding = umap.fit(data);
    if (embedding.length === data.length) {
      return embedding.map(([x, y]) => [x, y] as [number, number]);
    }
  } catch {
    // Fall through to random projection.
  }

  const dims = data[0].length;
  const randomVector = () => {
    const vec = new Float32Array(dims);
    for (let i = 0; i < dims; i += 1) {
      vec[i] = rng() - 0.5;
    }
    return normalize(vec);
  };

  const axisA = randomVector();
  const axisB = randomVector();

  return data.map((vector) => [
    dot(vector, axisA),
    dot(vector, axisB),
  ] as [number, number]);
};

/* ── Clustering: K-Means ── */

const kmeansPlusPlus = (
  data: Float32Array[],
  k: number,
  rng: () => number
) => {
  const centroids: Float32Array[] = [];
  const dims = data[0].length;

  const first = Math.floor(rng() * data.length);
  centroids.push(data[first].slice() as Float32Array);

  while (centroids.length < k) {
    const distances = data.map((point) => {
      let minDistance = Infinity;
      centroids.forEach((centroid) => {
        const distance = 1 - dot(point, centroid);
        if (distance < minDistance) {
          minDistance = distance;
        }
      });
      return minDistance;
    });

    const total = distances.reduce((sum, value) => sum + value, 0) || 1;
    let threshold = rng() * total;

    let nextIndex = 0;
    for (let i = 0; i < distances.length; i += 1) {
      threshold -= distances[i];
      if (threshold <= 0) {
        nextIndex = i;
        break;
      }
    }

    centroids.push(data[nextIndex].slice() as Float32Array);
  }

  return centroids.map((centroid) => {
    const vector = new Float32Array(dims);
    vector.set(centroid);
    return normalize(vector);
  });
};

const runKmeans = (
  data: Float32Array[],
  k: number,
  rng: () => number
) => {
  const dims = data[0].length;
  const centroids = kmeansPlusPlus(data, k, rng);
  const assignments = new Array<number>(data.length).fill(-1);

  for (let iter = 0; iter < 40; iter += 1) {
    let changed = false;

    for (let i = 0; i < data.length; i += 1) {
      const point = data[i];
      let best = 0;
      let bestDistance = Infinity;

      for (let c = 0; c < centroids.length; c += 1) {
        const distance = 1 - dot(point, centroids[c]);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = c;
        }
      }

      if (assignments[i] !== best) {
        assignments[i] = best;
        changed = true;
      }
    }

    if (!changed && iter > 2) {
      break;
    }

    const sums = Array.from({ length: k }, () => new Float32Array(dims));
    const counts = new Array(k).fill(0);

    for (let i = 0; i < data.length; i += 1) {
      const clusterId = assignments[i];
      counts[clusterId] += 1;
      const sum = sums[clusterId];
      const point = data[i];
      for (let d = 0; d < dims; d += 1) {
        sum[d] += point[d];
      }
    }

    for (let c = 0; c < k; c += 1) {
      if (counts[c] === 0) {
        const randIndex = Math.floor(rng() * data.length);
        centroids[c] = data[randIndex].slice() as Float32Array;
        continue;
      }
      const centroid = centroids[c];
      const sum = sums[c];
      for (let d = 0; d < dims; d += 1) {
        centroid[d] = sum[d] / counts[c];
      }
      normalize(centroid);
    }
  }

  return {
    assignments,
    centroids: centroids.map((centroid) => Array.from(centroid)),
  };
};

/* ── Clustering: DBSCAN ── */

const runDbscan = (
  data: Float32Array[],
  eps: number,
  minPts: number
) => {
  const assignments = new Array<number>(data.length).fill(-2);
  const visited = new Array<boolean>(data.length).fill(false);
  let clusterId = 0;

  const regionQuery = (index: number) => {
    const neighbors: number[] = [];
    const point = data[index];
    for (let i = 0; i < data.length; i += 1) {
      const distance = 1 - dot(point, data[i]);
      if (distance <= eps) {
        neighbors.push(i);
      }
    }
    return neighbors;
  };

  for (let i = 0; i < data.length; i += 1) {
    if (visited[i]) {
      continue;
    }
    visited[i] = true;
    const neighbors = regionQuery(i);
    if (neighbors.length < minPts) {
      assignments[i] = -1;
      continue;
    }

    assignments[i] = clusterId;
    const queue = [...neighbors];

    while (queue.length) {
      const neighbor = queue.shift();
      if (neighbor === undefined) {
        continue;
      }
      if (!visited[neighbor]) {
        visited[neighbor] = true;
        const neighborNeighbors = regionQuery(neighbor);
        if (neighborNeighbors.length >= minPts) {
          neighborNeighbors.forEach((candidate) => {
            if (!queue.includes(candidate)) {
              queue.push(candidate);
            }
          });
        }
      }
      if (assignments[neighbor] < 0) {
        assignments[neighbor] = clusterId;
      }
    }

    clusterId += 1;
  }

  const noiseCount = assignments.filter((value) => value === -1).length;
  return { assignments, clusterCount: clusterId, noiseCount };
};

/* ── Label vocabulary ── */

const buildLabelVocab = (
  tokens: string[][],
  maxSize: number,
  excludedTerms?: Set<string>
) => {
  const termCounts = new Map<string, number>();

  const addTerm = (term: string) => {
    if (excludedTerms?.has(term)) {
      return;
    }
    termCounts.set(term, (termCounts.get(term) ?? 0) + 1);
  };

  tokens.forEach((docTokens) => {
    docTokens.forEach((token) => addTerm(token));
    const bigrams = buildBigrams(docTokens);
    bigrams.forEach((term) => addTerm(term));
  });

  const sorted = Array.from(termCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, maxSize)
    .map(([term]) => term);

  const labelIndex = new Map<string, number>();
  sorted.forEach((term, index) => labelIndex.set(term, index));

  return { labelVocab: sorted, labelIndex };
};

const buildDocLabelMaps = (
  tokens: string[][],
  labelIndex: Map<string, number>
) => {
  const docLabelMaps: Map<number, number>[] = [];
  const docLabelTotals: number[] = [];

  tokens.forEach((docTokens) => {
    const counts = new Map<number, number>();

    docTokens.forEach((token) => {
      const idx = labelIndex.get(token);
      if (idx === undefined) {
        return;
      }
      counts.set(idx, (counts.get(idx) ?? 0) + 1);
    });

    const bigrams = buildBigrams(docTokens);
    bigrams.forEach((term) => {
      const idx = labelIndex.get(term);
      if (idx === undefined) {
        return;
      }
      counts.set(idx, (counts.get(idx) ?? 0) + 1);
    });

    let total = 0;
    counts.forEach((value) => {
      total += value;
    });

    docLabelMaps.push(counts);
    docLabelTotals.push(total || 1);
  });

  return { docLabelMaps, docLabelTotals };
};

/* ── c-TF-IDF scoring ── */

const buildClusterDocIndices = (assignments: number[], clusterCount: number) => {
  const clusterDocIndices = Array.from({ length: clusterCount }, () => [] as number[]);

  assignments.forEach((clusterId, docIndex) => {
    if (clusterId >= 0 && clusterId < clusterDocIndices.length) {
      clusterDocIndices[clusterId].push(docIndex);
    }
  });

  return clusterDocIndices;
};

const computeCentroids = (
  assignments: number[],
  vectors: Float32Array[],
  clusterCount: number
) => {
  if (!vectors.length || clusterCount <= 0) {
    return [] as number[][];
  }

  const dims = vectors[0].length;
  const sums = Array.from({ length: clusterCount }, () => new Float32Array(dims));
  const counts = new Array(clusterCount).fill(0);

  assignments.forEach((clusterId, index) => {
    if (clusterId < 0 || clusterId >= clusterCount) {
      return;
    }
    counts[clusterId] += 1;
    const sum = sums[clusterId];
    const vector = vectors[index];
    for (let d = 0; d < dims; d += 1) {
      sum[d] += vector[d];
    }
  });

  return sums.map((sum, index) => {
    if (!counts[index]) {
      return Array.from(sum);
    }
    for (let d = 0; d < dims; d += 1) {
      sum[d] /= counts[index];
    }
    normalize(sum);
    return Array.from(sum);
  });
};

const computeCtfidf = (
  clusterDocIndices: number[][],
  docLabelMaps: Map<number, number>[],
  labelVocabSize: number
) => {
  const clusterTermCounts = Array.from({ length: clusterDocIndices.length }, () =>
    new Float32Array(labelVocabSize)
  );

  clusterDocIndices.forEach((docIndices, clusterId) => {
    docIndices.forEach((docIndex) => {
      docLabelMaps[docIndex].forEach((count, idx) => {
        clusterTermCounts[clusterId][idx] += count;
      });
    });
  });

  const clusterTermPresence = new Float32Array(labelVocabSize);
  clusterTermCounts.forEach((counts) => {
    for (let i = 0; i < counts.length; i += 1) {
      if (counts[i] > 0) {
        clusterTermPresence[i] += 1;
      }
    }
  });

  const clusterTotals = clusterTermCounts.map((counts) =>
    counts.reduce((sum, value) => sum + value, 0)
  );

  return { clusterTermCounts, clusterTotals, clusterTermPresence };
};

const computeCtfidfScores = (
  clusterDocIndices: number[][],
  docLabelMaps: Map<number, number>[],
  labelVocabSize: number
) => {
  const { clusterTermCounts, clusterTotals, clusterTermPresence } = computeCtfidf(
    clusterDocIndices,
    docLabelMaps,
    labelVocabSize
  );

  const clusterCount = clusterDocIndices.length || 1;
  const idf = new Float32Array(labelVocabSize);
  for (let i = 0; i < labelVocabSize; i += 1) {
    idf[i] = Math.log((1 + clusterCount) / (1 + clusterTermPresence[i])) + 1;
  }

  return clusterTermCounts.map((counts, clusterId) => {
    const total = clusterTotals[clusterId] || 1;
    const scores = new Array(labelVocabSize).fill(0);
    for (let i = 0; i < counts.length; i += 1) {
      scores[i] = (counts[i] / total) * idf[i];
    }
    return scores;
  });
};

/* ── Ranked terms ── */

const buildRankedTerms = (
  ctfidfScores: number[][],
  labelVocab: string[]
) => {
  const candidateLimit = Math.max(30, MAX_KEYWORDS);
  return ctfidfScores.map((scores) =>
    scores
      .map((score, index) => ({ term: labelVocab[index], score }))
      .sort((a, b) => b.score - a.score)
      .slice(0, candidateLimit)
  );
};

const buildCandidateTermList = (rankedTermsByCluster: RankedTerm[][]) => {
  const terms = new Set<string>();
  rankedTermsByCluster.forEach((ranked) => {
    ranked.forEach((entry) => terms.add(entry.term));
  });
  return Array.from(terms);
};

/* ── MMR diversity ── */

const termTokens = (term: string) => term.split(' ');

const jaccardSimilarity = (a: string, b: string) => {
  const setA = new Set(termTokens(a));
  const setB = new Set(termTokens(b));
  let intersection = 0;
  setA.forEach((value) => {
    if (setB.has(value)) {
      intersection += 1;
    }
  });
  const union = setA.size + setB.size - intersection;
  return union === 0 ? 0 : intersection / union;
};

const applyMmr = (
  candidates: string[],
  scores: number[],
  count: number,
  lambda = 0.7
) => {
  const selected: string[] = [];
  const remaining = candidates.map((term, index) => ({ term, score: scores[index] }));

  while (selected.length < count && remaining.length) {
    let bestIndex = 0;
    let bestScore = -Infinity;

    remaining.forEach((candidate, index) => {
      const maxSimilarity = selected.reduce((max, chosen) => {
        return Math.max(max, jaccardSimilarity(candidate.term, chosen));
      }, 0);
      const mmrScore = lambda * candidate.score - (1 - lambda) * maxSimilarity;
      if (mmrScore > bestScore) {
        bestScore = mmrScore;
        bestIndex = index;
      }
    });

    const [next] = remaining.splice(bestIndex, 1);
    selected.push(next.term);
  }

  return selected;
};

/* ── Cluster summaries ── */

const buildClusterSummaries = (
  clusterDocIndices: number[][],
  centroids: number[][],
  vectors: Float32Array[],
  rankedTermsByCluster: RankedTerm[][],
  termEmbeddings: Map<string, Float32Array>
): ClusterSummary[] => {
  const exemplarCount = Math.min(5, Math.max(3, MAX_LABELS));

  const neighbors = centroids.map((centroid, index) => {
    const sims = centroids
      .map((other, otherIndex) => ({
        id: otherIndex,
        score: otherIndex === index ? -Infinity : dot(centroid, other),
      }))
      .filter((item) => item.id !== index)
      .sort((a, b) => b.score - a.score)
      .slice(0, 3)
      .map((item) => item.id);
    return sims;
  });

  const clusterSummaries: ClusterSummary[] = clusterDocIndices.map((docIndices, clusterId) => {
    const centroid = centroids[clusterId];
    const ranked = rankedTermsByCluster[clusterId] ?? [];
    const maxScore = ranked[0]?.score ?? 1;

    const ctfidfLabels = ranked
      .slice(0, MAX_LABELS)
      .map((entry) => entry.term);

    const hybridCandidates = ranked.map((entry) => entry.term);
    const hybridScores = ranked.map((entry) => {
      const termVector = termEmbeddings.get(entry.term);
      const sim = termVector ? dot(centroid, termVector) : 0;
      const simNorm = (sim + 1) / 2;
      const scoreNorm = maxScore ? entry.score / maxScore : 0;
      return 0.65 * scoreNorm + 0.35 * simNorm;
    });

    const hybridLabels = applyMmr(
      hybridCandidates,
      hybridScores,
      MAX_LABELS,
      0.7
    );

    const scored = docIndices
      .map((docIndex) => ({
        index: docIndex,
        score: dot(vectors[docIndex], centroid),
      }))
      .sort((a, b) => b.score - a.score);

    const thresholdIndex = Math.floor(scored.length * OUTLIER_PERCENTILE);
    const outlierThreshold =
      scored.length > 0 ? scored[Math.max(thresholdIndex, 0)].score : 0;

    const outlierCount = scored.filter((item) => item.score < outlierThreshold).length;

    return {
      id: clusterId,
      size: docIndices.length,
      keywords: ranked.slice(0, MAX_KEYWORDS).map((entry) => entry.term),
      ctfidfLabels,
      hybridLabels,
      exemplarIndices: scored.slice(0, exemplarCount).map((item) => item.index),
      neighborIds: neighbors[clusterId] ?? [],
      outlierCount,
    };
  });

  return clusterSummaries;
};

/* ── Label state builder ── */

const buildLabelState = async (
  tokens: string[][],
  vectors: Float32Array[],
  assignments: number[],
  centroids: number[][],
  options: PipelineOptions
) => {
  const domainTerms = new Set(
    options.domainStopwords
      .map((term) => term.toLowerCase().trim())
      .filter(Boolean)
  );
  const { labelVocab, labelIndex } = buildLabelVocab(
    tokens,
    VOCAB_SIZE,
    domainTerms
  );
  const { docLabelMaps, docLabelTotals } = buildDocLabelMaps(tokens, labelIndex);
  const clusterDocIndices = buildClusterDocIndices(assignments, centroids.length);

  const ctfidfScores = computeCtfidfScores(
    clusterDocIndices,
    docLabelMaps,
    labelVocab.length
  );

  const rankedTermsByCluster = buildRankedTerms(ctfidfScores, labelVocab);
  const candidateTerms = buildCandidateTermList(rankedTermsByCluster);
  const termEmbeddings = await embedTerms(candidateTerms, options);

  const clusterSummaries = buildClusterSummaries(
    clusterDocIndices,
    centroids,
    vectors,
    rankedTermsByCluster,
    termEmbeddings
  );

  return {
    labelVocab,
    labelIndex,
    docLabelMaps,
    docLabelTotals,
    clusterDocIndices,
    clusterSummaries,
  };
};

/* ── Summary builder ── */

const buildSummary = (
  state: AnalysisState,
  clusterSummaries: ClusterSummary[]
): PipelineSummary => {
  const embeddingDim = state.vectors.length > 0 ? state.vectors[0].length : 0;
  return {
    coords: state.coords,
    assignments: state.assignments,
    clusters: clusterSummaries,
    docCount: state.docs.length,
    embeddingDim,
    clusteringMethod: state.config.clusteringMethod,
    noiseCount: state.noiseCount,
  };
};

/* ── Compact assignments (for merge/split) ── */

const compactAssignments = (assignments: number[]) => {
  const activeIds = Array.from(
    new Set(assignments.filter((value) => value >= 0))
  ).sort((a, b) => a - b);
  const remap: Record<number, number> = {};
  activeIds.forEach((id, index) => {
    remap[id] = index;
  });
  const remapped = assignments.map((value) =>
    value < 0 ? value : remap[value]
  );
  return { assignments: remapped, remap, clusterCount: activeIds.length };
};

/* ── Pipeline orchestration ── */

const runPipeline = async (docs: DocumentRecord[], options: PipelineOptions) => {
  const rng = mulberry32(SEED);
  const stopwords = buildStopwordSet(options.domainStopwords);
  postProgress('Tokenizing corpus', 0.05, `${docs.length} docs`);

  const tokens = docs.map((doc) => tokenize(doc.text.slice(0, 12000), stopwords));

  postProgress('Loading embedding model', 0.12, options.embeddingModel);
  await getEmbedder(options.embeddingModel, options.preferWebGPU);
  const resolvedPreferWebGPU = embedderBackend === 'webgpu';
  const resolvedOptions: PipelineOptions = {
    ...options,
    preferWebGPU: resolvedPreferWebGPU,
  };

  const vectors = await embedDocuments(docs, resolvedOptions);

  postProgress('Reducing to 2D map', 0.55, 'UMAP projection');
  const coords = buildCoords(vectors, rng);

  let assignments: number[] = [];
  let centroids: number[][] = [];
  let noiseCount = 0;
  let clusterCount = resolvedOptions.clusterCount;

  if (resolvedOptions.clusteringMethod === 'dbscan') {
    postProgress(
      'Clustering topics',
      0.68,
      `DBSCAN eps ${resolvedOptions.dbscanEps}`
    );
    const dbscan = runDbscan(
      vectors,
      resolvedOptions.dbscanEps,
      Math.max(2, resolvedOptions.dbscanMinPts)
    );
    assignments = dbscan.assignments;
    noiseCount = dbscan.noiseCount;
    clusterCount = Math.max(dbscan.clusterCount, 1);
    if (dbscan.clusterCount === 0) {
      assignments = new Array(vectors.length).fill(0);
      noiseCount = 0;
    }
    centroids = computeCentroids(assignments, vectors, clusterCount);
  } else {
    postProgress('Clustering topics', 0.68, `${resolvedOptions.clusterCount} clusters`);
    const kmeans = runKmeans(vectors, resolvedOptions.clusterCount, rng);
    assignments = kmeans.assignments;
    centroids = kmeans.centroids;
    clusterCount = centroids.length;
  }

  const config: PipelineOptions = { ...resolvedOptions, clusterCount };

  postProgress('Preparing topic labels', 0.78, 'c-TF-IDF + KeyBERT + MMR');
  const labelState = await buildLabelState(
    tokens,
    vectors,
    assignments,
    centroids,
    config
  );

  analysis = {
    docs,
    tokens,
    vectors,
    coords,
    labelVocab: labelState.labelVocab,
    labelIndex: labelState.labelIndex,
    docLabelMaps: labelState.docLabelMaps,
    docLabelTotals: labelState.docLabelTotals,
    assignments,
    centroids,
    clusterDocIndices: labelState.clusterDocIndices,
    config,
    noiseCount,
  };

  postProgress('Finalizing', 0.95);

  const summary = buildSummary(analysis, labelState.clusterSummaries);
  const resultMessage: ResultMessage = { type: 'result', summary };
  ctx.postMessage(resultMessage);
  postProgress('Ready', 1);
};

/* ── OCR handler ── */

const handleOcr = async (message: OcrMessage) => {
  postLog('handleOcr started, images: ' + message.images.length + ', useWebGPU: ' + message.useWebGPU);

  // Lazy import OCR module (avoids onnxruntime-web blocking worker init)
  const { initOcr, runOcrOnBlob } = await import('./ocr');
  postLog('OCR module imported');

  try {
    await initOcr(message.useWebGPU);
    postLog('initOcr completed successfully');
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    postLog('initOcr FAILED: ' + msg);
    throw err;
  }

  const results: OcrResult[] = [];
  for (const image of message.images) {
    const result = await runOcrOnBlob(image.id, image.blob, (percent) => {
      const progressMsg: OcrProgressMessage = {
        type: 'ocr-progress',
        imageId: image.id,
        percent,
      };
      ctx.postMessage(progressMsg);
    });
    results.push(result);
  }

  const resultMsg: OcrResultMessage = { type: 'ocr-result', results };
  ctx.postMessage(resultMsg);
};

/* ── Interactive handlers ── */

const handleEvidence = (message: EvidenceMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const termIndex = current.labelIndex.get(message.keyword);
  if (termIndex === undefined) {
    const response: EvidenceResponse = {
      type: 'evidence',
      requestId: message.requestId,
      result: { keyword: message.keyword, docs: [] },
    };
    ctx.postMessage(response);
    return;
  }

  const docIndices = current.clusterDocIndices[message.clusterId] ?? [];
  const scored = docIndices
    .map((docIndex) => {
      const count = current.docLabelMaps[docIndex].get(termIndex) ?? 0;
      const score = count / (current.docLabelTotals[docIndex] || 1);
      return { index: docIndex, score };
    })
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 8);

  const response: EvidenceResponse = {
    type: 'evidence',
    requestId: message.requestId,
    result: { keyword: message.keyword, docs: scored },
  };
  ctx.postMessage(response);
};

const handleAssign = async (message: AssignMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const vector = await embedText(message.text, current.config);

  const suggestions = current.centroids
    .map((centroid, clusterId) => ({
      clusterId,
      score: dot(vector, centroid),
    }))
    .sort((a, b) => b.score - a.score);

  const best = suggestions[0];
  const bestClusterId = best ? best.clusterId : 0;
  const bestSimilarity = best ? best.score : 0;

  // Find the label for the best cluster
  const clusterDocIndices = current.clusterDocIndices[bestClusterId] ?? [];
  let bestLabel = 'Unknown';
  if (clusterDocIndices.length > 0) {
    // Rebuild a quick label from the label vocab for this cluster
    const centroid = current.centroids[bestClusterId];
    if (centroid) {
      // Use top term from c-TF-IDF for this cluster as label
      const ctfidfScores = computeCtfidfScores(
        current.clusterDocIndices,
        current.docLabelMaps,
        current.labelVocab.length
      );
      const scores = ctfidfScores[bestClusterId];
      if (scores) {
        let topIdx = 0;
        let topScore = -Infinity;
        for (let i = 0; i < scores.length; i += 1) {
          if (scores[i] > topScore) {
            topScore = scores[i];
            topIdx = i;
          }
        }
        bestLabel = current.labelVocab[topIdx] ?? 'Unknown';
      }
    }
  }

  const result: AssignmentResult = {
    clusterId: bestClusterId,
    similarity: bestSimilarity,
    label: bestLabel,
  };

  const response: AssignResponse = {
    type: 'assign',
    requestId: message.requestId,
    result,
  };
  ctx.postMessage(response);
};

const handleRelabel = async (message: RelabelMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const stopwords = buildStopwordSet(message.domainStopwords);
  const tokens = current.docs.map((doc) => tokenize(doc.text.slice(0, 12000), stopwords));
  const config: PipelineOptions = { ...current.config, domainStopwords: message.domainStopwords };

  const labelState = await buildLabelState(
    tokens,
    current.vectors,
    current.assignments,
    current.centroids,
    config
  );

  analysis = {
    ...current,
    tokens,
    labelVocab: labelState.labelVocab,
    labelIndex: labelState.labelIndex,
    docLabelMaps: labelState.docLabelMaps,
    docLabelTotals: labelState.docLabelTotals,
    clusterDocIndices: labelState.clusterDocIndices,
    config,
  };

  const summary = buildSummary(analysis, labelState.clusterSummaries);
  const resultMessage: ResultMessage = { type: 'result', summary };
  ctx.postMessage(resultMessage);
};

const handleMerge = async (message: MergeMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const clusterIds = Array.from(new Set(message.clusterIds)).filter(
    (value) => value >= 0
  );
  if (clusterIds.length < 2) {
    postError('Select at least two clusters to merge');
    return;
  }

  const target = Math.min(...clusterIds);
  const mergedSet = new Set(clusterIds);
  const mergedAssignments = current.assignments.map((clusterId) => {
    if (clusterId < 0) {
      return clusterId;
    }
    return mergedSet.has(clusterId) ? target : clusterId;
  });

  const compacted = compactAssignments(mergedAssignments);

  const centroids = computeCentroids(
    compacted.assignments,
    current.vectors,
    compacted.clusterCount
  );
  const config: PipelineOptions = { ...current.config, clusterCount: centroids.length };
  const labelState = await buildLabelState(
    current.tokens,
    current.vectors,
    compacted.assignments,
    centroids,
    config
  );

  const noiseCount = compacted.assignments.filter((value) => value === -1).length;

  analysis = {
    ...current,
    assignments: compacted.assignments,
    centroids,
    clusterDocIndices: labelState.clusterDocIndices,
    labelVocab: labelState.labelVocab,
    labelIndex: labelState.labelIndex,
    docLabelMaps: labelState.docLabelMaps,
    docLabelTotals: labelState.docLabelTotals,
    config,
    noiseCount,
  };

  const summary = buildSummary(analysis, labelState.clusterSummaries);
  const resultMessage: ResultMessage = { type: 'result', summary };
  ctx.postMessage(resultMessage);
};

const handleSplit = async (message: SplitMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const docIndices = current.clusterDocIndices[message.clusterId] ?? [];
  if (docIndices.length < 4) {
    postError('Not enough documents to split');
    return;
  }

  const parts = Math.max(2, message.parts || 2);
  if (docIndices.length < parts * 2) {
    postError('Cluster is too small to split further');
    return;
  }

  const subsetVectors = docIndices.map((index) => current.vectors[index]);
  const rng = mulberry32(SEED + message.clusterId + parts);
  const splitResult = runKmeans(subsetVectors, parts, rng);

  const nextAssignments = current.assignments.slice();
  let nextClusterId = current.centroids.length;
  const assignmentMap = new Map<number, number>();
  assignmentMap.set(0, message.clusterId);
  for (let i = 1; i < parts; i += 1) {
    assignmentMap.set(i, nextClusterId);
    nextClusterId += 1;
  }

  docIndices.forEach((docIndex, index) => {
    const localCluster = splitResult.assignments[index] ?? 0;
    const mapped = assignmentMap.get(localCluster) ?? message.clusterId;
    nextAssignments[docIndex] = mapped;
  });

  const clusterCount =
    Math.max(...nextAssignments.filter((value) => value >= 0)) + 1;
  const centroids = computeCentroids(nextAssignments, current.vectors, clusterCount);
  const config: PipelineOptions = { ...current.config, clusterCount: centroids.length };
  const labelState = await buildLabelState(
    current.tokens,
    current.vectors,
    nextAssignments,
    centroids,
    config
  );

  const noiseCount = nextAssignments.filter((value) => value === -1).length;

  analysis = {
    ...current,
    assignments: nextAssignments,
    centroids,
    clusterDocIndices: labelState.clusterDocIndices,
    labelVocab: labelState.labelVocab,
    labelIndex: labelState.labelIndex,
    docLabelMaps: labelState.docLabelMaps,
    docLabelTotals: labelState.docLabelTotals,
    config,
    noiseCount,
  };

  const summary = buildSummary(analysis, labelState.clusterSummaries);
  const resultMessage: ResultMessage = { type: 'result', summary };
  ctx.postMessage(resultMessage);
};

const handleRationale = (message: RationaleMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const docIndices = current.clusterDocIndices[message.clusterId] ?? [];

  // Find the most representative doc (closest to centroid)
  const centroid = current.centroids[message.clusterId];
  let bestDocIndex = docIndices[0] ?? 0;
  let bestCentroidSim = -Infinity;
  docIndices.forEach((docIndex) => {
    const sim = dot(current.vectors[docIndex], centroid);
    if (sim > bestCentroidSim) {
      bestCentroidSim = sim;
      bestDocIndex = docIndex;
    }
  });

  // Cohesion: average pairwise similarity among cluster members
  let pairSum = 0;
  let pairCount = 0;
  for (let i = 0; i < docIndices.length; i += 1) {
    for (let j = i + 1; j < docIndices.length; j += 1) {
      pairSum += dot(current.vectors[docIndices[i]], current.vectors[docIndices[j]]);
      pairCount += 1;
    }
  }
  const cohesion = pairCount > 0 ? pairSum / pairCount : 0;

  // Nearest in cluster (closest neighbors to the representative doc)
  const nearestInCluster = docIndices
    .filter((idx) => idx !== bestDocIndex)
    .map((idx) => ({
      index: idx,
      score: dot(current.vectors[bestDocIndex], current.vectors[idx]),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 5)
    .map((item) => item.index);

  // Nearest outside: for the representative doc, find closest docs in other clusters
  const clusterSet = new Set(docIndices);
  const outsideDocs: { clusterId: number; docIndex: number; similarity: number }[] = [];
  current.assignments.forEach((assignedCluster, docIndex) => {
    if (clusterSet.has(docIndex) || assignedCluster < 0) {
      return;
    }
    const sim = dot(current.vectors[bestDocIndex], current.vectors[docIndex]);
    outsideDocs.push({
      clusterId: assignedCluster,
      docIndex,
      similarity: sim,
    });
  });
  outsideDocs.sort((a, b) => b.similarity - a.similarity);
  const nearestOutside = outsideDocs.slice(0, 5);

  const result: RationaleResult = {
    docIndex: bestDocIndex,
    clusterId: message.clusterId,
    cohesion,
    nearestInCluster,
    nearestOutside,
  };

  const response: RationaleResponse = {
    type: 'rationale',
    requestId: message.requestId,
    result,
  };
  ctx.postMessage(response);
};

/* ── Search handler ── */

const handleSearch = async (message: SearchMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const queryVec = await embedText(message.query, current.config);
  const scored: { docIndex: number; score: number }[] = [];

  for (let i = 0; i < current.vectors.length; i += 1) {
    scored.push({ docIndex: i, score: dot(queryVec, current.vectors[i]) });
  }

  scored.sort((a, b) => b.score - a.score);
  const topK = scored.slice(0, message.topK || 10);

  const results: SearchResult[] = topK.map((item) => {
    const doc = current.docs[item.docIndex];
    return {
      docIndex: item.docIndex,
      score: item.score,
      snippet: doc.text.slice(0, 150) + (doc.text.length > 150 ? '...' : ''),
      title: doc.title ?? doc.id,
    };
  });

  const response: SearchResponse = {
    type: 'search',
    requestId: message.requestId,
    result: results,
  };
  ctx.postMessage(response);
};

/* ── Summarise handler ── */

const handleSummarise = async (message: SummariseMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  let text: string;
  let referenceVec: ArrayLike<number>;
  let reference: 'document' | 'cluster';

  if (message.docIndex !== undefined) {
    const doc = current.docs[message.docIndex];
    if (!doc) {
      postError('Document not found');
      return;
    }
    text = doc.text;
    referenceVec = current.vectors[message.docIndex];
    reference = 'document';
  } else if (message.clusterId !== undefined) {
    const docIndices = current.clusterDocIndices[message.clusterId] ?? [];
    text = docIndices.map((i) => current.docs[i].text).join('. ');
    referenceVec = current.centroids[message.clusterId];
    reference = 'cluster';
  } else {
    postError('Specify docIndex or clusterId');
    return;
  }

  // Split into sentences
  const sentences = text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 10);

  if (sentences.length === 0) {
    const response: SummariseResponse = {
      type: 'summarise',
      requestId: message.requestId,
      result: { sentences: [], reference },
    };
    ctx.postMessage(response);
    return;
  }

  // Cap at 50 sentences for performance
  const capped = sentences.slice(0, 50);

  // Embed sentences in batch
  const embedder = await getEmbedder(current.config.embeddingModel, current.config.preferWebGPU);
  const maxChars = Math.max(200, MAX_LENGTH * 8);
  const sentenceVecs: Float32Array[] = [];

  for (let start = 0; start < capped.length; start += BATCH_SIZE) {
    const batch = capped.slice(start, start + BATCH_SIZE).map((s) => s.slice(0, maxChars));
    const output = await embedder(batch, {
      pooling: 'mean',
      normalize: true,
      truncation: true,
      max_length: MAX_LENGTH,
    });
    sentenceVecs.push(...tensorToVectors(output));
  }

  // Score each sentence by similarity to reference vector
  const scored = capped.map((sentence, i) => ({
    sentence,
    score: dot(sentenceVecs[i], referenceVec),
    originalIndex: i,
  }));

  scored.sort((a, b) => b.score - a.score);
  const topK = scored.slice(0, message.topK || 3);

  // Return in original order
  topK.sort((a, b) => a.originalIndex - b.originalIndex);

  const response: SummariseResponse = {
    type: 'summarise',
    requestId: message.requestId,
    result: {
      sentences: topK.map((s) => s.sentence),
      reference,
    },
  };
  ctx.postMessage(response);
};

/* ── Entity extraction handler ── */

const ENTITY_PATTERNS: { kind: Entity['kind']; regex: RegExp }[] = [
  { kind: 'date', regex: /\b\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}\b/g },
  { kind: 'date', regex: /\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?\b/gi },
  { kind: 'date', regex: /\b\d{4}[\/\-]\d{2}[\/\-]\d{2}\b/g },
  { kind: 'email', regex: /\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b/g },
  { kind: 'phone', regex: /(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}\b/g },
  { kind: 'money', regex: /(?:\$|USD|EUR|GBP|£|€)\s?\d[\d,]*(?:\.\d{2})?\b/gi },
  { kind: 'money', regex: /\b\d[\d,]*(?:\.\d{2})?\s?(?:USD|EUR|GBP|dollars?|pounds?|euros?)\b/gi },
  { kind: 'percentage', regex: /\b\d+(?:\.\d+)?%/g },
];

const handleEntities = (message: EntitiesMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const doc = current.docs[message.docIndex];
  if (!doc) {
    postError('Document not found');
    return;
  }

  const text = doc.text;
  const seen = new Set<string>();
  const entities: Entity[] = [];

  for (const pattern of ENTITY_PATTERNS) {
    const regex = new RegExp(pattern.regex.source, pattern.regex.flags);
    let match: RegExpExecArray | null;
    while ((match = regex.exec(text)) !== null) {
      const key = `${pattern.kind}:${match.index}:${match[0]}`;
      if (!seen.has(key)) {
        seen.add(key);
        entities.push({
          kind: pattern.kind,
          text: match[0],
          start: match.index,
        });
      }
    }
  }

  // Filter out phone patterns that are too short (likely false positives)
  const filtered = entities.filter((e) => {
    if (e.kind === 'phone') {
      const digits = e.text.replace(/\D/g, '');
      return digits.length >= 7;
    }
    return true;
  });

  filtered.sort((a, b) => a.start - b.start);

  const response: EntitiesResponse = {
    type: 'entities',
    requestId: message.requestId,
    result: { entities: filtered },
  };
  ctx.postMessage(response);
};

/* ── Compliance handler ── */

const handleCompliance = async (message: ComplianceMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const docIndices: number[] =
    message.scope === 'all'
      ? current.docs.map((_, i) => i)
      : current.clusterDocIndices[message.scope] ?? [];

  const ruleResults: ComplianceRuleResult[] = [];

  for (const rule of message.rules) {
    const docResults: ComplianceDocResult[] = [];
    const keywordMissIndices: number[] = [];

    // Pass 1: Keyword match (sync)
    for (const idx of docIndices) {
      const text = current.docs[idx].text.toLowerCase();
      const hasKeyword = rule.keywords.some((kw) =>
        text.includes(kw.toLowerCase())
      );
      if (hasKeyword) {
        docResults.push({ docIndex: idx, passed: true, matchType: 'keyword' });
      } else {
        keywordMissIndices.push(idx);
      }
    }

    // Pass 2: Semantic match for misses (async)
    if (keywordMissIndices.length > 0 && rule.keywords.length > 0) {
      const ruleEmbeddings = await embedTerms(rule.keywords, current.config);
      // Average rule keyword embeddings into a single rule vector
      const dims = current.vectors[0]?.length ?? 384;
      const ruleVec = new Float32Array(dims);
      let count = 0;
      ruleEmbeddings.forEach((vec) => {
        for (let d = 0; d < dims; d += 1) {
          ruleVec[d] += vec[d];
        }
        count += 1;
      });
      if (count > 0) {
        for (let d = 0; d < dims; d += 1) {
          ruleVec[d] /= count;
        }
        normalize(ruleVec);
      }

      for (const idx of keywordMissIndices) {
        const sim = dot(ruleVec, current.vectors[idx]);
        if (sim >= 0.55) {
          docResults.push({ docIndex: idx, passed: true, matchType: 'semantic' });
        } else {
          docResults.push({ docIndex: idx, passed: false, matchType: 'none' });
        }
      }
    } else {
      for (const idx of keywordMissIndices) {
        docResults.push({ docIndex: idx, passed: false, matchType: 'none' });
      }
    }

    ruleResults.push({ rule, docs: docResults });
  }

  const response: ComplianceResponse = {
    type: 'compliance',
    requestId: message.requestId,
    result: { rules: ruleResults },
  };
  ctx.postMessage(response);
};

/* ── Analytics handler ── */

const handleAnalytics = (message: AnalyticsMessage) => {
  const current = analysis;
  if (!current) {
    postError('Pipeline not ready');
    return;
  }

  const clusterCount = current.centroids.length;

  // Cluster cohesion: avg/median dot(docVec, centroid) per cluster
  const cohesion: ClusterCohesion[] = [];
  for (let c = 0; c < clusterCount; c += 1) {
    const docIndices = current.clusterDocIndices[c] ?? [];
    const centroid = current.centroids[c];
    if (!centroid || docIndices.length === 0) {
      cohesion.push({ clusterId: c, avg: 0, median: 0 });
      continue;
    }
    const sims = docIndices.map((i) => dot(current.vectors[i], centroid));
    sims.sort((a, b) => a - b);
    const avg = sims.reduce((s, v) => s + v, 0) / sims.length;
    const mid = Math.floor(sims.length / 2);
    const median =
      sims.length % 2 === 0
        ? (sims[mid - 1] + sims[mid]) / 2
        : sims[mid];
    cohesion.push({ clusterId: c, avg, median });
  }

  // Inter-cluster similarity: centroid pairwise dot products
  const interCluster: ClusterPairSimilarity[] = [];
  for (let i = 0; i < clusterCount; i += 1) {
    for (let j = i + 1; j < clusterCount; j += 1) {
      interCluster.push({
        clusterA: i,
        clusterB: j,
        similarity: dot(current.centroids[i], current.centroids[j]),
      });
    }
  }
  interCluster.sort((a, b) => b.similarity - a.similarity);

  // Temporal bucketing: parse doc.meta.date -> quarterly buckets
  const temporal: TemporalBucket[] = [];
  const bucketMap = new Map<string, Record<number, number>>();

  for (let i = 0; i < current.docs.length; i += 1) {
    const dateStr = current.docs[i].meta?.date;
    if (typeof dateStr !== 'string') continue;
    const parsed = new Date(dateStr);
    if (isNaN(parsed.getTime())) continue;
    const year = parsed.getFullYear();
    const quarter = Math.floor(parsed.getMonth() / 3) + 1;
    const label = `${year} Q${quarter}`;
    const clusterId = current.assignments[i];
    if (clusterId < 0) continue;

    if (!bucketMap.has(label)) {
      bucketMap.set(label, {});
    }
    const bucket = bucketMap.get(label)!;
    bucket[clusterId] = (bucket[clusterId] ?? 0) + 1;
  }

  const sortedLabels = Array.from(bucketMap.keys()).sort();
  for (const label of sortedLabels) {
    temporal.push({ label, counts: bucketMap.get(label)! });
  }

  // Keyword overlap: shared top-10 terms between cluster pairs
  const keywordOverlap: KeywordOverlap[] = [];
  // Build top-10 keywords per cluster from the label state
  const ctfidfScores = computeCtfidfScores(
    current.clusterDocIndices,
    current.docLabelMaps,
    current.labelVocab.length
  );
  const clusterTopTerms: string[][] = ctfidfScores.map((scores) => {
    const indexed = scores.map((score, idx) => ({ score, idx }));
    indexed.sort((a, b) => b.score - a.score);
    return indexed.slice(0, 10).map((item) => current.labelVocab[item.idx]);
  });

  for (let i = 0; i < clusterCount; i += 1) {
    const setA = new Set(clusterTopTerms[i]);
    for (let j = i + 1; j < clusterCount; j += 1) {
      const shared = clusterTopTerms[j].filter((t) => setA.has(t));
      if (shared.length > 0) {
        keywordOverlap.push({ clusterA: i, clusterB: j, shared });
      }
    }
  }

  const response: AnalyticsResponse = {
    type: 'analytics',
    requestId: message.requestId,
    result: { cohesion, interCluster, temporal, keywordOverlap },
  };
  ctx.postMessage(response);
};

/* ── onmessage dispatcher ── */

ctx.onmessage = (event: MessageEvent<IncomingMessage>) => {
  const message = event.data;

  if (message.type === 'capabilities') {
    const response: CapabilitiesResponse = {
      type: 'capabilities',
      webgpuSupported: supportsWebGPU(),
    };
    ctx.postMessage(response);
    return;
  }

  if (message.type === 'ocr') {
    void handleOcr(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'OCR failed');
    });
    return;
  }

  if (message.type === 'run') {
    void runPipeline(message.docs, message.options).catch((err) => {
      postError(err instanceof Error ? err.message : 'Pipeline failed');
    });
    return;
  }

  if (message.type === 'evidence') {
    handleEvidence(message);
    return;
  }

  if (message.type === 'assign') {
    void handleAssign(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Assign failed');
    });
    return;
  }

  if (message.type === 'relabel') {
    void handleRelabel(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Relabel failed');
    });
    return;
  }

  if (message.type === 'merge') {
    void handleMerge(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Merge failed');
    });
    return;
  }

  if (message.type === 'split') {
    void handleSplit(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Split failed');
    });
    return;
  }

  if (message.type === 'rationale') {
    handleRationale(message);
    return;
  }

  if (message.type === 'search') {
    void handleSearch(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Search failed');
    });
    return;
  }

  if (message.type === 'summarise') {
    void handleSummarise(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Summarise failed');
    });
    return;
  }

  if (message.type === 'entities') {
    handleEntities(message);
    return;
  }

  if (message.type === 'compliance') {
    void handleCompliance(message).catch((err) => {
      postError(err instanceof Error ? err.message : 'Compliance failed');
    });
    return;
  }

  if (message.type === 'analytics') {
    handleAnalytics(message);
  }
};
