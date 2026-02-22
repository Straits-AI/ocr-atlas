import Papa from 'papaparse';
import { getDocument, GlobalWorkerOptions } from 'pdfjs-dist';
import type { DocumentRecord, PreprocessOptions } from '../types';

// Use bundled worker for pdf.js (Vite will handle the import)
GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url,
).toString();

const TEXT_FIELD_CANDIDATES = [
  'text',
  'content',
  'body',
  'message',
  'description',
  'details',
  'summary',
  'note',
  'ticket',
];

const TITLE_FIELD_CANDIDATES = [
  'title',
  'subject',
  'headline',
  'name',
  'topic',
];

const ENGLISH_MARKERS = ['the', 'and', 'of', 'to', 'in', 'for', 'with'];

const normalizeWhitespace = (value: string) => value.replace(/\s+/g, ' ').trim();

const safeString = (value: unknown) => (typeof value === 'string' ? value : undefined);

const pickField = (row: Record<string, unknown>, candidates: string[]) => {
  for (const candidate of candidates) {
    const value = safeString(row[candidate]);
    if (value && value.trim()) {
      return value.trim();
    }
  }
  return undefined;
};

const findLongestStringField = (row: Record<string, unknown>) => {
  let longest = '';
  for (const value of Object.values(row)) {
    if (typeof value === 'string' && value.trim().length > longest.length) {
      longest = value.trim();
    }
  }
  return longest || undefined;
};

export const buildId = (prefix: string, index: number, explicit?: string | number): string => {
  if (explicit !== undefined && explicit !== null && String(explicit).trim()) {
    return String(explicit).trim();
  }
  return `${prefix}-${index + 1}-${Math.random().toString(36).slice(2, 8)}`;
};

export const toDocumentFromObject = (
  obj: Record<string, unknown>,
  prefix: string,
  index: number
): DocumentRecord | null => {
  const textCandidate =
    pickField(obj, TEXT_FIELD_CANDIDATES) || findLongestStringField(obj);
  if (!textCandidate) {
    return null;
  }
  const titleCandidate = pickField(obj, TITLE_FIELD_CANDIDATES);
  const sourceCandidate = safeString(obj.source) || safeString(obj.origin);
  const idCandidate = obj.id ?? obj.uid ?? obj.key;

  return {
    id: buildId(prefix, index, idCandidate as string | number | undefined),
    title: titleCandidate,
    text: normalizeWhitespace(textCandidate),
    source: sourceCandidate,
  };
};

const toDocumentFromText = (value: string, index: number, prefix: string): DocumentRecord => ({
  id: buildId(prefix, index),
  text: normalizeWhitespace(value),
});

const parseArrayPayload = (payload: unknown[], prefix: string) => {
  const documents: DocumentRecord[] = [];
  payload.forEach((item, index) => {
    if (typeof item === 'string') {
      const normalized = normalizeWhitespace(item);
      if (normalized) {
        documents.push(toDocumentFromText(normalized, index, prefix));
      }
      return;
    }
    if (typeof item === 'object' && item !== null) {
      const doc = toDocumentFromObject(item as Record<string, unknown>, prefix, index);
      if (doc) {
        documents.push(doc);
      }
    }
  });
  return documents;
};

export const parseJsonl = (text: string): DocumentRecord[] => {
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const documents: DocumentRecord[] = [];
  lines.forEach((line, index) => {
    try {
      const payload = JSON.parse(line);
      if (typeof payload === 'string') {
        documents.push(toDocumentFromText(payload, index, 'jsonl'));
        return;
      }
      if (typeof payload === 'object' && payload !== null) {
        const doc = toDocumentFromObject(payload as Record<string, unknown>, 'jsonl', index);
        if (doc) {
          documents.push(doc);
        }
      }
    } catch {
      // Ignore malformed JSONL lines.
    }
  });
  return documents;
};

export const parseJson = (text: string): DocumentRecord[] => {
  try {
    const payload = JSON.parse(text) as unknown;
    if (Array.isArray(payload)) {
      return parseArrayPayload(payload, 'json');
    }
    if (typeof payload === 'object' && payload !== null) {
      const container = payload as Record<string, unknown>;
      const list =
        (container.documents as unknown[]) ||
        (container.docs as unknown[]) ||
        (container.items as unknown[]) ||
        (container.records as unknown[]);
      if (Array.isArray(list)) {
        return parseArrayPayload(list, 'json');
      }
      const textValue = safeString(container.text) || safeString(container.content);
      if (textValue) {
        return [toDocumentFromText(textValue, 0, 'json')];
      }
    }
  } catch {
    return [];
  }
  return [];
};

export const parseCsv = (text: string): DocumentRecord[] => {
  const parsed = Papa.parse<Record<string, unknown>>(text, {
    header: true,
    skipEmptyLines: true,
  });

  if (parsed.errors.length) {
    // Keep parsing errors silent for now; fall back to partial data.
  }

  const rows = parsed.data.filter((row) => Object.keys(row).length > 0);
  return rows
    .map((row, index) => toDocumentFromObject(row, 'csv', index))
    .filter((doc): doc is DocumentRecord => Boolean(doc));
};

export const parsePlainText = (text: string, prefix: string = 'text'): DocumentRecord[] => {
  const blocks = text
    .split(/\n\s*\n/)
    .map((block) => block.trim())
    .filter(Boolean);

  if (blocks.length <= 1) {
    const normalized = normalizeWhitespace(text);
    return normalized ? [toDocumentFromText(normalized, 0, prefix)] : [];
  }

  return blocks.map((block, index) => toDocumentFromText(block, index, prefix));
};

/** Minimum extracted text length to consider a PDF page as "has text". */
const PDF_TEXT_THRESHOLD = 50;

export type PdfOcrBlob = { id: string; blob: Blob; name: string };

export type ParseFileResult = {
  docs: DocumentRecord[];
  ocrBlobs: PdfOcrBlob[];
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const renderPageToBlob = async (page: any): Promise<Blob> => {
  const viewport = page.getViewport({ scale: 2.0 });
  const canvas = document.createElement('canvas');
  canvas.width = viewport.width;
  canvas.height = viewport.height;
  const ctx = canvas.getContext('2d')!;
  await page.render({ canvasContext: ctx, viewport }).promise;
  return new Promise<Blob>((resolve) =>
    canvas.toBlob((b) => resolve(b!), 'image/png'),
  );
};

export const parsePdf = async (file: File): Promise<ParseFileResult> => {
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await getDocument({ data: arrayBuffer }).promise;
  const textPages: string[] = [];
  const ocrBlobs: PdfOcrBlob[] = [];
  const pdfName = file.name.replace(/\.pdf$/i, '');

  for (let i = 1; i <= pdf.numPages; i += 1) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const text = content.items
      .map((item) => ('str' in item ? item.str : ''))
      .join(' ')
      .trim();

    if (text.length >= PDF_TEXT_THRESHOLD) {
      textPages.push(text);
    } else {
      // Page has little/no embedded text — render to image for OCR
      const blob = await renderPageToBlob(page);
      ocrBlobs.push({
        id: `pdf-${pdfName}-p${i}`,
        blob,
        name: `${pdfName} (page ${i})`,
      });
    }
  }

  const docs: DocumentRecord[] = [];
  if (textPages.length > 0) {
    const fullText = textPages.join('\n\n');
    docs.push({
      id: buildId('pdf', 0),
      title: pdfName,
      text: normalizeWhitespace(fullText),
      source: 'file',
      meta: { pages: pdf.numPages, textPages: textPages.length, format: 'pdf' },
    });
  }

  return { docs, ocrBlobs };
};

export const parseFile = async (file: File): Promise<ParseFileResult> => {
  const name = file.name.toLowerCase();

  if (name.endsWith('.pdf')) {
    return parsePdf(file);
  }

  const text = await file.text();
  let docs: DocumentRecord[];

  if (name.endsWith('.jsonl') || name.endsWith('.ndjson')) {
    docs = parseJsonl(text);
  } else if (name.endsWith('.json')) {
    const jsonDocs = parseJson(text);
    docs = jsonDocs.length ? jsonDocs : parseJsonl(text);
  } else if (name.endsWith('.csv')) {
    docs = parseCsv(text);
  } else {
    docs = parsePlainText(text, 'text');
  }

  return { docs, ocrBlobs: [] };
};

export const parsePastedText = (value: string): DocumentRecord[] => parsePlainText(value, 'paste');

const normalizeKey = (value: string) =>
  normalizeWhitespace(value).toLowerCase();

const chunkDocument = (doc: DocumentRecord, options: PreprocessOptions) => {
  const { chunkSize, chunkOverlap } = options;
  const text = doc.text;
  if (text.length <= chunkSize) {
    return [doc];
  }

  const chunks: { start: number; end: number }[] = [];
  let start = 0;

  while (start < text.length) {
    let end = Math.min(start + chunkSize, text.length);
    if (end < text.length) {
      const slice = text.slice(start, end);
      const lastSpace = slice.lastIndexOf(' ');
      if (lastSpace > slice.length * 0.6) {
        end = start + lastSpace;
      }
    }
    chunks.push({ start, end });
    if (end >= text.length) {
      break;
    }
    start = Math.max(end - chunkOverlap, start + 1);
  }

  const chunkCount = chunks.length;
  return chunks.map(({ start: chunkStart, end: chunkEnd }, index) => ({
    ...doc,
    id: `${doc.id}-chunk-${index + 1}`,
    text: normalizeWhitespace(text.slice(chunkStart, chunkEnd)),
    meta: {
      ...(doc.meta ?? {}),
      chunkIndex: index + 1,
      chunkCount,
    },
  }));
};

export const applyPreprocessing = (
  docs: DocumentRecord[],
  opts: PreprocessOptions
): DocumentRecord[] => {
  let next = [...docs];

  if (opts.dedupe) {
    const seen = new Set<string>();
    next = next.filter((doc) => {
      const key = normalizeKey(doc.text);
      if (!key || seen.has(key)) {
        return false;
      }
      seen.add(key);
      return true;
    });
  }

  if (opts.chunking) {
    next = next.flatMap((doc) => chunkDocument(doc, opts));
  }

  return next;
};

export const detectLanguage = (docs: DocumentRecord[]): string => {
  if (!docs.length) {
    return 'Unknown';
  }

  const sample = docs.slice(0, 20).map((doc) => doc.text.toLowerCase());
  let markerHits = 0;
  let markerTotal = 0;

  sample.forEach((text) => {
    ENGLISH_MARKERS.forEach((marker) => {
      markerTotal += 1;
      if (text.includes(` ${marker} `)) {
        markerHits += 1;
      }
    });
  });

  const ratio = markerTotal ? markerHits / markerTotal : 0;
  if (ratio > 0.18) {
    return 'English (heuristic)';
  }

  return 'Unknown or mixed';
};
