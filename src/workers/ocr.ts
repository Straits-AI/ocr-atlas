// Dynamic import using direct URL to bypass Vite's worker bundler.
// The Vite plugin in vite.config.ts serves /ort.wasm.min.mjs and WASM files
// directly from node_modules/onnxruntime-web/dist/.
// The /* @vite-ignore */ comment prevents Vite from bundling this import,
// which would break ONNX Runtime's internal dynamic WASM loading.
type OrtModule = typeof import('onnxruntime-web');
let ortModule: OrtModule | null = null;

const getOrt = async (): Promise<OrtModule> => {
  if (ortModule) return ortModule;
  console.log('[OCR] Loading ONNX Runtime...');
  // Use full URL because Vite may serve the worker as a blob URL,
  // and ES module resolution in blob workers can't resolve bare paths.
  const origin = self.location.origin;
  ortModule = await import(/* @vite-ignore */ `${origin}/ort.wasm.min.mjs`) as OrtModule;
  ortModule!.env.wasm.wasmPaths = `${origin}/`;
  ortModule!.env.wasm.numThreads = 1;
  ortModule!.env.logLevel = 'warning';
  console.log('[OCR] ONNX Runtime loaded');
  return ortModule!;
};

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

let detSession: import('onnxruntime-web').InferenceSession | null = null;
let recSession: import('onnxruntime-web').InferenceSession | null = null;
let dictionary: string[] = [];

// Use full URLs because the worker may run from a blob URL (production blob wrapper),
// where absolute paths like '/models/...' can't be resolved by fetch().
const ORIGIN = self.location.origin;
const DET_MODEL_PATH = `${ORIGIN}/models/ppocr-v4/ch_PP-OCRv4_det_infer.onnx`;
const REC_MODEL_PATH = `${ORIGIN}/models/ppocr-v4/ch_PP-OCRv4_rec_infer.onnx`;
const DICT_PATH = `${ORIGIN}/models/ppocr-v4/ppocr_keys_v1.txt`;

// ── Helpers ──

const fetchAsArrayBuffer = async (url: string): Promise<ArrayBuffer> => {
  console.log(`[OCR] Fetching ${url}...`);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch ${url}: ${response.status}`);
  const buffer = await response.arrayBuffer();
  console.log(`[OCR] Fetched ${url} (${(buffer.byteLength / 1024 / 1024).toFixed(1)} MB)`);
  return buffer;
};

// ── Initialization ──

export const initOcr = async (useWebGPU: boolean): Promise<void> => {
  if (detSession && recSession) return;

  console.log('[OCR] initOcr called, useWebGPU:', useWebGPU);

  const ort = await getOrt();

  const eps: import('onnxruntime-web').InferenceSession.ExecutionProviderConfig[] = useWebGPU
    ? ['webgpu', 'wasm']
    : ['wasm'];

  const sessionOptions: import('onnxruntime-web').InferenceSession.SessionOptions = {
    executionProviders: eps,
  };

  // Fetch models as ArrayBuffers (avoids ONNX Runtime internal fetch issues in Workers)
  console.log('[OCR] Fetching model files...');
  const [detBuffer, recBuffer, dictText] = await Promise.all([
    fetchAsArrayBuffer(DET_MODEL_PATH),
    fetchAsArrayBuffer(REC_MODEL_PATH),
    fetch(DICT_PATH).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch dictionary: ${r.status}`);
      return r.text();
    }),
  ]);
  console.log('[OCR] All model files fetched, creating ONNX sessions...');

  // Create sessions from ArrayBuffers (more reliable in Worker context)
  const [det, rec] = await Promise.all([
    ort.InferenceSession.create(detBuffer, sessionOptions).then(s => {
      console.log('[OCR] Detection session created');
      return s;
    }),
    ort.InferenceSession.create(recBuffer, sessionOptions).then(s => {
      console.log('[OCR] Recognition session created');
      return s;
    }),
  ]);
  console.log('[OCR] All ONNX sessions ready');

  detSession = det;
  recSession = rec;
  // Dictionary: one character per line, prepend blank for CTC
  dictionary = ['', ...dictText.split('\n').filter((l) => l.length > 0), ' '];
  console.log('[OCR] Dictionary loaded, entries:', dictionary.length);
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

const preprocessForDetection = async (
  imageData: ImageData
): Promise<{ tensor: import('onnxruntime-web').Tensor; resizedW: number; resizedH: number }> => {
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

  // Suppress unused-variable warning for `data` from destructuring
  void data;

  const ort = await getOrt();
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
): OcrRegion['bbox'][] => {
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
  const boxes: OcrRegion['bbox'][] = [];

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
  box: OcrRegion['bbox']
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
  const { tensor: detInput, resizedW, resizedH } = await preprocessForDetection(imageData);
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
    const ort = await getOrt();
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
        bbox: box,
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
