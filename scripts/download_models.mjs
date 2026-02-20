import { mkdirSync, createWriteStream, existsSync } from 'fs';
import { join } from 'path';
import { get } from 'https';
import { get as httpGet } from 'http';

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
    url: 'https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/ppocr/utils/ppocr_keys_v1.txt',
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
      const parsedUrl = new URL(targetUrl);
      const getter = parsedUrl.protocol === 'https:' ? get : httpGet;
      getter(targetUrl, (res) => {
        if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
          let redirectUrl = res.headers.location;
          // Handle relative redirects
          if (redirectUrl.startsWith('/')) {
            redirectUrl = `${parsedUrl.protocol}//${parsedUrl.host}${redirectUrl}`;
          }
          return request(redirectUrl);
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
