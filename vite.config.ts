import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';

// Custom plugin to serve ONNX Runtime files without Vite's import transform.
// Vite refuses to serve files from public/ as ES modules (?import fails),
// and Vite's worker bundler breaks ONNX Runtime's dynamic WASM loading.
// This middleware serves the main ORT module, .mjs glue, and .wasm binaries
// directly from node_modules so they can be loaded via /* @vite-ignore */ imports.
function onnxruntimeWasmPlugin() {
  const onnxDistDir = path.resolve(
    __dirname,
    'node_modules/onnxruntime-web/dist',
  );

  // Files to serve directly from onnxruntime-web/dist
  const ORT_FILE_PREFIXES = [
    '/ort-wasm-simd-threaded',  // WASM glue (.mjs) and binary (.wasm)
    '/ort.wasm.min.mjs',        // Main ORT module (non-bundle, uses external WASM)
  ];

  return {
    name: 'onnxruntime-wasm-serve',
    configureServer(server: any) {
      server.middlewares.use((req: any, res: any, next: any) => {
        const cleanUrl = req.url?.split('?')[0];
        const shouldServe = ORT_FILE_PREFIXES.some((prefix) =>
          cleanUrl?.startsWith(prefix)
        );
        if (shouldServe) {
          const fileName = cleanUrl!.substring(1); // strip leading /
          const filePath = path.join(onnxDistDir, fileName);
          if (fs.existsSync(filePath)) {
            const content = fs.readFileSync(filePath);
            const ext = path.extname(fileName);
            res.setHeader(
              'Content-Type',
              ext === '.wasm'
                ? 'application/wasm'
                : 'application/javascript',
            );
            res.setHeader('Cache-Control', 'public, max-age=3600');
            res.end(content);
            return;
          }
        }
        next();
      });
    },
  };
}

// Post-build plugin: wraps `new Worker(new URL(...), { type: "module" })` with a
// blob-URL wrapper. Direct module workers fail on some CDNs (e.g. Cloudflare Workers)
// because the host doesn't serve assets with the headers/MIME required for module workers.
// A blob wrapper that dynamically imports the bundled worker module works everywhere.
function workerBlobWrapperPlugin() {
  return {
    name: 'worker-blob-wrapper',
    apply: 'build' as const,
    generateBundle(_: unknown, bundle: Record<string, { type: string; code?: string }>) {
      for (const chunk of Object.values(bundle)) {
        if (chunk.type === 'chunk' && chunk.code) {
          chunk.code = chunk.code.replace(
            /new Worker\(new URL\("([^"]+)",\s*import\.meta\.url\),\s*\{\s*type:\s*"module"\s*\}\)/g,
            (_match: string, workerPath: string) => {
              // Replace with blob wrapper that imports the bundled worker module
              return `(()=>{const u=new URL("${workerPath}",import.meta.url).href;` +
                `const b=new Blob(["import "+JSON.stringify(u)+";"],{type:"application/javascript"});` +
                `return new Worker(URL.createObjectURL(b),{type:"module"})})()`;
            },
          );
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), onnxruntimeWasmPlugin(), workerBlobWrapperPlugin()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  worker: {
    format: 'es',
  },
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
});
