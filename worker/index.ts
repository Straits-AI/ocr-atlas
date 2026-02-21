interface Env {
  ASSETS: Fetcher;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    // For the root path and HTML paths, serve via ASSETS with COOP/COEP headers
    const isHtml =
      url.pathname === '/' ||
      url.pathname.endsWith('.html');

    if (isHtml) {
      const assetUrl = url.pathname === '/' ? '/index.html' : url.pathname;
      const response = await env.ASSETS.fetch(
        new Request(new URL(assetUrl, request.url), request),
      );
      const headers = new Headers(response.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    }

    // All other requests: serve directly from static assets
    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<Env>;
