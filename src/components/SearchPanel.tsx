import { useState, useCallback } from 'react';
import type { SearchResult } from '../types';

type SearchPanelProps = {
  onSearch: (query: string, topK: number) => Promise<SearchResult[]>;
  onSelectDoc: (docIndex: number) => void;
};

export default function SearchPanel({ onSearch, onSelectDoc }: SearchPanelProps) {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<SearchResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [searched, setSearched] = useState(false);

  const handleSearch = useCallback(async () => {
    const trimmed = query.trim();
    if (!trimmed) return;
    setLoading(true);
    try {
      const res = await onSearch(trimmed, 10);
      setResults(res);
      setSearched(true);
    } finally {
      setLoading(false);
    }
  }, [query, onSearch]);

  return (
    <div className="panel">
      <h2>Semantic Search</h2>
      <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') void handleSearch();
          }}
          placeholder="Search documents..."
          style={{
            flex: 1,
            padding: '8px 12px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--line)',
            background: 'var(--panel-solid)',
            color: 'var(--text)',
            fontSize: 13,
            fontFamily: 'var(--font-body)',
            outline: 'none',
          }}
        />
        <button
          type="button"
          onClick={() => void handleSearch()}
          disabled={loading || !query.trim()}
          style={{
            padding: '8px 16px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--accent)',
            background: 'var(--accent)',
            color: '#fff',
            fontSize: 13,
            fontFamily: 'var(--font-body)',
            fontWeight: 600,
            cursor: loading ? 'wait' : 'pointer',
            opacity: loading || !query.trim() ? 0.6 : 1,
          }}
        >
          {loading ? 'Searching...' : 'Search'}
        </button>
      </div>

      {results.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 300, overflowY: 'auto' }}>
          {results.map((r) => (
            <div
              key={r.docIndex}
              onClick={() => onSelectDoc(r.docIndex)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter') onSelectDoc(r.docIndex);
              }}
              style={{
                padding: '10px 14px',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--line)',
                background: 'var(--panel-solid)',
                cursor: 'pointer',
                transition: 'border-color 0.15s',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <span style={{ fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-body)', color: 'var(--text)' }}>
                  {r.title}
                </span>
                <span
                  style={{
                    fontSize: 12,
                    fontFamily: 'var(--font-mono)',
                    fontWeight: 600,
                    color: r.score > 0.7 ? 'var(--accent-2)' : r.score > 0.4 ? '#ca8a04' : 'var(--text-muted)',
                  }}
                >
                  {Math.round(r.score * 100)}%
                </span>
              </div>
              <p style={{ fontSize: 12, color: 'var(--text-muted)', fontFamily: 'var(--font-body)', lineHeight: 1.5, margin: 0 }}>
                {r.snippet}
              </p>
            </div>
          ))}
        </div>
      )}

      {searched && results.length === 0 && !loading && (
        <p style={{ fontSize: 13, color: 'var(--text-muted)', fontFamily: 'var(--font-body)', textAlign: 'center' }}>
          No results found.
        </p>
      )}
    </div>
  );
}
