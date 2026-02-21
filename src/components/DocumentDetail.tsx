import { useState, useCallback } from 'react';
import type { DocumentRecord, Entity, ImageRecord, OcrResult, SummariseResult } from '../types';

type DocumentDetailProps = {
  doc: DocumentRecord;
  image?: ImageRecord;
  ocrResult?: OcrResult;
  onSummarise?: (docIndex: number) => Promise<SummariseResult>;
  onExtractEntities?: (docIndex: number) => Promise<Entity[]>;
  docIndex?: number;
};

function getSourceLabel(source?: string): string {
  if (!source) return 'Unknown';
  switch (source) {
    case 'ocr':
      return 'OCR';
    case 'file':
      return 'File';
    case 'paste':
      return 'Paste';
    default:
      return source.charAt(0).toUpperCase() + source.slice(1);
  }
}

function getSourceBadgeColor(source?: string): string {
  switch (source) {
    case 'ocr':
      return 'var(--accent)';
    case 'file':
      return 'var(--accent-2)';
    case 'paste':
      return '#6366f1';
    default:
      return 'var(--text-muted)';
  }
}

const ENTITY_COLORS: Record<string, string> = {
  date: '#6366f1',
  email: '#0ea5e9',
  phone: '#8b5cf6',
  money: '#22c55e',
  percentage: '#f59e0b',
};

export default function DocumentDetail({
  doc,
  image,
  ocrResult,
  onSummarise,
  onExtractEntities,
  docIndex,
}: DocumentDetailProps) {
  const [summary, setSummary] = useState<SummariseResult | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [entities, setEntities] = useState<Entity[] | null>(null);
  const [entitiesLoading, setEntitiesLoading] = useState(false);

  const handleSummarise = useCallback(async () => {
    if (!onSummarise || docIndex === undefined) return;
    setSummaryLoading(true);
    try {
      const res = await onSummarise(docIndex);
      setSummary(res);
    } finally {
      setSummaryLoading(false);
    }
  }, [onSummarise, docIndex]);

  const handleExtractEntities = useCallback(async () => {
    if (!onExtractEntities || docIndex === undefined) return;
    setEntitiesLoading(true);
    try {
      const res = await onExtractEntities(docIndex);
      setEntities(res);
    } finally {
      setEntitiesLoading(false);
    }
  }, [onExtractEntities, docIndex]);
  const isOcr = doc.source === 'ocr' && image && ocrResult;

  const badgeStyle: React.CSSProperties = {
    display: 'inline-block',
    padding: '2px 10px',
    borderRadius: 'var(--radius-sm)',
    background: getSourceBadgeColor(doc.source),
    color: '#ffffff',
    fontSize: 12,
    fontWeight: 600,
    fontFamily: "var(--font-body)",
    letterSpacing: '0.02em',
  };

  const sectionTitleStyle: React.CSSProperties = {
    fontSize: 11,
    textTransform: 'uppercase',
    letterSpacing: '0.06em',
    color: 'var(--text-muted)',
    fontFamily: "var(--font-body)",
    marginBottom: 8,
    marginTop: 16,
  };

  const statRowStyle: React.CSSProperties = {
    display: 'flex',
    gap: 20,
    fontSize: 13,
    color: 'var(--text-muted)',
    fontFamily: "var(--font-body)",
    marginBottom: 8,
  };

  const textBlockStyle: React.CSSProperties = {
    fontSize: 13,
    fontFamily: "var(--font-body)",
    color: 'var(--text)',
    lineHeight: 1.7,
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
    padding: 14,
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--line)',
    background: 'var(--panel-solid)',
    maxHeight: 400,
    overflowY: 'auto',
  };

  const regionCardStyle: React.CSSProperties = {
    padding: '8px 12px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--line)',
    background: 'var(--panel-solid)',
    fontSize: 13,
    fontFamily: "var(--font-body)",
  };

  // Compute OCR stats
  let avgConfidence = 0;
  if (ocrResult && ocrResult.regions.length > 0) {
    avgConfidence =
      ocrResult.regions.reduce((sum, r) => sum + r.confidence, 0) /
      ocrResult.regions.length;
  }

  return (
    <div className="panel">
      <h2>Document Detail</h2>

      {/* Header: title + source badge */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          marginBottom: 12,
        }}
      >
        <span
          style={{
            fontSize: 18,
            fontWeight: 600,
            fontFamily: "var(--font-display)",
            color: 'var(--text)',
          }}
        >
          {doc.title ?? doc.id}
        </span>
        <span style={badgeStyle}>{getSourceLabel(doc.source)}</span>
      </div>

      {/* OCR document */}
      {isOcr ? (
        <>
          {/* Side by side: thumbnail + extracted text */}
          <div
            style={{
              display: 'flex',
              gap: 16,
              marginBottom: 12,
              flexWrap: 'wrap',
            }}
          >
            {/* Thumbnail */}
            <div
              style={{
                flex: '0 0 auto',
                maxWidth: 280,
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--line)',
                overflow: 'hidden',
              }}
            >
              <img
                src={image.thumbnail}
                alt={doc.title ?? doc.id}
                style={{
                  display: 'block',
                  width: '100%',
                  height: 'auto',
                }}
              />
            </div>

            {/* Extracted text */}
            <div style={{ flex: 1, minWidth: 200 }}>
              <div style={sectionTitleStyle}>Extracted Text</div>
              <div style={textBlockStyle}>{ocrResult.fullText}</div>
            </div>
          </div>

          {/* OCR stats */}
          <div style={sectionTitleStyle}>OCR Statistics</div>
          <div style={statRowStyle}>
            <span>
              <strong style={{ color: 'var(--text)' }}>
                {ocrResult.regions.length}
              </strong>{' '}
              regions
            </span>
            <span>
              <strong style={{ color: 'var(--text)' }}>
                {ocrResult.elapsed.toFixed(0)}
              </strong>{' '}
              ms elapsed
            </span>
            <span>
              <strong style={{ color: 'var(--text)' }}>
                {(avgConfidence * 100).toFixed(1)}%
              </strong>{' '}
              avg confidence
            </span>
          </div>

          {/* OCR regions list */}
          <div style={sectionTitleStyle}>OCR Regions</div>
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 6,
              maxHeight: 300,
              overflowY: 'auto',
            }}
          >
            {ocrResult.regions.map((region, i) => (
              <div key={i} style={regionCardStyle}>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 8,
                  }}
                >
                  <span
                    style={{
                      color: 'var(--text)',
                      flex: 1,
                      wordBreak: 'break-word',
                    }}
                  >
                    {region.text}
                  </span>
                  <span
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: 12,
                      color:
                        region.confidence > 0.9
                          ? 'var(--accent-2)'
                          : region.confidence >= 0.7
                            ? '#ca8a04'
                            : '#dc2626',
                      fontWeight: 600,
                      flexShrink: 0,
                    }}
                  >
                    {(region.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
          </div>
        </>
      ) : (
        /* Text document */
        <>
          <div style={sectionTitleStyle}>Full Text</div>
          <div style={textBlockStyle}>{doc.text}</div>

          {/* Metadata */}
          {doc.meta && Object.keys(doc.meta).length > 0 && (
            <>
              <div style={sectionTitleStyle}>Metadata</div>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'auto 1fr',
                  gap: '4px 16px',
                  fontSize: 13,
                  fontFamily: "var(--font-body)",
                }}
              >
                {Object.entries(doc.meta).map(([key, value]) => (
                  <div key={key} style={{ display: 'contents' }}>
                    <span
                      style={{
                        color: 'var(--text-muted)',
                        fontWeight: 500,
                      }}
                    >
                      {key}
                    </span>
                    <span
                      style={{
                        color: 'var(--text)',
                        fontFamily: "var(--font-mono)",
                      }}
                    >
                      {String(value)}
                    </span>
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      )}

      {/* Intelligence actions */}
      {(onSummarise || onExtractEntities) && (
        <>
          <div style={sectionTitleStyle}>Intelligence</div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
            {onSummarise && (
              <button
                type="button"
                onClick={() => void handleSummarise()}
                disabled={summaryLoading}
                style={{
                  padding: '6px 14px',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--line)',
                  background: 'var(--panel-solid)',
                  color: 'var(--text)',
                  fontSize: 13,
                  fontFamily: 'var(--font-body)',
                  fontWeight: 500,
                  cursor: summaryLoading ? 'wait' : 'pointer',
                }}
              >
                {summaryLoading ? 'Summarising...' : 'Summarise'}
              </button>
            )}
            {onExtractEntities && (
              <button
                type="button"
                onClick={() => void handleExtractEntities()}
                disabled={entitiesLoading}
                style={{
                  padding: '6px 14px',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--line)',
                  background: 'var(--panel-solid)',
                  color: 'var(--text)',
                  fontSize: 13,
                  fontFamily: 'var(--font-body)',
                  fontWeight: 500,
                  cursor: entitiesLoading ? 'wait' : 'pointer',
                }}
              >
                {entitiesLoading ? 'Extracting...' : 'Extract Entities'}
              </button>
            )}
          </div>

          {/* Summary output */}
          {summary && summary.sentences.length > 0 && (
            <div
              style={{
                padding: '12px 16px',
                borderRadius: 'var(--radius-sm)',
                borderLeft: '3px solid var(--accent)',
                background: 'var(--panel-solid)',
                marginBottom: 12,
              }}
            >
              <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--text-muted)', marginBottom: 6, fontFamily: 'var(--font-body)' }}>
                Key Sentences
              </div>
              {summary.sentences.map((s, i) => (
                <p
                  key={i}
                  style={{
                    fontSize: 13,
                    fontFamily: 'var(--font-body)',
                    color: 'var(--text)',
                    lineHeight: 1.6,
                    margin: i < summary.sentences.length - 1 ? '0 0 8px' : 0,
                  }}
                >
                  {s}
                </p>
              ))}
            </div>
          )}

          {/* Entities output */}
          {entities && entities.length > 0 && (
            <div>
              {(['date', 'email', 'phone', 'money', 'percentage'] as const).map((kind) => {
                const kindEntities = entities.filter((e) => e.kind === kind);
                if (kindEntities.length === 0) return null;
                return (
                  <div key={kind} style={{ marginBottom: 8 }}>
                    <span style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--text-muted)', fontFamily: 'var(--font-body)' }}>
                      {kind}
                    </span>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 4 }}>
                      {kindEntities.map((e, i) => (
                        <span
                          key={i}
                          style={{
                            display: 'inline-block',
                            padding: '2px 8px',
                            borderRadius: 12,
                            background: ENTITY_COLORS[kind] ?? 'var(--line)',
                            color: '#fff',
                            fontSize: 12,
                            fontFamily: 'var(--font-mono)',
                            fontWeight: 500,
                          }}
                        >
                          {e.text}
                        </span>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          {entities && entities.length === 0 && (
            <p style={{ fontSize: 13, color: 'var(--text-muted)', fontFamily: 'var(--font-body)' }}>
              No entities found in this document.
            </p>
          )}
        </>
      )}
    </div>
  );
}
