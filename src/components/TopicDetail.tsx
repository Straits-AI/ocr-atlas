import { useState, useCallback } from 'react';
import type { ClusterSummary, DocumentRecord, OcrResult, SummariseResult } from '../types';

type TopicDetailProps = {
  cluster: ClusterSummary;
  clusterName: string;
  docs: DocumentRecord[];
  assignments: number[];
  ocrResults: Map<string, OcrResult>;
  onRename: (name: string) => void;
  onMerge: () => void;
  onSplit: (k: number) => void;
  onSummarise?: (clusterId: number) => Promise<SummariseResult>;
};

export default function TopicDetail({
  cluster,
  clusterName,
  docs,
  assignments,
  ocrResults,
  onRename,
  onMerge,
  onSplit,
  onSummarise,
}: TopicDetailProps) {
  const [isEditing, setIsEditing] = useState(false);
  const [editValue, setEditValue] = useState(clusterName);
  const [splitOpen, setSplitOpen] = useState(false);
  const [summary, setSummary] = useState<SummariseResult | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(false);

  const handleSummarise = useCallback(async () => {
    if (!onSummarise) return;
    setSummaryLoading(true);
    try {
      const res = await onSummarise(cluster.id);
      setSummary(res);
    } finally {
      setSummaryLoading(false);
    }
  }, [onSummarise, cluster.id]);

  // Docs assigned to this cluster
  const clusterDocIndices: number[] = [];
  for (let i = 0; i < assignments.length; i++) {
    if (assignments[i] === cluster.id) {
      clusterDocIndices.push(i);
    }
  }

  // Source breakdown within this cluster
  const ocrDocCount = clusterDocIndices.filter(
    (i) => docs[i]?.source === 'ocr'
  ).length;
  const textDocCount = clusterDocIndices.length - ocrDocCount;

  // Exemplar excerpts (first 3)
  const exemplars = cluster.exemplarIndices.slice(0, 3).map((idx) => {
    const doc = docs[idx];
    return doc
      ? {
          title: doc.title ?? doc.id,
          excerpt: doc.text.slice(0, 100) + (doc.text.length > 100 ? '...' : ''),
        }
      : null;
  }).filter((e): e is { title: string; excerpt: string } => e !== null);

  // Labels to show: hybridLabels first, then keywords as fallback
  const labels =
    cluster.hybridLabels.length > 0
      ? cluster.hybridLabels
      : cluster.keywords;

  // Suppress unused var for ocrResults (used for type compatibility but
  // source breakdown is computed from doc.source)
  void ocrResults;

  const handleSave = () => {
    setIsEditing(false);
    onRename(editValue.trim() || clusterName);
  };

  const handleStartEdit = () => {
    setEditValue(clusterName);
    setIsEditing(true);
  };

  const chipStyle: React.CSSProperties = {
    display: 'inline-block',
    padding: '3px 10px',
    borderRadius: 20,
    background: 'var(--line)',
    color: 'var(--text)',
    fontSize: 12,
    fontFamily: "var(--font-body)",
    fontWeight: 500,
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

  const btnStyle: React.CSSProperties = {
    padding: '6px 14px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--line)',
    background: 'var(--panel-solid)',
    color: 'var(--text)',
    fontSize: 13,
    fontFamily: "var(--font-body)",
    fontWeight: 500,
    cursor: 'pointer',
    transition: 'background 0.15s, border-color 0.15s',
  };

  const excerptCardStyle: React.CSSProperties = {
    padding: '10px 14px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--line)',
    background: 'var(--panel-solid)',
  };

  return (
    <div className="panel">
      <h2>Topic Detail</h2>

      {/* Cluster name — editable */}
      <div style={{ marginBottom: 12 }}>
        {isEditing ? (
          <input
            type="text"
            value={editValue}
            onChange={(e) => setEditValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') handleSave();
              if (e.key === 'Escape') setIsEditing(false);
            }}
            onBlur={handleSave}
            autoFocus
            style={{
              fontSize: 18,
              fontWeight: 600,
              fontFamily: "var(--font-display)",
              color: 'var(--text)',
              border: '2px solid var(--accent)',
              borderRadius: 'var(--radius-sm)',
              padding: '4px 10px',
              outline: 'none',
              background: 'var(--panel-solid)',
              width: '100%',
              maxWidth: 400,
            }}
          />
        ) : (
          <span
            onClick={handleStartEdit}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') handleStartEdit();
            }}
            style={{
              fontSize: 18,
              fontWeight: 600,
              fontFamily: "var(--font-display)",
              color: 'var(--text)',
              cursor: 'pointer',
              borderBottom: '1px dashed var(--text-muted)',
              paddingBottom: 2,
            }}
            title="Click to rename"
          >
            {clusterName}
          </span>
        )}
      </div>

      {/* Stats */}
      <div
        style={{
          display: 'flex',
          gap: 20,
          fontSize: 13,
          color: 'var(--text-muted)',
          fontFamily: "var(--font-body)",
          marginBottom: 4,
        }}
      >
        <span>
          <strong style={{ color: 'var(--text)' }}>{cluster.size}</strong> documents
        </span>
        <span>
          <strong style={{ color: 'var(--text)' }}>{cluster.outlierCount}</strong> outliers
        </span>
      </div>

      {/* Source breakdown */}
      <div
        style={{
          fontSize: 13,
          color: 'var(--text-muted)',
          fontFamily: "var(--font-body)",
        }}
      >
        {ocrDocCount} from OCR &middot; {textDocCount} from text
      </div>

      {/* Keywords / Labels */}
      <div style={sectionTitleStyle}>Keywords</div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        {labels.map((label, i) => (
          <span key={i} style={chipStyle}>
            {label}
          </span>
        ))}
        {labels.length === 0 && (
          <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            No labels available
          </span>
        )}
      </div>

      {/* Exemplar Excerpts */}
      <div style={sectionTitleStyle}>Exemplar Excerpts</div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {exemplars.map((ex, i) => (
          <div key={i} style={excerptCardStyle}>
            <div
              style={{
                fontSize: 13,
                fontWeight: 600,
                fontFamily: "var(--font-body)",
                color: 'var(--text)',
                marginBottom: 4,
              }}
            >
              {ex.title}
            </div>
            <div
              style={{
                fontSize: 12,
                color: 'var(--text-muted)',
                fontFamily: "var(--font-body)",
                lineHeight: 1.5,
              }}
            >
              {ex.excerpt}
            </div>
          </div>
        ))}
        {exemplars.length === 0 && (
          <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            No exemplars available
          </span>
        )}
      </div>

      {/* Actions */}
      <div style={sectionTitleStyle}>Actions</div>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
        {onSummarise && (
          <button
            type="button"
            style={btnStyle}
            onClick={() => void handleSummarise()}
            disabled={summaryLoading}
          >
            {summaryLoading ? 'Summarising...' : 'Summarise'}
          </button>
        )}
        <button type="button" style={btnStyle} onClick={onMerge}>
          Merge
        </button>

        <div style={{ position: 'relative' }}>
          <button
            type="button"
            style={btnStyle}
            onClick={() => setSplitOpen(!splitOpen)}
          >
            Split &#9662;
          </button>
          {splitOpen && (
            <div
              style={{
                position: 'absolute',
                top: '100%',
                left: 0,
                marginTop: 4,
                background: 'var(--panel-solid)',
                border: '1px solid var(--line)',
                borderRadius: 'var(--radius-sm)',
                boxShadow: 'var(--shadow-sm)',
                zIndex: 10,
                overflow: 'hidden',
              }}
            >
              {[2, 3, 4].map((k) => (
                <button
                  key={k}
                  type="button"
                  style={{
                    display: 'block',
                    width: '100%',
                    padding: '8px 20px',
                    border: 'none',
                    background: 'transparent',
                    fontSize: 13,
                    fontFamily: "var(--font-body)",
                    color: 'var(--text)',
                    cursor: 'pointer',
                    textAlign: 'left',
                    whiteSpace: 'nowrap',
                  }}
                  onClick={() => {
                    onSplit(k);
                    setSplitOpen(false);
                  }}
                >
                  {k} parts
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Summary output */}
      {summary && summary.sentences.length > 0 && (
        <div
          style={{
            padding: '12px 16px',
            borderRadius: 'var(--radius-sm)',
            borderLeft: '3px solid var(--accent)',
            background: 'var(--panel-solid)',
            marginTop: 12,
          }}
        >
          <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--text-muted)', marginBottom: 6, fontFamily: 'var(--font-body)' }}>
            Topic Summary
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
    </div>
  );
}
