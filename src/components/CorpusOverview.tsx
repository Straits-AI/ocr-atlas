import type { DocumentRecord, OcrResult } from '../types';

type CorpusOverviewProps = {
  docs: DocumentRecord[];
  ocrResults: Map<string, OcrResult>;
  language: string;
};

export default function CorpusOverview({
  docs,
  ocrResults,
  language,
}: CorpusOverviewProps) {
  const totalDocs = docs.length;

  const ocrCount = docs.filter((d) => d.source === 'ocr').length;
  const textCount = totalDocs - ocrCount;

  // Average OCR confidence across all regions in all results
  let totalConfidence = 0;
  let regionCount = 0;
  for (const result of ocrResults.values()) {
    for (const region of result.regions) {
      totalConfidence += region.confidence;
      regionCount += 1;
    }
  }
  const avgConfidence = regionCount > 0 ? totalConfidence / regionCount : 0;

  // Average text length
  const avgTextLength =
    totalDocs > 0
      ? Math.round(docs.reduce((sum, d) => sum + d.text.length, 0) / totalDocs)
      : 0;

  const statStyle: React.CSSProperties = {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
  };

  const labelStyle: React.CSSProperties = {
    fontSize: 11,
    textTransform: 'uppercase',
    letterSpacing: '0.06em',
    color: 'var(--text-muted)',
    fontFamily: "var(--font-body)",
  };

  const valueStyle: React.CSSProperties = {
    fontSize: 24,
    fontWeight: 600,
    fontFamily: "var(--font-display)",
    color: 'var(--text)',
    lineHeight: 1.2,
  };

  const badgeStyle: React.CSSProperties = {
    display: 'inline-block',
    padding: '2px 10px',
    borderRadius: 'var(--radius-sm)',
    background: 'var(--accent-2)',
    color: '#ffffff',
    fontSize: 13,
    fontWeight: 600,
    fontFamily: "var(--font-body)",
    letterSpacing: '0.02em',
  };

  const subTextStyle: React.CSSProperties = {
    fontSize: 13,
    color: 'var(--text-muted)',
    fontFamily: "var(--font-body)",
  };

  return (
    <div className="panel">
      <h2>Corpus Overview</h2>
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
          gap: 20,
        }}
      >
        {/* Total documents */}
        <div style={statStyle}>
          <span style={labelStyle}>Total Documents</span>
          <span style={valueStyle}>{totalDocs}</span>
          <span style={subTextStyle}>
            {ocrCount} from OCR &middot; {textCount} from text
          </span>
        </div>

        {/* Language */}
        <div style={statStyle}>
          <span style={labelStyle}>Detected Language</span>
          <span style={{ ...badgeStyle, marginTop: 4 }}>{language}</span>
        </div>

        {/* Avg OCR Confidence */}
        <div style={statStyle}>
          <span style={labelStyle}>Avg OCR Confidence</span>
          <span style={valueStyle}>
            {regionCount > 0 ? `${(avgConfidence * 100).toFixed(1)}%` : 'N/A'}
          </span>
          <span style={subTextStyle}>
            {regionCount} region{regionCount !== 1 ? 's' : ''} analyzed
          </span>
        </div>

        {/* Avg Text Length */}
        <div style={statStyle}>
          <span style={labelStyle}>Avg Text Length</span>
          <span style={valueStyle}>
            {avgTextLength.toLocaleString()}
          </span>
          <span style={subTextStyle}>characters per document</span>
        </div>
      </div>
    </div>
  );
}
