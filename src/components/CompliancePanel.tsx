import { useState, useCallback } from 'react';
import type { ComplianceRule, ComplianceResult, DocumentRecord } from '../types';

type CompliancePanelProps = {
  docs: DocumentRecord[];
  clusterCount: number;
  onRunCompliance: (rules: ComplianceRule[], scope: 'all' | number) => Promise<ComplianceResult>;
};

const DEFAULT_RULES: ComplianceRule[] = [
  { label: 'Signature Required', keywords: ['signature', 'signed', 'sign'] },
  { label: 'Expiry Date', keywords: ['expiry', 'expires', 'expiration', 'valid until'] },
  { label: 'Approval Required', keywords: ['approved', 'approval', 'authorize', 'authorized'] },
];

export default function CompliancePanel({ docs, clusterCount, onRunCompliance }: CompliancePanelProps) {
  const [rules, setRules] = useState<ComplianceRule[]>(DEFAULT_RULES);
  const [newLabel, setNewLabel] = useState('');
  const [newKeywords, setNewKeywords] = useState('');
  const [scope, setScope] = useState<'all' | number>('all');
  const [result, setResult] = useState<ComplianceResult | null>(null);
  const [loading, setLoading] = useState(false);

  const addRule = useCallback(() => {
    const label = newLabel.trim();
    const keywords = newKeywords.split(',').map((k) => k.trim()).filter(Boolean);
    if (!label || keywords.length === 0) return;
    setRules((prev) => [...prev, { label, keywords }]);
    setNewLabel('');
    setNewKeywords('');
  }, [newLabel, newKeywords]);

  const removeRule = useCallback((index: number) => {
    setRules((prev) => prev.filter((_, i) => i !== index));
  }, []);

  const runCheck = useCallback(async () => {
    if (rules.length === 0) return;
    setLoading(true);
    try {
      const res = await onRunCompliance(rules, scope);
      setResult(res);
    } finally {
      setLoading(false);
    }
  }, [rules, scope, onRunCompliance]);

  const inputStyle: React.CSSProperties = {
    padding: '6px 10px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--line)',
    background: 'var(--panel-solid)',
    color: 'var(--text)',
    fontSize: 13,
    fontFamily: 'var(--font-body)',
    outline: 'none',
  };

  const btnStyle: React.CSSProperties = {
    padding: '6px 14px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--line)',
    background: 'var(--panel-solid)',
    color: 'var(--text)',
    fontSize: 13,
    fontFamily: 'var(--font-body)',
    fontWeight: 500,
    cursor: 'pointer',
  };

  return (
    <div className="panel">
      <h2>Compliance Monitor</h2>

      {/* Rule list */}
      <div style={{ marginBottom: 12 }}>
        {rules.map((rule, i) => (
          <div
            key={i}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              marginBottom: 6,
              padding: '6px 10px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--line)',
              background: 'var(--panel-solid)',
              fontSize: 13,
              fontFamily: 'var(--font-body)',
            }}
          >
            <span style={{ fontWeight: 600, color: 'var(--text)', minWidth: 80 }}>{rule.label}</span>
            <span style={{ color: 'var(--text-muted)', flex: 1, fontSize: 12 }}>
              {rule.keywords.join(', ')}
            </span>
            <button
              type="button"
              onClick={() => removeRule(i)}
              style={{
                border: 'none',
                background: 'transparent',
                color: 'var(--text-muted)',
                cursor: 'pointer',
                fontSize: 16,
                padding: '0 4px',
              }}
            >
              &times;
            </button>
          </div>
        ))}
      </div>

      {/* Add rule */}
      <div style={{ display: 'flex', gap: 6, marginBottom: 12, flexWrap: 'wrap' }}>
        <input
          type="text"
          value={newLabel}
          onChange={(e) => setNewLabel(e.target.value)}
          placeholder="Rule label"
          style={{ ...inputStyle, width: 120 }}
        />
        <input
          type="text"
          value={newKeywords}
          onChange={(e) => setNewKeywords(e.target.value)}
          placeholder="Keywords (comma-separated)"
          onKeyDown={(e) => {
            if (e.key === 'Enter') addRule();
          }}
          style={{ ...inputStyle, flex: 1, minWidth: 150 }}
        />
        <button type="button" onClick={addRule} style={btnStyle}>
          Add Rule
        </button>
      </div>

      {/* Scope & Run */}
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 12, flexWrap: 'wrap' }}>
        <label style={{ fontSize: 13, fontFamily: 'var(--font-body)', color: 'var(--text-muted)' }}>
          Scope:
        </label>
        <select
          value={scope === 'all' ? 'all' : String(scope)}
          onChange={(e) =>
            setScope(e.target.value === 'all' ? 'all' : Number(e.target.value))
          }
          style={{ ...inputStyle, width: 'auto' }}
        >
          <option value="all">All documents</option>
          {Array.from({ length: clusterCount }, (_, i) => (
            <option key={i} value={String(i)}>
              Cluster {i + 1}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => void runCheck()}
          disabled={loading || rules.length === 0}
          style={{
            ...btnStyle,
            border: '1px solid var(--accent)',
            color: loading ? 'var(--text-muted)' : 'var(--accent)',
            fontWeight: 600,
          }}
        >
          {loading ? 'Checking...' : 'Run Check'}
        </button>
      </div>

      {/* Results matrix */}
      {result && (
        <div style={{ overflowX: 'auto' }}>
          <table
            style={{
              width: '100%',
              borderCollapse: 'collapse',
              fontSize: 12,
              fontFamily: 'var(--font-body)',
            }}
          >
            <thead>
              <tr>
                <th
                  style={{
                    textAlign: 'left',
                    padding: '6px 8px',
                    borderBottom: '1px solid var(--line)',
                    color: 'var(--text-muted)',
                    fontSize: 11,
                    textTransform: 'uppercase',
                    letterSpacing: '0.04em',
                  }}
                >
                  Document
                </th>
                {result.rules.map((rr, i) => (
                  <th
                    key={i}
                    style={{
                      textAlign: 'center',
                      padding: '6px 8px',
                      borderBottom: '1px solid var(--line)',
                      color: 'var(--text-muted)',
                      fontSize: 11,
                      textTransform: 'uppercase',
                      letterSpacing: '0.04em',
                    }}
                  >
                    {rr.rule.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.rules[0]?.docs.map((_, docIdx) => {
                const actualDocIndex = result.rules[0].docs[docIdx].docIndex;
                const doc = docs[actualDocIndex];
                return (
                  <tr key={actualDocIndex}>
                    <td
                      style={{
                        padding: '6px 8px',
                        borderBottom: '1px solid var(--line)',
                        color: 'var(--text)',
                        maxWidth: 200,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {doc?.title ?? doc?.id ?? `Doc ${actualDocIndex}`}
                    </td>
                    {result.rules.map((rr, ruleIdx) => {
                      const dr = rr.docs.find((d) => d.docIndex === actualDocIndex);
                      const passed = dr?.passed ?? false;
                      const matchType = dr?.matchType ?? 'none';
                      return (
                        <td
                          key={ruleIdx}
                          style={{
                            textAlign: 'center',
                            padding: '6px 8px',
                            borderBottom: '1px solid var(--line)',
                            color: passed ? 'var(--accent-2)' : '#dc2626',
                            fontWeight: 600,
                          }}
                          title={matchType !== 'none' ? `Matched by ${matchType}` : 'No match'}
                        >
                          {passed ? (matchType === 'semantic' ? '~' : 'P') : 'F'}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 6, fontFamily: 'var(--font-body)' }}>
            P = keyword match &middot; ~ = semantic match &middot; F = fail
          </p>
        </div>
      )}
    </div>
  );
}
