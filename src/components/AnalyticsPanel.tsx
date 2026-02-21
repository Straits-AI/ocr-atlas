import { useState, useCallback } from 'react';
import ReactECharts from 'echarts-for-react';
import type { AnalyticsResult } from '../types';

type AnalyticsPanelProps = {
  clusterNames: Record<number, string>;
  onRunAnalytics: () => Promise<AnalyticsResult>;
};

export default function AnalyticsPanel({ clusterNames, onRunAnalytics }: AnalyticsPanelProps) {
  const [result, setResult] = useState<AnalyticsResult | null>(null);
  const [loading, setLoading] = useState(false);

  const handleRun = useCallback(async () => {
    setLoading(true);
    try {
      const res = await onRunAnalytics();
      setResult(res);
    } finally {
      setLoading(false);
    }
  }, [onRunAnalytics]);

  const sectionTitleStyle: React.CSSProperties = {
    fontSize: 11,
    textTransform: 'uppercase',
    letterSpacing: '0.06em',
    color: 'var(--text-muted)',
    fontFamily: 'var(--font-body)',
    marginBottom: 8,
    marginTop: 16,
  };

  const btnStyle: React.CSSProperties = {
    padding: '8px 18px',
    borderRadius: 'var(--radius-sm)',
    border: '1px solid var(--accent)',
    background: 'transparent',
    color: 'var(--accent)',
    fontSize: 13,
    fontFamily: 'var(--font-body)',
    fontWeight: 600,
    cursor: loading ? 'wait' : 'pointer',
    opacity: loading ? 0.6 : 1,
  };

  // Cohesion bar chart options
  const cohesionOption = result
    ? {
        tooltip: { trigger: 'axis' as const },
        xAxis: {
          type: 'category' as const,
          data: result.cohesion.map((c) => clusterNames[c.clusterId] ?? `Cluster ${c.clusterId + 1}`),
          axisLabel: { fontSize: 10, rotate: 30 },
        },
        yAxis: {
          type: 'value' as const,
          min: 0,
          max: 1,
          axisLabel: { fontSize: 10 },
        },
        series: [
          {
            name: 'Avg Cohesion',
            type: 'bar' as const,
            data: result.cohesion.map((c) => +c.avg.toFixed(3)),
            itemStyle: { color: '#6366f1' },
          },
          {
            name: 'Median Cohesion',
            type: 'bar' as const,
            data: result.cohesion.map((c) => +c.median.toFixed(3)),
            itemStyle: { color: '#22d3ee' },
          },
        ],
        grid: { left: 40, right: 16, top: 30, bottom: 60 },
        legend: {
          top: 0,
          textStyle: { fontSize: 11 },
        },
      }
    : null;

  // Temporal stacked bar chart options
  const temporalOption =
    result && result.temporal.length > 0
      ? (() => {
          const clusterIds = Array.from(
            new Set(result.temporal.flatMap((t) => Object.keys(t.counts).map(Number)))
          ).sort((a, b) => a - b);

          return {
            tooltip: { trigger: 'axis' as const },
            xAxis: {
              type: 'category' as const,
              data: result.temporal.map((t) => t.label),
              axisLabel: { fontSize: 10 },
            },
            yAxis: {
              type: 'value' as const,
              axisLabel: { fontSize: 10 },
            },
            series: clusterIds.map((cId) => ({
              name: clusterNames[cId] ?? `Cluster ${cId + 1}`,
              type: 'bar' as const,
              stack: 'total',
              data: result.temporal.map((t) => t.counts[cId] ?? 0),
            })),
            grid: { left: 40, right: 16, top: 30, bottom: 40 },
            legend: {
              top: 0,
              textStyle: { fontSize: 10 },
            },
          };
        })()
      : null;

  return (
    <div className="panel">
      <h2>Trend Analytics</h2>

      <button type="button" onClick={() => void handleRun()} disabled={loading} style={btnStyle}>
        {loading ? 'Analyzing...' : 'Run Analytics'}
      </button>

      {result && (
        <>
          {/* Cohesion chart */}
          <div style={sectionTitleStyle}>Cluster Cohesion</div>
          {cohesionOption && (
            <ReactECharts option={cohesionOption} style={{ height: 220 }} />
          )}

          {/* Top similar pairs */}
          <div style={sectionTitleStyle}>Most Similar Cluster Pairs</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginBottom: 8 }}>
            {result.interCluster.slice(0, 5).map((pair, i) => (
              <div
                key={i}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  padding: '6px 10px',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--line)',
                  background: 'var(--panel-solid)',
                  fontSize: 12,
                  fontFamily: 'var(--font-body)',
                }}
              >
                <span style={{ color: 'var(--text)' }}>
                  {clusterNames[pair.clusterA] ?? `Cluster ${pair.clusterA + 1}`}
                  {' <-> '}
                  {clusterNames[pair.clusterB] ?? `Cluster ${pair.clusterB + 1}`}
                </span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--accent)' }}>
                  {(pair.similarity * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>

          {/* Temporal chart (if data exists) */}
          {temporalOption && (
            <>
              <div style={sectionTitleStyle}>Temporal Distribution</div>
              <ReactECharts option={temporalOption} style={{ height: 220 }} />
            </>
          )}

          {/* Keyword overlap */}
          {result.keywordOverlap.length > 0 && (
            <>
              <div style={sectionTitleStyle}>Keyword Overlap</div>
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
                      <th style={{ textAlign: 'left', padding: '4px 8px', borderBottom: '1px solid var(--line)', color: 'var(--text-muted)', fontSize: 11 }}>
                        Clusters
                      </th>
                      <th style={{ textAlign: 'left', padding: '4px 8px', borderBottom: '1px solid var(--line)', color: 'var(--text-muted)', fontSize: 11 }}>
                        Shared Terms
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.keywordOverlap.slice(0, 10).map((overlap, i) => (
                      <tr key={i}>
                        <td style={{ padding: '4px 8px', borderBottom: '1px solid var(--line)', color: 'var(--text)', whiteSpace: 'nowrap' }}>
                          {clusterNames[overlap.clusterA] ?? `C${overlap.clusterA + 1}`}
                          {' / '}
                          {clusterNames[overlap.clusterB] ?? `C${overlap.clusterB + 1}`}
                        </td>
                        <td style={{ padding: '4px 8px', borderBottom: '1px solid var(--line)', color: 'var(--text-muted)' }}>
                          {overlap.shared.join(', ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}
