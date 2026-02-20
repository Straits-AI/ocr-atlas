import type { ClusterSummary } from '../types';
import { getClusterColor } from '../lib/colors';

type TopicBreakdownProps = {
  clusters: ClusterSummary[];
  clusterNames: Record<number, string>;
  selectedClusterId: number | null;
  onSelectCluster: (id: number) => void;
  totalDocs: number;
};

export default function TopicBreakdown({
  clusters,
  clusterNames,
  selectedClusterId,
  onSelectCluster,
  totalDocs,
}: TopicBreakdownProps) {
  const sorted = [...clusters].sort((a, b) => b.size - a.size);
  const maxSize = sorted.length > 0 ? sorted[0].size : 1;
  const total = clusters.length;

  const rowStyle = (isSelected: boolean): React.CSSProperties => ({
    display: 'flex',
    alignItems: 'center',
    gap: 10,
    padding: '8px 12px',
    borderRadius: 'var(--radius-sm)',
    border: isSelected ? '2px solid var(--accent)' : '2px solid transparent',
    cursor: 'pointer',
    transition: 'border-color 0.15s, background 0.15s',
    background: isSelected ? 'rgba(255, 122, 89, 0.06)' : 'transparent',
  });

  const dotStyle = (clusterId: number): React.CSSProperties => ({
    width: 12,
    height: 12,
    borderRadius: '50%',
    background: getClusterColor(clusterId, total),
    flexShrink: 0,
  });

  const nameStyle: React.CSSProperties = {
    fontSize: 13,
    fontWeight: 500,
    fontFamily: "var(--font-body)",
    color: 'var(--text)',
    minWidth: 100,
    flexShrink: 0,
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
  };

  const barContainerStyle: React.CSSProperties = {
    flex: 1,
    height: 20,
    background: 'var(--line)',
    borderRadius: 4,
    overflow: 'hidden',
    minWidth: 60,
  };

  const countStyle: React.CSSProperties = {
    fontSize: 13,
    fontFamily: "var(--font-mono)",
    color: 'var(--text)',
    fontWeight: 600,
    minWidth: 32,
    textAlign: 'right',
    flexShrink: 0,
  };

  const percentStyle: React.CSSProperties = {
    fontSize: 12,
    fontFamily: "var(--font-mono)",
    color: 'var(--text-muted)',
    minWidth: 44,
    textAlign: 'right',
    flexShrink: 0,
  };

  return (
    <div className="panel">
      <h2>Topic Breakdown</h2>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        {sorted.map((cluster) => {
          const isSelected = cluster.id === selectedClusterId;
          const pct =
            totalDocs > 0 ? ((cluster.size / totalDocs) * 100).toFixed(1) : '0';
          const barWidth =
            maxSize > 0 ? (cluster.size / maxSize) * 100 : 0;

          return (
            <div
              key={cluster.id}
              style={rowStyle(isSelected)}
              onClick={() => onSelectCluster(cluster.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectCluster(cluster.id);
                }
              }}
            >
              {/* Color dot */}
              <div style={dotStyle(cluster.id)} />

              {/* Cluster name */}
              <span style={nameStyle}>
                {clusterNames[cluster.id] ?? `Topic ${cluster.id}`}
              </span>

              {/* Horizontal bar */}
              <div style={barContainerStyle}>
                <div
                  style={{
                    width: `${barWidth}%`,
                    height: '100%',
                    background: getClusterColor(cluster.id, total),
                    borderRadius: 4,
                    transition: 'width 0.3s ease',
                  }}
                />
              </div>

              {/* Count */}
              <span style={countStyle}>{cluster.size}</span>

              {/* Percentage */}
              <span style={percentStyle}>{pct}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
