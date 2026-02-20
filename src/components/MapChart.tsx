import { useMemo } from 'react';
import ReactECharts from 'echarts-for-react';
import { getClusterColor } from '../lib/colors';

const MAX_LABELS = 8;
const FULL_LABEL_THRESHOLD = 12;
const NOISE_ID = -1;
const NOISE_COLOR = '#9ca3af';

type MapChartProps = {
  coords: [number, number][];
  assignments: number[];
  clusterNames: Record<number, string>;
  selectedClusterId: number | null;
  onSelectCluster: (id: number | null) => void;
  onHover: (docIndex: number | null) => void;
};

type PointData = {
  value: [number, number];
  docIndex: number;
  clusterId: number;
};

export default function MapChart({
  coords,
  assignments,
  clusterNames,
  selectedClusterId,
  onSelectCluster,
  onHover,
}: MapChartProps) {
  const clusterCount = useMemo(() => {
    const uniqueIds = new Set(assignments.filter((id) => id >= 0));
    return uniqueIds.size;
  }, [assignments]);

  const series = useMemo(() => {
    if (coords.length === 0) return [];

    // Group points by cluster
    const groups = new Map<number, PointData[]>();
    for (let i = 0; i < coords.length; i++) {
      const clusterId = assignments[i] ?? NOISE_ID;
      const coord = coords[i];
      if (!coord) continue;
      if (!groups.has(clusterId)) groups.set(clusterId, []);
      groups.get(clusterId)!.push({
        value: coord,
        docIndex: i,
        clusterId,
      });
    }

    const hasSelection = selectedClusterId !== null;
    const result: object[] = [];

    // Sorted cluster IDs (noise last)
    const clusterIds = [...groups.keys()].sort((a, b) => {
      if (a === NOISE_ID) return 1;
      if (b === NOISE_ID) return -1;
      return a - b;
    });

    // Scatter series per cluster
    for (const clusterId of clusterIds) {
      const points = groups.get(clusterId)!;
      const isNoise = clusterId === NOISE_ID;
      const isSelected = selectedClusterId === clusterId;

      const color = isNoise
        ? NOISE_COLOR
        : getClusterColor(clusterId, clusterCount);

      let opacity: number;
      if (isNoise) {
        opacity = hasSelection && !isSelected ? 0.15 : 0.3;
      } else if (hasSelection) {
        opacity = isSelected ? 1 : 0.4;
      } else {
        opacity = 0.85;
      }

      const name = isNoise
        ? 'Noise'
        : clusterNames[clusterId] ?? `Cluster ${clusterId}`;

      result.push({
        name,
        type: 'scatter',
        data: points,
        symbolSize: isNoise ? 4 : 6,
        itemStyle: {
          color,
          opacity,
        },
        emphasis: {
          itemStyle: {
            opacity: 1,
            borderColor: '#fff',
            borderWidth: 1,
          },
          scale: 1.6,
        },
        animation: false,
        large: points.length > 5000,
        largeThreshold: 5000,
      });
    }

    // Label series at cluster centroids
    const nonNoiseIds = clusterIds.filter((id) => id !== NOISE_ID);
    const labelCount = Math.min(nonNoiseIds.length, MAX_LABELS);
    const labelIds = nonNoiseIds.slice(0, labelCount);

    const labelData = labelIds.map((clusterId) => {
      const points = groups.get(clusterId)!;
      const cx = points.reduce((s, p) => s + p.value[0], 0) / points.length;
      const cy = points.reduce((s, p) => s + p.value[1], 0) / points.length;

      const rawName = clusterNames[clusterId] ?? `Cluster ${clusterId}`;
      const truncated =
        rawName.length > 24 ? rawName.slice(0, 24) + '\u2026' : rawName;

      // Show full labels only when cluster count is small enough
      const showFull = nonNoiseIds.length <= FULL_LABEL_THRESHOLD;

      return {
        value: [cx, cy],
        name: showFull ? truncated : truncated.split(' ').slice(0, 3).join(' '),
        clusterId,
        label: {
          show: true,
          formatter: showFull
            ? truncated
            : truncated.split(' ').slice(0, 3).join(' '),
          fontSize: 11,
          fontFamily: "'Space Grotesk', sans-serif",
          color: '#1f2a33',
          backgroundColor: 'rgba(255,255,255,0.88)',
          borderRadius: 4,
          padding: [3, 6],
          borderColor: 'rgba(0,0,0,0.08)',
          borderWidth: 1,
        },
      };
    });

    if (labelData.length > 0) {
      result.push({
        name: '__labels__',
        type: 'scatter',
        data: labelData,
        symbolSize: 0,
        silent: false,
        animation: false,
        emphasis: { disabled: true },
        tooltip: { show: false },
        z: 10,
      });
    }

    return result;
  }, [coords, assignments, clusterNames, selectedClusterId, clusterCount]);

  const option = useMemo(
    () => ({
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item' as const,
        formatter: (params: {
          data?: { docIndex?: number; clusterId?: number };
          seriesName?: string;
        }) => {
          const d = params.data;
          if (!d || d.docIndex === undefined || d.clusterId === undefined)
            return '';
          if (params.seriesName === '__labels__') return '';
          const name =
            d.clusterId === NOISE_ID
              ? 'Noise'
              : clusterNames[d.clusterId] ?? `Cluster ${d.clusterId}`;
          return `<strong>Doc ${d.docIndex}</strong><br/>${name}`;
        },
        backgroundColor: 'rgba(255,255,255,0.95)',
        borderColor: 'rgba(0,0,0,0.1)',
        borderWidth: 1,
        textStyle: {
          color: '#1f2a33',
          fontFamily: "'IBM Plex Sans', sans-serif",
          fontSize: 12,
        },
        padding: [6, 10],
      },
      xAxis: {
        type: 'value' as const,
        scale: true,
        show: false,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value' as const,
        scale: true,
        show: false,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { show: false },
      },
      series,
      dataZoom: [
        {
          type: 'inside' as const,
          xAxisIndex: 0,
          zoomOnMouseWheel: true,
          moveOnMouseMove: true,
          preventDefaultMouseMove: false,
        },
        {
          type: 'inside' as const,
          yAxisIndex: 0,
          zoomOnMouseWheel: true,
          moveOnMouseMove: true,
          preventDefaultMouseMove: false,
        },
      ],
      grid: {
        left: 0,
        right: 0,
        top: 0,
        bottom: 0,
        containLabel: false,
      },
    }),
    [series, clusterNames],
  );

  const onEvents = useMemo(
    () => ({
      mouseover: (params: {
        data?: { docIndex?: number };
        seriesName?: string;
      }) => {
        if (params.seriesName === '__labels__') return;
        onHover(params.data?.docIndex ?? null);
      },
      mouseout: () => {
        onHover(null);
      },
      click: (params: {
        data?: { clusterId?: number };
        seriesName?: string;
      }) => {
        if (params.seriesName === '__labels__') return;
        const clusterId = params.data?.clusterId;
        if (clusterId === undefined || clusterId === null) {
          onSelectCluster(null);
        } else {
          onSelectCluster(clusterId >= 0 ? clusterId : null);
        }
      },
    }),
    [onHover, onSelectCluster],
  );

  return (
    <div className="map-canvas" style={{ width: '100%', height: '100%' }}>
      <ReactECharts
        option={option}
        style={{ width: '100%', height: '100%' }}
        notMerge
        onEvents={onEvents}
      />
    </div>
  );
}
