import type { ClusterSummary, TaxonomyGroup, TaxonomySubgroup } from '../types';

const clusterLabel = (cluster: ClusterSummary): string =>
  cluster.hybridLabels?.[0] ?? cluster.ctfidfLabels?.[0] ?? cluster.keywords?.[0] ?? `Cluster ${cluster.id}`;

const makeGroupName = (clusters: ClusterSummary[], ids: number[], fallback: string) => {
  const labels = ids
    .map((id) => clusters.find((cluster) => cluster.id === id))
    .filter(Boolean)
    .map((cluster) => clusterLabel(cluster!))
    .slice(0, 2);

  if (!labels.length) {
    return fallback;
  }
  return labels.join(' / ');
};

const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value));

const randomChoice = (values: number[], seed: number) => {
  const index = Math.floor(Math.abs(Math.sin(seed)) * values.length) % values.length;
  return values[index];
};

const dot = (a: number[], b: number[]) => {
  let total = 0;
  for (let i = 0; i < a.length; i += 1) {
    total += a[i] * b[i];
  }
  return total;
};

const normalize = (vector: number[]) => {
  const magnitude = Math.sqrt(dot(vector, vector)) || 1;
  return vector.map((value) => value / magnitude);
};

const kmeansSimple = (data: number[][], k: number) => {
  if (data.length === 0) {
    return [] as number[];
  }

  const dims = data[0].length;
  const assignments = new Array<number>(data.length).fill(0);
  const indices = data.map((_, index) => index);

  let centroids = Array.from({ length: k }, (_, i) => {
    const seedIndex = randomChoice(indices, i + 1);
    return data[seedIndex].slice();
  });

  for (let iter = 0; iter < 20; iter += 1) {
    let changed = false;
    for (let i = 0; i < data.length; i += 1) {
      const point = data[i];
      let best = 0;
      let bestScore = -Infinity;
      for (let c = 0; c < k; c += 1) {
        const score = dot(point, centroids[c]);
        if (score > bestScore) {
          bestScore = score;
          best = c;
        }
      }
      if (assignments[i] !== best) {
        assignments[i] = best;
        changed = true;
      }
    }

    if (!changed && iter > 0) {
      break;
    }

    const sums = Array.from({ length: k }, () => new Array(dims).fill(0));
    const counts = new Array(k).fill(0);
    for (let i = 0; i < data.length; i += 1) {
      const clusterId = assignments[i];
      counts[clusterId] += 1;
      for (let d = 0; d < dims; d += 1) {
        sums[clusterId][d] += data[i][d];
      }
    }
    centroids = sums.map((sum, idx) => {
      if (!counts[idx]) {
        return sum;
      }
      const averaged = sum.map((value) => value / counts[idx]);
      return normalize(averaged);
    });
  }

  return assignments;
};

const buildSubgroups = (
  centroids: number[][],
  clusters: ClusterSummary[],
  clusterIds: number[],
  _groupIndex: number
) => {
  if (clusterIds.length <= 3) {
    return [
      {
        name: makeGroupName(clusters, clusterIds, `Subgroup 1`),
        clusterIds: clusterIds.slice(),
      },
    ] as TaxonomySubgroup[];
  }

  const subgroupCount = clamp(
    Math.round(Math.sqrt(clusterIds.length)),
    2,
    Math.min(4, clusterIds.length)
  );
  const subset = clusterIds.map((clusterId) => centroids[clusterId] ?? []);
  const assignments = kmeansSimple(subset, subgroupCount);
  const subgroups: TaxonomySubgroup[] = Array.from(
    { length: subgroupCount },
    () => ({
      name: '',
      clusterIds: [] as number[],
    })
  );

  assignments.forEach((subgroupId, idx) => {
    const subgroup = subgroups[subgroupId];
    if (subgroup) {
      subgroup.clusterIds.push(clusterIds[idx]);
    }
  });

  return subgroups
    .filter((subgroup) => subgroup.clusterIds.length > 0)
    .map((subgroup, _index) => ({
      ...subgroup,
      name: makeGroupName(
        clusters,
        subgroup.clusterIds,
        `Subgroup ${_index + 1}`
      ),
    }));
};

export const buildTaxonomy = (
  clusters: ClusterSummary[],
  centroids: number[][],
  k: number
): TaxonomyGroup[] => {
  if (!centroids.length) {
    return [] as TaxonomyGroup[];
  }

  const groupCount = clamp(k, 1, centroids.length);
  const assignments = kmeansSimple(centroids, groupCount);
  const groups: TaxonomyGroup[] = Array.from({ length: groupCount }, () => ({
    name: '',
    subgroups: [] as TaxonomySubgroup[],
  }));

  assignments.forEach((groupId, clusterId) => {
    const group = groups[groupId];
    if (group) {
      const base = group.subgroups[0];
      if (base) {
        base.clusterIds.push(clusterId);
      } else {
        group.subgroups = [
          {
            name: '',
            clusterIds: [clusterId],
          },
        ];
      }
    }
  });

  return groups
    .map((group, index) => {
      const clusterIds = group.subgroups.flatMap((subgroup) => subgroup.clusterIds);
      const subgroups = buildSubgroups(centroids, clusters, clusterIds, index);
      return {
        ...group,
        name: makeGroupName(clusters, clusterIds, `Group ${index + 1}`),
        subgroups: subgroups.length
          ? subgroups
          : [
              {
                name: `Subgroup 1`,
                clusterIds,
              },
            ],
      };
    })
    .filter((group) => group.subgroups.some((subgroup) => subgroup.clusterIds.length));
};
