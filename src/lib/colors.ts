export const getClusterColor = (id: number, total: number): string => {
  const hue = (id * 360) / Math.max(total, 1);
  return `hsl(${hue}, 72%, 58%)`;
};

export const getClusterColorMuted = (id: number, total: number): string => {
  const hue = (id * 360) / Math.max(total, 1);
  return `hsl(${hue}, 40%, 75%)`;
};
