const downloadBlob = (blob: Blob, filename: string) => {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
};

export const exportJson = (data: unknown, filename: string) => {
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: 'application/json',
  });
  downloadBlob(blob, filename);
};

const escapeCsv = (value: string | number | null | undefined) => {
  const text = value === null || value === undefined ? '' : String(value);
  if (/[",\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
};

export const exportCsv = (
  rows: Array<Record<string, string | number | null | undefined>>,
  filename: string
) => {
  if (!rows.length) {
    downloadBlob(new Blob([''], { type: 'text/csv' }), filename);
    return;
  }

  const headers = Object.keys(rows[0]);
  const lines = [headers.join(',')];

  rows.forEach((row) => {
    lines.push(headers.map((key) => escapeCsv(row[key])).join(','));
  });

  downloadBlob(new Blob([lines.join('\n')], { type: 'text/csv' }), filename);
};
