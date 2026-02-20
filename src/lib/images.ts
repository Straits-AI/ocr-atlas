import type { ImageRecord } from '../types';

let counter = 0;

const buildImageId = (prefix: string): string =>
  `${prefix}-${counter++}-${Math.random().toString(36).slice(2, 8)}`;

const THUMB_MAX = 256;

export const createThumbnail = (blob: Blob): Promise<string> =>
  new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(THUMB_MAX / img.width, THUMB_MAX / img.height, 1);
      const w = Math.round(img.width * scale);
      const h = Math.round(img.height * scale);
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d')!;
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      resolve(canvas.toDataURL('image/jpeg', 0.8));
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to load image'));
    };
    img.src = url;
  });

export const getImageDimensions = (blob: Blob): Promise<{ width: number; height: number }> =>
  new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to load image'));
    };
    img.src = url;
  });

export const fileToImageRecord = async (file: File): Promise<ImageRecord> => {
  const [thumbnail, dims] = await Promise.all([
    createThumbnail(file),
    getImageDimensions(file),
  ]);
  return {
    id: buildImageId('img'),
    blob: file,
    thumbnail,
    width: dims.width,
    height: dims.height,
    name: file.name,
  };
};

export const blobToImageRecord = async (
  blob: Blob,
  name: string
): Promise<ImageRecord> => {
  const [thumbnail, dims] = await Promise.all([
    createThumbnail(blob),
    getImageDimensions(blob),
  ]);
  return {
    id: buildImageId('clip'),
    blob,
    thumbnail,
    width: dims.width,
    height: dims.height,
    name,
  };
};

const IMAGE_EXTENSIONS = new Set([
  'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tiff', 'tif',
]);

export const isImageFile = (file: File): boolean => {
  if (file.type.startsWith('image/')) return true;
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  return IMAGE_EXTENSIONS.has(ext);
};
