import { useState, useRef, useCallback, useEffect } from 'react';
import type { ImageRecord } from '../types';
import { fileToImageRecord, blobToImageRecord, isImageFile } from '../lib/images';

type ImageInputProps = {
  images: ImageRecord[];
  textFiles: File[];
  onImagesChange: (images: ImageRecord[]) => void;
  onTextFilesChange: (files: File[]) => void;
};

const TEXT_EXTENSIONS = new Set(['csv', 'json', 'jsonl', 'ndjson', 'txt', 'pdf']);

const isTextFile = (file: File): boolean => {
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  return TEXT_EXTENSIONS.has(ext);
};

const ACCEPTED_TYPES = 'image/*,.csv,.json,.jsonl,.ndjson,.txt,.pdf';

export default function ImageInput({
  images,
  textFiles,
  onImagesChange,
  onTextFilesChange,
}: ImageInputProps) {
  const [dragActive, setDragActive] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [pasteError, setPasteError] = useState<string | null>(null);
  const [processing, setProcessing] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  /* ── helpers ── */

  const processFiles = useCallback(
    async (fileList: FileList | File[]) => {
      setProcessing(true);
      const newImages: ImageRecord[] = [];
      const newTextFiles: File[] = [];

      const promises = Array.from(fileList).map(async (file) => {
        if (isImageFile(file)) {
          try {
            const record = await fileToImageRecord(file);
            newImages.push(record);
          } catch {
            // silently skip unreadable images
          }
        } else if (isTextFile(file)) {
          newTextFiles.push(file);
        }
      });

      await Promise.all(promises);

      if (newImages.length > 0) {
        onImagesChange([...images, ...newImages]);
      }
      if (newTextFiles.length > 0) {
        onTextFilesChange([...textFiles, ...newTextFiles]);
      }
      setProcessing(false);
    },
    [images, textFiles, onImagesChange, onTextFilesChange],
  );

  /* ── drag & drop ── */

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      setDragActive(false);
      if (e.dataTransfer.files.length > 0) {
        void processFiles(e.dataTransfer.files);
      }
    },
    [processFiles],
  );

  /* ── file picker ── */

  const handleFileChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      if (e.target.files && e.target.files.length > 0) {
        void processFiles(e.target.files);
      }
      // reset so the same file can be re-selected
      e.target.value = '';
    },
    [processFiles],
  );

  const openFilePicker = useCallback(() => {
    fileInputRef.current?.click();
  }, []);

  /* ── clipboard paste ── */

  const handlePaste = useCallback(async () => {
    setPasteError(null);
    try {
      const clipboardItems = await navigator.clipboard.read();
      let foundImage = false;

      for (const item of clipboardItems) {
        const imageType = item.types.find((t) => t.startsWith('image/'));
        if (imageType) {
          const blob = await item.getType(imageType);
          const ext = imageType.split('/')[1] ?? 'png';
          const name = `clipboard-${Date.now()}.${ext}`;
          const record = await blobToImageRecord(blob, name);
          onImagesChange([...images, record]);
          foundImage = true;
        }
      }

      if (!foundImage) {
        setPasteError('No image found in clipboard');
        setTimeout(() => setPasteError(null), 3000);
      }
    } catch {
      setPasteError('Could not read clipboard. Check browser permissions.');
      setTimeout(() => setPasteError(null), 3000);
    }
  }, [images, onImagesChange]);

  /* ── camera ── */

  const openCamera = useCallback(async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      setCameraOpen(true);
    } catch {
      setCameraError('Camera access denied or unavailable.');
      setTimeout(() => setCameraError(null), 3000);
    }
  }, []);

  // Attach stream to video element when camera opens
  useEffect(() => {
    if (cameraOpen && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [cameraOpen]);

  const captureFrame = useCallback(async () => {
    const video = videoRef.current;
    if (!video) return;

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0);

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, 'image/png'),
    );

    if (blob) {
      const name = `camera-${Date.now()}.png`;
      const record = await blobToImageRecord(blob, name);
      onImagesChange([...images, record]);
    }

    closeCamera();
  }, [images, onImagesChange]);

  const closeCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }, []);

  // Cleanup camera on unmount
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  /* ── remove items ── */

  const removeImage = useCallback(
    (id: string) => {
      onImagesChange(images.filter((img) => img.id !== id));
    },
    [images, onImagesChange],
  );

  const removeTextFile = useCallback(
    (index: number) => {
      onTextFilesChange(textFiles.filter((_, i) => i !== index));
    },
    [textFiles, onTextFilesChange],
  );

  /* ── summary ── */

  const totalFiles = images.length + textFiles.length;
  const summaryText =
    totalFiles > 0
      ? `${totalFiles} file${totalFiles !== 1 ? 's' : ''} · ${images.length} image${images.length !== 1 ? 's' : ''} · ${textFiles.length} text file${textFiles.length !== 1 ? 's' : ''}`
      : null;

  /* ── render ── */

  return (
    <div>
      {/* Hidden file input */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={ACCEPTED_TYPES}
        onChange={handleFileChange}
        style={{ display: 'none' }}
      />

      {/* Dropzone */}
      <div
        className={`dropzone${dragActive ? ' drag-active' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={openFilePicker}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            openFilePicker();
          }
        }}
      >
        <div
          style={{
            fontSize: 32,
            marginBottom: 8,
            opacity: 0.5,
          }}
        >
          +
        </div>
        <p
          style={{
            fontFamily: 'var(--font-body)',
            color: 'var(--text-muted)',
            fontSize: 14,
            lineHeight: 1.5,
          }}
        >
          {processing
            ? 'Processing files...'
            : 'Drop images or text files here, or click to browse'}
        </p>
        <p
          style={{
            fontFamily: 'var(--font-mono)',
            color: 'var(--text-muted)',
            fontSize: 11,
            marginTop: 8,
            opacity: 0.7,
          }}
        >
          Supports: images, .pdf, .csv, .json, .jsonl, .ndjson, .txt
        </p>
      </div>

      {/* Action buttons */}
      <div
        style={{
          display: 'flex',
          gap: 8,
          marginTop: 12,
          flexWrap: 'wrap',
        }}
      >
        <button
          type="button"
          onClick={() => void handlePaste()}
          style={{
            fontFamily: 'var(--font-body)',
            fontSize: 13,
            padding: '6px 14px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--line)',
            background: 'var(--panel-solid)',
            color: 'var(--text)',
            cursor: 'pointer',
          }}
        >
          Paste from clipboard
        </button>
        <button
          type="button"
          onClick={() => void openCamera()}
          style={{
            fontFamily: 'var(--font-body)',
            fontSize: 13,
            padding: '6px 14px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--line)',
            background: 'var(--panel-solid)',
            color: 'var(--text)',
            cursor: 'pointer',
          }}
        >
          Camera capture
        </button>
      </div>

      {/* Error messages */}
      {pasteError && (
        <p
          style={{
            color: '#c0392b',
            fontSize: 13,
            marginTop: 8,
          }}
        >
          {pasteError}
        </p>
      )}
      {cameraError && (
        <p
          style={{
            color: '#c0392b',
            fontSize: 13,
            marginTop: 8,
          }}
        >
          {cameraError}
        </p>
      )}

      {/* Camera modal */}
      {cameraOpen && (
        <div
          style={{
            marginTop: 16,
            padding: 16,
            background: 'var(--panel-solid)',
            borderRadius: 'var(--radius)',
            border: '1px solid var(--line)',
            boxShadow: 'var(--shadow-sm)',
          }}
        >
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            style={{
              width: '100%',
              maxWidth: 480,
              borderRadius: 'var(--radius-sm)',
              background: '#000',
              display: 'block',
            }}
          />
          <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
            <button
              type="button"
              onClick={() => void captureFrame()}
              style={{
                fontFamily: 'var(--font-body)',
                fontSize: 13,
                padding: '8px 20px',
                borderRadius: 'var(--radius-sm)',
                border: 'none',
                background: 'var(--accent)',
                color: '#fff',
                cursor: 'pointer',
                fontWeight: 600,
              }}
            >
              Take photo
            </button>
            <button
              type="button"
              onClick={closeCamera}
              style={{
                fontFamily: 'var(--font-body)',
                fontSize: 13,
                padding: '8px 20px',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--line)',
                background: 'var(--panel-solid)',
                color: 'var(--text)',
                cursor: 'pointer',
              }}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* Summary */}
      {summaryText && (
        <p
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: 12,
            color: 'var(--text-muted)',
            marginTop: 16,
          }}
        >
          {summaryText}
        </p>
      )}

      {/* Thumbnail grid */}
      {(images.length > 0 || textFiles.length > 0) && (
        <div className="thumbnail-grid">
          {images.map((img) => (
            <div
              key={img.id}
              style={{ position: 'relative' }}
            >
              <img
                src={img.thumbnail}
                alt={img.name}
                title={`${img.name} (${img.width}x${img.height})`}
              />
              <span
                style={{
                  position: 'absolute',
                  bottom: 4,
                  left: 4,
                  fontSize: 9,
                  fontFamily: 'var(--font-mono)',
                  background: 'rgba(0,0,0,0.55)',
                  color: '#fff',
                  padding: '1px 5px',
                  borderRadius: 4,
                  lineHeight: 1.4,
                }}
              >
                IMG
              </span>
              <button
                type="button"
                onClick={() => removeImage(img.id)}
                title="Remove"
                style={{
                  position: 'absolute',
                  top: 2,
                  right: 2,
                  width: 20,
                  height: 20,
                  borderRadius: '50%',
                  border: 'none',
                  background: 'rgba(0,0,0,0.55)',
                  color: '#fff',
                  fontSize: 12,
                  lineHeight: '20px',
                  textAlign: 'center',
                  cursor: 'pointer',
                  padding: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                &times;
              </button>
            </div>
          ))}

          {textFiles.map((file, index) => (
            <div
              key={`text-${file.name}-${index}`}
              style={{
                position: 'relative',
                width: '100%',
                aspectRatio: '1',
                background: 'var(--panel)',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--line)',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                overflow: 'hidden',
              }}
            >
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: 10,
                  color: 'var(--text-muted)',
                  textAlign: 'center',
                  padding: '0 4px',
                  wordBreak: 'break-all',
                  lineHeight: 1.3,
                }}
              >
                {file.name}
              </span>
              <span
                style={{
                  position: 'absolute',
                  bottom: 4,
                  left: 4,
                  fontSize: 9,
                  fontFamily: 'var(--font-mono)',
                  background: file.name.toLowerCase().endsWith('.pdf') ? '#dc2626' : 'var(--accent-2)',
                  color: '#fff',
                  padding: '1px 5px',
                  borderRadius: 4,
                  lineHeight: 1.4,
                }}
              >
                {file.name.toLowerCase().endsWith('.pdf') ? 'PDF' : 'TXT'}
              </span>
              <button
                type="button"
                onClick={() => removeTextFile(index)}
                title="Remove"
                style={{
                  position: 'absolute',
                  top: 2,
                  right: 2,
                  width: 20,
                  height: 20,
                  borderRadius: '50%',
                  border: 'none',
                  background: 'rgba(0,0,0,0.55)',
                  color: '#fff',
                  fontSize: 12,
                  lineHeight: '20px',
                  textAlign: 'center',
                  cursor: 'pointer',
                  padding: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                &times;
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
