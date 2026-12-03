import React, { useEffect, useRef, useState } from 'react';
import { Brush, Check, Eraser, Loader2, RotateCcw } from 'lucide-react';
import { api, buildGalleryMediaUrl } from '../lib/api';
import type { GalleryAssetResponse } from '../types/api';
import { Modal } from './Modal';
import { useToast } from './Toast';

interface MaskEditorModalProps {
  open: boolean;
  onClose: () => void;
  sourceAsset: GalleryAssetResponse | null;
  projectId: string | null;
  onMaskSaved: (maskAsset: GalleryAssetResponse, growMaskBy: number, denoise: number) => void;
}

export const MaskEditorModal: React.FC<MaskEditorModalProps> = ({
  open,
  onClose,
  sourceAsset,
  projectId,
  onMaskSaved,
}) => {
  const toast = useToast();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);

  const [tool, setTool] = useState<'brush' | 'eraser'>('brush');
  const [brushSize, setBrushSize] = useState(28);
  const [growMaskBy, setGrowMaskBy] = useState(12);
  const [denoise, setDenoise] = useState(0.65);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, [open, sourceAsset?.id]);

  const getCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const paintDot = (x: number, y: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.save();
    ctx.globalCompositeOperation = tool === 'eraser' ? 'destination-out' : 'source-over';
    ctx.fillStyle = 'rgba(244, 63, 94, 0.72)';
    ctx.beginPath();
    ctx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  const handleClear = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  };

  const handleExportMask = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    setSaving(true);
    try {
      // Export binary black-and-white mask PNG
      const exportCanvas = document.createElement('canvas');
      exportCanvas.width = canvas.width;
      exportCanvas.height = canvas.height;
      const ectx = exportCanvas.getContext('2d')!;
      ectx.fillStyle = '#000000';
      ectx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);

      const srcData = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height);
      const outData = ectx.getImageData(0, 0, exportCanvas.width, exportCanvas.height);
      for (let i = 0; i < srcData.data.length; i += 4) {
        if (srcData.data[i + 3] > 10) {
          outData.data[i] = 255;
          outData.data[i + 1] = 255;
          outData.data[i + 2] = 255;
          outData.data[i + 3] = 255;
        }
      }
      ectx.putImageData(outData, 0, 0);

      const blob = await new Promise<Blob>((resolve, reject) =>
        exportCanvas.toBlob((b) => (b ? resolve(b) : reject(new Error('导出蒙版失败'))), 'image/png')
      );
      const file = new File([blob], `mask_${sourceAsset?.id || 'custom'}.png`, {
        type: 'image/png',
      });
      const uploaded = await api.uploadGalleryAsset(file, {
        project_id: projectId || undefined,
        kind: 'mask',
        prompt: `Inpaint mask for ${sourceAsset?.filename || 'canvas'}`,
      });
      toast.success('涂鸦蒙版已导出并绑定至局部重绘任务');
      onMaskSaved(uploaded, growMaskBy, denoise);
      onClose();
    } catch (err) {
      toast.error('保存蒙版失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="涂鸦蒙版编辑器 (MaskEditor)"
      subtitle="在参考图上涂抹需要局部重绘的区域（修手 / 换装 / 换脸），自动导出黑白 Mask 并回传至 Inpaint 工作流"
      size="lg"
    >
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-hairline bg-well px-3.5 py-2.5 text-xs">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setTool('brush')}
              className={tool === 'brush' ? 'btn-cyan px-2.5 py-1 text-xs' : 'btn-secondary px-2.5 py-1 text-xs'}
            >
              <Brush className="h-3.5 w-3.5" /> 涂抹画笔
            </button>
            <button
              type="button"
              onClick={() => setTool('eraser')}
              className={tool === 'eraser' ? 'btn-amber px-2.5 py-1 text-xs' : 'btn-secondary px-2.5 py-1 text-xs'}
            >
              <Eraser className="h-3.5 w-3.5" /> 橡皮擦
            </button>
            <button type="button" onClick={handleClear} className="btn-ghost px-2 py-1 text-xs">
              <RotateCcw className="h-3.5 w-3.5" /> 清空
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <label className="inline-flex items-center gap-2">
              <span className="text-slate-400">笔刷 {brushSize}px</span>
              <input
                type="range"
                min={8}
                max={96}
                value={brushSize}
                onChange={(e) => setBrushSize(parseInt(e.target.value, 10))}
                className="w-24 accent-cyan-400"
              />
            </label>
            <label className="inline-flex items-center gap-1.5">
              <span className="text-slate-400">羽化扩张</span>
              <input
                type="number"
                min={0}
                max={64}
                value={growMaskBy}
                onChange={(e) => setGrowMaskBy(parseInt(e.target.value, 10) || 0)}
                className="w-14 rounded border border-hairline bg-panel px-1.5 py-0.5 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="inline-flex items-center gap-1.5">
              <span className="text-slate-400">重绘幅度</span>
              <input
                type="number"
                min={0.1}
                max={1.0}
                step={0.05}
                value={denoise}
                onChange={(e) => setDenoise(parseFloat(e.target.value) || 0.65)}
                className="w-16 rounded border border-hairline bg-panel px-1.5 py-0.5 font-mono text-xs text-slate-200"
              />
            </label>
          </div>
        </div>

        <div className="flex items-center justify-center rounded-xl border border-hairline bg-slate-950 p-3">
          <div className="relative h-[360px] w-full max-w-[580px] overflow-hidden rounded-lg border border-slate-700 bg-well">
            {sourceAsset && (
              <img
                src={buildGalleryMediaUrl(sourceAsset.id)}
                alt={sourceAsset.filename}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-90"
              />
            )}
            <canvas
              ref={canvasRef}
              width={640}
              height={400}
              onPointerDown={(e) => {
                drawingRef.current = true;
                (e.currentTarget as HTMLCanvasElement).setPointerCapture(e.pointerId);
                const { x, y } = getCoords(e);
                paintDot(x, y);
              }}
              onPointerMove={(e) => {
                if (!drawingRef.current) return;
                const { x, y } = getCoords(e);
                paintDot(x, y);
              }}
              onPointerUp={() => {
                drawingRef.current = false;
              }}
              className="relative z-10 h-full w-full cursor-crosshair touch-none"
            />
          </div>
        </div>

        <div className="flex justify-end gap-2 border-t border-hairline pt-3">
          <button type="button" onClick={onClose} className="btn-secondary text-xs">
            取消
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleExportMask()}
            className="btn-primary text-xs"
          >
            {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
            导出蒙版并应用到局部重绘
          </button>
        </div>
      </div>
    </Modal>
  );
};
