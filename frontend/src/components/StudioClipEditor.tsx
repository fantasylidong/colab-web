import { useState } from 'react';
import { api, buildGalleryMediaUrl } from '../lib/api';
import type { GalleryAssetResponse } from '../types/api';
import { Modal } from './Modal';

export function StudioClipEditor({
  assets,
  project,
  onClose,
  onSave,
}: {
  assets: GalleryAssetResponse[];
  project: string;
  onClose: () => void;
  onSave: (asset: GalleryAssetResponse) => void;
}) {
  const [clips, setClips] = useState(() =>
    assets.map((asset) => ({ asset_id: asset.id, start_sec: 0, duration_sec: 0 }))
  );
  const [speed, setSpeed] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const save = async (event: React.FormEvent) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      onSave(await api.editGalleryVideo(clips, speed, project || undefined));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal
      open
      onClose={() => {
        if (!busy) onClose();
      }}
      title="本地剪辑与合并"
      size="lg"
      subtitle="无需 GPU。按顺序拼接，首段决定画幅与帧率（长边最高 1920、最高 60 fps），保留音频并同步变速，最多导出 10 分钟。"
    >
      <form onSubmit={save} className="studio-form space-y-4 text-xs text-slate-300">
        <fieldset className="min-w-0 space-y-3" disabled={busy}>
          <legend>片段顺序 · 时长为 0 时保留至片尾</legend>
          {clips.map((clip, index) => (
            <div
              className="flex flex-wrap items-center gap-3 border-t border-hairline pt-3"
              key={clip.asset_id}
            >
              <video
                className="w-48 rounded-lg bg-black"
                controls
                width="192"
                height="108"
                preload="metadata"
                aria-label={`片段 ${index + 1}`}
                src={buildGalleryMediaUrl(clip.asset_id)}
              />
              <div className="min-w-0 flex-1 basis-48 space-y-2">
                <p className="truncate text-slate-100">
                  {index + 1}. {assets.find((a) => a.id === clip.asset_id)?.filename}
                </p>
                <div className="flex gap-2">
                  {(['start_sec', 'duration_sec'] as const).map((key) => (
                    <label key={key}>
                      {key === 'start_sec' ? '起点' : '时长'}（秒）
                      <input
                        className="console-input mt-1 text-xs"
                        type="number"
                        min="0"
                        step="any"
                        required
                        value={clip[key]}
                        onChange={(e) =>
                          setClips(clips.map((c) => (c === clip ? { ...c, [key]: +e.target.value } : c)))
                        }
                      />
                    </label>
                  ))}
                </div>
              </div>
              {clips.length > 1 && (
                <button
                  type="button"
                  className="btn-secondary text-xs"
                  disabled={!index}
                  onClick={() => {
                    const reordered = clips.slice();
                    reordered.splice(index, 1);
                    reordered.splice(index - 1, 0, clip);
                    setClips(reordered);
                  }}
                >
                  上移
                </button>
              )}
            </div>
          ))}
          <label className="block">
            播放速度
            <select
              className="console-select mt-1 text-xs"
              value={speed}
              onChange={(e) => setSpeed(+e.target.value)}
            >
              <option value="0.5">0.5× 慢动作</option>
              <option value="1">原速</option>
              <option value="2">2× 加速</option>
            </select>
          </label>
        </fieldset>
        {error && (
          <p role="alert" className="text-rose-300">
            {error}
          </p>
        )}
        <button type="submit" className="btn-primary w-full" disabled={busy}>
          {busy ? '正在本地编码，请勿关闭页面…' : '另存为 MP4，保留原片'}
        </button>
      </form>
    </Modal>
  );
}
