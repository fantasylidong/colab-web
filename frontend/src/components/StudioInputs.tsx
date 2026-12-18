import { useEffect, useRef, useState } from 'react';
import { api, buildGalleryMediaUrl } from '../lib/api';
import type {
  GalleryAssetResponse,
  SpeechClipResponse,
  StudioTaskCreateRequest,
  StudioWorkflowResponse,
} from '../types/api';

export type StudioOptions = Pick<
  StudioTaskCreateRequest,
  | 'media'
  | 'tracks'
  | 'duration_sec'
  | 'start_sec'
  | 'mask_prompt'
  | 'bpm'
  | 'lyrics'
  | 'scale_by'
  | 'multiplier'
  | 'postprocess'
  | 'segment_sec'
  | 'auto_precision'
>;
type Paths = NonNullable<StudioOptions['tracks']>;
type Workflow = StudioWorkflowResponse;
const roles: Record<string, [string, string]> = {
  image: ['image', '参考图 / 首帧'],
  last_image: ['image', '尾帧'],
  source_video: ['video', '原视频'],
  mask_video: ['video', '同步黑白遮罩视频'],
  audio: ['audio', '驱动音频'],
};
const filters: Record<string, string> = {
  'post-seedvr2-3b-int8': 'SeedVR2 放大 2×',
  'post-relayvsr-x2': 'RelayVSR 放大 2×',
  'post-relayvsr-x4': 'RelayVSR 放大 4×',
  'post-rife': 'RIFE 补帧 2×',
  'post-film': 'FILM 补帧 2×',
};

export function goal(w: Workflow) {
  if (w.engine_family === 'video_post') return '视频后期';
  if (w.category === 'audio') return '音乐与音频';
  if (w.category === 'model') return '3D 模型';
  if (w.category === 'video') {
    if (w.param_mapping?.audio || w.engine_family === 'mmaudio') return '音画同步';
    if (w.param_mapping?.source_video || w.param_mapping?.tracks) return '视频编辑与控制';
    if (w.engine_family === 'ltx25') return 'LTX 视频';
    if (w.engine_family === 'wan22') return 'Wan 视频';
    return 'H3 与其他视频';
  }
  if (w.category === 'custom') return '自定义';
  return w.param_mapping?.image || ['inpaint', 'upscale'].includes(w.category)
    ? '图片编辑与精修'
    : '生图与排版';
}

export function inputRoles(w: Workflow) {
  return Object.keys(roles).filter(
    (key) =>
      w.param_mapping?.[key] && (w.preparation?.size_step || key === 'mask_video' || key === 'audio')
  );
}
export function reuseRole(w: Workflow, kind: string) {
  return inputRoles(w).find((role) => roles[role][0] === kind);
}
export function optionsFor(w: Workflow): StudioOptions {
  const d = w.default_params;
  const options: StudioOptions = { auto_precision: !!w.preparation?.precision_pair };
  for (const key of ['start_sec', 'duration_sec', 'multiplier', 'scale_by', 'bpm'] as const) {
    if (w.param_mapping?.[key] && typeof d[key] === 'number') options[key] = d[key];
  }
  return options;
}

function MotionEditor({
  paths,
  onChange,
  image,
  width,
  height,
}: {
  paths: Paths;
  onChange: (paths: Paths) => void;
  image?: string;
  width: number;
  height: number;
}) {
  const [x, setX] = useState(50);
  const [y, setY] = useState(50);
  const pointer = useRef<number | null>(null);
  const last = paths[paths.length - 1] ?? [];
  const append = (p: { x: number; y: number }, start = false) => {
    if (!paths.length || (start && last.length > 1)) {
      if (paths.length < 16) onChange([...paths, [p]]);
    } else if (last.length < 512) onChange([...paths.slice(0, -1), [...last, p]]);
  };
  function draw(e: React.PointerEvent<SVGSVGElement>, start: boolean) {
    const box = e.currentTarget.getBoundingClientRect();
    const clamp = (v: number) => Math.max(0, Math.min(1, v));
    append(
      { x: clamp((e.clientX - box.left) / box.width), y: clamp((e.clientY - box.top) / box.height) },
      start
    );
  }
  return (
    <fieldset className="min-w-0 space-y-2">
      <legend className="field-label">运动轨迹</legend>
      <p>在首帧上从起点拖到终点，或逐点输入坐标。每条 2–512 点，最多 16 条。</p>
      <svg
        className="w-full touch-none cursor-crosshair rounded-lg bg-well"
        viewBox="0 0 100 100"
        style={{ aspectRatio: `${width} / ${height}`, maxWidth: `${(60 * width) / height}vh` }}
        preserveAspectRatio="none"
        aria-label="轨迹绘图区，可用下方坐标代替拖动"
        role="img"
        onPointerDown={(e) => {
          if (!e.isPrimary || e.button !== 0 || (paths.length === 16 && last.length > 1)) return;
          pointer.current = e.pointerId;
          e.currentTarget.setPointerCapture(e.pointerId);
          draw(e, true);
        }}
        onPointerMove={(e) => {
          if (pointer.current === e.pointerId) draw(e, false);
        }}
        onLostPointerCapture={() => {
          pointer.current = null;
        }}
      >
        {image && (
          <image
            href={buildGalleryMediaUrl(image)}
            width="100"
            height="100"
            preserveAspectRatio="none"
          />
        )}
        {paths.map(
          (path, i) =>
            path.length > 0 && (
              <g key={i} fill="#fbbf24">
                <polyline
                  points={path.map((p) => `${p.x * 100},${p.y * 100}`).join(' ')}
                  fill="none"
                  stroke="#22d3ee"
                  strokeWidth="3"
                  vectorEffect="non-scaling-stroke"
                />
                <circle cx={path[0].x * 100} cy={path[0].y * 100} r="1.1" />
              </g>
            )
        )}
      </svg>
      <div className="flex flex-wrap items-end gap-2">
        <label>
          横向 %
          <input
            className="console-input block w-20 text-xs"
            type="number"
            min="0"
            max="100"
            value={x}
            onChange={(e) => setX(+e.target.value)}
          />
        </label>
        <label>
          纵向 %
          <input
            className="console-input block w-20 text-xs"
            type="number"
            min="0"
            max="100"
            value={y}
            onChange={(e) => setY(+e.target.value)}
          />
        </label>
        <button
          type="button"
          className="btn-secondary text-xs"
          disabled={last.length >= 512 || Math.min(x, y) < 0 || Math.max(x, y) > 100}
          onClick={() => append({ x: x / 100, y: y / 100 })}
        >
          加点
        </button>
        <button
          type="button"
          className="btn-secondary text-xs"
          disabled={last.length < 2 || paths.length >= 16}
          onClick={() => onChange([...paths, []])}
        >
          新轨迹
        </button>
        <button
          type="button"
          className="btn-secondary text-xs"
          disabled={!paths.length}
          onClick={() =>
            onChange(last.length > 1 ? [...paths.slice(0, -1), last.slice(0, -1)] : paths.slice(0, -1))
          }
        >
          撤销
        </button>
        <button type="button" className="btn-ghost text-xs" onClick={() => onChange([])}>
          清空
        </button>
      </div>
      <p aria-live="polite">
        {paths.length} 条轨迹，当前 {last.length} 点
      </p>
    </fieldset>
  );
}

// The Ingredients adapter takes one raster, not independent loader slots.
async function ingredientSheet(files: File[], project: string, aspect: number) {
  if (files.length < 2 || files.length > 9) throw new Error('拼图需要 2–9 张图片');
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(1536 * Math.min(1, aspect));
  canvas.height = Math.round(1536 * Math.min(1, 1 / aspect));
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('无法创建拼图画布');
  ctx.fillStyle = '#f1f5f9';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const cols = Math.max(1, Math.min(files.length, Math.round(Math.sqrt(files.length * aspect))));
  const cellW = canvas.width / cols;
  const cellH = canvas.height / Math.ceil(files.length / cols);
  for (const [i, file] of files.entries()) {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const scale = Math.min(cellW / img.width, cellH / img.height);
      const w = img.width * scale,
        h = img.height * scale;
      ctx.drawImage(
        img,
        (i % cols) * cellW + (cellW - w) / 2,
        Math.floor(i / cols) * cellH + (cellH - h) / 2,
        w,
        h
      );
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve));
  if (!blob) throw new Error('无法保存拼图');
  return api.uploadGalleryAsset(new File([blob], 'ingredients.png', { type: 'image/png' }), {
    project_id: project || undefined,
  });
}

function MediaSlot({
  role,
  wf,
  id,
  onChange,
  project,
  aspect,
}: {
  aspect: number;
  role: string;
  wf: Workflow;
  id?: string;
  onChange: (id: string) => void;
  project: string;
}) {
  const [kind, label] = roles[role];
  const caption =
    role === 'last_image' && wf.engine_family === 'flux2'
      ? '第二张参考图'
      : role === 'source_video' && wf.slug === 'wan22-14b-animate'
        ? '已提取的姿态视频'
        : label;
  const [items, setItems] = useState<GalleryAssetResponse[]>([]);
  const [clips, setClips] = useState<SpeechClipResponse[]>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    let ignore = false;
    api
      .listGalleryAssets({ kind })
      .then((data) => {
        if (!ignore)
          setItems((prev) => [...prev, ...data.filter((a) => !prev.some((p) => a.id === p.id))]);
      })
      .catch((e) => {
        if (!ignore) setError(e.message);
      });
    if (kind === 'audio')
      api
        .listSpeechClips()
        .then((data) => {
          if (!ignore) setClips(data);
        })
        .catch((e) => {
          if (!ignore) setError(e.message);
        });
    return () => {
      ignore = true;
      active.current = false;
    };
  }, [kind]);
  async function attach(load: Promise<GalleryAssetResponse>) {
    setBusy(true);
    setError('');
    try {
      const asset = await load;
      if (!active.current) return;
      if (asset.kind !== kind) throw new Error(`文件类型不符合「${caption}」要求`);
      setItems((prev) => [asset, ...prev.filter((a) => a.id !== asset.id)]);
      onChange(asset.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="min-w-0 space-y-2">
      <label className="field-label">
        {caption} *
        <select
          required
          disabled={busy}
          className="console-select mt-1 text-xs"
          value={id || ''}
          onChange={(e) => onChange(e.target.value)}
        >
          <option value="" disabled>
            从图库选择，或上传文件
          </option>
          {id && !items.some((a) => a.id === id) && <option value={id}>已选素材 {id}</option>}
          {items.map((a) => (
            <option key={a.id} value={a.id}>
              {a.filename} · {a.project_name}
            </option>
          ))}
        </select>
      </label>
      <label className="block">
        {busy ? '正在保存…' : '上传到当前项目'}
        <input
          type="file"
          disabled={busy}
          accept={kind === 'image' ? 'image/png,image/jpeg,image/webp' : `${kind}/*`}
          className="mt-1 block w-full text-xs file:mr-2 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-2 file:text-slate-100"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) void attach(api.uploadGalleryAsset(file, { project_id: project || undefined }));
          }}
        />
      </label>
      {wf.slug.includes('-ingredients-') && (
        <label className="block">
          或选择 2–9 张图片合成参考拼图（按文件顺序排列）
          <input
            type="file"
            multiple
            disabled={busy}
            accept="image/jpeg,image/png,image/webp"
            className="mt-1 block w-full"
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []);
              e.target.value = '';
              if (files.length) void attach(ingredientSheet(files, project, aspect));
            }}
          />
        </label>
      )}
      {clips.length > 0 && (
        <label className="block">
          从语音工坊复制
          <select
            className="console-select mt-1 text-xs"
            disabled={busy}
            value=""
            onChange={(e) => {
              if (e.target.value) void attach(api.importSpeechClip(e.target.value, project));
            }}
          >
            <option value="" disabled>
              选择一段已合成的语音
            </option>
            {clips.map((clip) => (
              <option value={clip.id} key={clip.id}>
                {clip.voice} · {clip.text.slice(0, 48)}
              </option>
            ))}
          </select>
        </label>
      )}
      {id &&
        (kind === 'audio' ? (
          <audio
            className="w-full"
            aria-label={caption}
            controls
            preload="none"
            src={buildGalleryMediaUrl(id)}
          />
        ) : kind === 'video' ? (
          <video
            className="max-h-52 w-full rounded bg-black"
            width="480"
            height="270"
            aria-label={caption}
            controls
            preload="metadata"
            src={buildGalleryMediaUrl(id)}
          />
        ) : (
          !wf.param_mapping?.tracks && (
            <img
              className="h-32 w-full rounded bg-well object-contain"
              src={buildGalleryMediaUrl(id)}
              alt={caption}
            />
          )
        ))}
      {error && (
        <p className="text-rose-300" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

export function StudioInputs({
  wf,
  value,
  set,
  project,
  width,
  height,
}: {
  wf: Workflow;
  value: StudioOptions;
  set: React.Dispatch<React.SetStateAction<StudioOptions>>;
  project: string;
  width: number;
  height: number;
}) {
  const map = wf.param_mapping ?? {};
  const patch = (fields: StudioOptions) => set((prev) => ({ ...prev, ...fields }));
  const slots = inputRoles(wf);
  const chain = value.postprocess ?? [];
  const canChain = wf.category === 'video' && !!wf.preparation?.size_step;
  const minDuration =
    wf.engine_family === 'ace_step' ? 1 : ['mmaudio', 'void'].includes(wf.engine_family) ? 0.1 : 0;
  const numbers = [
    ['start_sec', '素材起点（秒）', 0, 100000, 'any'],
    [
      'duration_sec',
      minDuration ? '时长（秒）' : '时长（秒，0 至结尾）',
      minDuration,
      wf.engine_family === 'mmaudio' ? 8 : 1000,
      'any',
    ],
    ['scale_by', '放大倍率', 0.25, 8, 'any'],
    ['multiplier', '补帧倍率', 2, 16, 1],
    ['bpm', '速度（BPM）', 10, 300, 1],
  ] as const;
  return (
    <div className="space-y-4 text-xs leading-relaxed text-slate-300">
      {slots.length > 0 && (
        <fieldset className="min-w-0 border-t border-hairline pt-2">
          <legend className="pr-3 font-semibold text-cyan-200">输入素材</legend>
          <div className={`grid gap-4 ${slots.length > 1 ? 'sm:grid-cols-2' : ''}`}>
            {slots.map((role) => (
              <MediaSlot
                key={role}
                aspect={Math.max(0.125, Math.min(width / height, 8))}
                role={role}
                wf={wf}
                project={project}
                id={value.media?.[role]}
                onChange={(id) =>
                  set((prev) => ({
                    ...prev,
                    media: { ...prev.media, [role]: id },
                    ...(role === 'image' ? { tracks: [] } : {}),
                  }))
                }
              />
            ))}
          </div>
        </fieldset>
      )}
      {map.tracks && (
        <MotionEditor
          width={width}
          height={height}
          image={value.media?.image}
          paths={value.tracks ?? []}
          onChange={(tracks) => patch({ tracks })}
        />
      )}
      {map.mask_prompt && (
        <label className="field-label">
          要移除的物体 *
          <input
            className="console-input mt-1 text-xs"
            required
            maxLength={512}
            value={value.mask_prompt ?? ''}
            onChange={(e) => patch({ mask_prompt: e.target.value })}
          />
        </label>
      )}
      {map.lyrics && (
        <label className="field-label">
          歌词（可选）
          <textarea
            className="console-input mt-1 text-xs"
            rows={5}
            maxLength={16384}
            value={value.lyrics ?? ''}
            onChange={(e) => patch({ lyrics: e.target.value })}
          />
        </label>
      )}
      {numbers.some(([key]) => map[key]) && (
        <div className="grid grid-cols-2 gap-3">
          {numbers.map(
            ([key, title, min, max, step]) =>
              map[key] && (
                <label key={key}>
                  {title}
                  <input
                    type="number"
                    className="console-input mt-1 text-xs"
                    min={min}
                    max={max}
                    step={step}
                    required
                    value={value[key] ?? ''}
                    onChange={(e) =>
                      patch({ [key]: e.target.value === '' ? undefined : e.target.valueAsNumber })
                    }
                  />
                </label>
              )
          )}
        </div>
      )}
      {canChain && (
        <details className="border-t border-hairline pt-3">
          <summary className="cursor-pointer text-cyan-200">
            {filters[wf.slug] ? '分段与合并 · ' : ''}追加视频后期（{chain.length}/3）
          </summary>
          {filters[wf.slug] && (
            <label className="mt-3 block">
              每段秒数（留空不分段，最多 32 段）
              <input
                type="number"
                min={1}
                max={120}
                className="console-input mt-1 text-xs"
                value={value.segment_sec ?? ''}
                onChange={(e) => patch({ segment_sec: e.target.value ? +e.target.value : undefined })}
              />
              <span className="text-slate-400">
                需指定总时长。各段在同一工作流内独立处理后合并，边界可能不连续。
              </span>
            </label>
          )}
          <ol className="my-2">
            {chain.map((slug, i) => (
              <li key={slug} className="flex items-center justify-between gap-2">
                {i + 1}. {filters[slug]}
                <button
                  type="button"
                  className="btn-ghost text-xs"
                  aria-label={`移除 ${filters[slug]}`}
                  onClick={() => patch({ postprocess: chain.filter((s) => s !== slug) })}
                >
                  移除
                </button>
              </li>
            ))}
          </ol>
          <label>
            按顺序处理，只导出最终视频
            <select
              disabled={chain.length >= 3}
              className="console-select mt-1 text-xs"
              value=""
              onChange={(e) => patch({ postprocess: [...chain, e.target.value] })}
            >
              <option value="" disabled>
                添加超分或补帧
              </option>
              {Object.entries(filters).map(
                ([slug, name]) =>
                  slug !== wf.slug &&
                  !chain.includes(slug) && (
                    <option key={slug} value={slug}>
                      {name}
                    </option>
                  )
              )}
            </select>
          </label>
        </details>
      )}
    </div>
  );
}
