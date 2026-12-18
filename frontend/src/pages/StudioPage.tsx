import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Archive,
  Brush,
  Clapperboard,
  FileText,
  FolderPlus,
  Image as ImageIcon,
  Layers,
  LayoutTemplate,
  ListChecks,
  Loader2,
  Palette,
  Play,
  Plus,
  RefreshCw,
  Rocket,
  RotateCcw,
  Search,
  Sparkles,
  Star,
  Trash2,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import { api, buildGalleryMediaUrl } from '../lib/api';
import { formatDateTime } from '../lib/format';
import type {
  AccountResponse,
  GalleryAssetResponse,
  RuntimeResponse,
  SavedSecretResponse,
  NotebookInfo,
  StudioLoraSlot,
  StudioProjectResponse,
  StudioTaskResponse,
  StudioWorkflowResponse,
} from '../types/api';
import { MaskEditorModal } from '../components/MaskEditorModal';
import { Modal } from '../components/Modal';
import { MossLayoutModal } from '../components/MossLayoutModal';
import { PromptParserModal } from '../components/PromptParserModal';
import { StatusBadge } from '../components/StatusBadge';
import { StudioClipEditor } from '../components/StudioClipEditor';
import { StudioExecution, STATION, isStudioRuntime } from '../components/StudioExecution';
import { StudioInputs, goal, inputRoles, optionsFor, reuseRole, type StudioOptions } from '../components/StudioInputs';
import { useToast } from '../components/Toast';

interface StudioPageProps {
  accounts: AccountResponse[];
  runtimes: RuntimeResponse[];
  savedSecrets: SavedSecretResponse[];
  notebooks: NotebookInfo[];
  onRefresh: () => Promise<void>;
  mock: boolean;
}

type StudioSubTab = 'compose' | 'tasks' | 'gallery' | 'workflows';

const RESOLUTION_TIERS = [
  { id: '1k', label: '1K', base: 1024 },
  { id: '2k', label: '2K', base: 1536 },
  { id: '4k', label: '4K', base: 2048 },
];

const ASPECT_RATIOS: Array<{ id: string; label: string; rw: number; rh: number }> = [
  { id: '1:1', label: '1:1', rw: 1, rh: 1 },
  { id: '2:3', label: '2:3', rw: 2, rh: 3 },
  { id: '3:2', label: '3:2', rw: 3, rh: 2 },
  { id: '3:4', label: '3:4', rw: 3, rh: 4 },
  { id: '4:3', label: '4:3', rw: 4, rh: 3 },
  { id: '16:9', label: '16:9', rw: 16, rh: 9 },
  { id: '9:16', label: '9:16', rw: 9, rh: 16 },
];

const MAX_REFERENCE_ASSETS = 9;

const CATEGORY_LABELS: Record<string, string> = {
  video: '视频生成',
  model: '3D 模型',
  audio: '音频生成',
  image: '图像 / 排版',
  upscale: '超分精修',
  inpaint: '局部重绘',
  custom: '自定义',
};

function computeDims(base: number, rw: number, rh: number, multiple = 32): [number, number] {
  const scale = base / Math.sqrt(rw * rh);
  const w = Math.max(256, Math.round((rw * scale) / multiple) * multiple);
  const h = Math.max(256, Math.round((rh * scale) / multiple) * multiple);
  return [w, h];
}

function alignH3FramesPreview(frames: number): number {
  const clamped = Math.max(5, Math.min(frames, 3600));
  if ((clamped - 5) % 17 === 0) return clamped;
  return Math.min(3592, 5 + 17 * Math.ceil((clamped - 5) / 17));
}

function alignLtxFramesPreview(frames: number): number {
  const clamped = Math.max(9, Math.min(frames, 481));
  return 1 + 8 * Math.ceil((clamped - 1) / 8);
}

export const StudioPage: React.FC<StudioPageProps> = ({ accounts, runtimes, savedSecrets, notebooks, onRefresh, mock }) => {
  const toast = useToast();
  const composeRef = useRef<HTMLFormElement>(null);
  const uploadAssetRef = useRef<HTMLInputElement | null>(null);

  const [subTab, setSubTab] = useState<StudioSubTab>('compose');
  const [loading, setLoading] = useState(true);
  const [projects, setProjects] = useState<StudioProjectResponse[]>([]);
  const [workflows, setWorkflows] = useState<StudioWorkflowResponse[]>([]);
  const [tasks, setTasks] = useState<StudioTaskResponse[]>([]);
  const [assets, setAssets] = useState<GalleryAssetResponse[]>([]);

  // Compose state
  const [workflowSlug, setWorkflowSlug] = useState('minimax-h3-fl2va-t2v');
  const [options, setOptions] = useState<StudioOptions>({});
  const [purpose, setPurpose] = useState('');
  const [projectId, setProjectId] = useState<string>('');
  const [targetRuntimeId, setTargetRuntimeId] = useState<string>('');
  const [targetAccountId, setTargetAccountId] = useState<string>('');
  const [title, setTitle] = useState('');
  const [prompt, setPrompt] = useState('');
  const [negativePrompt, setNegativePrompt] = useState('blurry, lowres, watermark, deformed');
  const [resTier, setResTier] = useState('1k');
  const [width, setWidth] = useState(1280);
  const [height, setHeight] = useState(736);
  const [steps, setSteps] = useState(8);
  const [cfg, setCfg] = useState(5.0);
  const [shift, setShift] = useState(3.5);
  const [seed, setSeed] = useState('');
  const [frames, setFrames] = useState(124);
  const [rifeFps, setRifeFps] = useState(0);
  const [crf, setCrf] = useState(18);
  const [mossVariant, setMossVariant] = useState<'sft' | 'base'>('sft');
  const [seedvr2Preset, setSeedvr2Preset] = useState<'full_hd' | 'balanced' | 'low_vram'>('balanced');
  const [denoise, setDenoise] = useState(0.65);
  const [growMaskBy, setGrowMaskBy] = useState(12);
  const [loras, setLoras] = useState<StudioLoraSlot[]>([]);
  const [newLoraName, setNewLoraName] = useState('');
  const [maskAsset, setMaskAsset] = useState<GalleryAssetResponse | null>(null);
  // Ordered: H3 workflows read them as reference images 1..9, or as keyframes along the timeline.
  const [referenceAssets, setReferenceAssets] = useState<GalleryAssetResponse[]>([]);
  const [guideTailFrames, setGuideTailFrames] = useState(5);
  const [submitting, setSubmitting] = useState(false);

  // Modals
  const [parserOpen, setParserOpen] = useState(false);
  const [mossOpen, setMossOpen] = useState(false);
  const [maskOpen, setMaskOpen] = useState(false);
  const [importWfOpen, setImportWfOpen] = useState(false);
  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const [newProjectName, setNewProjectName] = useState('');
  const [newProjectDesc, setNewProjectDesc] = useState('');

  // Import custom workflow state
  const [wfSlug, setWfSlug] = useState('');
  const [wfName, setWfName] = useState('');
  const [wfCategory, setWfCategory] = useState('custom');
  const [wfFamily, setWfFamily] = useState('generic');
  const [wfJsonText, setWfJsonText] = useState('{}');
  // Replacing the node graph of an existing workflow (built-in presets included)
  const [graphTarget, setGraphTarget] = useState<StudioWorkflowResponse | null>(null);
  const [graphJsonText, setGraphJsonText] = useState('');

  // Gallery filters & multi-select
  const [galleryProjectFilter, setGalleryProjectFilter] = useState<string>('');
  const [galleryKindFilter, setGalleryKindFilter] = useState<string>('');
  const [galleryFavOnly, setGalleryFavOnly] = useState(false);
  const [gallerySearch, setGallerySearch] = useState('');
  const [selectedAssetIds, setSelectedAssetIds] = useState<string[]>([]);
  const [bulkMoveTarget, setBulkMoveTarget] = useState<string>('');
  const [zipping, setZipping] = useState(false);
  const [editAssets, setEditAssets] = useState<GalleryAssetResponse[]>([]);
  const selectedVideos = selectedAssetIds.map(id => assets.find(a => a.id === id))
    .filter((a): a is GalleryAssetResponse => a?.kind === 'video');

  const activeRuntimes = useMemo(() => runtimes.filter(isStudioRuntime), [runtimes]);
  const targetRuntime = activeRuntimes.find(r => r.id === targetRuntimeId);
  const accountId = targetRuntime?.account_id || targetAccountId || accounts[0]?.id;
  const availableRuntime = targetRuntime || activeRuntimes.find(r => r.account_id === accountId && r.status === 'running')
    || activeRuntimes.find(r => r.account_id === accountId);
  const visibleWorkflows = workflows.filter(w => !purpose || purpose === goal(w));

  const selectedWorkflow = useMemo(
    () => workflows.find((w) => w.slug === workflowSlug) ?? workflows[0] ?? null,
    [workflows, workflowSlug]
  );

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [p, w, t, g] = await Promise.all([
        api.listStudioProjects(),
        api.listStudioWorkflows(),
        api.listStudioTasks(80),
        api.listGalleryAssets({
          project_id: galleryProjectFilter || undefined,
          kind: galleryKindFilter || undefined,
          favorites_only: galleryFavOnly,
          search: gallerySearch.trim() || undefined,
        }),
      ]);
      setProjects(p);
      setWorkflows(w);
      setTasks(t);
      setAssets(g);
      if (!projectId && p.length > 0) setProjectId(p[0].id);
    } catch (err) {
      toast.error('加载创作工坊失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [galleryProjectFilter, galleryKindFilter, galleryFavOnly, gallerySearch, projectId, toast]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // The server owns dispatch and archiving. Only refresh active tasks while this panel is visible.
  useEffect(() => {
    if (!tasks.some(t => t.status === 'running' || (t.status === 'queued' && t.runtime_id))) return;
    let canceled = false;
    const timer = window.setInterval(async () => {
      if (document.visibilityState !== 'visible') return;
      try {
        const next = await api.listStudioTasks(80);
        if (canceled) return;
        if (next.some(t => t.status === 'completed' && tasks.find(old => old.id === t.id)?.status !== 'completed')) {
          await loadAll();
        } else setTasks(next);
      } catch { /* keep the current list, retry on the next tick */ }
    }, 6000);
    return () => { canceled = true; window.clearInterval(timer); };
  }, [tasks, loadAll]);

  // Apply defaults when switching workflow
  const selectWorkflow = (wf: StudioWorkflowResponse) => {
    setWorkflowSlug(wf.slug);
    if (purpose && goal(wf) !== purpose) setPurpose('');
    setOptions(optionsFor(wf));
    setSeed('');
    setRifeFps(0);
    setCrf(18);
    if (wf.preparation?.size_step) {
      setReferenceAssets([]);
      setMaskAsset(null);
    }
    const d = wf.default_params || {};
    if (typeof d.width === 'number') setWidth(d.width);
    if (typeof d.height === 'number') setHeight(d.height);
    if (typeof d.steps === 'number') setSteps(d.steps);
    if (typeof d.cfg === 'number') setCfg(d.cfg);
    if (typeof d.shift === 'number') setShift(d.shift);
    if (typeof d.frames === 'number') setFrames(d.frames);
    if (typeof d.denoise === 'number') setDenoise(d.denoise);
    if (typeof d.grow_mask_by === 'number') setGrowMaskBy(d.grow_mask_by);
    if (d.moss_variant === 'base' || d.moss_variant === 'sft') setMossVariant(d.moss_variant);
    setGuideTailFrames(typeof d.guide_tail_frames === 'number' ? d.guide_tail_frames : 5);
    setLoras(wf.lora_slots ?? []);
  };

  const addReferenceAsset = (asset: GalleryAssetResponse) => {
    setReferenceAssets((prev) =>
      prev.some((a) => a.id === asset.id) ? prev : [...prev, asset].slice(0, MAX_REFERENCE_ASSETS)
    );
  };

  const validateTask = () => {
    if (!selectedWorkflow || submitting) return false;
    if (!prompt.trim() && showPrompt && selectedWorkflow.category !== 'upscale') {
      toast.warning('请填写正向提示词（或使用 MOSS 排版 / 分镜批量解析器）');
      return;
    }
    if (inputRoles(selectedWorkflow).some(role => !options.media?.[role])) {
      toast.warning('请先选择或上传所需素材');
      return;
    }
    if (mapping.tracks && (!options.tracks?.length || options.tracks.some(path => path.length < 2))) {
      toast.warning('请在首帧上绘制轨迹，每条至少两个点');
      return;
    }
    if (options.segment_sec && (!options.duration_sec || options.duration_sec > 32 * options.segment_sec)) {
      toast.warning('分段需要指定总时长，且不能超过 32 段');
      return;
    }
    if (composeRef.current?.querySelector('input[type=file]:disabled')) {
      toast.warning('素材正在上传，请等待保存完成');
      return;
    }
    if (targetRuntimeId && !targetRuntime) {
      toast.warning('原实例已不可用，请重新选择执行目标');
      setTargetRuntimeId('');
      return;
    }
    return true;
  };

  const handleSubmitTask = async (launched?: RuntimeResponse) => {
    if (!launched && !validateTask()) return;
    setSubmitting(true);
    try {
      const created = await api.createStudioTask({
        workflow_slug: selectedWorkflow.slug,
        project_id: projectId || null,
        runtime_id: launched?.id || targetRuntimeId || null,
        account_id: launched?.account_id || accountId,
        ...options,
        title: title.trim() || undefined,
        prompt: showPrompt ? prompt.trim() : '',
        negative_prompt: showNegative ? negativePrompt.trim() : '',
        width: showSize ? width : undefined,
        height: showSize ? height : undefined,
        steps: showSteps ? steps : undefined,
        cfg: showCfg ? cfg : undefined,
        shift: !isMapped || mapping.shift ? shift : undefined,
        seed: showSeed && seed.trim() ? parseInt(seed, 10) : undefined,
        frames: showFrames ? frames : undefined,
        rife_fps: selectedWorkflow.engine_family === 'minimax_h3' ? rifeFps : undefined,
        crf: selectedWorkflow.engine_family === 'minimax_h3' ? crf : undefined,
        moss_variant: selectedWorkflow.engine_family === 'moss' ? mossVariant : undefined,
        seedvr2_preset: selectedWorkflow.engine_family === 'seedvr2' ? seedvr2Preset : undefined,
        denoise: selectedWorkflow.category === 'inpaint' ? denoise : undefined,
        grow_mask_by: selectedWorkflow.category === 'inpaint' ? growMaskBy : undefined,
        guide_tail_frames: isContinuation ? guideTailFrames : undefined,
        reference_asset_ids: trusted ? [] : referenceAssets.map((a) => a.id),
        mask_asset_id: trusted ? null : maskAsset?.id ?? null,
        loras,
        auto_dispatch: true,
      });
      if (created.status === 'failed') toast.error('执行失败', created.error_message);
      else toast.success(
        `快照任务已入队 (${created.status})`,
        created.alignment_notes[0] || `工作流 ${created.workflow_name}`
      );
      await loadAll();
      setSubTab(created.status === 'completed' ? 'gallery' : 'tasks');
    } catch (err) {
      toast.error(launched ? '任务创建失败，实例仍可能计费，请前往实例管理检查' : '提交任务失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleReuseFromAsset = (asset: GalleryAssetResponse, overrideWorkflowSlug?: string) => {
    const targetSlug = overrideWorkflowSlug || asset.workflow_slug;
    const wf = workflows.find((w) => w.slug === targetSlug);
    if (wf) {
      selectWorkflow(wf);
    }
    setPrompt(asset.prompt || '');
    setNegativePrompt(asset.negative_prompt || '');
    if (overrideWorkflowSlug && wf) {
      const role = reuseRole(wf, asset.kind);
      if (role) setOptions({ ...optionsFor(wf), media: { [role]: asset.id } });
      else setReferenceAssets([asset]);
      setSubTab('compose');
      toast.success(`已载入素材到 ${wf.name}`);
      return;
    }
    if (asset.width) setWidth(asset.width);
    if (asset.height) setHeight(asset.height);
    const p = asset.params || {};
    if (typeof p.steps === 'number') setSteps(p.steps);
    if (typeof p.cfg === 'number') setCfg(p.cfg);
    if (typeof p.shift === 'number') setShift(p.shift);
    if (typeof p.seed === 'number') setSeed(String(p.seed));
    if (typeof p.frames === 'number') setFrames(p.frames);
    if (wf?.preparation?.size_step) {
      const next = optionsFor(wf);
      for (const key of ['start_sec', 'duration_sec', 'multiplier', 'scale_by', 'bpm'] as const) {
        const n = p[key];
        if (wf.param_mapping?.[key] && typeof n === 'number') next[key] = n;
      }
      if (typeof p.lyrics === 'string' && wf.param_mapping?.lyrics) next.lyrics = p.lyrics;
      if (typeof p.mask_prompt === 'string' && wf.param_mapping?.mask_prompt) next.mask_prompt = p.mask_prompt;
      setOptions(next);
    }
    setSubTab('compose');
    toast.success('已回填生成参数，请检查输入素材');
  };

  const handleUploadAsset = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      await api.uploadGalleryAsset(file, { project_id: galleryProjectFilter || projectId || undefined });
      toast.success(`已上传素材 ${file.name}`);
      await loadAll();
    } catch (err) {
      toast.error('上传失败', err instanceof Error ? err.message : String(err));
    }
  };

  const handleDownloadZip = async () => {
    if (selectedAssetIds.length === 0) return;
    setZipping(true);
    try {
      const blob = await api.downloadGalleryZip(selectedAssetIds, true);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `colab-studio-${selectedAssetIds.length}items.zip`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      toast.success(`已打包下载 ${selectedAssetIds.length} 项作品（含参数 JSON 旁车）`);
    } catch (err) {
      toast.error('ZIP 打包失败', err instanceof Error ? err.message : String(err));
    } finally {
      setZipping(false);
    }
  };

  const handleBulkMove = async () => {
    if (selectedAssetIds.length === 0) return;
    try {
      await api.bulkMoveGalleryAssets(selectedAssetIds, bulkMoveTarget || null);
      toast.success(`已将 ${selectedAssetIds.length} 项作品移入目标项目`);
      setSelectedAssetIds([]);
      await loadAll();
    } catch (err) {
      toast.error('移动失败', err instanceof Error ? err.message : String(err));
    }
  };

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newProjectName.trim()) return;
    try {
      await api.createStudioProject({
        name: newProjectName.trim(),
        description: newProjectDesc.trim(),
      });
      toast.success(`已新建项目文件夹「${newProjectName.trim()}」`);
      setNewProjectName('');
      setNewProjectDesc('');
      setNewProjectOpen(false);
      await loadAll();
    } catch (err) {
      toast.error('创建项目失败', err instanceof Error ? err.message : String(err));
    }
  };

  const handleImportWorkflow = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!wfSlug.trim() || !wfName.trim()) {
      toast.warning('请填写工作流 Slug 和显示名称');
      return;
    }
    let parsedJson: Record<string, unknown> = {};
    try {
      parsedJson = JSON.parse(wfJsonText) as Record<string, unknown>;
    } catch {
      toast.error('工作流 JSON 格式不合法');
      return;
    }
    try {
      await api.createStudioWorkflow({
        slug: wfSlug.trim(),
        name: wfName.trim(),
        category: wfCategory,
        engine_family: wfFamily,
        workflow_json: parsedJson,
      });
      toast.success(`已导入工作流「${wfName.trim()}」`);
      setImportWfOpen(false);
      setWfSlug('');
      setWfName('');
      setWfJsonText('{}');
      await loadAll();
    } catch (err) {
      toast.error('导入工作流失败', err instanceof Error ? err.message : String(err));
    }
  };

  const handleReplaceGraph = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!graphTarget) return;
    let parsedJson: Record<string, unknown> = {};
    try {
      parsedJson = JSON.parse(graphJsonText) as Record<string, unknown>;
    } catch {
      toast.error('工作流 JSON 格式不合法');
      return;
    }
    try {
      await api.replaceStudioWorkflowGraph(graphTarget.id, parsedJson);
      toast.success(`已更新「${graphTarget.name}」的节点图`);
      setGraphTarget(null);
      setGraphJsonText('');
      await loadAll();
    } catch (err) {
      toast.error('更新节点图失败', err instanceof Error ? err.message : String(err));
    }
  };

  const isH3 = selectedWorkflow?.engine_family === 'minimax_h3';
  const isMoss = selectedWorkflow?.engine_family === 'moss';
  const isLtx = selectedWorkflow?.engine_family === 'ltx25';
  const trusted = Boolean(selectedWorkflow?.preparation?.size_step);
  const sizeStep = selectedWorkflow?.preparation?.size_step ?? (isLtx ? 64 : isH3 ? 32 : 16);
  // A workflow that ships its own graph and mapping says exactly which inputs a task may set.
  const mapping = selectedWorkflow?.param_mapping ?? {};
  const isMapped = Object.keys(mapping).length > 0;
  const showPrompt = !isMapped || Boolean(mapping.prompt);
  const showNegative = !isMapped || Boolean(mapping.negative_prompt);
  const showSize = !isMapped || Boolean(mapping.width && mapping.height);
  const showSeed = !isMapped || Boolean(mapping.seed);
  const showFrames = isMapped ? Boolean(mapping.frames) : selectedWorkflow?.category === 'video';
  const isWan = selectedWorkflow?.engine_family === 'wan22';
  const alignedFrames = isLtx ? alignLtxFramesPreview(frames) : isWan
    ? 1 + 4 * Math.ceil((Math.min(481, Math.max(5, frames)) - 1) / 4) : alignH3FramesPreview(frames);
  const fps = Number(selectedWorkflow?.default_params.fps || 24);
  const isContinuation =
    isH3 && (Boolean(mapping.source_video) || selectedWorkflow?.slug === 'minimax-h3-continue');
  const isSeedVR2 = selectedWorkflow?.engine_family === 'seedvr2';
  const alignedH3Frames = alignH3FramesPreview(frames);
  // Mapped workflows ignore steps / CFG unless their mapping has an input for them.
  const showSteps = !isMapped || Boolean(mapping.steps);
  const showCfg = !isMapped || Boolean(mapping.cfg);

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <Palette className="h-5 w-5 text-cyan-400" />
            创作工坊与离线图库（Studio）
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            关机后仍可整理素材、剪辑和排分镜。任务入队后，修改面板不会影响已提交的参数。
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="grid grid-cols-2 rounded-xl border border-hairline bg-panel p-1 text-xs sm:flex">
            {[
              { id: 'compose' as const, label: '创作台', icon: Wand2 },
              { id: 'tasks' as const, label: `快照队列 (${tasks.length})`, icon: ListChecks },
              { id: 'gallery' as const, label: `离线图库 (${assets.length})`, icon: ImageIcon },
              { id: 'workflows' as const, label: `工作流库 (${workflows.length})`, icon: Layers },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setSubTab(item.id)}
                  aria-pressed={subTab === item.id}
                  className={`inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 font-medium transition-colors ${
                    subTab === item.id
                      ? 'bg-cyan-500/15 text-cyan-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </div>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="btn-secondary px-2.5 py-2 text-xs"
            title="刷新"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* TAB 1: COMPOSE WORKBENCH */}
      {subTab === 'compose' && (
        <form ref={composeRef} onSubmit={(e) => { e.preventDefault(); void handleSubmitTask(); }} className="studio-form">
          <fieldset disabled={submitting} className="grid min-w-0 grid-cols-1 gap-5 lg:grid-cols-12">
          <legend className="sr-only">创作任务配置</legend>
          {/* Left: Prompt, Visual Tools & LoRAs */}
          <div className="min-w-0 space-y-4 lg:col-span-7">
            {/* Visual creative tools toolbar */}
            <div className="console-card flex flex-wrap items-center justify-between gap-2 p-3.5">
              <span className="text-xs font-medium text-slate-300">专业创作工具：</span>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setParserOpen(true)}
                  className="btn-secondary px-2.5 py-1.5 text-xs"
                >
                  <FileText className="h-3.5 w-3.5 text-cyan-400" />
                  混排分镜批量解析
                </button>
                <button
                  type="button"
                  onClick={() => setMossOpen(true)}
                  className="btn-secondary px-2.5 py-1.5 text-xs"
                >
                  <LayoutTemplate className="h-3.5 w-3.5 text-amber-400" />
                  MOSS 坐标排版
                </button>
                <button
                  type="button"
                  onClick={() => setMaskOpen(true)}
                  className="btn-secondary px-2.5 py-1.5 text-xs"
                >
                  <Brush className="h-3.5 w-3.5 text-rose-400" />
                  涂鸦蒙版编辑
                </button>
              </div>
            </div>

            {/* Prompts Card */}
            <div className="console-card space-y-3.5 p-5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <label className="field-label">创作用途
                  <select className="console-select mt-1 text-xs" value={purpose} onChange={e => {
                    const value = e.target.value;
                    const wf = workflows.find(w => goal(w) === value);
                    if (wf && goal(selectedWorkflow) !== value) selectWorkflow(wf);
                    setPurpose(value);
                  }}>
                    <option value="">全部用途（{workflows.length}）</option>
                    {[...new Set(workflows.map(goal))].map(g => <option key={g} value={g}>{g}</option>)}
                  </select>
                </label>
                <div className="row-start-3 sm:col-start-2 sm:row-start-1">
                  <label className="field-label" htmlFor="studio-project">归档项目文件夹</label>
                  <select id="studio-project" value={projectId} onChange={(e) => setProjectId(e.target.value)} className="console-select text-xs">
                    {projects.map(p => <option key={p.id} value={p.id}>{p.name} ({p.asset_count} 作品)</option>)}
                  </select>
                </div>
                <div className="min-w-0 sm:col-span-2">
                  <label className="field-label" htmlFor="studio-workflow">选择工作流模板</label>
                  <select
                    id="studio-workflow" value={workflowSlug}
                    onChange={(e) => {
                      const wf = workflows.find((w) => w.slug === e.target.value);
                      if (wf) selectWorkflow(wf);
                    }}
                    className="console-select text-xs"
                  >
                    {visibleWorkflows.map((wf) => (
                      <option key={wf.slug} value={wf.slug}>
                        [{CATEGORY_LABELS[wf.category] || wf.category}] {wf.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              {selectedWorkflow && <div className="space-y-1.5 break-words border-l-2 border-cyan-500/40 pl-3 text-xs leading-relaxed text-slate-400">
                <p>{selectedWorkflow.description}</p>
                {trusted && (
                  <p className="text-cyan-200">
                    {[
                      selectedWorkflow.preparation?.verified_on?.length
                        ? `所选模板已在 ${selectedWorkflow.preparation.verified_on.join('、')} 实测`
                        : '',
                      ...(selectedWorkflow.preparation?.verified_chains ?? []),
                    ].filter(Boolean).join('；') || '所选模板尚未在 Colab 真机验证'}
                  </p>
                )}
              </div>}
              {selectedWorkflow && <StudioInputs key={selectedWorkflow.slug} wf={selectedWorkflow} project={projectId} value={options} set={setOptions} width={width} height={height} />}

              <div>
                <label className="field-label" htmlFor="studio-title">任务标题（可选）</label>
                <input id="studio-title"
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="留空则自动取提示词前段"
                  className="console-input text-xs"
                />
              </div>

              {showPrompt && <div>
                <label className="field-label" htmlFor="studio-prompt">{workflowSlug === 'post-sam3' ? '要分割的物体' : workflowSlug === 'void-remove' ? '移除后的场景' : selectedWorkflow?.engine_family === 'ace_step' ? '音乐风格与乐器' : isMoss ? '正向提示词 / MOSS 排版 JSON' : '正向提示词'} *</label>
                <textarea id="studio-prompt" required={selectedWorkflow?.category !== 'upscale'}
                  rows={4}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder={isMoss ? "描述画面或使用上方坐标排版工具" : "输入与所选工作流相关的描述"}
                  className="console-input text-xs"
                />
              </div>}

              {showNegative && <div>
                <label className="field-label" htmlFor="studio-negative">负向提示词</label>
                <textarea id="studio-negative"
                  rows={2}
                  value={negativePrompt}
                  onChange={(e) => setNegativePrompt(e.target.value)}
                  className="console-input text-xs"
                />
              </div>}

              {/* Attached reference / mask indicators */}
              {!trusted && (referenceAssets.length > 0 || maskAsset) && (
                <div className="flex flex-wrap gap-2 pt-1 text-xs">
                  {referenceAssets.map((asset, index) => (
                    <span
                      key={asset.id}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-cyan-200"
                    >
                      参考素材 {referenceAssets.length > 1 ? `#${index + 1}` : ''}: {asset.filename}
                      <button
                        type="button"
                        aria-label={`移除参考素材 ${asset.filename}`}
                        onClick={() => setReferenceAssets((prev) => prev.filter((a) => a.id !== asset.id))}
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  ))}
                  {maskAsset && (
                    <span className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-rose-200">
                      局部蒙版: {maskAsset.filename} (denoise {denoise})
                      <button type="button" onClick={() => setMaskAsset(null)}>
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Multi-LoRA Slot Manager */}
            {(!trusted || loras.length > 0 || selectedWorkflow.required_models?.some(m => m.folder === 'diffusion_models')) &&
            <details className="console-card space-y-3 p-4">
              <summary className="cursor-pointer text-xs text-slate-300">LoRA 槽位 ({loras.length})</summary>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-200">
                  多 LoRA 独立槽位与动态串接 ({loras.length})
                </span>
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    aria-label="LoRA 文件名" value={newLoraName}
                    onChange={(e) => setNewLoraName(e.target.value)}
                    placeholder="添加 LoRA 文件名..."
                    className="console-input w-48 py-1 font-mono text-[11px]"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      if (!newLoraName.trim()) return;
                      setLoras((prev) => [
                        ...prev,
                        {
                          name: newLoraName.trim(),
                          strength_model: 0.85,
                          strength_clip: 0.85,
                          enabled: true,
                        },
                      ]);
                      setNewLoraName('');
                    }}
                    className="btn-secondary px-2 py-1 text-xs"
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {loras.length === 0 ? (
                <p className="text-[11px] text-slate-500">
                  当前未挂载 LoRA，可在右上角输入权重文件名动态串接到工作流链尾。
                </p>
              ) : (
                <div className="space-y-2">
                  {loras.map((lora, idx) => (
                    <div
                      key={idx}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-hairline bg-well px-3 py-2 text-xs"
                    >
                      <label className="flex min-w-0 flex-1 items-center gap-2">
                        <input
                          type="checkbox"
                          checked={lora.enabled}
                          onChange={(e) =>
                            setLoras((prev) =>
                              prev.map((l, i) =>
                                i === idx ? { ...l, enabled: e.target.checked } : l
                              )
                            )
                          }
                          className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-emerald-500"
                        />
                        <span className="truncate font-mono text-[11px] text-slate-200">
                          {lora.name}
                        </span>
                      </label>
                      <div className="flex items-center gap-2 font-mono text-[11px]">
                        <span className="text-slate-400">权重</span>
                        <input
                          type="number"
                          step={0.05}
                          min={0}
                          max={2}
                          value={lora.strength_model}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value) || 0;
                            setLoras((prev) =>
                              prev.map((l, i) =>
                                i === idx ? { ...l, strength_model: v, strength_clip: v } : l
                              )
                            );
                          }}
                          className="w-16 rounded border border-hairline bg-panel px-1.5 py-0.5 text-slate-200"
                        />
                        <button
                          type="button"
                          onClick={() => setLoras((prev) => prev.filter((_, i) => i !== idx))}
                          className="text-slate-500 hover:text-rose-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </details>}
          </div>

          {/* Right: Resolution, Engine Constraints & Execution Target */}
          <div className="min-w-0 space-y-4 lg:col-span-5">
            <div className="console-card space-y-4 p-5">
              <div className="flex items-center justify-between border-b border-hairline pb-2.5">
                <span className="text-xs font-semibold text-slate-200">画幅、引擎参数与算力目标</span>
                <span className="font-mono text-[11px] text-cyan-300">
                  {showSize ? `${width}×${height}` : null}
                </span>
              </div>

              {/* 1K/2K/4K + 7 Aspect Ratios */}
              {showSize && <div className="space-y-2">
                <div className="flex items-center gap-1.5">
                  <span className="text-[11px] text-slate-400">档位：</span>
                  {RESOLUTION_TIERS.map((tier) => (
                    <button
                      key={tier.id}
                      type="button"
                      onClick={() => setResTier(tier.id)}
                      className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                        resTier === tier.id
                          ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200'
                          : 'border-hairline bg-well text-slate-400'
                      }`}
                    >
                      {tier.label}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {ASPECT_RATIOS.map((ar) => (
                    <button
                      key={ar.id}
                      type="button"
                      onClick={() => {
                        const base =
                          RESOLUTION_TIERS.find((t) => t.id === resTier)?.base ?? 1024;
                        const [w, h] = computeDims(base, ar.rw, ar.rh, sizeStep);
                        setWidth(w);
                        setHeight(h);
                      }}
                      className="rounded-md border border-hairline bg-well px-2 py-1 font-mono text-[11px] text-slate-300 hover:border-cyan-500/45 hover:text-cyan-200"
                    >
                      {ar.label}
                    </button>
                  ))}
                </div>
              </div>}

              <div className="grid grid-cols-2 gap-3">
                {showSize && <>
                <div>
                  <label className="field-label" htmlFor="studio-width">宽度 (Width)</label>
                  <input id="studio-width"
                    type="number"
                    step={sizeStep} min={64} max={8192}
                    value={width}
                    onChange={(e) => setWidth(parseInt(e.target.value, 10) || 1024)}
                    className="console-input font-mono text-xs"
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="studio-height">高度 (Height)</label>
                  <input id="studio-height"
                    type="number"
                    step={sizeStep} min={64} max={8192}
                    value={height}
                    onChange={(e) => setHeight(parseInt(e.target.value, 10) || 768)}
                    className="console-input font-mono text-xs"
                  />
                </div>
                </>}
                {showSteps && (
                <div>
                  <label className="field-label" htmlFor="studio-steps">Steps</label>
                  <input id="studio-steps"
                    type="number"
                    min={1}
                    max={200}
                    value={steps}
                    onChange={(e) => setSteps(parseInt(e.target.value, 10) || 20)}
                    className="console-input font-mono text-xs"
                  />
                </div>
                )}
                {showCfg && (
                <div>
                  <label className="field-label" htmlFor="studio-cfg">CFG Scale</label>
                  <input id="studio-cfg"
                    type="number"
                    min={0} max={30} step={0.1}
                    value={cfg}
                    onChange={(e) => setCfg(Number(e.target.value))}
                    className="console-input font-mono text-xs"
                  />
                </div>
                )}
              </div>

              {!isH3 && showFrames && <div className="flex flex-wrap items-end justify-between gap-2 rounded-lg bg-well p-3 text-xs text-slate-300">
                <label>帧数 {isLtx ? '(8k+1)' : isWan ? '(4k+1)' : selectedWorkflow.engine_family.includes('h3') ? '(5+17k)' : ''}
                  <input type="number" min={1} max={isLtx || isWan ? 481 : 3600} value={frames}
                    onChange={e => setFrames(+e.target.value)} className="console-input mt-1 block w-32 text-xs" />
                </label>
                {(isWan || isLtx || selectedWorkflow.engine_family.includes('h3')) && <p className="text-cyan-200">对齐后 {alignedFrames} 帧 ≈ {(alignedFrames / fps).toFixed(2)} 秒 @ {fps} fps</p>}
              </div>}

              {/* Engine-specific panels */}
              {isH3 && (
                <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-3 space-y-2.5 text-xs">
                  <div className="flex items-center justify-between font-medium text-cyan-200">
                    <span>MiniMax H3 硬约束对齐</span>
                    <span className="font-mono text-[11px]">
                      对齐后 {alignedH3Frames} 帧 ≈ {(alignedH3Frames / 24).toFixed(2)}s @ 24fps
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <label className="field-label" htmlFor="studio-h3-length">帧数 (5+17k)</label>
                      <input id="studio-h3-length"
                        type="number"
                        value={frames}
                        onChange={(e) => setFrames(parseInt(e.target.value, 10) || 124)}
                        className="console-input py-1 font-mono text-xs"
                      />
                    </div>
                    <div>
                      <label className="field-label" htmlFor="studio-rife">RIFE 补帧</label>
                      <select id="studio-rife"
                        value={rifeFps}
                        onChange={(e) => setRifeFps(parseInt(e.target.value, 10))}
                        className="console-select py-1 text-xs"
                      >
                        <option value={0}>关闭 (24fps)</option>
                        <option value={48}>48fps</option>
                        <option value={60}>60fps</option>
                      </select>
                    </div>
                    <div>
                      <label className="field-label" htmlFor="studio-crf">CRF 画质</label>
                      <input id="studio-crf"
                        type="number"
                        min={0}
                        max={30}
                        value={crf}
                        onChange={(e) => setCrf(parseInt(e.target.value, 10) || 18)}
                        className="console-input py-1 font-mono text-xs"
                      />
                    </div>
                  </div>
                  {isContinuation && (
                    <div className="grid grid-cols-3 gap-2">
                      <div>
                        <label className="field-label" htmlFor="studio-tail">续写重叠帧 (5+17k)</label>
                        <select id="studio-tail"
                          value={guideTailFrames}
                          onChange={(e) => setGuideTailFrames(parseInt(e.target.value, 10))}
                          className="console-select py-1 text-xs"
                        >
                          {[5, 22, 39].map((n) => (
                            <option key={n} value={n}>
                              {n} 帧 ≈ {(n / 24).toFixed(2)}s
                            </option>
                          ))}
                        </select>
                      </div>
                      <p className="col-span-2 self-end text-[11px] text-cyan-100/80">
                        在图库对上一段视频点「加入参考」。取它末尾这些帧衔接运动与声音；再加入图片可指定后续走向。
                      </p>
                    </div>
                  )}
                  {isMapped && !isContinuation && (
                    <p className="text-[11px] text-cyan-100/80">
                      {mapping.image
                        ? '参考素材按加入顺序使用（最多 9 张）：参考图工作流对应 <Picture 1..9>；关键帧工作流 1 张为首帧、2 张为首尾帧、3 张以上沿时间轴均匀锚定。'
                        : '该工作流为纯文生视频，不读取参考素材。'}
                    </p>
                  )}
                </div>
              )}

              {isMapped && !isMoss && mapping.shift && (
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div>
                    <label className="field-label" htmlFor="studio-shift">Shift</label>
                    <input id="studio-shift"
                      type="number"
                      step={0.1}
                      value={shift}
                      onChange={(e) => setShift(parseFloat(e.target.value) || 3.0)}
                      className="console-input font-mono text-xs"
                    />
                  </div>
                </div>
              )}

              {isMoss && (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 space-y-2.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-amber-200">
                      {isMapped ? `MOSS ${mossVariant === 'base' ? 'Base' : 'SFT'}（由该工作流的节点图固定）` : 'MOSS 变体快捷切换'}
                    </span>
                    <div
                      className={`rounded-lg border border-amber-500/30 bg-well p-0.5 text-[11px] ${isMapped ? 'hidden' : 'inline-flex'}`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setMossVariant('sft');
                          setShift(3.5);
                          setSteps(28);
                          setCfg(3.5);
                        }}
                        className={`rounded px-2 py-0.5 ${mossVariant === 'sft' ? 'bg-amber-500/25 text-amber-200' : 'text-slate-400'}`}
                      >
                        SFT（稳健分镜）
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setMossVariant('base');
                          setShift(5.0);
                          setSteps(36);
                          setCfg(3.2);
                        }}
                        className={`rounded px-2 py-0.5 ${mossVariant === 'base' ? 'bg-amber-500/25 text-amber-200' : 'text-slate-400'}`}
                      >
                        Base（厚涂高 Shift）
                      </button>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="field-label" htmlFor="studio-moss-shift">Shift</label>
                      <input id="studio-moss-shift"
                        type="number"
                        step={0.1}
                        value={shift}
                        onChange={(e) => setShift(parseFloat(e.target.value) || 3.5)}
                        className="console-input py-1 font-mono text-xs"
                      />
                    </div>
                    <div>
                      <label className="field-label" htmlFor="studio-moss-seed">Seed（留空随机）</label>
                      <input id="studio-moss-seed"
                        type="number"
                        value={seed}
                        onChange={(e) => setSeed(e.target.value)}
                        placeholder="随机种子"
                        className="console-input py-1 font-mono text-xs"
                      />
                    </div>
                  </div>
                  {mossVariant === 'base' && shift < 4.3 && (
                    <p className="text-[11px] text-rose-300">
                      ⚠ 防呆预警：MOSS Base 推荐 shift ≥ 4.3，当前值偏低可能发灰。
                    </p>
                  )}
                </div>
              )}

              {isSeedVR2 && (
                <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 space-y-2 text-xs">
                  <div className="font-medium text-emerald-200">SeedVR2 AI 精修预设（自动 4k+1 批帧）</div>
                  <div className="grid grid-cols-3 gap-2">
                    {[
                      { id: 'full_hd' as const, label: 'Full-HD (1080p)' },
                      { id: 'balanced' as const, label: '均衡 (768p)' },
                      { id: 'low_vram' as const, label: '低显存 (512p)' },
                    ].map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => setSeedvr2Preset(p.id)}
                        className={`rounded-lg border px-2 py-1.5 text-[11px] ${
                          seedvr2Preset === p.id
                            ? 'border-emerald-400/50 bg-emerald-500/20 text-emerald-100'
                            : 'border-hairline bg-well text-slate-400'
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {!isMoss && showSeed && (
                <div>
                  <label className="field-label" htmlFor="studio-seed">Seed（留空自动随机）</label>
                  <input id="studio-seed"
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                    placeholder="留空随机"
                    className="console-input font-mono text-xs"
                  />
                </div>
              )}

              {/* Target Runtime / Account */}
              <div className="grid grid-cols-1 gap-3 border-t border-hairline pt-3 sm:grid-cols-2">
                <div>
                  <label className="field-label" htmlFor="studio-target">执行 ComfyUI 实例</label>
                  <select id="studio-target"
                    value={targetRuntimeId}
                    onChange={(e) => {
                      setTargetRuntimeId(e.target.value);
                      const rt = activeRuntimes.find(r => r.id === e.target.value);
                      if (rt) setTargetAccountId(rt.account_id);
                    }}
                    className="console-select text-xs"
                  >
                    <option value="">账户内自动匹配 / 离线排队</option>
                    {targetRuntimeId && !targetRuntime && <option value={targetRuntimeId}>实例已结束或正在刷新</option>}
                    {activeRuntimes.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.session_name} ({r.gpu_type} · {r.status})
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="field-label" htmlFor="studio-account">归属 Colab 账户</label>
                  <select id="studio-account"
                    value={accountId ?? ''}
                    onChange={(e) => { setTargetAccountId(e.target.value); setTargetRuntimeId(''); }}
                    className="console-select text-xs"
                  >
                    {!accounts.length && <option value="">未添加账户</option>}
                    {accounts.map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.name} ({a.tier})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {selectedWorkflow && <StudioExecution key={`${workflowSlug}-${accountId}`} savedSecrets={savedSecrets}
                workflows={[selectedWorkflow, ...workflows.filter(w => options.postprocess?.includes(w.slug))]}
                account={accounts.find(a => a.id === accountId)} runtime={availableRuntime} mock={mock}
                stationAvailable={notebooks.some(n => n.id === STATION)} auto={!!options.auto_precision}
                setAuto={auto_precision => setOptions(prev => ({ ...prev, auto_precision }))}
                validate={validateTask} onStarting={setSubmitting}
                onStart={(rt, submit) => {
                  setTargetAccountId(rt.account_id); setTargetRuntimeId(rt.id); void onRefresh();
                  if (submit) void handleSubmitTask(rt);
                }} />}
              <button
                type="submit"
                disabled={submitting || !selectedWorkflow}
                className="btn-primary w-full justify-center py-2.5 text-sm"
              >
                {submitting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Rocket className="h-4 w-4" />
                )}
                提交快照任务入队
              </button>
            </div>
          </div>
          </fieldset>
        </form>
      )}

      {/* TAB 2: SNAPSHOT TASK QUEUE */}
      {subTab === 'tasks' && (
        <div className="console-card overflow-hidden">
          <div className="border-b border-hairline bg-panel/80 px-5 py-3 text-xs font-semibold text-slate-200">
            提交即快照持久化队列 ({tasks.length}) — 修改面板参数不会影响已冻结任务
          </div>
          {tasks.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              暂无创作任务，前往「创作台」或使用「混排分镜批量解析」提交任务。
            </div>
          ) : (
            <div className="divide-y divide-hairline">
              {tasks.map((task) => (
                <div key={task.id} className="space-y-2 px-5 py-3.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <StatusBadge status={task.status} size="xs" />
                      <span className="font-semibold text-slate-100">{task.title}</span>
                      <code className="rounded bg-well px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                        {task.workflow_slug}
                      </code>
                      {task.project_name && (
                        <span className="rounded bg-well px-1.5 py-0.5 text-[10px] text-slate-400">
                          📁 {task.project_name}
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      {(task.status === 'failed' || (task.status === 'queued' && (!task.runtime_id || !task.dispatch_when_ready))) && (
                        <button
                          type="button"
                          onClick={async () => {
                            if (task.status === 'failed' && !window.confirm('重新派发可能重复执行并消耗积分。请确认原任务已停止。')) return;
                            try {
                              const result = await api.dispatchStudioTask(task.id);
                              if (result.status === 'failed') toast.error('派发失败', result.error_message);
                              else toast.success('已触发派发任务');
                              await loadAll();
                            } catch (e) { toast.error('无法派发', e instanceof Error ? e.message : String(e)); }
                          }}
                          className="btn-cyan px-2.5 py-1 text-xs"
                        >
                          <Play className="h-3 w-3" /> 派发执行
                        </button>
                      )}
                      {(task.status === 'queued' || task.status === 'running') && (
                        <button
                          type="button"
                          onClick={async () => {
                            if (task.status === 'running' && !window.confirm('仅取消 Studio 跟踪和归档，不会中断 ComfyUI 正在执行的任务。确定取消？')) return;
                            await api.cancelStudioTask(task.id);
                            toast.info('已取消任务');
                            await loadAll();
                          }}
                          className="btn-secondary px-2.5 py-1 text-xs"
                        >
                          取消
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={async () => {
                          if (!window.confirm('删除这条任务记录？')) return;
                          await api.deleteStudioTask(task.id);
                          await loadAll();
                        }}
                        disabled={task.status === 'running'} aria-label="删除任务记录" className="btn-ghost px-2 py-1 text-rose-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <p className="line-clamp-2 text-[11px] text-slate-400">{task.prompt}</p>
                  {task.status === 'queued' && <p className="text-cyan-200">{task.runtime_id && task.dispatch_when_ready ?
                    (runtimes.find(r => r.id === task.runtime_id)?.status === 'waiting_drive_auth' ? '请在实例管理完成 Drive 授权' : '等待绑定实例就绪或前序任务完成，可关闭页面') : '等待手动派发至已启动的实例'}</p>}
                  {typeof task.stage_timings.total_ms === 'number' && <p className="text-slate-300">
                    {task.stage_timings.mode === 'mock' ? '模拟执行' : String(task.stage_timings.gpu ?? '')} · 任务 {(task.stage_timings.total_ms / 1000).toFixed(1)} 秒
                    {typeof task.stage_timings.startup_ms === 'number' && ` · 启动 ${(task.stage_timings.startup_ms / 1000).toFixed(1)} 秒`}
                    {typeof task.stage_timings.sampled_device_peak_mb === 'number' && ` · 整卡采样峰值 ${(task.stage_timings.sampled_device_peak_mb / 1024).toFixed(1)} GiB`}
                    {typeof task.stage_timings.station_model_bytes === 'number' && ` · 实例模型 ${(task.stage_timings.station_model_bytes / 2 ** 30).toFixed(1)} GiB`}
                    {task.stage_timings.mode !== 'mock' && typeof task.stage_timings.estimated_cu === 'number' && ` · 任务估算 ${task.stage_timings.estimated_cu} CU（非账单）`}
                  </p>}
                  {task.alignment_notes.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {task.alignment_notes.map((n, i) => (
                        <span
                          key={i}
                          className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-200"
                        >
                          {n}
                        </span>
                      ))}
                    </div>
                  )}
                  {task.error_message && (
                    <p className="font-mono text-[11px] text-rose-300">{task.error_message}</p>
                  )}
                  <div className="font-mono text-[10px] text-slate-500">
                    创建于 {formatDateTime(task.created_at)} · 进度 {task.progress_pct}% · 归档作品{' '}
                    {task.asset_ids.length} 件
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* TAB 3: OFFLINE GALLERY & PROJECTS */}
      {subTab === 'gallery' && (
        <div className="space-y-4">
          {/* Project folders + filter toolbar */}
          <div className="console-card space-y-3 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setGalleryProjectFilter('')}
                  className={`rounded-lg border px-2.5 py-1 text-xs ${
                    !galleryProjectFilter
                      ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200'
                      : 'border-hairline bg-well text-slate-400'
                  }`}
                >
                  全部项目
                </button>
                {projects.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setGalleryProjectFilter(p.id)}
                    className={`rounded-lg border px-2.5 py-1 text-xs ${
                      galleryProjectFilter === p.id
                        ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200'
                        : 'border-hairline bg-well text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    📁 {p.name} ({p.asset_count})
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setNewProjectOpen(true)}
                  className="btn-secondary px-2.5 py-1 text-xs"
                >
                  <FolderPlus className="h-3.5 w-3.5 text-emerald-400" /> 新建项目
                </button>
              </div>

              <div className="flex items-center gap-2">
                <input
                  ref={uploadAssetRef}
                  type="file"
                  accept="image/*,video/*,audio/*"
                  onChange={(e) => void handleUploadAsset(e)}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => uploadAssetRef.current?.click()}
                  className="btn-secondary px-2.5 py-1 text-xs"
                >
                  <Upload className="h-3.5 w-3.5" /> 上传图片、视频或音频
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-3">
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                  <input
                    type="text"
                    aria-label="搜索图库" value={gallerySearch}
                    onChange={(e) => setGallerySearch(e.target.value)}
                    placeholder="搜索提示词 / 文件名 / 标签..."
                    className="console-input w-56 py-1 pl-8 text-xs"
                  />
                </div>
                <select
                  aria-label="图库素材类型" value={galleryKindFilter}
                  onChange={(e) => setGalleryKindFilter(e.target.value)}
                  className="console-select w-28 py-1 text-xs"
                >
                  <option value="">全部类型</option>
                  <option value="video">视频</option>
                  <option value="image">图片</option>
                  <option value="audio">音频</option>
                  <option value="model">3D 模型</option>
                  <option value="mask">蒙版</option>
                </select>
                <button
                  type="button"
                  onClick={() => setGalleryFavOnly(!galleryFavOnly)}
                  className={`rounded-lg border px-2.5 py-1 text-xs ${
                    galleryFavOnly
                      ? 'border-amber-500/45 bg-amber-500/15 text-amber-200'
                      : 'border-hairline bg-well text-slate-400'
                  }`}
                >
                  ★ 仅看收藏
                </button>
              </div>

              {/* Multi-select batch bar */}
              {selectedAssetIds.length > 0 && (
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-mono text-cyan-300">已选 {selectedAssetIds.length} 项</span>
                  <select
                    aria-label="目标项目" value={bulkMoveTarget}
                    onChange={(e) => setBulkMoveTarget(e.target.value)}
                    className="console-select w-32 py-1 text-xs"
                  >
                    <option value="">移至项目...</option>
                    {projects.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                  {selectedVideos.length === selectedAssetIds.length && selectedVideos.length <= 12 &&
                    <button type="button" className="btn-cyan text-xs" onClick={() => setEditAssets(selectedVideos)}>本地剪辑 / 合并</button>}
                  <button type="button" onClick={() => void handleBulkMove()} className="btn-secondary px-2.5 py-1 text-xs">
                    批量移动
                  </button>
                  <button
                    type="button"
                    disabled={zipping}
                    onClick={() => void handleDownloadZip()}
                    className="btn-primary px-2.5 py-1 text-xs"
                  >
                    {zipping ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Archive className="h-3.5 w-3.5" />}
                    打包 ZIP (含 JSON)
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedAssetIds([])}
                    className="btn-ghost px-2 py-1 text-xs"
                  >
                    取消选择
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Gallery Cards */}
          {assets.length === 0 ? (
            <div className="console-card py-14 text-center text-xs text-slate-500">
              当前筛选下暂无图库作品。可在「创作台」提交任务，或点击「上传图片、视频或音频」导入素材。
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {assets.map((asset) => {
                const isSelected = selectedAssetIds.includes(asset.id);
                const mediaSrc = buildGalleryMediaUrl(asset.id);
                const isImage = ['image', 'gif'].includes(asset.kind);
                const reuse = workflows.filter(w => reuseRole(w, asset.kind));
                return (
                  <div
                    key={asset.id}
                    className={`console-card overflow-hidden transition-colors ${
                      isSelected ? 'border-cyan-400/70 ring-1 ring-cyan-400/40' : ''
                    }`}
                  >
                    <div className="relative aspect-[16/10] bg-slate-950">
                      {['model', 'file'].includes(asset.kind) ? (
                        <a className="flex h-full items-center justify-center px-4 text-sm text-cyan-200 underline" href={mediaSrc} download={asset.filename}>
                          下载 {asset.kind === 'model' ? '3D 模型（GLB）' : asset.filename}
                        </a>
                      ) : asset.kind === 'audio' ? (
                        <div className="flex h-full items-center px-4">
                          <audio className="w-full" aria-label={asset.filename} controls src={mediaSrc} {...{ loading: 'lazy' }} preload="none" />
                        </div>
                      ) : asset.mime_type.startsWith('video/') ? (
                        <video aria-label={asset.filename} width={asset.width || 640} height={asset.height || 360} {...{ loading: 'lazy' }} preload="metadata"
                          src={mediaSrc}
                          controls
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <img loading="lazy"
                          src={mediaSrc}
                          alt={asset.filename}
                          className="h-full w-full object-cover"
                        />
                      )}

                      <div className="absolute left-2.5 top-2.5 flex items-center gap-1.5">
                        <input
                          type="checkbox"
                          aria-label={`选择 ${asset.filename}`} checked={isSelected}
                          onChange={(e) =>
                            setSelectedAssetIds((prev) =>
                              e.target.checked
                                ? [...prev, asset.id]
                                : prev.filter((id) => id !== asset.id)
                            )
                          }
                          className="h-4 w-4 rounded border-slate-500 bg-slate-900/90 text-cyan-500"
                        />
                        <span className="rounded bg-slate-950/80 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300 backdrop-blur">
                          {asset.kind.toUpperCase()}
                          {asset.width && asset.height ? ` · ${asset.width}×${asset.height}` : ''}
                        </span>
                      </div>

                      <button
                        type="button"
                        onClick={async () => {
                          await api.updateGalleryAsset(asset.id, { is_favorite: !asset.is_favorite });
                          await loadAll();
                        }}
                        className="absolute right-2.5 top-2.5 rounded-lg bg-slate-950/75 p-1.5 backdrop-blur hover:bg-slate-900"
                      >
                        <Star
                          className={`h-3.5 w-3.5 ${
                            asset.is_favorite ? 'fill-amber-400 text-amber-400' : 'text-slate-400'
                          }`}
                        />
                      </button>
                    </div>

                    <div className="space-y-2.5 p-3.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-semibold text-slate-100">
                          {asset.workflow_name || asset.filename}
                        </span>
                        <span className="shrink-0 font-mono text-[10px] text-slate-500">
                          {asset.project_name || '未分组'}
                        </span>
                      </div>
                      <p className="line-clamp-2 text-[11px] text-slate-400">
                        {asset.prompt || asset.filename}
                      </p>

                      {reuse.length > 0 && <label className="block text-slate-400">以此素材创作
                        <select className="console-select mt-1 text-xs" value="" onChange={e => handleReuseFromAsset(asset, e.target.value)}>
                          <option value="" disabled>选择下一步工作流</option>
                          {reuse.map(w => <option key={w.slug} value={w.slug}>{w.name}</option>)}
                        </select>
                      </label>}
                      {/* One-click creative chain buttons */}
                      <div className="flex flex-wrap gap-1.5 border-t border-hairline/70 pt-2.5">
                        {workflows.some(w => w.slug === asset.workflow_slug) && <button
                          type="button"
                          onClick={() => handleReuseFromAsset(asset)}
                          className="btn-secondary px-2 py-1 text-[11px]"
                        >
                          <RotateCcw className="h-3 w-3 text-cyan-400" /> 复用参数
                        </button>}
                        {isImage && <button
                          type="button"
                          onClick={() => {
                            setReferenceAssets([asset]);
                            setMaskOpen(true);
                          }}
                          className="btn-secondary px-2 py-1 text-[11px]"
                        >
                          <Brush className="h-3 w-3 text-rose-400" /> 蒙版修复
                        </button>}
                        {(isImage || asset.kind === 'video') && !trusted && <button
                          type="button"
                          title="按点击顺序加入创作台的参考素材：H3 参考图 / 关键帧最多 9 张，续写选上一段视频"
                          disabled={referenceAssets.some((a) => a.id === asset.id)}
                          onClick={() => {
                            addReferenceAsset(asset);
                            toast.success(`已加入参考素材：${asset.filename}`);
                          }}
                          className="btn-secondary px-2 py-1 text-[11px] disabled:opacity-50"
                        >
                          <Plus className="h-3 w-3 text-cyan-400" /> 加入参考
                        </button>}
                        {isImage && <button
                          type="button"
                          onClick={() => handleReuseFromAsset(asset, 'seedvr2-upscale')}
                          className="btn-secondary px-2 py-1 text-[11px]"
                        >
                          <Sparkles className="h-3 w-3 text-emerald-400" /> SeedVR2 精修
                        </button>}
                        {asset.kind === 'video' && <button type="button" className="btn-secondary px-2 py-1 text-[11px]" onClick={() => setEditAssets([asset])}>剪辑 / 变速</button>}
                        {asset.kind === 'video' && (
                          <button
                            type="button"
                            onClick={() => handleReuseFromAsset(asset, 'minimax-h3-continue')}
                            className="btn-secondary px-2 py-1 text-[11px]"
                          >
                            <Clapperboard className="h-3 w-3 text-amber-400" /> 续写
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={async () => {
                            if (!window.confirm(`删除作品 ${asset.filename}？`)) return;
                            await api.deleteGalleryAsset(asset.id);
                            await loadAll();
                          }}
                          className="btn-ghost ml-auto px-1.5 py-1 text-rose-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* TAB 4: WORKFLOW LIBRARY */}
      {subTab === 'workflows' && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <p className="text-xs text-slate-400">
              内置 {workflows.filter((w) => w.is_builtin).length} 套工作流：引擎预设在运行时读取 ComfyUI 上的官方模板，
              其余自带可直接执行的节点图（含 Drawing Studio 的 MiniMax H3 / MOSS / Anima / Illustrious 配方）；也可导入任意
              ComfyUI 工作流 JSON。
            </p>
            <button
              type="button"
              onClick={() => setImportWfOpen(true)}
              className="btn-primary text-xs"
            >
              <Plus className="h-4 w-4" /> 导入自定义工作流 JSON
            </button>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {workflows.map((wf) => (
              <div key={wf.id} className="console-card flex flex-col justify-between gap-3 p-4 text-xs">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-100">{wf.name}</span>
                    <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                      {wf.engine_family}
                    </span>
                  </div>
                  <code className="block font-mono text-[11px] text-slate-500">{wf.slug}</code>
                  <p className="text-[11px] text-slate-400">{wf.description}</p>
                  <p className="text-[11px] text-slate-500">
                    {wf.graph_source === 'api' && '节点图：已内置可执行的 API 格式工作流'}
                    {wf.graph_source === 'editor' && '节点图：已导入编辑器格式工作流，提交时自动转换'}
                    {wf.graph_source === 'comfy_template' && (
                      <>
                        节点图：运行时读取 ComfyUI 上的{' '}
                        <code className="font-mono text-slate-400">{wf.comfy_templates?.[0]}</code>
                      </>
                    )}
                    {wf.graph_source === 'none' && (
                      <span className="text-amber-300/90">节点图：尚未导入，接真实 ComfyUI 前需先导入工作流 JSON</span>
                    )}
                  </p>
                  {(wf.required_models?.length ?? 0) > 0 && (
                    <details className="text-[11px] text-slate-500">
                      <summary className="cursor-pointer select-none hover:text-slate-300">
                        需要 {wf.required_models!.length} 个模型文件（放进 ComfyUI 的 models/ 对应目录）
                      </summary>
                      <ul className="mt-1 space-y-0.5 font-mono text-[10.5px] text-slate-400">
                        {wf.required_models!.map((m) => (
                          <li key={`${m.folder}/${m.name}`} className="break-all">
                            {m.folder}/{m.name}
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                  <div className="flex flex-wrap gap-1 pt-1">
                    {wf.tags.map((t) => (
                      <span
                        key={t}
                        className="rounded border border-hairline bg-well px-1.5 py-0.5 text-[10px] text-slate-300"
                      >
                        {t}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="flex items-center justify-between border-t border-hairline/70 pt-2.5">
                  <button
                    type="button"
                    onClick={() => {
                      selectWorkflow(wf);
                      setSubTab('compose');
                    }}
                    className="btn-cyan px-3 py-1 text-xs"
                  >
                    在创作台使用 →
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setGraphTarget(wf);
                      setGraphJsonText('');
                    }}
                    className="btn-secondary px-2.5 py-1 text-xs"
                  >
                    导入节点图
                  </button>
                  {!wf.is_builtin && (
                    <button
                      type="button"
                      onClick={async () => {
                        await api.deleteStudioWorkflow(wf.id);
                        await loadAll();
                      }}
                      className="btn-danger px-2.5 py-1 text-xs"
                    >
                      删除
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Modals */}
      {editAssets.length > 0 && <StudioClipEditor assets={editAssets} project={galleryProjectFilter || projectId}
        onClose={() => setEditAssets([])} onSave={asset => {
          setEditAssets([]); setSelectedAssetIds([]);
          toast.success(`已导出 ${asset.filename}`);
          void loadAll();
        }} />}
      <PromptParserModal
        open={parserOpen}
        onClose={() => setParserOpen(false)}
        workflowSlug={workflowSlug}
        projectId={projectId || null}
        runtimeId={targetRuntimeId || null}
        options={options}
        accountId={accountId || ''}
        onBatchSubmitted={async () => {
          await loadAll();
          setSubTab('tasks');
        }}
      />

      <MossLayoutModal
        open={mossOpen}
        onClose={() => setMossOpen(false)}
        canvasWidth={width}
        canvasHeight={height}
        onApply={(compiled, stripConflicts) => {
          setPrompt(compiled);
          if (stripConflicts) {
            setNegativePrompt((prev) =>
              prev
                .replace(/\b(?:text|speech\s*bubbles?|watermark|letters?|typography)\b,?\s*/gi, '')
                .replace(/,\s*,/g, ',')
                .trim()
            );
          }
          const mossWf = workflows.find((w) => w.slug === 'moss-image-sft');
          if (mossWf) selectWorkflow(mossWf);
        }}
      />

      <MaskEditorModal
        open={maskOpen}
        onClose={() => setMaskOpen(false)}
        sourceAsset={referenceAssets[0] ?? null}
        projectId={projectId || null}
        onMaskSaved={(savedMask, gm, dn) => {
          setMaskAsset(savedMask);
          setGrowMaskBy(gm);
          setDenoise(dn);
          setOptions({});
          setPurpose('');
          setLoras([]);
          setWorkflowSlug('sdxl-inpaint');
          setSubTab('compose');
          void loadAll();
        }}
      />

      <Modal
        open={newProjectOpen}
        onClose={() => setNewProjectOpen(false)}
        title="新建离线项目文件夹"
        size="sm"
      >
        <form onSubmit={(e) => void handleCreateProject(e)} className="space-y-3">
          <div>
            <label className="field-label">项目名称 *</label>
            <input
              type="text"
              value={newProjectName}
              onChange={(e) => setNewProjectName(e.target.value)}
              placeholder="例如：角色设定 / 赛博短片第一集"
              className="console-input"
              autoFocus
            />
          </div>
          <div>
            <label className="field-label">描述（可选）</label>
            <input
              type="text"
              value={newProjectDesc}
              onChange={(e) => setNewProjectDesc(e.target.value)}
              className="console-input"
            />
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button type="button" onClick={() => setNewProjectOpen(false)} className="btn-secondary">
              取消
            </button>
            <button type="submit" className="btn-primary">
              创建项目
            </button>
          </div>
        </form>
      </Modal>

      <Modal
        open={graphTarget !== null}
        onClose={() => setGraphTarget(null)}
        title={`导入节点图 · ${graphTarget?.name ?? ''}`}
        size="md"
      >
        <form onSubmit={(e) => void handleReplaceGraph(e)} className="space-y-3">
          <p className="text-[11px] leading-relaxed text-slate-400">
            粘贴 ComfyUI 编辑器「保存」的工作流 JSON，或「导出 (API)」得到的 JSON，两种都可以；
            编辑器格式会在提交任务时按那台 ComfyUI 的节点定义自动转换。提示词、种子、尺寸和帧数会在提交时自动填入。
          </p>
          <div>
            <label className="field-label" htmlFor="graph-json">
              工作流 JSON
            </label>
            <textarea
              id="graph-json"
              rows={10}
              value={graphJsonText}
              onChange={(e) => setGraphJsonText(e.target.value)}
              className="console-input font-mono text-[11px]"
            />
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button type="button" onClick={() => setGraphTarget(null)} className="btn-secondary">
              取消
            </button>
            <button type="submit" className="btn-primary">
              保存节点图
            </button>
          </div>
        </form>
      </Modal>

      <Modal
        open={importWfOpen}
        onClose={() => setImportWfOpen(false)}
        title="导入自定义 ComfyUI 工作流 JSON"
        size="md"
      >
        <form onSubmit={(e) => void handleImportWorkflow(e)} className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="field-label">唯一标识 Slug *</label>
              <input
                type="text"
                value={wfSlug}
                onChange={(e) => setWfSlug(e.target.value)}
                placeholder="my-custom-flow"
                className="console-input font-mono text-xs"
              />
            </div>
            <div>
              <label className="field-label">显示名称 *</label>
              <input
                type="text"
                value={wfName}
                onChange={(e) => setWfName(e.target.value)}
                placeholder="我的自定义工作流"
                className="console-input text-xs"
              />
            </div>
            <div>
              <label className="field-label">分类</label>
              <select
                value={wfCategory}
                onChange={(e) => setWfCategory(e.target.value)}
                className="console-select text-xs"
              >
                <option value="video">视频生成</option>
                <option value="image">图像 / 排版</option>
                <option value="upscale">超分精修</option>
                <option value="inpaint">局部重绘</option>
                <option value="custom">自定义</option>
              </select>
            </div>
            <div>
              <label className="field-label">引擎族（用于参数硬约束）</label>
              <select
                value={wfFamily}
                onChange={(e) => setWfFamily(e.target.value)}
                className="console-select text-xs"
              >
                <option value="generic">generic</option>
                <option value="minimax_h3">minimax_h3 (32倍数 + 5+17k)</option>
                <option value="ltx25">ltx25 (64倍数 + 8k+1)</option>
                <option value="moss">moss (Base/SFT + 16px)</option>
                <option value="seedvr2">seedvr2 (4k+1 批帧)</option>
                <option value="wan22">wan22</option>
                <option value="sdxl">sdxl</option>
              </select>
            </div>
          </div>
          <div>
            <label className="field-label">
              ComfyUI 工作流 JSON（编辑器「保存」的文件或「导出 (API)」的文件均可）
            </label>
            <textarea
              rows={6}
              value={wfJsonText}
              onChange={(e) => setWfJsonText(e.target.value)}
              className="console-input font-mono text-[11px]"
            />
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button type="button" onClick={() => setImportWfOpen(false)} className="btn-secondary">
              取消
            </button>
            <button type="submit" className="btn-primary">
              导入工作流
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
};
