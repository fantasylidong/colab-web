import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  BookOpen,
  Bookmark,
  BookmarkPlus,
  Cpu,
  HardDrive,
  History,
  Key,
  KeyRound,
  Loader2,
  Play,
  Rocket,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from '../lib/api';
import {
  CAPABILITY_LABELS,
  formatDateTime,
  GPU_OPTIONS,
  SERVICE_TYPE_META,
  sortCapabilities,
} from '../lib/format';
import type {
  AccountResponse,
  CloudflareMode,
  NavTab,
  NotebookInfo,
  NotebookLastConfigResponse,
  PresetResponse,
  SavedSecretResponse,
} from '../types/api';
import { Modal } from '../components/Modal';
import { ParamFieldsEditor } from '../components/ParamFieldsEditor';
import { useToast } from '../components/Toast';

interface NotebooksPageProps {
  accounts: AccountResponse[];
  notebooks: NotebookInfo[];
  presets: PresetResponse[];
  savedSecrets: SavedSecretResponse[];
  lastConfigs: Record<string, NotebookLastConfigResponse>;
  initialNotebookId?: string | null;
  onClearInitialNotebook?: () => void;
  onRefreshAll: () => Promise<void>;
  onNavigate: (tab: NavTab) => void;
}

function buildDefaultParams(nb: NotebookInfo): Record<string, unknown> {
  const map: Record<string, unknown> = {};
  for (const field of nb.params) {
    map[field.name] = field.default;
  }
  return map;
}

export const NotebooksPage: React.FC<NotebooksPageProps> = ({
  accounts,
  notebooks,
  presets,
  savedSecrets,
  lastConfigs,
  initialNotebookId,
  onClearInitialNotebook,
  onRefreshAll,
  onNavigate,
}) => {
  const toast = useToast();
  const uploadInputRef = useRef<HTMLInputElement | null>(null);

  const [uploading, setUploading] = useState(false);
  const [selectedNotebookId, setSelectedNotebookId] = useState<string | null>(null);

  // Configurator state
  const [accountId, setAccountId] = useState('');
  const [gpuType, setGpuType] = useState('H100');
  const [highMem, setHighMem] = useState(true);
  const [mountDrive, setMountDrive] = useState(false);
  const [driveAccountId, setDriveAccountId] = useState('');
  const [gpuStrategy, setGpuStrategy] = useState<'strict' | 'fallback'>('strict');
  const [minVramGb, setMinVramGb] = useState(0);
  const [autoRetryOnBusy, setAutoRetryOnBusy] = useState(false);
  const [subdomain, setSubdomain] = useState('');
  const [cfMode, setCfMode] = useState<CloudflareMode>('direct_tunnel');
  const [idleTimeout, setIdleTimeout] = useState(25);
  const [hfToken, setHfToken] = useState('');
  const [saveHfToVault, setSaveHfToVault] = useState(true);
  const [rememberConfig, setRememberConfig] = useState(true);
  const [selectedSecretIds, setSelectedSecretIds] = useState<string[]>([]);
  const [loadedFromLastConfig, setLoadedFromLastConfig] = useState(false);
  const [paramValues, setParamValues] = useState<Record<string, unknown>>({});
  const [launching, setLaunching] = useState(false);

  // Save as Preset modal
  const [presetModalOpen, setPresetModalOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [presetDesc, setPresetDesc] = useState('');
  const [savingPreset, setSavingPreset] = useState(false);

  // Preset quick launch state
  const [presetAccountId, setPresetAccountId] = useState('');
  const [launchingPresetId, setLaunchingPresetId] = useState<string | null>(null);
  const [deletingPresetId, setDeletingPresetId] = useState<string | null>(null);

  const selectedNotebook = useMemo(
    () => notebooks.find((n) => n.id === selectedNotebookId) ?? null,
    [notebooks, selectedNotebookId]
  );

  const effectivePresetAccountId = useMemo(() => {
    if (presetAccountId && accounts.some((a) => a.id === presetAccountId)) {
      return presetAccountId;
    }
    return accounts[0]?.id ?? '';
  }, [accounts, presetAccountId]);

  const autoInjectSecrets = useMemo(
    () => savedSecrets.filter((s) => s.auto_inject),
    [savedSecrets]
  );
  const manualSecrets = useMemo(
    () => savedSecrets.filter((s) => !s.auto_inject),
    [savedSecrets]
  );
  const hasSavedHfToken = useMemo(
    () => savedSecrets.some((s) => s.env_key === 'HF_TOKEN'),
    [savedSecrets]
  );

  const applyDefaults = (nb: NotebookInfo) => {
    setGpuType(nb.default_gpu || 'H100');
    setHighMem(true);
    setMountDrive(nb.requires_drive);
    setSubdomain('');
    setCfMode('direct_tunnel');
    setIdleTimeout(25);
    setSelectedSecretIds([]);
    setParamValues(buildDefaultParams(nb));
    setLoadedFromLastConfig(false);
  };

  const applyLastConfig = (nb: NotebookInfo, last: NotebookLastConfigResponse) => {
    if (last.account_id && accounts.some((a) => a.id === last.account_id)) {
      setAccountId(last.account_id);
    }
    setGpuType(last.gpu_type || nb.default_gpu || 'H100');
    setHighMem(last.high_mem);
    setMountDrive(last.mount_drive);
    setSubdomain(last.subdomain || '');
    setCfMode((last.cf_mode as CloudflareMode) || 'direct_tunnel');
    setIdleTimeout(last.idle_timeout_minutes);
    const validIds = new Set(savedSecrets.map((s) => s.id));
    setSelectedSecretIds((last.secret_ids ?? []).filter((id) => validIds.has(id)));
    setParamValues({
      ...buildDefaultParams(nb),
      ...(last.params ?? {}),
    });
    setLoadedFromLastConfig(true);
  };

  const openNotebookConfigurator = (nb: NotebookInfo, presetOverride?: PresetResponse) => {
    setSelectedNotebookId(nb.id);
    setAccountId((prev) =>
      prev && accounts.some((a) => a.id === prev) ? prev : (accounts[0]?.id ?? '')
    );
    if (presetOverride) {
      setGpuType(presetOverride.gpu_type);
      setHighMem(presetOverride.high_mem);
      setMountDrive(presetOverride.mount_drive);
      setSubdomain(presetOverride.subdomain || '');
      setCfMode('direct_tunnel');
      setIdleTimeout(presetOverride.idle_timeout_minutes);
      setSelectedSecretIds([]);
      setParamValues({
        ...buildDefaultParams(nb),
        ...(presetOverride.params ?? {}),
      });
      setLoadedFromLastConfig(false);
    } else if (lastConfigs[nb.id]) {
      applyLastConfig(nb, lastConfigs[nb.id]);
    } else {
      applyDefaults(nb);
    }
    setHfToken('');
    setRememberConfig(true);
  };

  const persistHfTokenToVaultIfNeeded = async () => {
    const trimmed = hfToken.trim();
    if (!trimmed || !saveHfToVault) return;
    const existing = savedSecrets.find((s) => s.env_key === 'HF_TOKEN');
    try {
      if (existing) {
        await api.updateSavedSecret(existing.id, { value: trimmed, auto_inject: true });
      } else {
        await api.createSavedSecret({
          name: 'Hugging Face 主力 Token',
          env_key: 'HF_TOKEN',
          category: 'huggingface',
          value: trimmed,
          auto_inject: true,
          description: '由笔记启动页自动保存，后续开机自动复用',
        });
      }
      toast.info('HF_TOKEN 已加密存入全局密钥库，下次开机自动复用');
    } catch {
      // Non-fatal: still inject into current launch
    }
  };

  useEffect(() => {
    if (initialNotebookId) {
      const nb = notebooks.find((n) => n.id === initialNotebookId);
      if (nb) {
        openNotebookConfigurator(nb);
      }
      onClearInitialNotebook?.();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialNotebookId, notebooks]);

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.ipynb')) {
      toast.warning('请上传 .ipynb 格式的 Jupyter / Colab 笔记文件');
      return;
    }
    setUploading(true);
    try {
      const nb = await api.uploadNotebook(file);
      toast.success(`已上传笔记 ${nb.filename}`, `自动解析到 ${nb.params.length} 个 #@param 字段`);
      await onRefreshAll();
      openNotebookConfigurator(nb);
    } catch (err) {
      toast.error('上传笔记失败', err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  };

  const handleLaunchNow = async () => {
    if (!selectedNotebook) return;
    const targetAcc = accountId || accounts[0]?.id;
    if (!targetAcc) {
      toast.warning('请先添加至少一个 Colab 账户', '正在前往「Colab 账户」页面');
      onNavigate('accounts');
      return;
    }
    setLaunching(true);
    try {
      await persistHfTokenToVaultIfNeeded();
      const envSecrets: Record<string, string> = {};
      if (hfToken.trim()) {
        envSecrets.HF_TOKEN = hfToken.trim();
      }
      const rt = await api.launchRuntime({
        account_id: targetAcc,
        notebook_id: selectedNotebook.id,
        gpu_type: gpuType,
        high_mem: highMem,
        mount_drive: mountDrive,
        drive_account_id: mountDrive && driveAccountId ? driveAccountId : undefined,
        gpu_strategy: gpuStrategy,
        min_vram_gb: gpuStrategy === 'fallback' ? minVramGb : 0,
        auto_retry_on_busy: autoRetryOnBusy,
        subdomain: subdomain.trim(),
        cf_mode: subdomain.trim() ? cfMode : 'none',
        idle_timeout_minutes: Number(idleTimeout) || 0,
        params: paramValues,
        env_secrets: envSecrets,
        secret_ids: selectedSecretIds,
        remember_config: rememberConfig,
      });
      toast.success(
        `已拉起实例 ${rt.session_name}`,
        `${rt.gpu_type} · 正在跳转「运行实例」查看日志`
      );
      await onRefreshAll();
      onNavigate('runtimes');
    } catch (err) {
      toast.error('拉起机器失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  const handleSavePreset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedNotebook) return;
    if (!presetName.trim()) {
      toast.warning('请填写 Preset 名称');
      return;
    }
    setSavingPreset(true);
    try {
      await persistHfTokenToVaultIfNeeded();
      const envSecrets: Record<string, string> = {};
      if (hfToken.trim()) {
        envSecrets.HF_TOKEN = hfToken.trim();
      }
      await api.createPreset({
        name: presetName.trim(),
        notebook_id: selectedNotebook.id,
        gpu_type: gpuType,
        high_mem: highMem,
        mount_drive: mountDrive,
        subdomain: subdomain.trim(),
        idle_timeout_minutes: Number(idleTimeout) || 0,
        params: paramValues,
        env_secrets: envSecrets,
        description: presetDesc.trim(),
      });
      toast.success(`已保存 Preset「${presetName.trim()}」`);
      setPresetModalOpen(false);
      setPresetName('');
      setPresetDesc('');
      await onRefreshAll();
    } catch (err) {
      toast.error('保存 Preset 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingPreset(false);
    }
  };

  const handleLaunchPreset = async (preset: PresetResponse) => {
    if (!effectivePresetAccountId) {
      toast.warning('请先添加 Colab 账户');
      onNavigate('accounts');
      return;
    }
    setLaunchingPresetId(preset.id);
    try {
      const rt = await api.launchRuntime({
        account_id: effectivePresetAccountId,
        notebook_id: preset.notebook_id,
        preset_id: preset.id,
        gpu_type: preset.gpu_type,
        high_mem: preset.high_mem,
        mount_drive: preset.mount_drive,
        subdomain: preset.subdomain,
        idle_timeout_minutes: preset.idle_timeout_minutes,
        params: preset.params,
      });
      toast.success(`已使用 Preset「${preset.name}」拉起实例`, rt.session_name);
      await onRefreshAll();
      onNavigate('runtimes');
    } catch (err) {
      toast.error('启动 Preset 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingPresetId(null);
    }
  };

  const handleDeletePreset = async (preset: PresetResponse) => {
    if (!window.confirm(`确定删除 Preset「${preset.name}」吗？`)) return;
    setDeletingPresetId(preset.id);
    try {
      await api.deletePreset(preset.id);
      toast.success(`已删除 Preset「${preset.name}」`);
      await onRefreshAll();
    } catch (err) {
      toast.error('删除 Preset 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingPresetId(null);
    }
  };

  // Detail & Configurator view when a notebook is clicked
  if (selectedNotebook) {
    const svc = SERVICE_TYPE_META[selectedNotebook.service_type] ?? SERVICE_TYPE_META.generic;
    return (
      <div className="mx-auto max-w-6xl space-y-5">
        {/* Top bar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSelectedNotebookId(null)}
              className="btn-secondary px-2.5 py-1.5 text-xs"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              返回模板列表
            </button>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base font-semibold text-slate-100">
                  {selectedNotebook.title}
                </h3>
                <span
                  className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${svc.className}`}
                >
                  {svc.label}
                </span>
              </div>
              <p className="font-mono text-xs text-slate-500">
                {selectedNotebook.filename} · {selectedNotebook.cell_count} Cells · 端口{' '}
                {selectedNotebook.default_port} · 健康检查 {selectedNotebook.health_path}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setPresetName(`${selectedNotebook.title} - ${gpuType}`);
                setPresetDesc(selectedNotebook.description || '');
                setPresetModalOpen(true);
              }}
              className="btn-secondary text-xs"
            >
              <BookmarkPlus className="h-4 w-4 text-cyan-400" />
              保存为 Preset
            </button>
            <button
              type="button"
              disabled={launching}
              onClick={() => void handleLaunchNow()}
              className="btn-primary text-xs"
            >
              {launching ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Rocket className="h-4 w-4" />
              )}
              立即拉起机器
            </button>
          </div>
        </div>

        {/* Machine & Network Configuration */}
        <div className="console-card p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-emerald-400" />
              <h4 className="text-sm font-semibold text-slate-100">算力、账户与隧道配置</h4>
              {loadedFromLastConfig && (
                <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                  <History className="h-3 w-3" />
                  已自动载入上次启动配置
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {lastConfigs[selectedNotebook.id] && !loadedFromLastConfig && (
                <button
                  type="button"
                  onClick={() => applyLastConfig(selectedNotebook, lastConfigs[selectedNotebook.id])}
                  className="btn-ghost px-2 py-1 text-xs text-emerald-300"
                >
                  <History className="h-3.5 w-3.5" />
                  载入上次配置
                </button>
              )}
              {loadedFromLastConfig && (
                <button
                  type="button"
                  onClick={() => applyDefaults(selectedNotebook)}
                  className="btn-ghost px-2 py-1 text-xs"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  恢复默认
                </button>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            <div>
              <label className="field-label">执行 Colab 账户 *</label>
              <select
                value={accountId}
                onChange={(e) => setAccountId(e.target.value)}
                className="console-select"
              >
                {accounts.length === 0 ? (
                  <option value="">请先添加 Colab 账户</option>
                ) : (
                  accounts.map((acc) => (
                    <option key={acc.id} value={acc.id}>
                      {acc.name} ({acc.email || acc.tier})
                    </option>
                  ))
                )}
              </select>
            </div>

            <div>
              <label className="field-label">GPU 规格</label>
              <select
                value={gpuType}
                onChange={(e) => setGpuType(e.target.value)}
                className="console-select"
              >
                {GPU_OPTIONS.map((g) => (
                  <option key={g.value} value={g.value}>
                    {g.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="field-label">GPU 抢卡与防降级策略</label>
              <select
                value={gpuStrategy}
                onChange={(e) => setGpuStrategy(e.target.value as 'strict' | 'fallback')}
                className="console-select"
              >
                <option value="strict">严格仅抢指定卡（不降级）</option>
                <option value="fallback">候选卡轮询（按最低显存安全下限）</option>
              </select>
            </div>

            {gpuStrategy === 'fallback' && (
              <div>
                <label className="field-label">最低显存安全下限</label>
                <select
                  value={minVramGb}
                  onChange={(e) => setMinVramGb(parseInt(e.target.value, 10) || 0)}
                  className="console-select"
                >
                  <option value={96}>G4 96GB</option>
                  <option value={80}>H100 80GB+</option>
                  <option value={40}>A100 40GB+</option>
                  <option value={24}>L4 24GB+</option>
                  <option value={16}>T4 16GB+</option>
                  <option value={0}>不限</option>
                </select>
              </div>
            )}

            {mountDrive && accounts.length > 1 && (
              <div>
                <label className="field-label">独立 Google Drive 存储账号（可选解耦）</label>
                <select
                  value={driveAccountId}
                  onChange={(e) => setDriveAccountId(e.target.value)}
                  className="console-select"
                >
                  <option value="">默认与算力账号相同</option>
                  {accounts.map((acc) => (
                    <option key={acc.id} value={acc.id}>
                      Drive 存储: {acc.name} ({acc.email || acc.tier})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div>
              <label className="field-label">空闲自动停机 (分钟, 0=禁用)</label>
              <input
                type="number"
                min={0}
                max={1440}
                value={idleTimeout}
                onChange={(e) => setIdleTimeout(parseInt(e.target.value, 10) || 0)}
                className="console-input font-mono"
              />
            </div>

            <div>
              <label className="field-label">Cloudflare 固定子域名（可选）</label>
              <input
                type="text"
                value={subdomain}
                onChange={(e) => setSubdomain(e.target.value)}
                placeholder="例如：comfy 或 vllm-01"
                className="console-input font-mono"
              />
            </div>

            <div>
              <label className="field-label">Cloudflare 接入模式</label>
              <select
                value={cfMode}
                onChange={(e) => setCfMode(e.target.value)}
                className="console-select"
              >
                <option value="direct_tunnel">直连独立隧道 (direct_tunnel)</option>
                <option value="control_plane_proxy">控制面反代 (control_plane_proxy)</option>
                <option value="none">不配置 Cloudflare (none)</option>
              </select>
            </div>

            <div>
              <label className="field-label flex items-center justify-between gap-1.5">
                <span className="inline-flex items-center gap-1.5">
                  <Key className="h-3 w-3 text-amber-400" />
                  HF_TOKEN（{hasSavedHfToken ? '密钥库已有，留空自动复用' : '可选，安全注入'}）
                </span>
                <button
                  type="button"
                  onClick={() => onNavigate('settings')}
                  className="text-[10px] font-normal text-cyan-400 hover:text-cyan-300"
                >
                  管理密钥库 →
                </button>
              </label>
              <input
                type="password"
                value={hfToken}
                onChange={(e) => setHfToken(e.target.value)}
                placeholder={
                  hasSavedHfToken
                    ? '已存密钥库（输入新值可临时覆盖或更新）'
                    : 'hf_... (勾选下方可保存供下次复用)'
                }
                className="console-input font-mono"
              />
              {hfToken.trim() && (
                <label className="mt-1.5 flex cursor-pointer items-center gap-1.5 text-[11px] text-amber-300">
                  <input
                    type="checkbox"
                    checked={saveHfToVault}
                    onChange={(e) => setSaveHfToVault(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-amber-500"
                  />
                  同时保存到全局密钥库（下次开机自动复用）
                </label>
              )}
            </div>
          </div>

          {/* Saved Secrets Vault Reuse Bar */}
          {(autoInjectSecrets.length > 0 || manualSecrets.length > 0) && (
            <div className="mt-4 rounded-xl border border-hairline bg-well/80 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
                  <KeyRound className="h-3.5 w-3.5 text-cyan-400" />
                  已保存密钥复用
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate('settings')}
                  className="text-[11px] text-cyan-400 hover:text-cyan-300"
                >
                  前往「密钥与配置库」管理 →
                </button>
              </div>

              {autoInjectSecrets.length > 0 && (
                <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-slate-400">自动注入：</span>
                  {autoInjectSecrets.map((s) => (
                    <span
                      key={s.id}
                      className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300"
                    >
                      {s.env_key}
                      <span className="font-sans text-[10px] text-emerald-200/75">({s.name})</span>
                    </span>
                  ))}
                </div>
              )}

              {manualSecrets.length > 0 && (
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <span className="text-[11px] text-slate-400">按需附带：</span>
                  {manualSecrets.map((s) => {
                    const checked = selectedSecretIds.includes(s.id);
                    return (
                      <label
                        key={s.id}
                        className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] transition-colors ${
                          checked
                            ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200'
                            : 'border-hairline bg-panel text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) =>
                            setSelectedSecretIds((prev) =>
                              e.target.checked
                                ? [...prev, s.id]
                                : prev.filter((id) => id !== s.id)
                            )
                          }
                          className="h-3 w-3 rounded border-slate-600 bg-slate-900 text-cyan-500"
                        />
                        <span className="font-mono">{s.env_key}</span>
                        <span className="text-[10px] opacity-75">({s.name})</span>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
              <div className="flex items-center gap-2.5">
                <HardDrive className="h-4 w-4 text-amber-400" />
                <div>
                  <div className="text-xs font-medium text-slate-200">挂载 Google Drive</div>
                  <div className="text-[11px] text-slate-500">
                    启动时将暂停并提示完成一次性 Drive 授权码
                  </div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={mountDrive}
                onChange={(e) => setMountDrive(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-emerald-500"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
              <div className="flex items-center gap-2.5">
                <Cpu className="h-4 w-4 text-cyan-400" />
                <div>
                  <div className="text-xs font-medium text-slate-200">High-RAM 高内存实例</div>
                  <div className="text-[11px] text-slate-500">
                    推荐加载大参数模型或 ComfyUI 权重时开启
                  </div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={highMem}
                onChange={(e) => setHighMem(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-cyan-500"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
              <div className="flex items-center gap-2.5">
                <Rocket className="h-4 w-4 text-violet-400" />
                <div>
                  <div className="text-xs font-medium text-slate-200">无空闲卡自动排队抢卡</div>
                  <div className="text-[11px] text-slate-500">
                    遇到暂无空闲 GPU 时按间隔自动探测，随时可一键停止抢卡
                  </div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={autoRetryOnBusy}
                onChange={(e) => setAutoRetryOnBusy(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-violet-500"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
              <div className="flex items-center gap-2.5">
                <History className="h-4 w-4 text-emerald-400" />
                <div>
                  <div className="text-xs font-medium text-slate-200">记住本次配置</div>
                  <div className="text-[11px] text-slate-500">
                    下次打开此笔记自动恢复 GPU、参数与开关
                  </div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={rememberConfig}
                onChange={(e) => setRememberConfig(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-emerald-500"
              />
            </label>
          </div>
        </div>

        {/* Dynamic #@param fields */}
        <div className="console-card p-5">
          <div className="mb-4 flex items-center justify-between border-b border-hairline pb-3">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-cyan-400" />
              <h4 className="text-sm font-semibold text-slate-100">
                动态解析的 <code className="font-mono text-cyan-300">#@param</code> 笔记参数
              </h4>
            </div>
            <button
              type="button"
              onClick={() => setParamValues(buildDefaultParams(selectedNotebook))}
              className="btn-ghost text-xs"
            >
              恢复默认值
            </button>
          </div>

          <ParamFieldsEditor
            fields={selectedNotebook.params}
            values={paramValues}
            onChange={setParamValues}
          />
        </div>

        {/* Save as Preset modal */}
        <Modal
          open={presetModalOpen}
          onClose={() => setPresetModalOpen(false)}
          title="保存为可复用 Preset"
          subtitle={`基于笔记 ${selectedNotebook.filename} 与当前参数配置`}
          size="sm"
        >
          <form onSubmit={(e) => void handleSavePreset(e)} className="space-y-3.5">
            <div>
              <label className="field-label">Preset 名称 *</label>
              <input
                type="text"
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
                placeholder="例如：ComfyUI 视频工作站 (G4)"
                className="console-input"
                autoFocus
              />
            </div>
            <div>
              <label className="field-label">描述（可选）</label>
              <textarea
                rows={2}
                value={presetDesc}
                onChange={(e) => setPresetDesc(e.target.value)}
                placeholder="记录模型权重或用途说明"
                className="console-input"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setPresetModalOpen(false)}
                className="btn-secondary"
              >
                取消
              </button>
              <button type="submit" disabled={savingPreset} className="btn-primary">
                {savingPreset && <Loader2 className="h-4 w-4 animate-spin" />}
                保存 Preset
              </button>
            </div>
          </form>
        </Modal>
      </div>
    );
  }

  // Master view: Notebook cards + Saved Presets
  return (
    <div className="mx-auto max-w-7xl space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-100">笔记模板 (.ipynb)</h3>
          <p className="mt-0.5 text-xs text-slate-400">
            自动扫描工作区和上传目录中的 Colab 笔记，点击任意卡片可检视与覆写{' '}
            <code className="font-mono text-slate-300">#@param</code> 表单参数并一键拉起。
          </p>
        </div>

        <div>
          <input
            ref={uploadInputRef}
            type="file"
            accept=".ipynb"
            onChange={(e) => void handleUploadFile(e)}
            className="hidden"
          />
          <button
            type="button"
            disabled={uploading}
            onClick={() => uploadInputRef.current?.click()}
            className="btn-primary text-xs"
          >
            {uploading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Upload className="h-4 w-4" />
            )}
            上传 .ipynb 笔记
          </button>
        </div>
      </div>

      {/* Discovered Notebooks Grid */}
      {notebooks.length === 0 ? (
        <div className="console-card flex flex-col items-center justify-center py-14 text-center">
          <BookOpen className="h-9 w-9 text-slate-600" />
          <p className="mt-2.5 text-sm font-medium text-slate-300">未扫描到任何 .ipynb 文件</p>
          <p className="mt-1 text-xs text-slate-500">点击右上角按钮上传自定义的 Colab 笔记模板。</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {notebooks.map((nb) => {
            const svc = SERVICE_TYPE_META[nb.service_type] ?? SERVICE_TYPE_META.generic;
            return (
              <div
                key={nb.id}
                onClick={() => openNotebookConfigurator(nb)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') openNotebookConfigurator(nb);
                }}
                className="console-card group flex cursor-pointer flex-col justify-between p-5 transition-all hover:border-cyan-500/45 hover:bg-slate-900/90"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${svc.className}`}
                    >
                      {svc.label}
                    </span>
                    <div className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
                      <span className="rounded bg-well px-1.5 py-0.5 text-cyan-300">
                        {nb.default_gpu}
                      </span>
                      <span>:{nb.default_port}</span>
                    </div>
                  </div>

                  <h4 className="mt-3 text-sm font-semibold text-slate-100 transition-colors group-hover:text-cyan-200">
                    {nb.title}
                  </h4>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">{nb.filename}</p>
                  {nb.description && (
                    <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-slate-400">
                      {nb.description}
                    </p>
                  )}
                  {(nb.capabilities?.length ?? 0) > 0 && (
                    <ul className="mt-3 flex flex-wrap gap-1.5" aria-label="支持的能力">
                      {sortCapabilities(nb.capabilities).map((cap) => (
                        <li
                          key={cap}
                          className="rounded border border-hairline bg-well px-1.5 py-0.5 text-[10px] text-slate-300"
                        >
                          {CAPABILITY_LABELS[cap] ?? cap}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-hairline pt-3 text-[11px]">
                  <div className="flex items-center gap-2 font-mono text-slate-400">
                    <span>{nb.params.length} 参数</span>
                    <span>·</span>
                    <span>{nb.cell_count} Cells</span>
                    {nb.requires_drive && (
                      <>
                        <span>·</span>
                        <span className="text-amber-300">Drive</span>
                      </>
                    )}
                  </div>
                  <span className="inline-flex items-center gap-1 font-medium text-cyan-400 group-hover:text-cyan-300">
                    配置并拉起
                    <Rocket className="h-3.5 w-3.5" />
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Saved Presets Section */}
      <section className="space-y-3 pt-2">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Bookmark className="h-4 w-4 text-emerald-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                已保存的启动预设 (Presets · {presets.length})
              </h3>
              <p className="text-xs text-slate-500">
                固化常用 GPU、域名、参数与加密环境变量，支持跨账户一键复用。
              </p>
            </div>
          </div>

          {accounts.length > 0 && presets.length > 0 && (
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-400">拉起账户:</span>
              <select
                value={effectivePresetAccountId}
                onChange={(e) => setPresetAccountId(e.target.value)}
                className="console-select w-52 py-1.5 text-xs"
              >
                {accounts.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name} ({a.tier})
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {presets.length === 0 ? (
          <div className="console-card p-6 text-center text-xs text-slate-500">
            暂无已保存的 Preset。点击上方任意笔记进入配置页即可点击「保存为 Preset」。
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
            {presets.map((preset) => {
              const nb = notebooks.find((n) => n.id === preset.notebook_id);
              return (
                <div
                  key={preset.id}
                  className="console-card flex flex-col justify-between p-4"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h4 className="truncate text-sm font-semibold text-slate-100">
                          {preset.name}
                        </h4>
                        <p className="mt-0.5 truncate font-mono text-[11px] text-slate-400">
                          {preset.notebook_id}
                        </p>
                      </div>
                      <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-cyan-300">
                        {preset.gpu_type}
                      </span>
                    </div>

                    {preset.description && (
                      <p className="mt-2 text-xs text-slate-400">{preset.description}</p>
                    )}

                    <div className="mt-3 flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500">
                      <span>{Object.keys(preset.params || {}).length} 个覆盖参数</span>
                      <span>·</span>
                      <span>空闲停机 {preset.idle_timeout_minutes}m</span>
                      {preset.subdomain && (
                        <>
                          <span>·</span>
                          <span className="text-cyan-300">子域名 {preset.subdomain}</span>
                        </>
                      )}
                      {preset.has_env_secrets && (
                        <>
                          <span>·</span>
                          <span className="text-amber-300">含加密 Secrets</span>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="mt-3.5 flex items-center justify-between gap-2 border-t border-hairline pt-3">
                    <span className="font-mono text-[10px] text-slate-500">
                      {formatDateTime(preset.created_at)}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {nb && (
                        <button
                          type="button"
                          onClick={() => openNotebookConfigurator(nb, preset)}
                          className="btn-ghost px-2 py-1 text-xs"
                        >
                          编辑
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={launchingPresetId === preset.id}
                        onClick={() => void handleLaunchPreset(preset)}
                        className="btn-primary px-3 py-1 text-xs"
                      >
                        {launchingPresetId === preset.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Play className="h-3.5 w-3.5" />
                        )}
                        一键拉起
                      </button>
                      <button
                        type="button"
                        disabled={deletingPresetId === preset.id}
                        onClick={() => void handleDeletePreset(preset)}
                        className="btn-danger px-2 py-1 text-xs"
                        title="删除 Preset"
                      >
                        {deletingPresetId === preset.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
