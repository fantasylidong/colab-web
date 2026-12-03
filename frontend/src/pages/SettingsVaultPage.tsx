import React, { useRef, useState } from 'react';
import {
  Bot,
  CheckCircle2,
  Download,
  Edit3,
  Eye,
  EyeOff,
  FileCode2,
  KeyRound,
  Loader2,
  Lock,
  Plus,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from '../lib/api';
import { formatDateTime } from '../lib/format';
import type {
  BackupImportResponse,
  SavedSecretResponse,
  SecretCategory,
} from '../types/api';
import { CopyButton } from '../components/CopyButton';
import { McpAccessPanel } from '../components/McpAccessPanel';
import { Modal } from '../components/Modal';
import { useToast } from '../components/Toast';

interface SettingsVaultPageProps {
  secrets: SavedSecretResponse[];
  onRefreshAll: () => Promise<void>;
}

type VaultSubTab = 'secrets' | 'mcp' | 'backup' | 'env';

const QUICK_KEY_TEMPLATES: Array<{
  label: string;
  name: string;
  env_key: string;
  category: SecretCategory;
  desc: string;
}> = [
  {
    label: 'HF_TOKEN',
    name: 'Hugging Face 主力 Token',
    env_key: 'HF_TOKEN',
    category: 'huggingface',
    desc: '下载受限模型（LTX-2.5 / Llama / Gemma）与加速 HF 拉取',
  },
  {
    label: 'NGROK_AUTHTOKEN',
    name: 'ngrok 隧道 Token',
    env_key: 'NGROK_AUTHTOKEN',
    category: 'tunnel',
    desc: '备用隧道穿透授权令牌',
  },
  {
    label: 'CIVITAI_API_KEY',
    name: 'Civitai API Key',
    env_key: 'CIVITAI_API_KEY',
    category: 'custom',
    desc: '下载 Civitai LoRA 与模型权重',
  },
  {
    label: 'OPENAI_API_KEY',
    name: 'OpenAI API Key',
    env_key: 'OPENAI_API_KEY',
    category: 'llm_api',
    desc: '脚本或外部工具调用 OpenAI 兼容服务',
  },
  {
    label: 'ANTHROPIC_API_KEY',
    name: 'Anthropic API Key',
    env_key: 'ANTHROPIC_API_KEY',
    category: 'llm_api',
    desc: '脚本或 Agent 调用 Claude 接口',
  },
];

const CATEGORY_META: Record<string, { label: string; className: string }> = {
  huggingface: {
    label: 'Hugging Face',
    className: 'border-amber-500/35 bg-amber-500/10 text-amber-300',
  },
  tunnel: {
    label: '隧道 / 网络',
    className: 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300',
  },
  llm_api: {
    label: 'LLM API',
    className: 'border-violet-500/35 bg-violet-500/10 text-violet-300',
  },
  custom: {
    label: '自定义 Key',
    className: 'border-slate-700 bg-slate-800/80 text-slate-300',
  },
};

export const SettingsVaultPage: React.FC<SettingsVaultPageProps> = ({
  secrets,
  onRefreshAll,
}) => {
  const toast = useToast();
  const importFileRef = useRef<HTMLInputElement | null>(null);

  const [subTab, setSubTab] = useState<VaultSubTab>('secrets');

  // Secrets modal state
  const [modalOpen, setModalOpen] = useState(false);
  const [editingSecret, setEditingSecret] = useState<SavedSecretResponse | null>(null);
  const [secName, setSecName] = useState('');
  const [secEnvKey, setSecEnvKey] = useState('');
  const [secCategory, setSecCategory] = useState<SecretCategory>('huggingface');
  const [secValue, setSecValue] = useState('');
  const [secAutoInject, setSecAutoInject] = useState(true);
  const [secDesc, setSecDesc] = useState('');
  const [savingSecret, setSavingSecret] = useState(false);

  const [revealedMap, setRevealedMap] = useState<Record<string, string>>({});
  const [revealingId, setRevealingId] = useState<string | null>(null);
  const [togglingId, setTogglingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Backup Export state
  const [exportPassphrase, setExportPassphrase] = useState('');
  const [incAccounts, setIncAccounts] = useState(true);
  const [incCloudflare, setIncCloudflare] = useState(true);
  const [incSecrets, setIncSecrets] = useState(true);
  const [incPresets, setIncPresets] = useState(true);
  const [incConversations, setIncConversations] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [lastExportSummary, setLastExportSummary] = useState<{
    filename: string;
    summary: Record<string, number>;
  } | null>(null);

  // Backup Import state
  const [importPassphrase, setImportPassphrase] = useState('');
  const [importBundleText, setImportBundleText] = useState('');
  const [importFilename, setImportFilename] = useState('');
  const [conflictStrategy, setConflictStrategy] = useState<'merge' | 'overwrite'>('merge');
  const [importing, setImporting] = useState(false);
  const [importResult, setImportResult] = useState<BackupImportResponse | null>(null);

  // .env export state
  const [envIncludeSecrets, setEnvIncludeSecrets] = useState(false);
  const [envLoading, setEnvLoading] = useState(false);
  const [envContent, setEnvContent] = useState('');

  const openCreateModal = (tpl?: (typeof QUICK_KEY_TEMPLATES)[number]) => {
    setEditingSecret(null);
    setSecName(tpl?.name ?? '');
    setSecEnvKey(tpl?.env_key ?? '');
    setSecCategory(tpl?.category ?? 'custom');
    setSecValue('');
    setSecAutoInject(true);
    setSecDesc(tpl?.desc ?? '');
    setModalOpen(true);
  };

  const openEditModal = (sec: SavedSecretResponse) => {
    setEditingSecret(sec);
    setSecName(sec.name);
    setSecEnvKey(sec.env_key);
    setSecCategory(sec.category);
    setSecValue('');
    setSecAutoInject(sec.auto_inject);
    setSecDesc(sec.description);
    setModalOpen(true);
  };

  const handleSaveSecret = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!secName.trim() || !secEnvKey.trim()) {
      toast.warning('请填写密钥名称和环境变量名');
      return;
    }
    if (!editingSecret && !secValue.trim()) {
      toast.warning('请填写密钥值');
      return;
    }
    setSavingSecret(true);
    try {
      if (editingSecret) {
        await api.updateSavedSecret(editingSecret.id, {
          name: secName.trim(),
          env_key: secEnvKey.trim().toUpperCase(),
          category: secCategory,
          value: secValue.trim() || undefined,
          auto_inject: secAutoInject,
          description: secDesc.trim(),
        });
        toast.success(`已更新密钥「${secName.trim()}」`);
      } else {
        await api.createSavedSecret({
          name: secName.trim(),
          env_key: secEnvKey.trim().toUpperCase(),
          category: secCategory,
          value: secValue.trim(),
          auto_inject: secAutoInject,
          description: secDesc.trim(),
        });
        toast.success(
          `已保存密钥「${secName.trim()}」`,
          secAutoInject ? '以后启动机器将自动注入该密钥' : '可在笔记启动页按需勾选复用'
        );
      }
      setModalOpen(false);
      await onRefreshAll();
    } catch (err) {
      toast.error('保存密钥失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingSecret(false);
    }
  };

  const handleToggleAutoInject = async (sec: SavedSecretResponse) => {
    setTogglingId(sec.id);
    try {
      await api.updateSavedSecret(sec.id, { auto_inject: !sec.auto_inject });
      toast.success(
        !sec.auto_inject ? `已开启 ${sec.env_key} 自动注入` : `已关闭 ${sec.env_key} 自动注入`
      );
      await onRefreshAll();
    } catch (err) {
      toast.error('更新失败', err instanceof Error ? err.message : String(err));
    } finally {
      setTogglingId(null);
    }
  };

  const handleRevealToggle = async (sec: SavedSecretResponse) => {
    if (revealedMap[sec.id]) {
      setRevealedMap((prev) => {
        const next = { ...prev };
        delete next[sec.id];
        return next;
      });
      return;
    }
    setRevealingId(sec.id);
    try {
      const res = await api.revealSavedSecret(sec.id);
      setRevealedMap((prev) => ({ ...prev, [sec.id]: res.plain_value }));
    } catch (err) {
      toast.error('解密密钥失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRevealingId(null);
    }
  };

  const handleDeleteSecret = async (sec: SavedSecretResponse) => {
    if (!window.confirm(`确定删除已保存的密钥「${sec.name}」(${sec.env_key}) 吗？`)) return;
    setDeletingId(sec.id);
    try {
      await api.deleteSavedSecret(sec.id);
      toast.success(`已删除密钥「${sec.name}」`);
      await onRefreshAll();
    } catch (err) {
      toast.error('删除失败', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingId(null);
    }
  };

  const handleExportBackup = async (e: React.FormEvent) => {
    e.preventDefault();
    if (exportPassphrase.length < 6) {
      toast.warning('请设置至少 6 位的备份加密口令');
      return;
    }
    setExporting(true);
    try {
      const res = await api.exportBackup({
        passphrase: exportPassphrase,
        include_accounts: incAccounts,
        include_cloudflare: incCloudflare,
        include_secrets: incSecrets,
        include_presets: incPresets,
        include_conversations: incConversations,
      });
      const blob = new Blob([JSON.stringify(res.bundle, null, 2)], {
        type: 'application/json;charset=utf-8',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = res.filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);

      setLastExportSummary({ filename: res.filename, summary: res.summary });
      toast.success('加密配置备份已下载', res.filename);
    } catch (err) {
      toast.error('导出失败', err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const handleReadImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      setImportBundleText(text);
      setImportFilename(file.name);
      toast.info(`已载入备份文件 ${file.name}`);
    } catch {
      toast.error('读取文件失败');
    }
  };

  const handleImportBackup = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!importBundleText.trim()) {
      toast.warning('请先选择备份 JSON 文件或粘贴内容');
      return;
    }
    if (importPassphrase.length < 6) {
      toast.warning('请输入导出时设置的备份口令（至少 6 位）');
      return;
    }
    let parsedBundle: Record<string, unknown>;
    try {
      parsedBundle = JSON.parse(importBundleText) as Record<string, unknown>;
    } catch {
      toast.error('备份内容不是合法的 JSON 格式');
      return;
    }

    setImporting(true);
    setImportResult(null);
    try {
      const res = await api.importBackup({
        passphrase: importPassphrase,
        bundle: parsedBundle,
        conflict_strategy: conflictStrategy,
      });
      setImportResult(res);
      toast.success('备份导入完成', '所有恢复的账户、密钥与配置已生效');
      await onRefreshAll();
    } catch (err) {
      toast.error('导入备份失败', err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  const handleGenerateEnv = async (includeSecrets: boolean) => {
    setEnvIncludeSecrets(includeSecrets);
    setEnvLoading(true);
    try {
      const res = await api.exportEnvSnippet({ include_secrets: includeSecrets });
      setEnvContent(res.content);
    } catch (err) {
      toast.error('生成 .env 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setEnvLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      {/* Header & Sub-tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-100">密钥库与配置复用中心</h3>
          <p className="mt-0.5 text-xs text-slate-400">
            一次保存常用 Key（如 HF_TOKEN / 自定义环境变量）开机自动注入，或将全部账户与设置加密打包，换机 / 重装 Docker 一键恢复。
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-hairline bg-panel p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubTab('secrets')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition-colors ${
              subTab === 'secrets'
                ? 'bg-cyan-500/15 text-cyan-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <KeyRound className="h-3.5 w-3.5" />
            全局密钥库 ({secrets.length})
          </button>
          <button
            type="button"
            onClick={() => setSubTab('mcp')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition-colors ${
              subTab === 'mcp'
                ? 'bg-cyan-500/20 text-cyan-100'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Bot className="h-3.5 w-3.5" />
            AI / MCP 接入
          </button>
          <button
            type="button"
            onClick={() => setSubTab('backup')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition-colors ${
              subTab === 'backup'
                ? 'bg-emerald-500/15 text-emerald-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            加密备份与导入
          </button>
          <button
            type="button"
            onClick={() => {
              setSubTab('env');
              if (!envContent) void handleGenerateEnv(false);
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition-colors ${
              subTab === 'env'
                ? 'bg-violet-500/15 text-violet-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <FileCode2 className="h-3.5 w-3.5" />
            导出 .env 片段
          </button>
        </div>
      </div>

      {/* SUBTAB 1: Global Secrets Vault */}
      {subTab === 'secrets' && (
        <div className="space-y-5">
          {/* Quick templates strip */}
          <div className="console-card p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-300">
                  <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                  快捷添加常用 Key：
                </span>
                {QUICK_KEY_TEMPLATES.map((tpl) => (
                  <button
                    key={tpl.env_key}
                    type="button"
                    onClick={() => openCreateModal(tpl)}
                    className="rounded-lg border border-hairline bg-well px-2.5 py-1 font-mono text-[11px] text-slate-300 transition-colors hover:border-cyan-500/45 hover:text-cyan-200"
                  >
                    + {tpl.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => openCreateModal()}
                className="btn-primary text-xs"
              >
                <Plus className="h-4 w-4" />
                新增自定义密钥
              </button>
            </div>
          </div>

          {/* Saved Secrets List */}
          {secrets.length === 0 ? (
            <div className="console-card flex flex-col items-center justify-center py-14 text-center">
              <KeyRound className="h-9 w-9 text-slate-600" />
              <p className="mt-2.5 text-sm font-medium text-slate-300">密钥库为空</p>
              <p className="mt-1 max-w-md text-xs text-slate-500">
                点击上方快捷按钮保存你的 <code className="font-mono text-amber-300">HF_TOKEN</code> 或其他常用 Key。开启「自动注入」后，下次从任意笔记拉起 GPU 都会自动带上，无需重复输入。
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {secrets.map((sec) => {
                const cat = CATEGORY_META[sec.category] ?? CATEGORY_META.custom;
                const plain = revealedMap[sec.id];
                return (
                  <div
                    key={sec.id}
                    className="console-card flex flex-col justify-between gap-3.5 p-4"
                  >
                    <div className="space-y-2.5">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="truncate text-sm font-semibold text-slate-100">
                              {sec.name}
                            </span>
                            <span
                              className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${cat.className}`}
                            >
                              {cat.label}
                            </span>
                          </div>
                          <div className="mt-1 flex items-center gap-2 font-mono text-xs text-cyan-300">
                            <span>{sec.env_key}</span>
                            <span className="text-slate-600">·</span>
                            <span className="text-[11px] text-slate-500">
                              更新于 {formatDateTime(sec.updated_at)}
                            </span>
                          </div>
                        </div>

                        {/* Auto-inject switch */}
                        <label className="inline-flex shrink-0 cursor-pointer items-center gap-2 rounded-lg border border-hairline bg-well px-2.5 py-1 text-[11px] select-none">
                          <span
                            className={
                              sec.auto_inject ? 'font-medium text-emerald-300' : 'text-slate-400'
                            }
                          >
                            {sec.auto_inject ? '开机自动注入' : '手动勾选'}
                          </span>
                          <input
                            type="checkbox"
                            checked={sec.auto_inject}
                            disabled={togglingId === sec.id}
                            onChange={() => void handleToggleAutoInject(sec)}
                            className="sr-only"
                          />
                          <span
                            className={`relative inline-flex h-4 w-7 items-center rounded-full border transition-colors ${
                              sec.auto_inject
                                ? 'border-emerald-400/50 bg-emerald-500/30'
                                : 'border-slate-700 bg-slate-800'
                            }`}
                          >
                            <span
                              className={`inline-block h-2.5 w-2.5 transform rounded-full transition-transform ${
                                sec.auto_inject
                                  ? 'translate-x-3.5 bg-emerald-400'
                                  : 'translate-x-0.5 bg-slate-400'
                              }`}
                            />
                          </span>
                        </label>
                      </div>

                      {sec.description && (
                        <p className="text-xs text-slate-400">{sec.description}</p>
                      )}

                      <div className="flex items-center justify-between gap-2 rounded-lg border border-hairline bg-well px-3 py-2">
                        <code className="min-w-0 flex-1 break-all font-mono text-xs text-slate-200">
                          {plain ?? sec.value_preview}
                        </code>
                        <div className="flex shrink-0 items-center gap-1.5">
                          <button
                            type="button"
                            disabled={revealingId === sec.id}
                            onClick={() => void handleRevealToggle(sec)}
                            className="btn-ghost px-2 py-1 text-xs"
                            title={plain ? '隐藏明文' : '解密查看'}
                          >
                            {revealingId === sec.id ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : plain ? (
                              <EyeOff className="h-3.5 w-3.5 text-amber-300" />
                            ) : (
                              <Eye className="h-3.5 w-3.5 text-slate-300" />
                            )}
                            {plain ? '隐藏' : '查看'}
                          </button>
                          {plain && (
                            <CopyButton
                              text={plain}
                              label="复制"
                              toastMessage={`${sec.env_key} 已复制`}
                            />
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-end gap-2 border-t border-hairline/70 pt-2.5">
                      <button
                        type="button"
                        onClick={() => openEditModal(sec)}
                        className="btn-secondary px-2.5 py-1 text-xs"
                      >
                        <Edit3 className="h-3.5 w-3.5" />
                        编辑
                      </button>
                      <button
                        type="button"
                        disabled={deletingId === sec.id}
                        onClick={() => void handleDeleteSecret(sec)}
                        className="btn-danger px-2.5 py-1 text-xs"
                      >
                        {deletingId === sec.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                        删除
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* SUBTAB 2: AI / MCP Server Access */}
      {subTab === 'mcp' && <McpAccessPanel />}

      {/* SUBTAB 3: Portable Passphrase-Encrypted Export / Import */}
      {subTab === 'backup' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Export card */}
          <form onSubmit={(e) => void handleExportBackup(e)} className="console-card space-y-4 p-5">
            <div className="flex items-center gap-2.5 border-b border-hairline pb-3">
              <Download className="h-5 w-5 text-emerald-400" />
              <div>
                <h4 className="text-sm font-semibold text-slate-100">导出加密配置备份包</h4>
                <p className="text-xs text-slate-400">
                  使用独立口令（PBKDF2 + Fernet）加密打包，换任意新服务器或重装 Docker 都能直接导入复用。
                </p>
              </div>
            </div>

            <div className="space-y-2">
              <p className="text-xs font-medium text-slate-300">选择要打包保存的内容：</p>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {[
                  { label: 'Colab 多账户凭据', checked: incAccounts, set: setIncAccounts },
                  { label: 'Cloudflare Key 与域名', checked: incCloudflare, set: setIncCloudflare },
                  { label: '全局密钥库 (HF_TOKEN 等)', checked: incSecrets, set: setIncSecrets },
                  { label: 'Notebook 预设 (Presets)', checked: incPresets, set: setIncPresets },
                  { label: '对话与账户绑定配置', checked: incConversations, set: setIncConversations },
                ].map((item) => (
                  <label
                    key={item.label}
                    className="flex cursor-pointer items-center gap-2 rounded-lg border border-hairline bg-well px-3 py-2 text-xs text-slate-200"
                  >
                    <input
                      type="checkbox"
                      checked={item.checked}
                      onChange={(e) => item.set(e.target.checked)}
                      className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-emerald-500"
                    />
                    <span>{item.label}</span>
                  </label>
                ))}
              </div>
            </div>

            <div>
              <label className="field-label flex items-center gap-1.5">
                <Lock className="h-3 w-3 text-emerald-400" />
                备份加密口令 *（至少 6 位，导入时需填写同一口令）
              </label>
              <input
                type="password"
                value={exportPassphrase}
                onChange={(e) => setExportPassphrase(e.target.value)}
                placeholder="输入用于加密此备份文件的口令..."
                className="console-input font-mono"
              />
            </div>

            {lastExportSummary && (
              <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs text-emerald-200">
                <div className="flex items-center gap-1.5 font-medium">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  已导出：{lastExportSummary.filename}
                </div>
                <div className="mt-1 font-mono text-[11px] text-emerald-200/80">
                  账户 {lastExportSummary.summary.accounts ?? 0} · Cloudflare{' '}
                  {lastExportSummary.summary.cloudflare ?? 0} · 密钥{' '}
                  {lastExportSummary.summary.secrets ?? 0} · 预设{' '}
                  {lastExportSummary.summary.presets ?? 0} · 对话{' '}
                  {lastExportSummary.summary.conversations ?? 0}
                </div>
              </div>
            )}

            <button type="submit" disabled={exporting} className="btn-primary w-full justify-center">
              {exporting ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Download className="h-4 w-4" />
              )}
              生成并下载加密备份 (.json)
            </button>
          </form>

          {/* Import card */}
          <form onSubmit={(e) => void handleImportBackup(e)} className="console-card space-y-4 p-5">
            <div className="flex items-center gap-2.5 border-b border-hairline pb-3">
              <Upload className="h-5 w-5 text-cyan-400" />
              <div>
                <h4 className="text-sm font-semibold text-slate-100">从加密备份一键恢复</h4>
                <p className="text-xs text-slate-400">
                  上传此前导出的 <code className="font-mono">.json</code> 备份文件，自动解密并恢复到当前实例的加密数据库中。
                </p>
              </div>
            </div>

            <div>
              <input
                ref={importFileRef}
                type="file"
                accept=".json,application/json"
                onChange={(e) => void handleReadImportFile(e)}
                className="hidden"
              />
              <div className="flex items-center justify-between gap-2">
                <label className="field-label mb-0">备份文件内容</label>
                <button
                  type="button"
                  onClick={() => importFileRef.current?.click()}
                  className="btn-secondary px-2.5 py-1 text-xs"
                >
                  <Upload className="h-3.5 w-3.5" />
                  选择 .json 文件
                </button>
              </div>
              {importFilename && (
                <p className="mt-1 font-mono text-[11px] text-cyan-300">已载入：{importFilename}</p>
              )}
              <textarea
                rows={4}
                value={importBundleText}
                onChange={(e) => setImportBundleText(e.target.value)}
                placeholder='点击右上角选择备份 .json 文件，或直接粘贴 {"format": "colab-web-backup", ...}'
                className="console-input mt-2 font-mono text-[11px]"
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="field-label">备份解密口令 *</label>
                <input
                  type="password"
                  value={importPassphrase}
                  onChange={(e) => setImportPassphrase(e.target.value)}
                  placeholder="输入导出时的口令"
                  className="console-input font-mono"
                />
              </div>

              <div>
                <label className="field-label">同名冲突策略</label>
                <select
                  value={conflictStrategy}
                  onChange={(e) => setConflictStrategy(e.target.value as 'merge' | 'overwrite')}
                  className="console-select"
                >
                  <option value="merge">合并导入（跳过已存在同名项）</option>
                  <option value="overwrite">覆盖更新（用备份覆盖同名项）</option>
                </select>
              </div>
            </div>

            {importResult && (
              <div className="rounded-xl border border-cyan-500/35 bg-cyan-500/10 p-3 text-xs text-cyan-100">
                <div className="font-semibold text-cyan-200">恢复结果汇总</div>
                <div className="mt-1 space-y-0.5 font-mono text-[11px]">
                  <div>
                    新增：账户 {importResult.imported.accounts} · CF {importResult.imported.cloudflare} · 密钥{' '}
                    {importResult.imported.secrets} · 预设 {importResult.imported.presets} · 对话{' '}
                    {importResult.imported.conversations}
                  </div>
                  <div>
                    覆盖：账户 {importResult.updated.accounts} · CF {importResult.updated.cloudflare} · 密钥{' '}
                    {importResult.updated.secrets} · 预设 {importResult.updated.presets} · 对话{' '}
                    {importResult.updated.conversations}
                  </div>
                  <div className="text-slate-300">
                    跳过：账户 {importResult.skipped.accounts} · CF {importResult.skipped.cloudflare} · 密钥{' '}
                    {importResult.skipped.secrets} · 预设 {importResult.skipped.presets} · 对话{' '}
                    {importResult.skipped.conversations}
                  </div>
                </div>
                {importResult.warnings.length > 0 && (
                  <ul className="mt-2 list-disc pl-4 text-[11px] text-amber-300">
                    {importResult.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            <button type="submit" disabled={importing} className="btn-cyan w-full justify-center">
              {importing ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Upload className="h-4 w-4" />
              )}
              解密并导入恢复配置
            </button>
          </form>
        </div>
      )}

      {/* SUBTAB 3: .env Snippet Export */}
      {subTab === 'env' && (
        <div className="console-card space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3">
            <div>
              <h4 className="text-sm font-semibold text-slate-100">导出 Docker 复用 `.env` 片段</h4>
              <p className="text-xs text-slate-400">
                将当前已配置的 Cloudflare 域名参数与全局密钥库生成 `.env` 格式，便于下次直接部署复用。
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={envLoading}
                onClick={() => void handleGenerateEnv(!envIncludeSecrets)}
                className="btn-secondary text-xs"
              >
                {envIncludeSecrets ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                {envIncludeSecrets ? '切换为脱敏预览' : '显示明文密钥'}
              </button>
              {envContent && (
                <CopyButton text={envContent} label="复制 .env" toastMessage=".env 配置片段已复制" />
              )}
            </div>
          </div>

          {envLoading ? (
            <div className="flex items-center justify-center py-10 text-xs text-slate-400">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-cyan-400" />
              正在生成 .env 片段...
            </div>
          ) : (
            <pre className="max-h-[420px] overflow-auto rounded-xl border border-hairline bg-well p-4 font-mono text-xs leading-relaxed text-slate-200">
              {envContent || '# 点击上方按钮生成 .env 片段'}
            </pre>
          )}
        </div>
      )}

      {/* Create / Edit Secret Modal */}
      <Modal
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        title={editingSecret ? `编辑密钥「${editingSecret.name}」` : '添加可复用密钥到密钥库'}
        subtitle="密钥使用 MASTER_KEY 加密存库，下次启动机器时自动或按需注入运行时环境变量"
        size="sm"
      >
        <form onSubmit={(e) => void handleSaveSecret(e)} className="space-y-3.5">
          <div>
            <label className="field-label">显示名称 *</label>
            <input
              type="text"
              value={secName}
              onChange={(e) => setSecName(e.target.value)}
              placeholder="例如：Hugging Face 主力 Token"
              className="console-input"
              autoFocus
            />
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="field-label">环境变量名 (ENV Key) *</label>
              <input
                type="text"
                value={secEnvKey}
                onChange={(e) => setSecEnvKey(e.target.value.toUpperCase())}
                placeholder="HF_TOKEN"
                className="console-input font-mono"
              />
            </div>
            <div>
              <label className="field-label">分类</label>
              <select
                value={secCategory}
                onChange={(e) => setSecCategory(e.target.value as SecretCategory)}
                className="console-select"
              >
                <option value="huggingface">Hugging Face</option>
                <option value="tunnel">隧道 / 网络</option>
                <option value="llm_api">LLM API</option>
                <option value="custom">自定义 Key</option>
              </select>
            </div>
          </div>

          <div>
            <label className="field-label">
              密钥值 {editingSecret ? '（留空则保留原密钥不变）' : '*'}
            </label>
            <input
              type="password"
              value={secValue}
              onChange={(e) => setSecValue(e.target.value)}
              placeholder={editingSecret ? '留空不修改' : '粘贴 hf_... 或任意 Token / Key'}
              className="console-input font-mono"
            />
          </div>

          <div>
            <label className="field-label">用途备注（可选）</label>
            <input
              type="text"
              value={secDesc}
              onChange={(e) => setSecDesc(e.target.value)}
              placeholder="例如：用于下载 LTX-2.5 与 Qwen 权重"
              className="console-input"
            />
          </div>

          <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
            <div>
              <div className="text-xs font-medium text-slate-200">启动机器时默认自动注入</div>
              <div className="text-[11px] text-slate-500">
                开启后，所有拉起的 Colab 实例都会自动注入该环境变量
              </div>
            </div>
            <input
              type="checkbox"
              checked={secAutoInject}
              onChange={(e) => setSecAutoInject(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-emerald-500"
            />
          </label>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => setModalOpen(false)}
              className="btn-secondary"
            >
              取消
            </button>
            <button type="submit" disabled={savingSecret} className="btn-primary">
              {savingSecret && <Loader2 className="h-4 w-4 animate-spin" />}
              {editingSecret ? '保存修改' : '加密保存到密钥库'}
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
};
