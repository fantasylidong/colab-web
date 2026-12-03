import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Bot,
  Code2,
  Cpu,
  ExternalLink,
  Eye,
  HardDrive,
  KeyRound,
  Loader2,
  MessageSquare,
  Play,
  Plus,
  Send,
  Settings2,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  User,
  Zap,
} from 'lucide-react';
import { api } from '../lib/api';
import { formatDateTime, getOrigin, GPU_OPTIONS, isRuntimeActive } from '../lib/format';
import type {
  AccountResponse,
  ConversationMessageResponse,
  ConversationResponse,
  NotebookInfo,
  PresetResponse,
  RuntimeResponse,
  VirtualApiKeyResponse,
} from '../types/api';
import { CopyButton } from '../components/CopyButton';
import { MultimodalApiPanel } from '../components/MultimodalApiPanel';
import { LogViewer } from '../components/LogViewer';
import { Modal } from '../components/Modal';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/Toast';

interface ConversationsPageProps {
  accounts: AccountResponse[];
  notebooks: NotebookInfo[];
  presets: PresetResponse[];
  runtimes: RuntimeResponse[];
  conversations: ConversationResponse[];
  onRefreshAll: () => Promise<void>;
  onOpenDriveAuth: (runtime: RuntimeResponse) => void;
}

type SubTab = 'chat' | 'keys' | 'logs';

export const ConversationsPage: React.FC<ConversationsPageProps> = ({
  accounts,
  notebooks,
  presets,
  runtimes,
  conversations,
  onRefreshAll,
  onOpenDriveAuth,
}) => {
  const toast = useToast();
  const [selectedId, setSelectedId] = useState<string>('');
  const [subTab, setSubTab] = useState<SubTab>('chat');

  // Messages & chat
  const [messages, setMessages] = useState<ConversationMessageResponse[]>([]);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [chatInput, setChatInput] = useState('');
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(2048);
  const [sendingChat, setSendingChat] = useState(false);
  const [autoWakeBanner, setAutoWakeBanner] = useState<string | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  // Virtual API Keys
  const [apiKeys, setApiKeys] = useState<VirtualApiKeyResponse[]>([]);
  const [loadingKeys, setLoadingKeys] = useState(false);
  const [newKeyName, setNewKeyName] = useState('');
  const [creatingKey, setCreatingKey] = useState(false);
  const [revealedKey, setRevealedKey] = useState<VirtualApiKeyResponse | null>(null);
  const [revokingKeyId, setRevokingKeyId] = useState<string | null>(null);

  // Runtime lifecycle controls
  const [runtimeActionLoading, setRuntimeActionLoading] = useState(false);

  // Create / Edit Conversation modal
  const [createOpen, setCreateOpen] = useState(false);
  const [editingConv, setEditingConv] = useState<ConversationResponse | null>(null);
  const [formTitle, setFormTitle] = useState('');
  const [formAccountId, setFormAccountId] = useState('');
  const [formPresetId, setFormPresetId] = useState('');
  const [formNotebookId, setFormNotebookId] = useState('');
  const [formGpuType, setFormGpuType] = useState('H100');
  const [formMountDrive, setFormMountDrive] = useState(false);
  const [formSubdomain, setFormSubdomain] = useState('');
  const [formModelName, setFormModelName] = useState('default');
  const [formAutoWake, setFormAutoWake] = useState(true);
  const [formSystemPrompt, setFormSystemPrompt] = useState('');
  const [savingConv, setSavingConv] = useState(false);

  // Keep selectedId valid
  useEffect(() => {
    if (conversations.length === 0) {
      setSelectedId('');
      return;
    }
    if (!selectedId || !conversations.some((c) => c.id === selectedId)) {
      setSelectedId(conversations[0].id);
    }
  }, [conversations, selectedId]);

  const selectedConv = useMemo(
    () => conversations.find((c) => c.id === selectedId) ?? null,
    [conversations, selectedId]
  );

  const activeRuntime = useMemo(() => {
    if (!selectedConv?.active_runtime_id) return null;
    return runtimes.find((r) => r.id === selectedConv.active_runtime_id) ?? null;
  }, [runtimes, selectedConv]);

  const accountLookup = useMemo(() => {
    const map = new Map<string, AccountResponse>();
    accounts.forEach((a) => map.set(a.id, a));
    return map;
  }, [accounts]);

  const loadMessages = useCallback(async (convId: string) => {
    setLoadingMessages(true);
    try {
      const list = await api.listConversationMessages(convId);
      setMessages(list);
    } catch {
      setMessages([]);
    } finally {
      setLoadingMessages(false);
    }
  }, []);

  const loadApiKeys = useCallback(async (convId: string) => {
    setLoadingKeys(true);
    try {
      const list = await api.listConversationApiKeys(convId);
      setApiKeys(list);
    } catch {
      setApiKeys([]);
    } finally {
      setLoadingKeys(false);
    }
  }, []);

  useEffect(() => {
    setAutoWakeBanner(null);
    setRevealedKey(null);
    if (!selectedId) {
      setMessages([]);
      setApiKeys([]);
      return;
    }
    void loadMessages(selectedId);
    void loadApiKeys(selectedId);
  }, [selectedId, loadMessages, loadApiKeys]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const openCreateModal = () => {
    const defaultNb =
      notebooks.find((n) => n.service_type === 'vllm') ??
      notebooks.find((n) => n.service_type === 'llamacpp') ??
      notebooks[0];
    setEditingConv(null);
    setFormTitle('');
    setFormAccountId(accounts[0]?.id ?? '');
    setFormPresetId('');
    setFormNotebookId(defaultNb?.id ?? '');
    setFormGpuType(defaultNb?.default_gpu ?? 'H100');
    setFormMountDrive(defaultNb?.requires_drive ?? false);
    setFormSubdomain('');
    setFormModelName('default');
    setFormAutoWake(true);
    setFormSystemPrompt('');
    setCreateOpen(true);
  };

  const openEditModal = (conv: ConversationResponse) => {
    setEditingConv(conv);
    setFormTitle(conv.title);
    setFormAccountId(conv.account_id);
    setFormPresetId(conv.preset_id ?? '');
    setFormNotebookId(conv.notebook_id);
    setFormGpuType(conv.gpu_type);
    setFormMountDrive(conv.mount_drive);
    setFormSubdomain(conv.subdomain || '');
    setFormModelName(conv.model_name || 'default');
    setFormAutoWake(conv.auto_wake);
    setFormSystemPrompt(conv.system_prompt || '');
    setCreateOpen(true);
  };

  const handlePresetChange = (presetId: string) => {
    setFormPresetId(presetId);
    const preset = presets.find((p) => p.id === presetId);
    if (preset) {
      setFormNotebookId(preset.notebook_id);
      setFormGpuType(preset.gpu_type);
      setFormMountDrive(preset.mount_drive);
      if (preset.subdomain) setFormSubdomain(preset.subdomain);
    }
  };

  const handleNotebookChange = (notebookId: string) => {
    setFormNotebookId(notebookId);
    const nb = notebooks.find((n) => n.id === notebookId);
    if (nb) {
      setFormGpuType(nb.default_gpu);
      setFormMountDrive(nb.requires_drive);
    }
  };

  const handleSaveConversation = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!formTitle.trim()) {
      toast.warning('请输入对话名称');
      return;
    }
    if (!formAccountId) {
      toast.warning('请选择绑定的 Colab 账户');
      return;
    }
    if (!formNotebookId) {
      toast.warning('请选择绑定的笔记模板');
      return;
    }

    setSavingConv(true);
    try {
      if (editingConv) {
        await api.updateConversation(editingConv.id, {
          title: formTitle.trim(),
          account_id: formAccountId,
          notebook_id: formNotebookId,
          gpu_type: formGpuType,
          mount_drive: formMountDrive,
          subdomain: formSubdomain.trim(),
          model_name: formModelName.trim() || 'default',
          system_prompt: formSystemPrompt,
          auto_wake: formAutoWake,
        });
        toast.success('已更新对话绑定配置');
      } else {
        const created = await api.createConversation({
          title: formTitle.trim(),
          account_id: formAccountId,
          notebook_id: formNotebookId,
          preset_id: formPresetId || null,
          gpu_type: formGpuType,
          mount_drive: formMountDrive,
          subdomain: formSubdomain.trim(),
          model_name: formModelName.trim() || 'default',
          system_prompt: formSystemPrompt,
          auto_wake: formAutoWake,
        });
        setSelectedId(created.id);
        toast.success(`已创建对话「${created.title}」`, '已绑定独立 Colab 账户与路由');
      }
      setCreateOpen(false);
      await onRefreshAll();
    } catch (err) {
      toast.error('保存对话失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingConv(false);
    }
  };

  const handleDeleteConversation = async (conv: ConversationResponse) => {
    if (!window.confirm(`确定删除对话「${conv.title}」及其绑定的 Virtual API Keys 吗？`)) {
      return;
    }
    try {
      await api.deleteConversation(conv.id);
      toast.success(`已删除对话「${conv.title}」`);
      await onRefreshAll();
    } catch (err) {
      toast.error('删除对话失败', err instanceof Error ? err.message : String(err));
    }
  };

  const handleStartRuntime = async () => {
    if (!selectedConv) return;
    setRuntimeActionLoading(true);
    try {
      await api.startConversationRuntime(selectedConv.id);
      toast.success('已触发启动绑定实例', `使用账户 ${selectedConv.account_name}`);
      await onRefreshAll();
    } catch (err) {
      toast.error('启动实例失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRuntimeActionLoading(false);
    }
  };

  const handleStopRuntime = async () => {
    if (!selectedConv) return;
    setRuntimeActionLoading(true);
    try {
      await api.stopConversationRuntime(selectedConv.id);
      toast.success('已停止绑定实例');
      await onRefreshAll();
    } catch (err) {
      toast.error('停止实例失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRuntimeActionLoading(false);
    }
  };

  const handleSendChat = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!selectedConv || !chatInput.trim() || sendingChat) return;

    const text = chatInput.trim();
    setChatInput('');
    setSendingChat(true);
    setAutoWakeBanner(null);

    try {
      const res = await api.sendConversationChat(selectedConv.id, {
        message: text,
        temperature,
        max_tokens: maxTokens,
      });
      setMessages((prev) => [...prev, res.user_message, res.assistant_message]);
      if (res.auto_woke) {
        const accName =
          accountLookup.get(res.account_id)?.name || selectedConv.account_name || res.account_id;
        setAutoWakeBanner(
          `已自动唤醒绑定账户「${accName}」的 GPU 实例 (${res.runtime_id.slice(0, 8)}) 并完成本次推理`
        );
      }
      await onRefreshAll();
    } catch (err) {
      setChatInput(text);
      toast.error('发送对话失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSendingChat(false);
    }
  };

  const handleCreateApiKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedConv) return;
    const name = newKeyName.trim() || `Key-${new Date().toLocaleDateString('zh-CN')}`;
    setCreatingKey(true);
    try {
      const created = await api.createConversationApiKey(selectedConv.id, { name });
      setRevealedKey(created);
      setNewKeyName('');
      toast.success('已生成新的 Virtual API Key', '已加密存档，后续也可随时点击「查看密钥」复制复用');
      await loadApiKeys(selectedConv.id);
    } catch (err) {
      toast.error('生成 API Key 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingKey(false);
    }
  };

  const [revealingKeyId, setRevealingKeyId] = useState<string | null>(null);

  const handleRevealKey = async (key: VirtualApiKeyResponse) => {
    if (!selectedConv) return;
    setRevealingKeyId(key.id);
    try {
      const res = await api.revealConversationApiKey(selectedConv.id, key.id);
      setRevealedKey({ ...key, plain_key: res.plain_key });
      toast.success(`已解密密钥「${key.name}」`, '可直接复制或套用到下方 Cline / Claude Code 配置');
    } catch (err) {
      toast.error('查看密钥失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRevealingKeyId(null);
    }
  };

  const handleRevokeKey = async (key: VirtualApiKeyResponse) => {
    if (!selectedConv) return;
    setRevokingKeyId(key.id);
    try {
      await api.deleteConversationApiKey(selectedConv.id, key.id);
      if (revealedKey?.id === key.id) setRevealedKey(null);
      toast.success(`已吊销密钥 ${key.name}`);
      await loadApiKeys(selectedConv.id);
    } catch (err) {
      toast.error('吊销密钥失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRevokingKeyId(null);
    }
  };

  const statusDotClass = (status: string): string => {
    const s = (status || 'stopped').toLowerCase();
    if (s === 'running') return 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]';
    if (s === 'waiting_drive_auth') return 'animate-pulse bg-amber-400';
    if (s === 'provisioning' || s === 'launching_notebook' || s === 'starting') {
      return 'animate-pulse bg-cyan-400';
    }
    if (s === 'error') return 'bg-rose-400';
    return 'bg-slate-600';
  };

  const origin = getOrigin();
  const sampleKey = revealedKey?.plain_key || 'cw_your_virtual_api_key';
  const modelName = selectedConv?.model_name || 'default';

  const clineSnippet = `Provider: OpenAI Compatible
Base URL: ${origin}/gateway/v1
API Key:  ${sampleKey}
Model ID: ${modelName}`;

  const curlSnippet = `curl ${origin}/gateway/v1/chat/completions \\
  -H "Authorization: Bearer ${sampleKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelName}",
    "messages": [{"role": "user", "content": "Hello from Colab Web Gateway!"}]
  }'`;

  const claudeCodeBashSnippet = `export ANTHROPIC_BASE_URL="${origin}/gateway"
export ANTHROPIC_AUTH_TOKEN="${sampleKey}"
export ANTHROPIC_MODEL="${modelName}"
claude`;

  const claudeCodeSettingsSnippet = JSON.stringify(
    {
      env: {
        ANTHROPIC_BASE_URL: `${origin}/gateway`,
        ANTHROPIC_AUTH_TOKEN: sampleKey,
        ANTHROPIC_MODEL: modelName,
      },
    },
    null,
    2
  );

  const isConvRunning = selectedConv ? isRuntimeActive(selectedConv.runtime_status) : false;

  // Capabilities of the notebook this conversation is bound to decide which client guides apply.
  const boundCapabilities =
    notebooks.find((n) => n.id === selectedConv?.notebook_id)?.capabilities ?? [];
  // Unknown / custom notebooks declare nothing: keep showing the chat guides for them.
  const showChatGuides = boundCapabilities.length === 0 || boundCapabilities.includes('chat');

  return (
    <div className="mx-auto flex h-[calc(100vh-7.5rem)] max-w-7xl flex-col gap-4 lg:flex-row">
      {/* Left pane: Conversations list */}
      <aside className="console-card flex w-full shrink-0 flex-col overflow-hidden lg:w-80">
        <div className="flex items-center justify-between border-b border-hairline px-4 py-3.5">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">对话与路由</h3>
            <p className="text-[11px] text-slate-500">每个对话独立绑定 1 个 Colab 账户</p>
          </div>
          <button type="button" onClick={openCreateModal} className="btn-primary px-2.5 py-1.5 text-xs">
            <Plus className="h-3.5 w-3.5" />
            新建对话
          </button>
        </div>

        <div className="flex-1 space-y-1.5 overflow-y-auto p-2.5">
          {conversations.length === 0 ? (
            <div className="flex flex-col items-center justify-center px-4 py-10 text-center">
              <MessageSquare className="h-8 w-8 text-slate-600" />
              <p className="mt-2 text-xs font-medium text-slate-300">暂无绑定对话</p>
              <p className="mt-1 text-[11px] text-slate-500">
                创建对话以将某个 Colab 账户绑定到内置聊天或 VS Code / Claude Code 的 Virtual API Key。
              </p>
              <button
                type="button"
                onClick={openCreateModal}
                className="btn-secondary mt-3 text-xs"
              >
                新建第一个对话
              </button>
            </div>
          ) : (
            conversations.map((conv) => {
              const selected = conv.id === selectedId;
              return (
                <div
                  key={conv.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => setSelectedId(conv.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') setSelectedId(conv.id);
                  }}
                  className={`group rounded-xl border p-3 transition-all ${
                    selected
                      ? 'border-cyan-500/40 bg-cyan-500/10'
                      : 'border-transparent bg-panel/60 hover:border-hairline hover:bg-slate-800/40'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <span
                        className={`h-2 w-2 shrink-0 rounded-full ${statusDotClass(
                          conv.runtime_status
                        )}`}
                      />
                      <span className="truncate text-sm font-medium text-slate-100">
                        {conv.title}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeleteConversation(conv);
                      }}
                      className="rounded p-1 text-slate-500 opacity-0 transition-opacity hover:bg-rose-500/15 hover:text-rose-300 group-hover:opacity-100"
                      title="删除对话"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  <div className="mt-2 flex flex-wrap items-center gap-1.5">
                    <span className="inline-flex max-w-[140px] items-center truncate rounded-md border border-slate-700/80 bg-well px-1.5 py-0.5 text-[11px] text-slate-300">
                      {conv.account_name || conv.account_id}
                    </span>
                    <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                      {conv.gpu_type}
                    </span>
                    {conv.auto_wake && (
                      <span
                        className="inline-flex items-center gap-0.5 rounded-md border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-300"
                        title="请求到来时自动拉起机器"
                      >
                        <Zap className="h-2.5 w-2.5" />
                        自动唤醒
                      </span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Right pane: Selected conversation workspace */}
      <section className="console-card flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        {!selectedConv ? (
          <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
            <Sparkles className="h-10 w-10 text-slate-600" />
            <h3 className="mt-3 text-base font-semibold text-slate-200">
              选择或创建一个多账户绑定对话
            </h3>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
              每个对话绑定指定的 Colab 账户、笔记模板与 GPU 规格，并可签发专属 Virtual API Key
              供 VS Code Cline / Roo Code 或 Claude Code 直接调用。
            </p>
            <button type="button" onClick={openCreateModal} className="btn-primary mt-5">
              <Plus className="h-4 w-4" />
              新建绑定对话
            </button>
          </div>
        ) : (
          <>
            {/* Top Binding Bar */}
            <div className="border-b border-hairline bg-panel/80 px-4 py-3.5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-base font-semibold text-slate-50">{selectedConv.title}</h3>
                    <StatusBadge status={selectedConv.runtime_status} />
                    <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300">
                      {selectedConv.gpu_type}
                    </span>
                    {selectedConv.auto_wake && (
                      <span className="inline-flex items-center gap-1 rounded border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 text-[11px] text-emerald-300">
                        <Zap className="h-3 w-3" />
                        Auto-Wake
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <User className="h-3.5 w-3.5 text-cyan-400" />
                      <strong className="font-medium text-slate-200">
                        {selectedConv.account_name || selectedConv.account_id}
                      </strong>
                      {selectedConv.account_email && (
                        <span className="font-mono text-[11px] text-slate-500">
                          ({selectedConv.account_email})
                        </span>
                      )}
                    </span>
                    <span className="text-slate-600">·</span>
                    <span className="inline-flex items-center gap-1 font-mono text-[11px]">
                      <Cpu className="h-3.5 w-3.5 text-slate-500" />
                      {selectedConv.notebook_id}
                    </span>
                    {selectedConv.runtime_public_url && (
                      <>
                        <span className="text-slate-600">·</span>
                        <a
                          href={selectedConv.runtime_public_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 font-mono text-[11px] text-cyan-300 hover:underline"
                        >
                          {selectedConv.runtime_public_url}
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      </>
                    )}
                  </div>
                </div>

                {/* Action buttons */}
                <div className="flex flex-wrap items-center gap-2">
                  {activeRuntime?.status === 'waiting_drive_auth' && (
                    <button
                      type="button"
                      onClick={() => onOpenDriveAuth(activeRuntime)}
                      className="btn-amber px-2.5 py-1.5 text-xs"
                    >
                      <HardDrive className="h-3.5 w-3.5" />
                      授权 Drive
                    </button>
                  )}

                  {isConvRunning ? (
                    <button
                      type="button"
                      disabled={runtimeActionLoading}
                      onClick={() => void handleStopRuntime()}
                      className="btn-danger px-3 py-1.5 text-xs"
                    >
                      {runtimeActionLoading ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Square className="h-3.5 w-3.5" />
                      )}
                      停止机器
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={runtimeActionLoading}
                      onClick={() => void handleStartRuntime()}
                      className="btn-primary px-3 py-1.5 text-xs"
                    >
                      {runtimeActionLoading ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      启动机器
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => openEditModal(selectedConv)}
                    className="btn-secondary px-2.5 py-1.5 text-xs"
                    title="编辑对话绑定配置"
                  >
                    <Settings2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {/* 3 Sub-tabs */}
              <div className="mt-3.5 flex items-center gap-1 border-t border-hairline/70 pt-3">
                {[
                  { id: 'chat' as SubTab, label: '内置对话', icon: MessageSquare },
                  {
                    id: 'keys' as SubTab,
                    label: `外部接入 API Key (${apiKeys.length})`,
                    icon: KeyRound,
                  },
                  { id: 'logs' as SubTab, label: '机器日志', icon: Terminal },
                ].map((tab) => {
                  const Icon = tab.icon;
                  const active = subTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setSubTab(tab.id)}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                        active
                          ? 'bg-cyan-500/15 text-cyan-200 ring-1 ring-inset ring-cyan-500/35'
                          : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {tab.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Sub-Tab 1: Built-in Chat */}
            {subTab === 'chat' && (
              <div className="flex min-h-0 flex-1 flex-col">
                {autoWakeBanner && (
                  <div className="flex items-center gap-2 border-b border-emerald-500/30 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200">
                    <Zap className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    <span>{autoWakeBanner}</span>
                  </div>
                )}

                {sendingChat && !isConvRunning && selectedConv.auto_wake && (
                  <div className="flex items-center gap-2 border-b border-cyan-500/30 bg-cyan-500/10 px-4 py-2 text-xs text-cyan-200">
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-cyan-400" />
                    <span>
                      实例当前未运行，正在通过 Auto-Wake 自动拉起账户「
                      {selectedConv.account_name}」的 {selectedConv.gpu_type} 机器...
                    </span>
                  </div>
                )}

                <div className="flex-1 space-y-4 overflow-y-auto p-4">
                  {loadingMessages ? (
                    <div className="flex items-center justify-center py-12 text-xs text-slate-500">
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                      加载对话历史...
                    </div>
                  ) : messages.length === 0 ? (
                    <div className="flex flex-col items-center justify-center py-14 text-center">
                      <Bot className="h-9 w-9 text-slate-600" />
                      <p className="mt-2.5 text-sm font-medium text-slate-300">
                        开始向「{selectedConv.account_name}」发送消息
                      </p>
                      <p className="mt-1 max-w-md text-xs text-slate-500">
                        {selectedConv.auto_wake
                          ? '已开启 Auto-Wake：即使当前 GPU 已停机，发送消息也会自动唤醒绑定账户的 Colab 机器并路由请求。'
                          : '请先点击右上角「启动机器」，再发送对话消息。'}
                      </p>
                    </div>
                  ) : (
                    messages.map((msg) => {
                      const isUser = msg.role === 'user';
                      const msgAccName =
                        accountLookup.get(msg.account_id)?.name ||
                        selectedConv.account_name ||
                        msg.account_id;

                      return (
                        <div
                          key={msg.id}
                          className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
                        >
                          {!isUser && (
                            <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
                              <Bot className="h-4 w-4" />
                            </div>
                          )}

                          <div
                            className={`max-w-[82%] rounded-2xl border px-4 py-3 text-sm leading-relaxed ${
                              isUser
                                ? 'border-cyan-500/30 bg-cyan-500/15 text-slate-100'
                                : 'border-hairline bg-panel text-slate-200'
                            }`}
                          >
                            <div className="whitespace-pre-wrap break-words">{msg.content}</div>
                            <div className="mt-2 flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-500">
                              <span>{formatDateTime(msg.created_at)}</span>
                              {!isUser && msgAccName && (
                                <span className="rounded border border-slate-700 bg-well px-1.5 py-0.5 text-cyan-300">
                                  {msgAccName}
                                </span>
                              )}
                              {!isUser && msg.latency_ms !== null && (
                                <span className="rounded border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
                                  {msg.latency_ms} ms
                                </span>
                              )}
                            </div>
                          </div>

                          {isUser && (
                            <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-800 text-slate-300">
                              <User className="h-4 w-4" />
                            </div>
                          )}
                        </div>
                      );
                    })
                  )}
                  <div ref={chatEndRef} />
                </div>

                {/* Chat Composer */}
                <form
                  onSubmit={(e) => void handleSendChat(e)}
                  className="border-t border-hairline bg-panel/70 p-3.5"
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
                    <div className="flex items-center gap-3">
                      <label className="inline-flex items-center gap-1.5">
                        <span>Temperature</span>
                        <input
                          type="number"
                          min={0}
                          max={2}
                          step={0.1}
                          value={temperature}
                          onChange={(e) => setTemperature(parseFloat(e.target.value) || 0.7)}
                          className="w-14 rounded border border-hairline bg-well px-1.5 py-0.5 font-mono text-[11px] text-slate-200"
                        />
                      </label>
                      <label className="inline-flex items-center gap-1.5">
                        <span>Max Tokens</span>
                        <input
                          type="number"
                          min={1}
                          max={65536}
                          step={1}
                          value={maxTokens}
                          onChange={(e) => setMaxTokens(parseInt(e.target.value, 10) || 2048)}
                          className="w-20 rounded border border-hairline bg-well px-1.5 py-0.5 font-mono text-[11px] text-slate-200"
                        />
                      </label>
                    </div>
                    <span className="font-mono">Enter 发送 · Shift+Enter 换行</span>
                  </div>

                  <div className="flex gap-2">
                    <textarea
                      rows={2}
                      value={chatInput}
                      onChange={(e) => setChatInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault();
                          void handleSendChat();
                        }
                      }}
                      placeholder={`向 ${selectedConv.account_name} (${selectedConv.gpu_type}) 发送消息...`}
                      className="console-input flex-1 resize-none"
                      disabled={sendingChat}
                    />
                    <button
                      type="submit"
                      disabled={sendingChat || !chatInput.trim()}
                      className="btn-primary self-end px-4 py-2.5"
                    >
                      {sendingChat ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Send className="h-4 w-4" />
                      )}
                      发送
                    </button>
                  </div>
                </form>
              </div>
            )}

            {/* Sub-Tab 2: Virtual API Keys & External Client Snippets */}
            {subTab === 'keys' && (
              <div className="flex-1 space-y-5 overflow-y-auto p-4">
                {/* Newly created key one-time reveal */}
                {revealedKey?.plain_key && (
                  <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <p className="text-sm font-semibold text-emerald-200">
                          Virtual API Key（{revealedKey.name}）— 已自动填充至下方配置示例
                        </p>
                        <p className="mt-0.5 text-xs text-emerald-200/80">
                          使用此密钥发起的 OpenAI / Anthropic 请求将严格路由到账户「
                          {selectedConv.account_name}」。密钥已加密保存，后续随时可重新查看。
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => setRevealedKey(null)}
                        className="text-xs text-emerald-300/70 hover:text-emerald-200"
                      >
                        收起
                      </button>
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-well p-2.5">
                      <code className="min-w-0 flex-1 break-all font-mono text-xs text-emerald-300">
                        {revealedKey.plain_key}
                      </code>
                      <CopyButton
                        text={revealedKey.plain_key}
                        label="复制密钥"
                        toastMessage="Virtual API Key 已复制"
                      />
                    </div>
                  </div>
                )}

                {/* Create key form */}
                <form
                  onSubmit={(e) => void handleCreateApiKey(e)}
                  className="flex flex-wrap items-end gap-3 rounded-xl border border-hairline bg-panel/70 p-4"
                >
                  <div className="min-w-[200px] flex-1">
                    <label className="field-label">签发新的 Virtual API Key</label>
                    <input
                      type="text"
                      value={newKeyName}
                      onChange={(e) => setNewKeyName(e.target.value)}
                      placeholder="例如：VSCode-Cline / Claude-Code-Mac"
                      className="console-input"
                    />
                  </div>
                  <button type="submit" disabled={creatingKey} className="btn-primary">
                    {creatingKey ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Plus className="h-4 w-4" />
                    )}
                    生成 cw_ 密钥
                  </button>
                </form>

                {/* Keys table */}
                <div className="overflow-hidden rounded-xl border border-hairline">
                  <div className="border-b border-hairline bg-panel/80 px-4 py-2.5 text-xs font-semibold text-slate-300">
                    已签发密钥列表 ({apiKeys.length})
                  </div>
                  {loadingKeys ? (
                    <div className="p-6 text-center text-xs text-slate-500">加载密钥列表...</div>
                  ) : apiKeys.length === 0 ? (
                    <div className="p-6 text-center text-xs text-slate-500">
                      暂无 Virtual API Key，在上方点击「生成 cw_ 密钥」即可接入外部编程客户端。
                    </div>
                  ) : (
                    <div className="divide-y divide-hairline">
                      {apiKeys.map((k) => (
                        <div
                          key={k.id}
                          className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs"
                        >
                          <div className="min-w-0 space-y-0.5">
                            <div className="flex items-center gap-2">
                              <span className="font-medium text-slate-100">{k.name}</span>
                              <code className="rounded bg-well px-1.5 py-0.5 font-mono text-[11px] text-cyan-300">
                                {k.key_prefix}••••••••
                              </code>
                              <StatusBadge status={k.is_active ? 'active' : 'inactive'} size="xs" />
                            </div>
                            <div className="font-mono text-[11px] text-slate-500">
                              创建于 {formatDateTime(k.created_at)} · 最近调用{' '}
                              {k.last_used_at ? formatDateTime(k.last_used_at) : '未使用'}
                            </div>
                          </div>
                          <div className="flex items-center gap-2">
                            {k.can_reveal && (
                              <button
                                type="button"
                                disabled={revealingKeyId === k.id}
                                onClick={() => void handleRevealKey(k)}
                                className="btn-secondary px-2.5 py-1 text-xs"
                              >
                                {revealingKeyId === k.id ? (
                                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                ) : (
                                  <Eye className="h-3.5 w-3.5 text-cyan-300" />
                                )}
                                查看密钥
                              </button>
                            )}
                            <button
                              type="button"
                              disabled={revokingKeyId === k.id}
                              onClick={() => void handleRevokeKey(k)}
                              className="btn-danger px-2.5 py-1 text-xs"
                            >
                              {revokingKeyId === k.id ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <Trash2 className="h-3.5 w-3.5" />
                              )}
                              吊销
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <MultimodalApiPanel
                  origin={origin}
                  apiKey={sampleKey}
                  modelName={modelName}
                  capabilities={boundCapabilities}
                />

                {/* Ready-to-copy client snippets */}
                {showChatGuides && (
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                  {/* VS Code Cline / Roo Code */}
                  <div className="rounded-xl border border-hairline bg-panel/70 p-4">
                    <div className="mb-3 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Code2 className="h-4 w-4 text-cyan-400" />
                        <h4 className="text-xs font-semibold text-slate-100">
                          VS Code Cline / Roo Code (OpenAI API)
                        </h4>
                      </div>
                      <CopyButton text={`${origin}/gateway/v1`} label="复制 Base URL" />
                    </div>
                    <p className="mb-2.5 text-[11px] text-slate-400">
                      在 Cline / Roo Code 设置中选择 <strong className="text-slate-200">OpenAI Compatible</strong>，填入以下参数：
                    </p>
                    <pre className="overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-cyan-200">
                      {clineSnippet}
                    </pre>
                    <div className="mt-3 flex items-center justify-between">
                      <span className="text-[11px] text-slate-500">cURL 快速测试</span>
                      <CopyButton text={curlSnippet} label="复制 cURL" />
                    </div>
                    <pre className="mt-1.5 overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                      {curlSnippet}
                    </pre>
                  </div>

                  {/* Claude Code */}
                  <div className="rounded-xl border border-hairline bg-panel/70 p-4">
                    <div className="mb-3 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Terminal className="h-4 w-4 text-emerald-400" />
                        <h4 className="text-xs font-semibold text-slate-100">
                          Claude Code (Anthropic API)
                        </h4>
                      </div>
                      <CopyButton text={`${origin}/gateway`} label="复制 Base URL" />
                    </div>
                    <p className="mb-2.5 text-[11px] text-slate-400">
                      网关原生兼容 <code className="font-mono text-slate-200">POST /gateway/v1/messages</code>，终端导出环境变量即可运行：
                    </p>
                    <div className="relative">
                      <div className="mb-1.5 flex items-center justify-between">
                        <span className="text-[11px] text-slate-500">Shell 启动命令</span>
                        <CopyButton text={claudeCodeBashSnippet} label="复制命令" />
                      </div>
                      <pre className="overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-emerald-200">
                        {claudeCodeBashSnippet}
                      </pre>
                    </div>
                    <div className="mt-3 flex items-center justify-between">
                      <span className="text-[11px] text-slate-500">
                        ~/.claude/settings.json 片段
                      </span>
                      <CopyButton text={claudeCodeSettingsSnippet} label="复制 JSON" />
                    </div>
                    <pre className="mt-1.5 overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                      {claudeCodeSettingsSnippet}
                    </pre>
                  </div>
                </div>
                )}
              </div>
            )}

            {/* Sub-Tab 3: Runtime Logs */}
            {subTab === 'logs' && (
              <div className="flex-1 overflow-y-auto p-4">
                {selectedConv.active_runtime_id ? (
                  <LogViewer
                    runtimeId={selectedConv.active_runtime_id}
                    heightClass="h-[26rem]"
                    onStatusUpdate={() => void onRefreshAll()}
                  />
                ) : (
                  <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-hairline bg-well/60 py-16 text-center">
                    <Terminal className="h-8 w-8 text-slate-600" />
                    <p className="mt-2 text-sm text-slate-300">该对话当前没有关联的活跃实例</p>
                    <p className="mt-1 text-xs text-slate-500">
                      点击上方「启动机器」或发送一条对话消息后，可在此实时查看运行日志。
                    </p>
                    <button
                      type="button"
                      disabled={runtimeActionLoading}
                      onClick={() => void handleStartRuntime()}
                      className="btn-primary mt-4 text-xs"
                    >
                      <Play className="h-3.5 w-3.5" />
                      立即启动绑定实例
                    </button>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </section>

      {/* Create / Edit Conversation Modal */}
      <Modal
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        title={editingConv ? `编辑对话配置 · ${editingConv.title}` : '新建绑定对话'}
        subtitle="将独立 Colab 账户与服务笔记绑定到固定对话通道和 Virtual API Key 路由"
        size="lg"
      >
        <form onSubmit={(e) => void handleSaveConversation(e)} className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="field-label">对话名称 *</label>
              <input
                type="text"
                value={formTitle}
                onChange={(e) => setFormTitle(e.target.value)}
                placeholder="例如：账号 A · vLLM 编程专线"
                className="console-input"
                autoFocus
              />
            </div>

            <div>
              <label className="field-label">绑定 Colab 账户 *</label>
              <select
                value={formAccountId}
                onChange={(e) => setFormAccountId(e.target.value)}
                className="console-select"
              >
                <option value="">-- 请选择 Colab 账户 --</option>
                {accounts.map((acc) => (
                  <option key={acc.id} value={acc.id}>
                    {acc.name} ({acc.email || acc.tier})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {!editingConv && presets.length > 0 && (
            <div>
              <label className="field-label">从已保存 Preset 快速导入（可选）</label>
              <select
                value={formPresetId}
                onChange={(e) => handlePresetChange(e.target.value)}
                className="console-select"
              >
                <option value="">-- 不使用 Preset，手动选择笔记 --</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.notebook_id} · {p.gpu_type})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="field-label">服务笔记 (.ipynb) *</label>
              <select
                value={formNotebookId}
                onChange={(e) => handleNotebookChange(e.target.value)}
                className="console-select font-mono text-xs"
              >
                <option value="">-- 请选择笔记模板 --</option>
                {notebooks.map((nb) => (
                  <option key={nb.id} value={nb.id}>
                    {nb.title} ({nb.id})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="field-label">目标 GPU 规格</label>
              <select
                value={formGpuType}
                onChange={(e) => setFormGpuType(e.target.value)}
                className="console-select"
              >
                {GPU_OPTIONS.map((g) => (
                  <option key={g.value} value={g.value}>
                    {g.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="field-label">Cloudflare 固定子域名（可选）</label>
              <input
                type="text"
                value={formSubdomain}
                onChange={(e) => setFormSubdomain(e.target.value)}
                placeholder="例如：llm-a（留空则仅控制面网关访问）"
                className="console-input font-mono"
              />
            </div>

            <div>
              <label className="field-label">对外暴露模型名 (model_name)</label>
              <input
                type="text"
                value={formModelName}
                onChange={(e) => setFormModelName(e.target.value)}
                placeholder="default"
                className="console-input font-mono"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
              <div>
                <div className="text-xs font-medium text-slate-200">开启自动唤醒 (Auto-Wake)</div>
                <div className="text-[11px] text-slate-500">
                  收到对话或外部 API 请求时自动拉起机器
                </div>
              </div>
              <input
                type="checkbox"
                checked={formAutoWake}
                onChange={(e) => setFormAutoWake(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-emerald-500"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-well px-3.5 py-2.5">
              <div>
                <div className="text-xs font-medium text-slate-200">挂载 Google Drive</div>
                <div className="text-[11px] text-slate-500">
                  ComfyUI 等需持久化模型/产出时开启
                </div>
              </div>
              <input
                type="checkbox"
                checked={formMountDrive}
                onChange={(e) => setFormMountDrive(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-cyan-500"
              />
            </label>
          </div>

          <div>
            <label className="field-label">System Prompt（可选）</label>
            <textarea
              rows={3}
              value={formSystemPrompt}
              onChange={(e) => setFormSystemPrompt(e.target.value)}
              placeholder="可选的系统提示词，内置对话与网关推理时注入..."
              className="console-input"
            />
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => setCreateOpen(false)}
              className="btn-secondary"
            >
              取消
            </button>
            <button type="submit" disabled={savingConv} className="btn-primary">
              {savingConv && <Loader2 className="h-4 w-4 animate-spin" />}
              {editingConv ? '保存修改' : '创建绑定对话'}
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
};
