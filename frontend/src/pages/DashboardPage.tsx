import React, { useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  ExternalLink,
  Gauge,
  HardDrive,
  Loader2,
  MessageSquare,
  Play,
  Plus,
  Rocket,
  SlidersHorizontal,
  Square,
  Users,
} from 'lucide-react';
import { api } from '../lib/api';
import {
  formatCu,
  formatDurationSince,
  isRuntimeActive,
  SERVICE_TYPE_META,
  TIER_META,
} from '../lib/format';
import type {
  AccountResponse,
  ConversationResponse,
  NavTab,
  NotebookInfo,
  RuntimeResponse,
} from '../types/api';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/Toast';

interface DashboardPageProps {
  accounts: AccountResponse[];
  notebooks: NotebookInfo[];
  runtimes: RuntimeResponse[];
  conversations: ConversationResponse[];
  onNavigate: (tab: NavTab) => void;
  onInspectNotebook: (notebookId: string) => void;
  onRefreshAll: () => Promise<void>;
  onOpenDriveAuth: (runtime: RuntimeResponse) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  accounts,
  notebooks,
  runtimes,
  conversations,
  onNavigate,
  onInspectNotebook,
  onRefreshAll,
  onOpenDriveAuth,
}) => {
  const toast = useToast();
  const [selectedAccountId, setSelectedAccountId] = useState<string>('');
  const [launchingNotebookId, setLaunchingNotebookId] = useState<string | null>(null);
  const [stoppingRuntimeId, setStoppingRuntimeId] = useState<string | null>(null);

  const effectiveAccountId = useMemo(() => {
    if (selectedAccountId && accounts.some((a) => a.id === selectedAccountId)) {
      return selectedAccountId;
    }
    return accounts[0]?.id ?? '';
  }, [accounts, selectedAccountId]);

  const activeRuntimes = useMemo(
    () => runtimes.filter((r) => isRuntimeActive(r.status)),
    [runtimes]
  );

  const totalCuUsed = useMemo(
    () => accounts.reduce((acc, a) => acc + (a.estimated_cu_used || 0), 0),
    [accounts]
  );

  const totalCuBudget = useMemo(
    () => accounts.reduce((acc, a) => acc + (a.monthly_cu_budget || 0), 0),
    [accounts]
  );

  const autoWakeCount = useMemo(
    () => conversations.filter((c) => c.auto_wake).length,
    [conversations]
  );

  const handleQuickLaunch = async (nb: NotebookInfo) => {
    if (!effectiveAccountId) {
      toast.warning('请先添加至少一个 Colab 账户', '正在前往「Colab 账户」页面');
      onNavigate('accounts');
      return;
    }
    setLaunchingNotebookId(nb.id);
    try {
      const rt = await api.launchRuntime({
        account_id: effectiveAccountId,
        notebook_id: nb.id,
        gpu_type: nb.default_gpu,
        mount_drive: nb.requires_drive,
      });
      toast.success(`已触发拉起 ${nb.title}`, `实例 ${rt.session_name} (${rt.gpu_type})`);
      await onRefreshAll();
      onNavigate('runtimes');
    } catch (err) {
      toast.error('一键拉起失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingNotebookId(null);
    }
  };

  const handleStopRuntime = async (rt: RuntimeResponse) => {
    setStoppingRuntimeId(rt.id);
    try {
      await api.stopRuntime(rt.id);
      toast.success(`已停止实例 ${rt.session_name}`);
      await onRefreshAll();
    } catch (err) {
      toast.error('停止实例失败', err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingRuntimeId(null);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      {/* KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="console-card p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">已登录账户数</span>
            <div className="rounded-lg border border-cyan-500/25 bg-cyan-500/10 p-1.5 text-cyan-300">
              <Users className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-50">
              {accounts.length}
            </span>
            <span className="text-xs text-slate-400">
              有效 {accounts.filter((a) => a.status === 'active').length} 个
            </span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('accounts')}
            className="mt-3 inline-flex items-center gap-1 text-xs text-cyan-400 hover:text-cyan-300"
          >
            管理账户池 <ArrowRight className="h-3 w-3" />
          </button>
        </div>

        <div className="console-card p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">运行中 GPU</span>
            <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/10 p-1.5 text-emerald-300">
              <Cpu className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-emerald-300">
              {activeRuntimes.length}
            </span>
            <span className="truncate font-mono text-xs text-slate-400">
              {activeRuntimes.length > 0
                ? activeRuntimes.map((r) => r.gpu_type).join(' · ')
                : '当前空闲'}
            </span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('runtimes')}
            className="mt-3 inline-flex items-center gap-1 text-xs text-emerald-400 hover:text-emerald-300"
          >
            查看全部实例 <ArrowRight className="h-3 w-3" />
          </button>
        </div>

        <div className="console-card p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">已绑定对话数</span>
            <div className="rounded-lg border border-violet-500/25 bg-violet-500/10 p-1.5 text-violet-300">
              <MessageSquare className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-50">
              {conversations.length}
            </span>
            <span className="text-xs text-slate-400">自动唤醒 {autoWakeCount} 个</span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('conversations')}
            className="mt-3 inline-flex items-center gap-1 text-xs text-violet-300 hover:text-violet-200"
          >
            进入对话路由 <ArrowRight className="h-3 w-3" />
          </button>
        </div>

        <div className="console-card p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">累计估算 CU</span>
            <div className="rounded-lg border border-amber-500/25 bg-amber-500/10 p-1.5 text-amber-300">
              <Gauge className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-50">
              {formatCu(totalCuUsed)}
            </span>
            <span className="font-mono text-xs text-slate-400">
              / {formatCu(totalCuBudget)} CU
            </span>
          </div>
          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-cyan-400 transition-all"
              style={{
                width: `${
                  totalCuBudget > 0 ? Math.min(100, (totalCuUsed / totalCuBudget) * 100) : 0
                }%`,
              }}
            />
          </div>
        </div>
      </section>

      {/* Running Machines Strip */}
      <section className="console-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">活跃 GPU 机器</h3>
            <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
              {activeRuntimes.length}
            </span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('runtimes')}
            className="btn-ghost text-xs"
          >
            完整监控与日志 <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {activeRuntimes.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-5 py-8 text-center">
            <p className="text-sm text-slate-400">当前没有运行中的 Colab GPU 实例</p>
            <p className="mt-1 text-xs text-slate-500">
              可从下方「一键快捷拉起」卡片直接部署 ComfyUI / vLLM / LlamaCPP，或由外部 API 请求自动唤醒。
            </p>
          </div>
        ) : (
          <div className="divide-y divide-hairline">
            {activeRuntimes.map((rt) => (
              <div
                key={rt.id}
                className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 transition-colors hover:bg-slate-800/30"
              >
                <div className="flex min-w-0 flex-wrap items-center gap-3">
                  <StatusBadge status={rt.status} />
                  <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-xs font-semibold text-cyan-300">
                    {rt.gpu_type}
                  </span>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-mono text-sm font-medium text-slate-100">
                        {rt.session_name}
                      </span>
                      <span className="text-xs text-slate-500">·</span>
                      <span className="truncate text-xs text-slate-300">
                        {rt.account_name || rt.account_id}
                      </span>
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500">
                      <span>{rt.notebook_id}</span>
                      <span>·</span>
                      <span>运行时长 {formatDurationSince(rt.started_at || rt.created_at)}</span>
                      <span>·</span>
                      <span>{rt.cu_rate_per_hour} CU/h</span>
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {rt.status === 'waiting_drive_auth' && (
                    <button
                      type="button"
                      onClick={() => onOpenDriveAuth(rt)}
                      className="btn-amber px-2.5 py-1.5 text-xs"
                    >
                      <HardDrive className="h-3.5 w-3.5" />
                      授权 Drive
                    </button>
                  )}

                  {rt.public_url && (
                    <a
                      href={rt.public_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn-secondary px-2.5 py-1.5 font-mono text-xs text-cyan-300"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                      访问端点
                    </a>
                  )}

                  <button
                    type="button"
                    disabled={stoppingRuntimeId === rt.id}
                    onClick={() => void handleStopRuntime(rt)}
                    className="btn-danger px-2.5 py-1.5 text-xs"
                  >
                    {stoppingRuntimeId === rt.id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Square className="h-3.5 w-3.5" />
                    )}
                    停止
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Multi-Account Quota Pool */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">多账户算力配额池</h3>
            <p className="text-xs text-slate-500">
              每个 Colab 账户凭证独立隔离，支持按对话与 Virtual API Key 精确绑定计费。
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('accounts')}
            className="btn-secondary text-xs"
          >
            <Plus className="h-3.5 w-3.5" />
            添加账户
          </button>
        </div>

        {accounts.length === 0 ? (
          <div className="console-card flex flex-col items-center justify-center p-8 text-center">
            <Users className="h-8 w-8 text-slate-600" />
            <p className="mt-2 text-sm font-medium text-slate-300">尚未添加 Colab 账户</p>
            <p className="mt-1 text-xs text-slate-500">
              通过 OAuth 远程授权码或导入 ADC JSON 添加你的第一个 Google Colab 账户。
            </p>
            <button
              type="button"
              onClick={() => onNavigate('accounts')}
              className="btn-primary mt-4 text-xs"
            >
              立即添加 Colab 账户
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {accounts.map((acc) => {
              const tier = TIER_META[acc.tier] ?? TIER_META.pro_plus;
              const pct =
                acc.monthly_cu_budget > 0
                  ? Math.min(100, (acc.estimated_cu_used / acc.monthly_cu_budget) * 100)
                  : 0;
              const barColor =
                pct >= 85
                  ? 'bg-rose-500'
                  : pct >= 60
                    ? 'bg-amber-400'
                    : 'bg-emerald-400';

              return (
                <div key={acc.id} className="console-card flex flex-col justify-between p-4">
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <h4 className="truncate text-sm font-semibold text-slate-100">
                            {acc.name}
                          </h4>
                          <span
                            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${tier.className}`}
                          >
                            {tier.label}
                          </span>
                        </div>
                        <p className="mt-0.5 truncate font-mono text-xs text-slate-400">
                          {acc.email || '未返回邮箱'}
                        </p>
                      </div>
                      <StatusBadge status={acc.status} size="xs" />
                    </div>

                    <div className="mt-4">
                      <div className="mb-1.5 flex items-center justify-between text-xs">
                        <span className="text-slate-400">本月估算 CU 消耗</span>
                        <span className="font-mono text-slate-200">
                          {formatCu(acc.estimated_cu_used)} / {formatCu(acc.monthly_cu_budget)} CU
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-well">
                        <div
                          className={`h-full rounded-full transition-all ${barColor}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  <div className="mt-4 flex items-center justify-between border-t border-hairline/80 pt-3 text-xs text-slate-400">
                    <span>
                      运行中实例:{' '}
                      <strong className="font-mono text-slate-200">
                        {acc.active_runtime_count}
                      </strong>
                    </span>
                    <span className="font-mono text-[11px] uppercase text-slate-500">
                      {acc.auth_mode}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Quick Launch Notebook Cards */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Rocket className="h-4 w-4 text-cyan-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">一键快捷拉起</h3>
              <p className="text-xs text-slate-500">
                已自动扫描工作区与模板目录中的 <code className="font-mono">.ipynb</code> 服务笔记
              </p>
            </div>
          </div>

          {accounts.length > 0 && (
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-400">目标账户:</span>
              <select
                value={effectiveAccountId}
                onChange={(e) => setSelectedAccountId(e.target.value)}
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

        {notebooks.length === 0 ? (
          <div className="console-card p-6 text-center text-xs text-slate-500">
            未发现可用笔记，前往「笔记模板」页面上传 <code className="font-mono">.ipynb</code> 文件。
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {notebooks.map((nb) => {
              const svc = SERVICE_TYPE_META[nb.service_type] ?? SERVICE_TYPE_META.generic;
              const isLaunching = launchingNotebookId === nb.id;

              return (
                <div
                  key={nb.id}
                  className="console-card flex flex-col justify-between p-4 transition-colors hover:border-slate-700"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <span
                        className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${svc.className}`}
                      >
                        {svc.label}
                      </span>
                      <div className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-cyan-300">
                          {nb.default_gpu}
                        </span>
                        <span>:{nb.default_port}</span>
                      </div>
                    </div>

                    <h4 className="mt-3 text-sm font-semibold text-slate-100">{nb.title}</h4>
                    <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-slate-400">
                      {nb.description || nb.filename}
                    </p>

                    <div className="mt-3 flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500">
                      <span>{nb.params.length} 个 #@param</span>
                      <span>·</span>
                      <span>{nb.requires_drive ? '需挂载 Drive' : '免挂载 Drive'}</span>
                    </div>
                  </div>

                  <div className="mt-4 flex items-center gap-2 border-t border-hairline/80 pt-3">
                    <button
                      type="button"
                      disabled={isLaunching}
                      onClick={() => void handleQuickLaunch(nb)}
                      className="btn-primary flex-1 py-1.5 text-xs"
                    >
                      {isLaunching ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      一键拉起
                    </button>
                    <button
                      type="button"
                      onClick={() => onInspectNotebook(nb.id)}
                      className="btn-secondary px-2.5 py-1.5 text-xs"
                      title="配置参数与域名"
                    >
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                      配置
                    </button>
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
