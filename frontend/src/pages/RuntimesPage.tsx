import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Bot,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  Gauge,
  HardDrive,
  Loader2,
  RefreshCw,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react';
import { api } from '../lib/api';
import {
  formatCu,
  formatDateTime,
  formatDurationSince,
  isRuntimeActive,
  SERVICE_TYPE_META,
} from '../lib/format';
import type { NotebookInfo, RuntimeMetricsResponse, RuntimeResponse } from '../types/api';
import { CopyButton } from '../components/CopyButton';
import { LogViewer } from '../components/LogViewer';
import { RuntimeControlPanel } from '../components/RuntimeControlPanel';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/Toast';

interface RuntimesPageProps {
  runtimes: RuntimeResponse[];
  notebooks?: NotebookInfo[];
  onRefreshAll: () => Promise<void>;
  onOpenDriveAuth: (runtime: RuntimeResponse) => void;
}

type StatusFilter = 'all' | 'active' | 'stopped' | 'error';

export const RuntimesPage: React.FC<RuntimesPageProps> = ({
  runtimes,
  notebooks = [],
  onRefreshAll,
  onOpenDriveAuth,
}) => {
  const toast = useToast();
  const [filter, setFilter] = useState<StatusFilter>('all');
  const [expandedLogId, setExpandedLogId] = useState<string | null>(null);
  const [expandedControlId, setExpandedControlId] = useState<string | null>(null);
  const [visibleKeyIds, setVisibleKeyIds] = useState<Record<string, boolean>>({});
  const [metricsById, setMetricsById] = useState<Record<string, RuntimeMetricsResponse>>({});
  const [loadingMetricsId, setLoadingMetricsId] = useState<string | null>(null);
  const [stoppingId, setStoppingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const filteredRuntimes = useMemo(() => {
    return runtimes.filter((r) => {
      if (filter === 'active') return isRuntimeActive(r.status);
      if (filter === 'stopped') return r.status === 'stopped';
      if (filter === 'error') return r.status === 'error' || r.status === 'failed';
      return true;
    });
  }, [runtimes, filter]);

  const counts = useMemo(
    () => ({
      all: runtimes.length,
      active: runtimes.filter((r) => isRuntimeActive(r.status)).length,
      stopped: runtimes.filter((r) => r.status === 'stopped').length,
      error: runtimes.filter((r) => r.status === 'error' || r.status === 'failed').length,
    }),
    [runtimes]
  );

  const handleManualRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefreshAll();
    } finally {
      setRefreshing(false);
    }
  };

  const handleFetchMetrics = async (rt: RuntimeResponse) => {
    setLoadingMetricsId(rt.id);
    try {
      const m = await api.getRuntimeMetrics(rt.id);
      setMetricsById((prev) => ({ ...prev, [rt.id]: m }));
      toast.success(`已采集 ${rt.session_name} GPU 指标`);
    } catch (err) {
      toast.error('获取 nvidia-smi 指标失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingMetricsId(null);
    }
  };

  const handleStop = async (rt: RuntimeResponse) => {
    setStoppingId(rt.id);
    try {
      await api.stopRuntime(rt.id);
      toast.success(`已停止实例 ${rt.session_name}`, 'CU 消耗已结算并归档');
      await onRefreshAll();
    } catch (err) {
      toast.error('停止实例失败', err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingId(null);
    }
  };

  const handleDelete = async (rt: RuntimeResponse) => {
    if (
      !window.confirm(
        `确定删除实例记录「${rt.session_name}」吗？若实例仍在运行，将同步尝试终止并清理隧道。`
      )
    ) {
      return;
    }
    setDeletingId(rt.id);
    try {
      await api.deleteRuntime(rt.id);
      if (expandedLogId === rt.id) setExpandedLogId(null);
      toast.success(`已删除实例 ${rt.session_name}`);
      await onRefreshAll();
    } catch (err) {
      toast.error('删除实例失败', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingId(null);
    }
  };

  const toggleKeyVisible = (id: string) => {
    setVisibleKeyIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      {/* Header & filter strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-base font-semibold text-slate-100">GPU 运行实例监控</h3>
            <span className="rounded-full border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              每 4s 自动刷新
            </span>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            实时追踪 Colab 运行时生命周期、Drive 挂载授权、WebSocket 终端日志与 nvidia-smi 显存状态。
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center rounded-xl border border-hairline bg-panel p-1 text-xs">
            {(
              [
                { id: 'all', label: `全部 (${counts.all})` },
                { id: 'active', label: `活跃 (${counts.active})` },
                { id: 'stopped', label: `已停止 (${counts.stopped})` },
                { id: 'error', label: `异常 (${counts.error})` },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setFilter(item.id)}
                className={`rounded-lg px-2.5 py-1 transition-colors ${
                  filter === item.id
                    ? 'bg-cyan-500/15 font-medium text-cyan-200'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={refreshing}
            onClick={() => void handleManualRefresh()}
            className="btn-secondary text-xs"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            刷新
          </button>
        </div>
      </div>

      {/* Runtime cards */}
      {filteredRuntimes.length === 0 ? (
        <div className="console-card flex flex-col items-center justify-center py-14 text-center">
          <Activity className="h-9 w-9 text-slate-600" />
          <p className="mt-2.5 text-sm font-medium text-slate-300">当前筛选条件下暂无运行实例</p>
          <p className="mt-1 text-xs text-slate-500">
            可前往「总览」或「笔记模板」一键拉起 GPU 服务，或在「对话与路由」中发送消息触发自动唤醒。
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {filteredRuntimes.map((rt) => {
            const active = isRuntimeActive(rt.status);
            const svc = SERVICE_TYPE_META[rt.service_type] ?? SERVICE_TYPE_META.generic;
            const logOpen = expandedLogId === rt.id;
            const metrics = metricsById[rt.id];
            const keyVisible = Boolean(visibleKeyIds[rt.id]);
            const vramPct =
              metrics &&
              metrics.vram_used_mb !== null &&
              metrics.vram_total_mb !== null &&
              metrics.vram_total_mb > 0
                ? Math.min(100, (metrics.vram_used_mb / metrics.vram_total_mb) * 100)
                : null;

            return (
              <div key={rt.id} className="console-card overflow-hidden">
                <div className="p-5">
                  {/* Top row */}
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <StatusBadge status={rt.status} />
                        <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-2 py-0.5 font-mono text-xs font-semibold text-cyan-300">
                          {rt.gpu_type}
                          {rt.high_mem ? ' · High-RAM' : ''}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${svc.className}`}
                        >
                          {svc.label}
                        </span>
                        <h4 className="font-mono text-sm font-semibold text-slate-100">
                          {rt.session_name}
                        </h4>
                      </div>

                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
                        <span>
                          账户：
                          <strong className="font-medium text-slate-200">
                            {rt.account_name || rt.account_id}
                          </strong>
                        </span>
                        <span className="text-slate-600">·</span>
                        <span className="font-mono text-[11px]">{rt.notebook_id}</span>
                        <span className="text-slate-600">·</span>
                        <span className="font-mono text-[11px]">端口 :{rt.remote_port}</span>
                        <span className="text-slate-600">·</span>
                        <span className="font-mono text-[11px]">
                          {rt.cu_rate_per_hour} CU/h · 已估算 {formatCu(rt.estimated_cu_consumed)} CU
                        </span>
                        {rt.idle_timeout_minutes > 0 && (
                          <>
                            <span className="text-slate-600">·</span>
                            <span className="font-mono text-[11px]">
                              空闲 {rt.idle_timeout_minutes}m 自动停机
                            </span>
                          </>
                        )}
                      </div>
                    </div>

                    {/* Action buttons */}
                    <div className="flex flex-wrap items-center gap-2">
                      {rt.status === 'waiting_drive_auth' && (
                        <button
                          type="button"
                          onClick={() => onOpenDriveAuth(rt)}
                          className="btn-amber text-xs shadow-sm"
                        >
                          <HardDrive className="h-4 w-4" />
                          授权挂载 Google Drive
                        </button>
                      )}

                      {rt.status === 'queuing_gpu' && (
                        <button
                          type="button"
                          onClick={async () => {
                            await api.cancelRuntimeQueue(rt.id);
                            toast.info(`已停止排队抢卡 ${rt.session_name}`);
                            await onRefreshAll();
                          }}
                          className="btn-amber text-xs shadow-sm"
                        >
                          <Square className="h-3.5 w-3.5" />
                          停止抢卡
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={() => setExpandedLogId(logOpen ? null : rt.id)}
                        className={`px-3 py-1.5 text-xs ${
                          logOpen ? 'btn-cyan' : 'btn-secondary'
                        }`}
                      >
                        <Terminal className="h-3.5 w-3.5" />
                        {logOpen ? '收起日志' : '实时日志'}
                      </button>

                      {rt.status === 'running' && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedControlId(expandedControlId === rt.id ? null : rt.id)
                          }
                          className={`px-3 py-1.5 text-xs ${
                            expandedControlId === rt.id ? 'btn-primary' : 'btn-secondary'
                          }`}
                        >
                          <Bot className="h-3.5 w-3.5" />
                          {expandedControlId === rt.id
                            ? '收起控制台'
                            : rt.service_type === 'comfyui'
                              ? 'ComfyUI / 动作'
                              : 'AI 动作 / 执行'}
                        </button>
                      )}

                      {active && (
                        <button
                          type="button"
                          disabled={loadingMetricsId === rt.id}
                          onClick={() => void handleFetchMetrics(rt)}
                          className="btn-secondary px-3 py-1.5 text-xs"
                        >
                          {loadingMetricsId === rt.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Gauge className="h-3.5 w-3.5 text-emerald-400" />
                          )}
                          GPU 指标
                        </button>
                      )}

                      {active && (
                        <button
                          type="button"
                          disabled={stoppingId === rt.id}
                          onClick={() => void handleStop(rt)}
                          className="btn-danger px-3 py-1.5 text-xs"
                        >
                          {stoppingId === rt.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Square className="h-3.5 w-3.5" />
                          )}
                          停止
                        </button>
                      )}

                      <button
                        type="button"
                        disabled={deletingId === rt.id}
                        onClick={() => void handleDelete(rt)}
                        className="btn-ghost px-2 py-1.5 text-xs hover:text-rose-300"
                        title="删除实例记录"
                      >
                        {deletingId === rt.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                  </div>

                  {/* Drive Auth Prominent Callout */}
                  {rt.status === 'waiting_drive_auth' && (
                    <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
                      <div className="flex items-center gap-2">
                        <HardDrive className="h-4 w-4 shrink-0 text-amber-300" />
                        <span>
                          实例已暂停在 <code className="font-mono">drive.mount()</code>，需要提交一次性授权码以继续启动服务。
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => onOpenDriveAuth(rt)}
                        className="btn-amber px-3 py-1 text-xs"
                      >
                        打开授权弹窗
                      </button>
                    </div>
                  )}

                  {/* Error Message Callout */}
                  {rt.error_message && (
                    <div className="mt-4 flex items-start gap-2 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                      <div className="min-w-0 break-all font-mono">{rt.error_message}</div>
                    </div>
                  )}

                  {/* Endpoints & Service API Key Strip */}
                  <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
                    <div className="rounded-xl border border-hairline bg-well/80 p-3">
                      <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500">
                        <span>公网 / 访问端点 ({rt.cf_mode || 'local'})</span>
                        {rt.public_url && (
                          <div className="flex items-center gap-1.5">
                            <CopyButton text={rt.public_url} label="复制" />
                            <a
                              href={rt.public_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300"
                            >
                              打开
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          </div>
                        )}
                      </div>
                      <div className="truncate font-mono text-xs text-cyan-300">
                        {rt.public_url || rt.local_upstream_url || '尚未分配访问地址'}
                      </div>
                    </div>

                    <div className="rounded-xl border border-hairline bg-well/80 p-3">
                      <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500">
                        <span>实例 Service API Key</span>
                        {rt.service_api_key && (
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => toggleKeyVisible(rt.id)}
                              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                              title={keyVisible ? '隐藏' : '显示'}
                            >
                              {keyVisible ? (
                                <EyeOff className="h-3.5 w-3.5" />
                              ) : (
                                <Eye className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <CopyButton text={rt.service_api_key} label="复制" />
                          </div>
                        )}
                      </div>
                      <div className="truncate font-mono text-xs text-slate-300">
                        {rt.service_api_key
                          ? keyVisible
                            ? rt.service_api_key
                            : `${rt.service_api_key.slice(0, 8)}••••••••••••••••`
                          : '无'}
                      </div>
                    </div>
                  </div>

                  {/* Timestamps footer */}
                  <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-slate-500">
                    <span>创建于 {formatDateTime(rt.created_at)}</span>
                    {rt.started_at && (
                      <span>
                        已运行 {rt.stopped_at ? '已结束' : formatDurationSince(rt.started_at)}
                      </span>
                    )}
                    <span>最近活跃 {formatDateTime(rt.last_activity_at)}</span>
                    {rt.stopped_at && <span>停止于 {formatDateTime(rt.stopped_at)}</span>}
                  </div>

                  {/* GPU Metrics Panel (nvidia-smi) */}
                  {metrics && (
                    <div className="mt-4 rounded-xl border border-emerald-500/25 bg-panel p-4">
                      <div className="mb-3 flex items-center justify-between">
                        <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
                          <Cpu className="h-4 w-4" />
                          {metrics.gpu_name || 'GPU 遥测 (nvidia-smi)'}
                        </div>
                        <button
                          type="button"
                          onClick={() => void handleFetchMetrics(rt)}
                          className="text-[11px] text-slate-400 hover:text-slate-200"
                        >
                          重新采样
                        </button>
                      </div>

                      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                        <div>
                          <div className="mb-1 flex items-center justify-between text-xs">
                            <span className="text-slate-400">显存占用 (VRAM)</span>
                            <span className="font-mono text-slate-200">
                              {metrics.vram_used_mb ?? '—'} / {metrics.vram_total_mb ?? '—'} MB
                              {vramPct !== null ? ` (${vramPct.toFixed(0)}%)` : ''}
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-well">
                            <div
                              className="h-full rounded-full bg-cyan-400 transition-all"
                              style={{ width: `${vramPct ?? 0}%` }}
                            />
                          </div>
                        </div>

                        <div>
                          <div className="mb-1 flex items-center justify-between text-xs">
                            <span className="text-slate-400">GPU 利用率</span>
                            <span className="font-mono text-slate-200">
                              {metrics.gpu_util_pct !== null ? `${metrics.gpu_util_pct}%` : '—'}
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-well">
                            <div
                              className="h-full rounded-full bg-emerald-400 transition-all"
                              style={{ width: `${metrics.gpu_util_pct ?? 0}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      {metrics.raw_output && (
                        <pre className="mt-3 max-h-40 overflow-auto rounded-lg border border-hairline bg-well p-2.5 font-mono text-[11px] text-slate-300">
                          {metrics.raw_output}
                        </pre>
                      )}
                    </div>
                  )}
                </div>

                {/* AI Action / Remote Exec / ComfyUI Bridge Console */}
                {expandedControlId === rt.id && rt.status === 'running' && (
                  <RuntimeControlPanel
                    runtime={rt}
                    notebook={notebooks.find((n) => n.id === rt.notebook_id)}
                  />
                )}

                {/* Live Log Viewer */}
                {logOpen && (
                  <div className="border-t border-hairline bg-panel/60 p-4">
                    <LogViewer
                      runtimeId={rt.id}
                      heightClass="h-80"
                      onStatusUpdate={() => void onRefreshAll()}
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
