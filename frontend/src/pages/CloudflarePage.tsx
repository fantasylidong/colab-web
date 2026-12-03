import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cloud,
  ExternalLink,
  Globe,
  KeyRound,
  Loader2,
  Network,
  Plus,
  RefreshCw,
  Save,
  ShieldAlert,
  Trash2,
  Wifi,
} from 'lucide-react';
import { api } from '../lib/api';
import { formatDateTime } from '../lib/format';
import type {
  CloudflareConfigResponse,
  CloudflareTestResponse,
  NavTab,
  TunnelRecordResponse,
} from '../types/api';
import { CopyButton } from '../components/CopyButton';
import { Modal } from '../components/Modal';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/Toast';

interface CloudflarePageProps {
  onNavigate?: (tab: NavTab) => void;
}

export const CloudflarePage: React.FC<CloudflarePageProps> = ({ onNavigate }) => {
  const toast = useToast();

  const [loading, setLoading] = useState(true);
  const [config, setConfig] = useState<CloudflareConfigResponse | null>(null);
  const [tunnels, setTunnels] = useState<TunnelRecordResponse[]>([]);

  // Form fields
  const [enabled, setEnabled] = useState(false);
  const [apiToken, setApiToken] = useState('');
  const [accountId, setAccountId] = useState('');
  const [zoneId, setZoneId] = useState('');
  const [baseDomain, setBaseDomain] = useState('');
  const [defaultMode, setDefaultMode] = useState('direct_tunnel');
  const [controlPlaneSubdomain, setControlPlaneSubdomain] = useState('colab');

  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<CloudflareTestResponse | null>(null);

  // Manual tunnel creation modal
  const [createOpen, setCreateOpen] = useState(false);
  const [tunnelSubdomain, setTunnelSubdomain] = useState('');
  const [tunnelServiceUrl, setTunnelServiceUrl] = useState('http://127.0.0.1:8000');
  const [tunnelMode, setTunnelMode] = useState('direct_tunnel');
  const [creatingTunnel, setCreatingTunnel] = useState(false);
  const [createdTunnelToken, setCreatedTunnelToken] = useState<{
    hostname: string;
    token: string;
  } | null>(null);
  const [deletingTunnelId, setDeletingTunnelId] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [cfg, list] = await Promise.all([
        api.getCloudflareConfig(),
        api.listCloudflareTunnels(),
      ]);
      setConfig(cfg);
      setTunnels(list);
      setEnabled(cfg.enabled);
      setAccountId(cfg.account_id || '');
      setZoneId(cfg.zone_id || '');
      setBaseDomain(cfg.base_domain || '');
      setDefaultMode(cfg.default_mode || 'direct_tunnel');
      setControlPlaneSubdomain(cfg.control_plane_subdomain || 'colab');
      setApiToken('');
    } catch (err) {
      toast.error('加载 Cloudflare 配置失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [toast]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const updated = await api.updateCloudflareConfig({
        enabled,
        api_token: apiToken.trim() ? apiToken.trim() : null,
        account_id: accountId.trim(),
        zone_id: zoneId.trim(),
        base_domain: baseDomain.trim(),
        default_mode: defaultMode,
        control_plane_subdomain: controlPlaneSubdomain.trim() || 'colab',
      });
      setConfig(updated);
      setApiToken('');
      toast.success('Cloudflare 配置已加密保存');
    } catch (err) {
      toast.error('保存配置失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleTestConnection = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await api.testCloudflareConfig();
      setTestResult(res);
      if (res.ok) {
        toast.success('Cloudflare 连通性测试通过', res.zone_name || res.message);
      } else {
        toast.warning('Cloudflare 连通性测试未通过', res.message);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTestResult({
        ok: false,
        token_status: 'error',
        zone_name: '',
        tunnel_count: 0,
        message: msg,
      });
      toast.error('测试连接出错', msg);
    } finally {
      setTesting(false);
    }
  };

  const handleCreateTunnel = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!tunnelSubdomain.trim()) {
      toast.warning('请输入子域名前缀');
      return;
    }
    setCreatingTunnel(true);
    try {
      const created = await api.createCloudflareTunnel({
        subdomain: tunnelSubdomain.trim(),
        service_url: tunnelServiceUrl.trim() || 'http://127.0.0.1:8000',
        mode: tunnelMode,
      });
      toast.success(`已创建隧道与 DNS CNAME`, created.hostname);
      if (created.tunnel_token) {
        setCreatedTunnelToken({
          hostname: created.hostname,
          token: created.tunnel_token,
        });
      }
      setCreateOpen(false);
      setTunnelSubdomain('');
      await loadData();
    } catch (err) {
      toast.error('创建隧道失败', err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingTunnel(false);
    }
  };

  const handleDeleteTunnel = async (tunnel: TunnelRecordResponse) => {
    if (!window.confirm(`确定删除隧道与 DNS 记录「${tunnel.hostname}」吗？`)) return;
    setDeletingTunnelId(tunnel.id);
    try {
      await api.deleteCloudflareTunnel(tunnel.id);
      toast.success(`已清理隧道 ${tunnel.hostname}`);
      await loadData();
    } catch (err) {
      toast.error('删除隧道失败', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingTunnelId(null);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-xs text-slate-400">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-cyan-400" />
        加载 Cloudflare 配置...
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      {/* Configuration Card */}
      <section className="console-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline bg-panel/80 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <Cloud className="h-5 w-5 text-cyan-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Cloudflare Tunnel & DNS 自动化配置
              </h3>
              <p className="text-xs text-slate-400">
                为每个 Colab GPU 实例自动签发固定 HTTPS 子域名，停止实例时自动回收隧道与 CNAME。
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {onNavigate && (
              <button
                type="button"
                onClick={() => onNavigate('settings')}
                className="btn-secondary px-3 py-1.5 text-xs"
              >
                <KeyRound className="h-3.5 w-3.5 text-cyan-400" />
                加密备份 / 导出配置 →
              </button>
            )}
            <label className="inline-flex cursor-pointer items-center gap-2.5 rounded-xl border border-hairline bg-well px-3 py-1.5 text-xs select-none">
            <span className={enabled ? 'font-medium text-emerald-300' : 'text-slate-400'}>
              {enabled ? '已启用 Cloudflare 域名' : '未启用'}
            </span>
            <input
              type="checkbox"
              checked={enabled}
              onChange={(e) => setEnabled(e.target.checked)}
              className="sr-only"
            />
            <span
              className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                enabled
                  ? 'border-emerald-400/50 bg-emerald-500/30'
                  : 'border-slate-700 bg-slate-800'
              }`}
            >
              <span
                className={`inline-block h-3.5 w-3.5 transform rounded-full transition-transform ${
                  enabled
                    ? 'translate-x-4 bg-emerald-400'
                    : 'translate-x-0.5 bg-slate-400'
                }`}
              />
            </span>
          </label>
          </div>
        </div>

        <form onSubmit={(e) => void handleSaveConfig(e)} className="space-y-5 p-5">
          {/* API Token & IDs */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label className="text-xs font-medium text-slate-300">
                  Cloudflare API Token
                </label>
                {config?.has_api_token && (
                  <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                    已配置: {config.token_preview || '••••••'}
                  </span>
                )}
              </div>
              <div className="relative">
                <KeyRound className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  type="password"
                  value={apiToken}
                  onChange={(e) => setApiToken(e.target.value)}
                  placeholder={
                    config?.has_api_token
                      ? '留空则保留当前已加密存储的 Token'
                      : '需 Tunnel: Edit + Zone DNS: Edit 权限'
                  }
                  className="console-input pl-9 font-mono text-xs"
                />
              </div>
            </div>

            <div>
              <label className="field-label">根域名 (Base Domain)</label>
              <div className="relative">
                <Globe className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  type="text"
                  value={baseDomain}
                  onChange={(e) => setBaseDomain(e.target.value)}
                  placeholder="例如：gpu.example.com"
                  className="console-input pl-9 font-mono text-xs"
                />
              </div>
            </div>

            <div>
              <label className="field-label">Account ID</label>
              <input
                type="text"
                value={accountId}
                onChange={(e) => setAccountId(e.target.value)}
                placeholder="Cloudflare Account ID (32位十六进制)"
                className="console-input font-mono text-xs"
              />
            </div>

            <div>
              <label className="field-label">Zone ID</label>
              <input
                type="text"
                value={zoneId}
                onChange={(e) => setZoneId(e.target.value)}
                placeholder="对应根域名的 Zone ID"
                className="console-input font-mono text-xs"
              />
            </div>
          </div>

          {/* Default Ingress Mode selector */}
          <div>
            <label className="field-label">默认接入模式</label>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <label
                className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3.5 transition-colors ${
                  defaultMode === 'direct_tunnel'
                    ? 'border-cyan-500/50 bg-cyan-500/10'
                    : 'border-hairline bg-well hover:border-slate-700'
                }`}
              >
                <input
                  type="radio"
                  name="cf_default_mode"
                  value="direct_tunnel"
                  checked={defaultMode === 'direct_tunnel'}
                  onChange={() => setDefaultMode('direct_tunnel')}
                  className="mt-0.5 text-cyan-500"
                />
                <div>
                  <div className="text-xs font-semibold text-slate-100">
                    直连独立隧道 <code className="font-mono text-cyan-300">direct_tunnel</code>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                    直接在 Colab 容器内注入专属 cloudflared Token，流量直连 Cloudflare 边缘节点，适合 ComfyUI 大图/视频流与 WebSocket 低延迟访问。
                  </p>
                </div>
              </label>

              <label
                className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3.5 transition-colors ${
                  defaultMode === 'control_plane_proxy'
                    ? 'border-cyan-500/50 bg-cyan-500/10'
                    : 'border-hairline bg-well hover:border-slate-700'
                }`}
              >
                <input
                  type="radio"
                  name="cf_default_mode"
                  value="control_plane_proxy"
                  checked={defaultMode === 'control_plane_proxy'}
                  onChange={() => setDefaultMode('control_plane_proxy')}
                  className="mt-0.5 text-cyan-500"
                />
                <div>
                  <div className="text-xs font-semibold text-slate-100">
                    控制面反代{' '}
                    <code className="font-mono text-emerald-300">control_plane_proxy</code>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                    经由本控制面统一反代与鉴权（<code className="font-mono">/gateway/proxy/</code>），无需在每个 Colab 实例内单独运行 cloudflared。
                  </p>
                </div>
              </label>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="field-label">控制面子域名 (Control Plane Subdomain)</label>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={controlPlaneSubdomain}
                  onChange={(e) => setControlPlaneSubdomain(e.target.value)}
                  placeholder="colab"
                  className="console-input font-mono text-xs"
                />
                {baseDomain && (
                  <span className="shrink-0 font-mono text-xs text-slate-500">
                    .{baseDomain}
                  </span>
                )}
              </div>
            </div>

            {config?.updated_at && (
              <div className="flex items-end pb-2 text-xs text-slate-500">
                上次更新：<span className="ml-1 font-mono">{formatDateTime(config.updated_at)}</span>
              </div>
            )}
          </div>

          {/* Diagnostics Banner */}
          {testResult && (
            <div
              className={`rounded-xl border p-4 text-xs ${
                testResult.ok
                  ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-100'
                  : 'border-rose-500/40 bg-rose-500/10 text-rose-100'
              }`}
            >
              <div className="flex items-center gap-2 font-semibold">
                {testResult.ok ? (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                ) : (
                  <ShieldAlert className="h-4 w-4 text-rose-400" />
                )}
                <span>{testResult.ok ? 'Cloudflare API 连通性验证通过' : 'Cloudflare API 验证失败'}</span>
              </div>
              <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 font-mono text-[11px] opacity-90">
                <span>Token 状态: {testResult.token_status || '—'}</span>
                <span>Zone 域名: {testResult.zone_name || '—'}</span>
                <span>现有隧道数: {testResult.tunnel_count}</span>
              </div>
              {testResult.message && <p className="mt-1.5 opacity-90">{testResult.message}</p>}
            </div>
          )}

          {/* Action buttons */}
          <div className="flex flex-wrap items-center justify-end gap-2.5 border-t border-hairline pt-4">
            <button
              type="button"
              disabled={testing}
              onClick={() => void handleTestConnection()}
              className="btn-secondary text-xs"
            >
              {testing ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Wifi className="h-4 w-4 text-cyan-400" />
              )}
              测试连接
            </button>
            <button type="submit" disabled={saving} className="btn-primary text-xs">
              {saving ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Save className="h-4 w-4" />
              )}
              保存配置
            </button>
          </div>
        </form>
      </section>

      {/* Newly created manual tunnel token banner */}
      {createdTunnelToken && (
        <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-emerald-200">
              隧道 {createdTunnelToken.hostname} 的 cloudflared 运行 Token：
            </span>
            <button
              type="button"
              onClick={() => setCreatedTunnelToken(null)}
              className="text-xs text-emerald-300/80 hover:text-emerald-200"
            >
              关闭
            </button>
          </div>
          <div className="mt-2 flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-well p-2.5">
            <code className="min-w-0 flex-1 truncate font-mono text-xs text-emerald-300">
              {createdTunnelToken.token}
            </code>
            <CopyButton text={createdTunnelToken.token} label="复制 Token" />
          </div>
        </div>
      )}

      {/* Active Tunnels & DNS CNAME Table */}
      <section className="console-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Network className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              活跃隧道与 DNS CNAME 记录 ({tunnels.length})
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void loadData()}
              className="btn-secondary px-2.5 py-1.5 text-xs"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              刷新
            </button>
            <button
              type="button"
              onClick={() => {
                setTunnelMode(defaultMode || 'direct_tunnel');
                setCreateOpen(true);
              }}
              className="btn-primary px-3 py-1.5 text-xs"
            >
              <Plus className="h-3.5 w-3.5" />
              手动创建隧道
            </button>
          </div>
        </div>

        {tunnels.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            暂无 Cloudflare 隧道记录。在拉起实例时填写子域名或点击右上角「手动创建隧道」即可自动配置。
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-hairline bg-panel/70 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="px-4 py-3 font-medium">域名 (Hostname)</th>
                  <th className="px-4 py-3 font-medium">模式</th>
                  <th className="px-4 py-3 font-medium">上游 Service URL</th>
                  <th className="px-4 py-3 font-medium">状态</th>
                  <th className="px-4 py-3 font-medium">创建时间</th>
                  <th className="px-4 py-3 text-right font-medium">操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {tunnels.map((t) => (
                  <tr key={t.id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        <a
                          href={`https://${t.hostname}`}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 font-mono font-medium text-cyan-300 hover:underline"
                        >
                          {t.hostname}
                          <ExternalLink className="h-3 w-3" />
                        </a>
                        <CopyButton text={`https://${t.hostname}`} />
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                        {t.tunnel_name} · ID {t.tunnel_id.slice(0, 10)}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <span className="rounded border border-hairline bg-well px-2 py-0.5 font-mono text-[11px] text-slate-300">
                        {t.mode}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-300">
                      {t.service_url}
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge status={t.status} size="xs" />
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-400">
                      {formatDateTime(t.created_at)}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        disabled={deletingTunnelId === t.id}
                        onClick={() => void handleDeleteTunnel(t)}
                        className="btn-danger px-2.5 py-1 text-xs"
                      >
                        {deletingTunnelId === t.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                        删除
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Manual Create Tunnel Modal */}
      <Modal
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        title="手动创建 Cloudflare Tunnel & DNS"
        subtitle="将自动调用 Cloudflare API 创建隧道、配置 Ingress 并添加 CNAME 记录"
        size="sm"
      >
        <form onSubmit={(e) => void handleCreateTunnel(e)} className="space-y-3.5">
          <div>
            <label className="field-label">子域名前缀 *</label>
            <div className="flex items-center gap-2">
              <input
                type="text"
                value={tunnelSubdomain}
                onChange={(e) => setTunnelSubdomain(e.target.value)}
                placeholder="例如：comfy 或 vllm"
                className="console-input font-mono"
                autoFocus
              />
              {baseDomain && (
                <span className="shrink-0 font-mono text-xs text-slate-500">.{baseDomain}</span>
              )}
            </div>
          </div>

          <div>
            <label className="field-label">本地上游 Service URL</label>
            <input
              type="text"
              value={tunnelServiceUrl}
              onChange={(e) => setTunnelServiceUrl(e.target.value)}
              placeholder="http://127.0.0.1:8000"
              className="console-input font-mono text-xs"
            />
          </div>

          <div>
            <label className="field-label">隧道模式</label>
            <select
              value={tunnelMode}
              onChange={(e) => setTunnelMode(e.target.value)}
              className="console-select"
            >
              <option value="direct_tunnel">直连独立隧道 (direct_tunnel)</option>
              <option value="control_plane_proxy">控制面反代 (control_plane_proxy)</option>
            </select>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => setCreateOpen(false)}
              className="btn-secondary"
            >
              取消
            </button>
            <button type="submit" disabled={creatingTunnel} className="btn-primary">
              {creatingTunnel && <Loader2 className="h-4 w-4 animate-spin" />}
              创建隧道与 CNAME
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
};
