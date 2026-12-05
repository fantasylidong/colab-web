import React, { useRef, useState } from 'react';
import {
  CheckCircle2,
  ExternalLink,
  FileJson,
  KeyRound,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Upload,
  Users,
} from 'lucide-react';
import { api } from '../lib/api';
import { formatCu, formatDateTime, formatRelativeTime, TIER_META, TIER_OPTIONS } from '../lib/format';
import type { AccountResponse, AccountUsageResponse, OAuthStartResponse } from '../types/api';
import { CopyButton } from '../components/CopyButton';
import { Modal } from '../components/Modal';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/Toast';

interface AccountsPageProps {
  accounts: AccountResponse[];
  providerMode: string;
  onRefreshAll: () => Promise<void>;
}

type AddTab = 'oauth' | 'adc';

function AccountUsagePanel({ account, isMock }: { account: AccountResponse; isMock: boolean }) {
  const [usage, setUsage] = useState<AccountUsageResponse | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const pending = useRef(false);
  const action = loading ? '查询中…' : usage ? '刷新余额' : '查询余额';

  const refresh = async () => {
    if (pending.current || isMock) return;
    pending.current = true;
    setLoading(true);
    try {
      setUsage(await api.getAccountUsage(account.id));
      setError('');
    } catch (err) {
      setError(err instanceof Error ? err.message : '暂时无法查询，请稍后重试。');
    } finally {
      pending.current = false;
      setLoading(false);
    }
  };

  return (
    <div className="mt-3 rounded-xl border border-hairline bg-panel/70 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h5 className="text-xs font-medium text-slate-300">Google Colab 付费 CU</h5>
        {!isMock && (
          <button
            type="button"
            aria-disabled={loading}
            onClick={() => void refresh()}
            className="btn-secondary min-h-7 px-2 py-1 text-xs aria-disabled:opacity-60"
          >
            {loading ? (
              <Loader2 aria-hidden="true" className="h-3.5 w-3.5 motion-safe:animate-spin" />
            ) : (
              <RefreshCw aria-hidden="true" className="h-3.5 w-3.5" />
            )}
            {action}<span className="sr-only">：{account.name}</span>
          </button>
        )}
      </div>
      <div role="status" className="mt-2 space-y-1 text-xs">
        {isMock ? (
          <p className="text-slate-400">模拟模式不读取 Google 余额。</p>
        ) : (
          <>
            {usage && (
              <>
                <dl className="flex flex-wrap gap-x-5 gap-y-1">
                  <div className="flex items-baseline gap-2">
                    <dt className="text-slate-400">{error ? '上次余额（旧数据）' : '剩余余额'}</dt>
                    <dd className="font-mono text-slate-100">{usage.balance_cu.toFixed(2)} CU</dd>
                  </div>
                  <div className="flex items-baseline gap-2">
                    <dt className="text-slate-400">消耗速率</dt>
                    <dd className="font-mono text-slate-100">
                      {usage.usage_rate_cu_per_hour === null
                        ? '未报告'
                        : `${usage.usage_rate_cu_per_hour.toFixed(2)} CU/h`}
                    </dd>
                  </div>
                </dl>
                <p className="text-slate-400">
                  查询时间：<time dateTime={usage.checked_at}>{formatDateTime(usage.checked_at)}</time>
                </p>
              </>
            )}
            {error ? (
              <p className="text-amber-300">{usage ? '刷新失败' : '余额暂不可用'}：{error}</p>
            ) : !usage && (
              <p className="text-slate-400">未查询</p>
            )}
          </>
        )}
      </div>
    </div>
  );
}

export const AccountsPage: React.FC<AccountsPageProps> = ({
  accounts,
  providerMode,
  onRefreshAll,
}) => {
  const toast = useToast();
  const isMock = providerMode === 'mock';

  const [addOpen, setAddOpen] = useState(false);
  const [addTab, setAddTab] = useState<AddTab>('oauth');
  const [verifyingId, setVerifyingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // OAuth flow state
  const [oauthName, setOauthName] = useState('');
  const [oauthTier, setOauthTier] = useState('pro_plus');
  const [oauthBudget, setOauthBudget] = useState(500);
  const [oauthNotes, setOauthNotes] = useState('');
  const [showCustomOAuth, setShowCustomOAuth] = useState(false);
  const [customClientId, setCustomClientId] = useState('');
  const [customClientSecret, setCustomClientSecret] = useState('');
  const [oauthFlow, setOauthFlow] = useState<OAuthStartResponse | null>(null);
  const [oauthCode, setOauthCode] = useState('');
  const [oauthLoading, setOauthLoading] = useState(false);

  // ADC import state
  const [adcName, setAdcName] = useState('');
  const [adcEmail, setAdcEmail] = useState('');
  const [adcTier, setAdcTier] = useState('pro_plus');
  const [adcBudget, setAdcBudget] = useState(500);
  const [adcNotes, setAdcNotes] = useState('');
  const [adcJson, setAdcJson] = useState('');
  const [adcLoading, setAdcLoading] = useState(false);

  // Edit account modal state
  const [editingAccount, setEditingAccount] = useState<AccountResponse | null>(null);
  const [editName, setEditName] = useState('');
  const [editTier, setEditTier] = useState('pro_plus');
  const [editBudget, setEditBudget] = useState(500);
  const [editNotes, setEditNotes] = useState('');
  const [savingEdit, setSavingEdit] = useState(false);

  const resetAddModal = () => {
    setOauthName('');
    setOauthTier('pro_plus');
    setOauthBudget(500);
    setOauthNotes('');
    setShowCustomOAuth(false);
    setCustomClientId('');
    setCustomClientSecret('');
    setOauthFlow(null);
    setOauthCode('');
    setAdcName('');
    setAdcEmail('');
    setAdcTier('pro_plus');
    setAdcBudget(500);
    setAdcNotes('');
    setAdcJson('');
  };

  const openAddModal = () => {
    resetAddModal();
    setAddTab('oauth');
    setAddOpen(true);
  };

  const handleTierSelect = (
    tier: string,
    setTier: (v: string) => void,
    setBudget: (v: number) => void
  ) => {
    setTier(tier);
    const meta = TIER_OPTIONS.find((t) => t.value === tier);
    if (meta) setBudget(meta.defaultBudget);
  };

  const handleStartOAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!oauthName.trim()) {
      toast.warning('请填写账户别名');
      return;
    }
    setOauthLoading(true);
    try {
      const flow = await api.startAccountOAuth({
        name: oauthName.trim(),
        tier: oauthTier,
        monthly_cu_budget: Number(oauthBudget) || 0,
        notes: oauthNotes.trim(),
        custom_client_id: customClientId.trim() || null,
        custom_client_secret: customClientSecret.trim() || null,
      });
      setOauthFlow(flow);
      toast.success('已生成 Google OAuth 授权链接', '请在第 2 步完成授权并粘贴授权码');
    } catch (err) {
      toast.error('生成 OAuth 链接失败', err instanceof Error ? err.message : String(err));
    } finally {
      setOauthLoading(false);
    }
  };

  const handleCompleteOAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!oauthFlow) return;
    if (oauthCode.trim().length < 4) {
      toast.warning('请粘贴至少 4 位有效授权码');
      return;
    }
    setOauthLoading(true);
    try {
      const account = await api.completeAccountOAuth({
        flow_id: oauthFlow.flow_id,
        code: oauthCode.trim(),
      });
      toast.success(`账户「${account.name}」授权成功`, account.email || '凭证已加密入库');
      setAddOpen(false);
      resetAddModal();
      await onRefreshAll();
    } catch (err) {
      toast.error('完成 OAuth 授权失败', err instanceof Error ? err.message : String(err));
    } finally {
      setOauthLoading(false);
    }
  };

  const handleImportADC = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!adcName.trim()) {
      toast.warning('请填写账户别名');
      return;
    }
    if (adcJson.trim().length < 10) {
      toast.warning('请粘贴完整的 ADC JSON 内容');
      return;
    }
    setAdcLoading(true);
    try {
      const account = await api.importAccountADC({
        name: adcName.trim(),
        email: adcEmail.trim(),
        tier: adcTier,
        monthly_cu_budget: Number(adcBudget) || 0,
        notes: adcNotes.trim(),
        adc_json: adcJson.trim(),
      });
      toast.success(`已导入 ADC 账户「${account.name}」`, account.email || '凭证已加密保存');
      setAddOpen(false);
      resetAddModal();
      await onRefreshAll();
    } catch (err) {
      toast.error('导入 ADC JSON 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setAdcLoading(false);
    }
  };

  const handleAdcFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setAdcJson(reader.result);
        toast.info(`已读取文件 ${file.name}`);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleVerifyAccount = async (acc: AccountResponse) => {
    setVerifyingId(acc.id);
    try {
      const res = await api.verifyAccount(acc.id);
      const isOk =
        res.ok !== false &&
        res.valid !== false &&
        (res.status ? res.status === 'active' || res.status === 'ok' : true);
      if (isOk) {
        toast.success(`账户「${acc.name}」凭证验证通过`, res.email || res.message || acc.email);
      } else {
        toast.warning(
          `账户「${acc.name}」凭证可能已失效`,
          res.message || res.detail || '请重新授权'
        );
      }
      await onRefreshAll();
    } catch (err) {
      toast.error('验证账户凭证失败', err instanceof Error ? err.message : String(err));
    } finally {
      setVerifyingId(null);
    }
  };

  const handleDeleteAccount = async (acc: AccountResponse) => {
    if (
      !window.confirm(
        `确定删除 Colab 账户「${acc.name}」(${acc.email || acc.id}) 吗？其加密凭证将被永久移除。`
      )
    ) {
      return;
    }
    setDeletingId(acc.id);
    try {
      await api.deleteAccount(acc.id);
      toast.success(`已删除账户「${acc.name}」`);
      await onRefreshAll();
    } catch (err) {
      toast.error('删除账户失败', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingId(null);
    }
  };

  const openEditModal = (acc: AccountResponse) => {
    setEditingAccount(acc);
    setEditName(acc.name);
    setEditTier(acc.tier);
    setEditBudget(acc.monthly_cu_budget);
    setEditNotes(acc.notes || '');
  };

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingAccount) return;
    setSavingEdit(true);
    try {
      await api.updateAccount(editingAccount.id, {
        name: editName.trim() || undefined,
        tier: editTier,
        monthly_cu_budget: Number(editBudget) || 0,
        notes: editNotes,
      });
      toast.success('账户信息已更新');
      setEditingAccount(null);
      await onRefreshAll();
    } catch (err) {
      toast.error('更新账户失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingEdit(false);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-100">Colab 多账户算力池</h3>
          <p className="mt-0.5 text-xs text-slate-400">
            每个账户使用独立加密 ADC 凭证与隔离会话运行，互不干扰、按需调度。
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void onRefreshAll()}
            className="btn-secondary text-xs"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            刷新
          </button>
          <button type="button" onClick={openAddModal} className="btn-primary text-xs">
            <Plus className="h-4 w-4" />
            添加 Colab 账户
          </button>
        </div>
      </div>

      {/* Accounts grid */}
      {accounts.length === 0 ? (
        <div className="console-card flex flex-col items-center justify-center px-6 py-14 text-center">
          <div className="rounded-2xl border border-hairline bg-well p-4">
            <Users className="h-8 w-8 text-slate-500" />
          </div>
          <h4 className="mt-3 text-sm font-semibold text-slate-200">账户池为空</h4>
          <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-400">
            支持通过浏览器 OAuth 远程授权码一键登录任意多个 Google 账号，或直接粘贴{' '}
            <code className="font-mono text-slate-300">application_default_credentials.json</code>{' '}
            导入。
          </p>
          <button type="button" onClick={openAddModal} className="btn-primary mt-5">
            <Plus className="h-4 w-4" />
            添加第一个 Colab 账户
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {accounts.map((acc) => {
            const tier = TIER_META[acc.tier] ?? TIER_META.pro_plus;
            const pct =
              acc.monthly_cu_budget > 0
                ? Math.min(100, (acc.estimated_cu_used / acc.monthly_cu_budget) * 100)
                : 0;
            const barColor =
              pct >= 85 ? 'bg-rose-500' : pct >= 60 ? 'bg-amber-400' : 'bg-emerald-400';

            return (
              <div key={acc.id} className="console-card flex flex-col justify-between p-5">
                <div>
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <h4 className="truncate text-base font-semibold text-slate-100">
                          {acc.name}
                        </h4>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${tier.className}`}
                        >
                          {tier.label}
                        </span>
                        <span className="rounded border border-hairline bg-well px-1.5 py-0.5 font-mono text-[10px] uppercase text-slate-400">
                          {acc.auth_mode}
                        </span>
                      </div>
                      <p className="mt-1 truncate font-mono text-xs text-slate-400">
                        {acc.email || '未绑定邮箱信息'}
                      </p>
                    </div>
                    <StatusBadge status={acc.status} />
                  </div>

                  <AccountUsagePanel account={acc} isMock={isMock} />

                  {/* CU Budget Bar */}
                  <div className="mt-3 rounded-xl border border-hairline bg-panel/70 p-3">
                    <div className="flex flex-wrap items-center justify-between gap-x-2 text-xs">
                      <span className="text-slate-400">本地估算用量 / 手填预算</span>
                      <span className="font-mono font-medium text-slate-100">
                        {formatCu(acc.estimated_cu_used)} / {formatCu(acc.monthly_cu_budget)} CU
                        <span className="ml-1.5 text-slate-500">({pct.toFixed(0)}%)</span>
                      </span>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-well">
                      <div
                        className={`h-full rounded-full transition-all ${barColor}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>

                  <div className="mt-3.5 grid grid-cols-2 gap-3 text-xs">
                    <div className="rounded-lg border border-hairline/70 bg-well/60 px-3 py-2">
                      <div className="text-[11px] text-slate-500">运行中实例</div>
                      <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
                        {acc.active_runtime_count}
                      </div>
                    </div>
                    <div className="rounded-lg border border-hairline/70 bg-well/60 px-3 py-2">
                      <div className="text-[11px] text-slate-500">最近验证</div>
                      <div className="mt-0.5 font-mono text-xs text-slate-300">
                        {formatRelativeTime(acc.last_verified_at)}
                      </div>
                    </div>
                  </div>

                  {acc.notes && (
                    <p className="mt-3 rounded-lg bg-well/50 px-3 py-2 text-xs text-slate-400">
                      备注：{acc.notes}
                    </p>
                  )}
                </div>

                <div className="mt-4 flex flex-wrap items-center justify-end gap-2 border-t border-hairline pt-3.5">
                  <button
                    type="button"
                    onClick={() => openEditModal(acc)}
                    className="btn-ghost text-xs"
                  >
                    <Pencil className="h-3.5 w-3.5" />
                    编辑
                  </button>
                  <button
                    type="button"
                    disabled={verifyingId === acc.id}
                    onClick={() => void handleVerifyAccount(acc)}
                    className="btn-secondary px-3 py-1.5 text-xs"
                  >
                    {verifyingId === acc.id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                    )}
                    验证凭证
                  </button>
                  <button
                    type="button"
                    disabled={deletingId === acc.id}
                    onClick={() => void handleDeleteAccount(acc)}
                    className="btn-danger px-3 py-1.5 text-xs"
                  >
                    {deletingId === acc.id ? (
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

      {/* Add Account Modal */}
      <Modal
        open={addOpen}
        onClose={() => setAddOpen(false)}
        title="添加 Colab 账户"
        subtitle="支持 OAuth 远程授权码（推荐，适配无浏览器服务器）或直接导入 ADC JSON"
        size="lg"
      >
        <div className="space-y-4">
          {/* Two tabs */}
          <div className="grid grid-cols-2 gap-2 rounded-xl border border-hairline bg-well p-1">
            <button
              type="button"
              onClick={() => setAddTab('oauth')}
              className={`flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-medium transition-colors ${
                addTab === 'oauth'
                  ? 'bg-cyan-500/15 text-cyan-200 ring-1 ring-inset ring-cyan-500/35'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" />
              OAuth 远程授权登录
            </button>
            <button
              type="button"
              onClick={() => setAddTab('adc')}
              className={`flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-medium transition-colors ${
                addTab === 'adc'
                  ? 'bg-cyan-500/15 text-cyan-200 ring-1 ring-inset ring-cyan-500/35'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <FileJson className="h-3.5 w-3.5" />
              导入 ADC JSON
            </button>
          </div>

          {addTab === 'oauth' ? (
            <div className="space-y-4">
              {isMock && (
                <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-100">
                  <strong>MOCK 模拟模式提示：</strong>
                  无需真实登录 Google。点击「生成 Google OAuth 链接」后，在第 2 步直接填入任意授权码（例如{' '}
                  <code className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-amber-200">
                    mock-code-123
                  </code>
                  ）即可即时添加测试账户！
                </div>
              )}

              {/* Step 1: Account metadata & start flow */}
              <form onSubmit={(e) => void handleStartOAuth(e)} className="space-y-3.5">
                <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-3">
                  <div className="sm:col-span-1">
                    <label className="field-label">账户别名 *</label>
                    <input
                      type="text"
                      value={oauthName}
                      onChange={(e) => setOauthName(e.target.value)}
                      placeholder="例如：主号-Ultra"
                      className="console-input"
                      disabled={Boolean(oauthFlow)}
                    />
                  </div>
                  <div>
                    <label className="field-label">订阅等级 (Tier)</label>
                    <select
                      value={oauthTier}
                      onChange={(e) =>
                        handleTierSelect(e.target.value, setOauthTier, setOauthBudget)
                      }
                      className="console-select"
                      disabled={Boolean(oauthFlow)}
                    >
                      {TIER_OPTIONS.map((t) => (
                        <option key={t.value} value={t.value}>
                          {t.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="field-label">月度 CU 预算</label>
                    <input
                      type="number"
                      min={0}
                      step={10}
                      value={oauthBudget}
                      onChange={(e) => setOauthBudget(Number(e.target.value))}
                      className="console-input font-mono"
                      disabled={Boolean(oauthFlow)}
                    />
                  </div>
                </div>

                <div>
                  <label className="field-label">备注（可选）</label>
                  <input
                    type="text"
                    value={oauthNotes}
                    onChange={(e) => setOauthNotes(e.target.value)}
                    placeholder="例如：专门跑 ComfyUI 视频生成"
                    className="console-input"
                    disabled={Boolean(oauthFlow)}
                  />
                </div>

                <div>
                  <button
                    type="button"
                    onClick={() => setShowCustomOAuth((v) => !v)}
                    className="text-xs text-slate-400 hover:text-cyan-300"
                  >
                    {showCustomOAuth ? '▾ 隐藏自定义 OAuth Client' : '▸ 高级：自定义 Google OAuth Client（可选）'}
                  </button>
                  {showCustomOAuth && (
                    <div className="mt-2 grid grid-cols-1 gap-3 rounded-xl border border-hairline bg-well p-3 sm:grid-cols-2">
                      <div>
                        <label className="field-label">Custom Client ID</label>
                        <input
                          type="text"
                          value={customClientId}
                          onChange={(e) => setCustomClientId(e.target.value)}
                          placeholder="留空使用默认 Cloud SDK Client"
                          className="console-input font-mono text-xs"
                          disabled={Boolean(oauthFlow)}
                        />
                      </div>
                      <div>
                        <label className="field-label">Custom Client Secret</label>
                        <input
                          type="password"
                          value={customClientSecret}
                          onChange={(e) => setCustomClientSecret(e.target.value)}
                          placeholder="留空使用默认"
                          className="console-input font-mono text-xs"
                          disabled={Boolean(oauthFlow)}
                        />
                      </div>
                    </div>
                  )}
                </div>

                {!oauthFlow && (
                  <div className="flex justify-end">
                    <button type="submit" disabled={oauthLoading} className="btn-cyan">
                      {oauthLoading && <Loader2 className="h-4 w-4 animate-spin" />}
                      第 1 步：生成 Google OAuth 链接
                    </button>
                  </div>
                )}
              </form>

              {/* Step 2: Open URL & paste auth code */}
              {oauthFlow && (
                <form
                  onSubmit={(e) => void handleCompleteOAuth(e)}
                  className="space-y-3.5 rounded-xl border border-cyan-500/35 bg-cyan-500/5 p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs font-semibold text-cyan-200">
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                      第 2 步：在浏览器（推荐无痕窗口）打开链接并粘贴授权码
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setOauthFlow(null);
                        setOauthCode('');
                      }}
                      className="text-xs text-slate-400 hover:text-slate-200"
                    >
                      重新填写
                    </button>
                  </div>

                  {oauthFlow.instructions && (
                    <p className="text-xs leading-relaxed text-slate-300">
                      {oauthFlow.instructions}
                    </p>
                  )}

                  <div className="flex flex-wrap items-center gap-2 rounded-lg border border-hairline bg-well p-2.5">
                    <code className="min-w-0 flex-1 truncate font-mono text-xs text-cyan-300">
                      {oauthFlow.auth_url}
                    </code>
                    <CopyButton text={oauthFlow.auth_url} label="复制链接" />
                    <a
                      href={oauthFlow.auth_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn-cyan px-2.5 py-1 text-xs"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                      打开 Google 授权
                    </a>
                  </div>

                  <div>
                    <label className="field-label">粘贴授权码 (Authorization Code) *</label>
                    <input
                      type="text"
                      value={oauthCode}
                      onChange={(e) => setOauthCode(e.target.value)}
                      placeholder={isMock ? '输入 mock-code-123 即可测试' : '4/0A...'}
                      className="console-input font-mono"
                      autoFocus
                    />
                  </div>

                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setAddOpen(false)}
                      className="btn-secondary"
                    >
                      取消
                    </button>
                    <button type="submit" disabled={oauthLoading} className="btn-primary">
                      {oauthLoading && <Loader2 className="h-4 w-4 animate-spin" />}
                      完成授权并添加账户
                    </button>
                  </div>
                </form>
              )}
            </div>
          ) : (
            /* Tab 2: Import ADC JSON */
            <form onSubmit={(e) => void handleImportADC(e)} className="space-y-3.5">
              <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
                <div>
                  <label className="field-label">账户别名 *</label>
                  <input
                    type="text"
                    value={adcName}
                    onChange={(e) => setAdcName(e.target.value)}
                    placeholder="例如：副号-ProPlus"
                    className="console-input"
                  />
                </div>
                <div>
                  <label className="field-label">关联邮箱（可选，便于识别）</label>
                  <input
                    type="email"
                    value={adcEmail}
                    onChange={(e) => setAdcEmail(e.target.value)}
                    placeholder="user@gmail.com"
                    className="console-input font-mono"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
                <div>
                  <label className="field-label">订阅等级 (Tier)</label>
                  <select
                    value={adcTier}
                    onChange={(e) => handleTierSelect(e.target.value, setAdcTier, setAdcBudget)}
                    className="console-select"
                  >
                    {TIER_OPTIONS.map((t) => (
                      <option key={t.value} value={t.value}>
                        {t.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="field-label">月度 CU 预算</label>
                  <input
                    type="number"
                    min={0}
                    step={10}
                    value={adcBudget}
                    onChange={(e) => setAdcBudget(Number(e.target.value))}
                    className="console-input font-mono"
                  />
                </div>
              </div>

              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <label className="text-xs font-medium text-slate-300">
                    application_default_credentials.json 内容 *
                  </label>
                  <label className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] text-slate-300 hover:border-slate-600 hover:text-white">
                    <Upload className="h-3 w-3" />
                    从本地选择 .json
                    <input
                      type="file"
                      accept=".json,application/json"
                      onChange={handleAdcFileUpload}
                      className="hidden"
                    />
                  </label>
                </div>
                <textarea
                  rows={7}
                  value={adcJson}
                  onChange={(e) => setAdcJson(e.target.value)}
                  placeholder={`{\n  "type": "authorized_user",\n  "client_id": "...",\n  "client_secret": "...",\n  "refresh_token": "..."\n}`}
                  className="console-input font-mono text-xs"
                />
              </div>

              <div>
                <label className="field-label">备注（可选）</label>
                <input
                  type="text"
                  value={adcNotes}
                  onChange={(e) => setAdcNotes(e.target.value)}
                  placeholder="可选说明"
                  className="console-input"
                />
              </div>

              <div className="flex justify-end gap-2 pt-1">
                <button type="button" onClick={() => setAddOpen(false)} className="btn-secondary">
                  取消
                </button>
                <button type="submit" disabled={adcLoading} className="btn-primary">
                  {adcLoading && <Loader2 className="h-4 w-4 animate-spin" />}
                  验证并导入 ADC 凭证
                </button>
              </div>
            </form>
          )}
        </div>
      </Modal>

      {/* Edit Account Modal */}
      <Modal
        open={Boolean(editingAccount)}
        onClose={() => setEditingAccount(null)}
        title={`编辑账户 · ${editingAccount?.name ?? ''}`}
        size="sm"
      >
        <form onSubmit={(e) => void handleSaveEdit(e)} className="space-y-3.5">
          <div>
            <label className="field-label">账户别名</label>
            <input
              type="text"
              value={editName}
              onChange={(e) => setEditName(e.target.value)}
              className="console-input"
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="field-label">订阅等级</label>
              <select
                value={editTier}
                onChange={(e) => setEditTier(e.target.value)}
                className="console-select"
              >
                {TIER_OPTIONS.map((t) => (
                  <option key={t.value} value={t.value}>
                    {t.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="field-label">月度 CU 预算</label>
              <input
                type="number"
                min={0}
                step={10}
                value={editBudget}
                onChange={(e) => setEditBudget(Number(e.target.value))}
                className="console-input font-mono"
              />
            </div>
          </div>
          <div>
            <label className="field-label">备注</label>
            <input
              type="text"
              value={editNotes}
              onChange={(e) => setEditNotes(e.target.value)}
              className="console-input"
            />
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => setEditingAccount(null)}
              className="btn-secondary"
            >
              取消
            </button>
            <button type="submit" disabled={savingEdit} className="btn-primary">
              {savingEdit && <Loader2 className="h-4 w-4 animate-spin" />}
              保存
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
};
