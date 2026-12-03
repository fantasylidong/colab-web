import React from 'react';

interface StatusBadgeProps {
  status: string;
  size?: 'xs' | 'sm';
}

interface StatusStyle {
  label: string;
  className: string;
  dotClass: string;
  pulse?: boolean;
}

const STATUS_MAP: Record<string, StatusStyle> = {
  running: {
    label: '运行中',
    className: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    dotClass: 'bg-emerald-400',
    pulse: true,
  },
  active: {
    label: '已就绪',
    className: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    dotClass: 'bg-emerald-400',
  },
  healthy: {
    label: '健康',
    className: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    dotClass: 'bg-emerald-400',
  },
  provisioning: {
    label: '分配算力中',
    className: 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300',
    dotClass: 'bg-cyan-400',
    pulse: true,
  },
  queuing_gpu: {
    label: '排队抢卡中',
    className: 'border-violet-500/40 bg-violet-500/15 text-violet-200',
    dotClass: 'bg-violet-400',
    pulse: true,
  },
  queued: {
    label: '已冻结排队',
    className: 'border-cyan-500/35 bg-cyan-500/15 text-cyan-200',
    dotClass: 'bg-cyan-400',
  },
  completed: {
    label: '已完成',
    className: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    dotClass: 'bg-emerald-400',
  },
  canceled: {
    label: '已取消',
    className: 'border-slate-700 bg-slate-800/80 text-slate-400',
    dotClass: 'bg-slate-500',
  },
  starting: {
    label: '启动中',
    className: 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300',
    dotClass: 'bg-cyan-400',
    pulse: true,
  },
  launching_notebook: {
    label: '拉起笔记服务',
    className: 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300',
    dotClass: 'bg-cyan-400',
    pulse: true,
  },
  waiting_drive_auth: {
    label: '待授权 Drive',
    className: 'border-amber-500/40 bg-amber-500/15 text-amber-200',
    dotClass: 'bg-amber-400',
    pulse: true,
  },
  needs_reauth: {
    label: '需重新授权',
    className: 'border-amber-500/40 bg-amber-500/15 text-amber-200',
    dotClass: 'bg-amber-400',
  },
  stopped: {
    label: '已停止',
    className: 'border-slate-700 bg-slate-800/80 text-slate-400',
    dotClass: 'bg-slate-500',
  },
  inactive: {
    label: '未启用',
    className: 'border-slate-700 bg-slate-800/80 text-slate-400',
    dotClass: 'bg-slate-500',
  },
  error: {
    label: '异常',
    className: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    dotClass: 'bg-rose-400',
  },
  failed: {
    label: '失败',
    className: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    dotClass: 'bg-rose-400',
  },
  invalid: {
    label: '凭证失效',
    className: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    dotClass: 'bg-rose-400',
  },
  expired: {
    label: '凭证过期',
    className: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    dotClass: 'bg-rose-400',
  },
  pending: {
    label: '等待中',
    className: 'border-amber-500/35 bg-amber-500/10 text-amber-200',
    dotClass: 'bg-amber-400',
    pulse: true,
  },
  deleted: {
    label: '已删除',
    className: 'border-slate-700 bg-slate-800/80 text-slate-500',
    dotClass: 'bg-slate-600',
  },
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, size = 'sm' }) => {
  const key = (status || 'stopped').toLowerCase();
  const cfg = STATUS_MAP[key] ?? {
    label: status || '未知',
    className: 'border-slate-700 bg-slate-800/70 text-slate-300',
    dotClass: 'bg-slate-400',
  };

  const sizeClass =
    size === 'xs' ? 'px-2 py-0.5 text-[11px] gap-1.5' : 'px-2.5 py-0.5 text-xs gap-1.5';

  return (
    <span
      className={`inline-flex items-center whitespace-nowrap rounded-full border font-medium ${sizeClass} ${cfg.className}`}
    >
      <span className="relative flex h-1.5 w-1.5 shrink-0">
        {cfg.pulse && (
          <span
            className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${cfg.dotClass}`}
          />
        )}
        <span className={`relative inline-flex h-1.5 w-1.5 rounded-full ${cfg.dotClass}`} />
      </span>
      {cfg.label}
    </span>
  );
};
