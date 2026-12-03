import React, { useState } from 'react';
import {
  Activity,
  AudioLines,
  BookOpen,
  Cloud,
  Cpu,
  HardDrive,
  KeyRound,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquare,
  Palette,
  Users,
  X,
} from 'lucide-react';
import type { NavTab, RuntimeResponse } from '../types/api';
import { isRuntimeActive } from '../lib/format';

interface LayoutProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  username: string;
  providerMode: string;
  runtimes: RuntimeResponse[];
  onLogout: () => void;
  onOpenDriveAuth: (runtime: RuntimeResponse) => void;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  sublabel: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'dashboard', label: '总览', sublabel: 'Dashboard', icon: LayoutDashboard },
  { id: 'studio', label: '创作工坊与图库', sublabel: 'Studio & Gallery', icon: Palette },
  { id: 'speech', label: '语音生成', sublabel: 'Text to Speech', icon: AudioLines },
  { id: 'conversations', label: '对话与路由', sublabel: 'Gateway & Chat', icon: MessageSquare },
  { id: 'accounts', label: 'Colab 账户', sublabel: 'OAuth / ADC', icon: Users },
  { id: 'notebooks', label: '笔记模板', sublabel: 'Notebooks', icon: BookOpen },
  { id: 'runtimes', label: '运行实例', sublabel: 'GPU Runtimes', icon: Activity },
  { id: 'cloudflare', label: 'Cloudflare 域名', sublabel: 'Tunnel & DNS', icon: Cloud },
  { id: 'settings', label: '密钥与配置库', sublabel: 'Vault & Backup', icon: KeyRound },
];

export const Layout: React.FC<LayoutProps> = ({
  activeTab,
  onSelectTab,
  username,
  providerMode,
  runtimes,
  onLogout,
  onOpenDriveAuth,
  children,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);

  const activeRuntimes = runtimes.filter((r) => isRuntimeActive(r.status));
  const runningCount = runtimes.filter((r) => r.status === 'running').length;
  const driveWaiting = runtimes.filter((r) => r.status === 'waiting_drive_auth');
  const isMock = providerMode === 'mock';

  const currentNav = NAV_ITEMS.find((n) => n.id === activeTab) ?? NAV_ITEMS[0];

  const renderSidebarContent = () => (
    <div className="flex h-full flex-col">
      {/* Brand */}
      <div className="flex items-center justify-between border-b border-hairline px-4 py-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/35 bg-gradient-to-br from-cyan-500/20 to-emerald-500/15">
            <Cpu className="h-5 w-5 text-cyan-300" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold tracking-tight text-slate-50">Colab Web</span>
            </div>
            <p className="font-mono text-[10px] text-slate-500">GPU Orchestrator</p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setMobileOpen(false)}
          className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Mode & Live Instances summary */}
      <div className="space-y-2 border-b border-hairline px-4 py-3">
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400">执行引擎</span>
          <span
            className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${
              isMock
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                : 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
            }`}
          >
            {isMock ? 'MOCK 模拟' : 'REAL CLI'}
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            onSelectTab('runtimes');
            setMobileOpen(false);
          }}
          className="flex w-full items-center justify-between rounded-lg border border-hairline bg-well px-2.5 py-2 text-xs transition-colors hover:border-slate-700"
        >
          <span className="flex items-center gap-2 text-slate-300">
            <span
              className={`h-2 w-2 rounded-full ${
                runningCount > 0
                  ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.75)]'
                  : activeRuntimes.length > 0
                    ? 'animate-pulse bg-cyan-400'
                    : 'bg-slate-600'
              }`}
            />
            活跃 GPU 实例
          </span>
          <span className="font-mono text-xs font-semibold text-slate-100">
            {runningCount}
            {activeRuntimes.length > runningCount && (
              <span className="text-cyan-400"> (+{activeRuntimes.length - runningCount})</span>
            )}
          </span>
        </button>
      </div>

      {/* Navigation */}
      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-3">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectTab(item.id);
                setMobileOpen(false);
              }}
              className={`group flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left transition-all ${
                active
                  ? 'border border-cyan-500/30 bg-cyan-500/10 text-cyan-100 shadow-sm'
                  : 'border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-100'
              }`}
            >
              <div className="flex items-center gap-3">
                <Icon
                  className={`h-4 w-4 shrink-0 transition-colors ${
                    active ? 'text-cyan-300' : 'text-slate-500 group-hover:text-slate-300'
                  }`}
                />
                <div>
                  <div className="text-sm font-medium leading-tight">{item.label}</div>
                  <div className="font-mono text-[10px] text-slate-500">{item.sublabel}</div>
                </div>
              </div>

              {item.id === 'runtimes' && activeRuntimes.length > 0 && (
                <span
                  className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                    driveWaiting.length > 0
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'bg-emerald-500/20 text-emerald-300'
                  }`}
                >
                  {activeRuntimes.length}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Footer user / logout */}
      <div className="border-t border-hairline p-3">
        <div className="flex items-center justify-between rounded-xl border border-hairline bg-well/80 px-3 py-2.5">
          <div className="min-w-0">
            <div className="truncate text-xs font-semibold text-slate-200">{username || 'admin'}</div>
            <div className="font-mono text-[10px] text-slate-500">控制面管理员</div>
          </div>
          <button
            type="button"
            onClick={onLogout}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700/70 bg-slate-800/70 px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300"
            title="退出登录"
          >
            <LogOut className="h-3.5 w-3.5" />
            退出
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-canvas text-slate-100">
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-hairline bg-panel lg:block">
        {renderSidebarContent()}
      </aside>

      {/* Mobile sidebar drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-64 border-r border-hairline bg-panel">
            {renderSidebarContent()}
          </aside>
        </div>
      )}

      {/* Main viewport */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Top bar */}
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-hairline bg-panel/80 px-4 backdrop-blur-md lg:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
              aria-label="打开导航菜单"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-baseline gap-2.5">
              <h2 className="text-sm font-semibold text-slate-100 sm:text-base">
                {currentNav.label}
              </h2>
              <span className="hidden font-mono text-xs text-slate-500 sm:inline">
                / {currentNav.sublabel}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-medium sm:inline-flex ${
                isMock
                  ? 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                  : 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${isMock ? 'bg-amber-400' : 'bg-emerald-400'}`}
              />
              {isMock ? 'MOCK 模拟' : 'REAL CLI'}
            </span>

            <button
              type="button"
              onClick={() => onSelectTab('runtimes')}
              className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-2.5 py-1 font-mono text-[11px] text-slate-300 transition-colors hover:border-slate-700 hover:text-white"
            >
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              <span>{runningCount} 运行中</span>
            </button>
          </div>
        </header>

        {/* Global Drive Auth Action Banner */}
        {driveWaiting.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs text-amber-100 lg:px-6">
            <div className="flex items-center gap-2">
              <HardDrive className="h-4 w-4 shrink-0 text-amber-300" />
              <span>
                有 <strong className="font-mono">{driveWaiting.length}</strong> 个实例正在等待
                Google Drive 挂载授权：
                <span className="ml-1 font-mono text-amber-200">
                  {driveWaiting.map((r) => r.session_name).join(', ')}
                </span>
              </span>
            </div>
            <button
              type="button"
              onClick={() => onOpenDriveAuth(driveWaiting[0])}
              className="btn-amber px-2.5 py-1 text-xs"
            >
              立即授权挂载 Google Drive
            </button>
          </div>
        )}

        {/* Content body */}
        <main className="flex-1 overflow-y-auto px-4 py-5 lg:px-6">{children}</main>
      </div>
    </div>
  );
};
