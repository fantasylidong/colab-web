import React, { useCallback, useEffect, useState } from 'react';
import { Cpu, Loader2, RefreshCw } from 'lucide-react';
import { api, clearToken, onUnauthorized } from './lib/api';
import type {
  AccountResponse,
  AuthStatusResponse,
  ConversationResponse,
  NavTab,
  NotebookInfo,
  NotebookLastConfigResponse,
  PresetResponse,
  RuntimeResponse,
  SavedSecretResponse,
} from './types/api';
import { DriveAuthModal } from './components/DriveAuthModal';
import { Layout } from './components/Layout';
import { useToast } from './components/Toast';
import { AccountsPage } from './pages/AccountsPage';
import { AuthScreen } from './pages/AuthScreen';
import { CloudflarePage } from './pages/CloudflarePage';
import { ConversationsPage } from './pages/ConversationsPage';
import { DashboardPage } from './pages/DashboardPage';
import { NotebooksPage } from './pages/NotebooksPage';
import { RuntimesPage } from './pages/RuntimesPage';
import { SettingsVaultPage } from './pages/SettingsVaultPage';
import { SpeechPage } from './pages/SpeechPage';
import { StudioPage } from './pages/StudioPage';

export const App: React.FC = () => {
  const toast = useToast();

  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authError, setAuthError] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [inspectNotebookId, setInspectNotebookId] = useState<string | null>(null);

  // Core control-plane state
  const [accounts, setAccounts] = useState<AccountResponse[]>([]);
  const [notebooks, setNotebooks] = useState<NotebookInfo[]>([]);
  const [presets, setPresets] = useState<PresetResponse[]>([]);
  const [runtimes, setRuntimes] = useState<RuntimeResponse[]>([]);
  const [conversations, setConversations] = useState<ConversationResponse[]>([]);
  const [savedSecrets, setSavedSecrets] = useState<SavedSecretResponse[]>([]);
  const [notebookLastConfigs, setNotebookLastConfigs] = useState<
    Record<string, NotebookLastConfigResponse>
  >({});
  const [driveAuthRuntime, setDriveAuthRuntime] = useState<RuntimeResponse | null>(null);

  const checkAuthStatus = useCallback(async () => {
    setAuthLoading(true);
    setAuthError(null);
    try {
      const status = await api.authStatus();
      setAuthStatus(status);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : '无法连接控制面后端 API');
    } finally {
      setAuthLoading(false);
    }
  }, []);

  useEffect(() => {
    void checkAuthStatus();
    return onUnauthorized(() => {
      setAuthStatus((prev) =>
        prev ? { ...prev, authenticated: false, username: null } : null
      );
    });
  }, [checkAuthStatus]);

  const refreshAll = useCallback(async () => {
    const results = await Promise.allSettled([
      api.listAccounts(),
      api.listNotebooks(),
      api.listPresets(),
      api.listRuntimes(),
      api.listConversations(),
      api.listSavedSecrets(),
      api.listNotebookLastConfigs(),
    ]);
    if (results[0].status === 'fulfilled') setAccounts(results[0].value);
    if (results[1].status === 'fulfilled') setNotebooks(results[1].value);
    if (results[2].status === 'fulfilled') setPresets(results[2].value);
    if (results[3].status === 'fulfilled') setRuntimes(results[3].value);
    if (results[4].status === 'fulfilled') setConversations(results[4].value);
    if (results[5].status === 'fulfilled') setSavedSecrets(results[5].value);
    if (results[6].status === 'fulfilled') setNotebookLastConfigs(results[6].value);
  }, []);

  const refreshLiveState = useCallback(async () => {
    const results = await Promise.allSettled([
      api.listRuntimes(),
      api.listConversations(),
      api.listAccounts(),
    ]);
    if (results[0].status === 'fulfilled') setRuntimes(results[0].value);
    if (results[1].status === 'fulfilled') setConversations(results[1].value);
    if (results[2].status === 'fulfilled') setAccounts(results[2].value);
  }, []);

  const isAuthenticated = Boolean(authStatus?.authenticated && !authStatus.needs_setup);

  // Initial data load upon authentication
  useEffect(() => {
    if (!isAuthenticated) return;
    void refreshAll();
  }, [isAuthenticated, refreshAll]);

  // 4-second live polling for runtimes, conversations, and account active counts
  useEffect(() => {
    if (!isAuthenticated) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refreshLiveState();
      }
    }, 4000);
    return () => window.clearInterval(timer);
  }, [isAuthenticated, refreshLiveState]);

  const handleAuthenticated = (username: string) => {
    setAuthStatus((prev) => ({
      needs_setup: false,
      authenticated: true,
      username,
      provider_mode: prev?.provider_mode ?? 'real',
    }));
  };

  const handleLogout = () => {
    clearToken();
    setAuthStatus((prev) =>
      prev
        ? { ...prev, authenticated: false, username: null }
        : { needs_setup: false, authenticated: false, username: null, provider_mode: 'real' }
    );
    toast.info('已退出控制面登录');
  };

  const handleInspectNotebook = (notebookId: string) => {
    setInspectNotebookId(notebookId);
    setActiveTab('notebooks');
  };

  if (authLoading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-canvas text-slate-300">
        <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-500/30 bg-cyan-500/10">
          <Cpu className="h-6 w-6 text-cyan-300" />
        </div>
        <div className="mt-4 flex items-center gap-2 text-xs text-slate-400">
          <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
          正在连接 Colab Web 控制面...
        </div>
      </div>
    );
  }

  if (authError || !authStatus) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-canvas px-4 text-center">
        <div className="console-card max-w-md p-6">
          <h2 className="text-base font-semibold text-rose-300">无法连接后端服务</h2>
          <p className="mt-2 font-mono text-xs text-slate-400">
            {authError || 'GET /api/auth/status 未返回有效响应'}
          </p>
          <button
            type="button"
            onClick={() => void checkAuthStatus()}
            className="btn-cyan mt-5 text-xs"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            重试连接
          </button>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <AuthScreen authStatus={authStatus} onAuthenticated={handleAuthenticated} />;
  }

  return (
    <>
      <Layout
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        username={authStatus.username ?? 'admin'}
        providerMode={authStatus.provider_mode}
        runtimes={runtimes}
        onLogout={handleLogout}
        onOpenDriveAuth={setDriveAuthRuntime}
      >
        {activeTab === 'dashboard' && (
          <DashboardPage
            accounts={accounts}
            notebooks={notebooks}
            runtimes={runtimes}
            conversations={conversations}
            onNavigate={setActiveTab}
            onInspectNotebook={handleInspectNotebook}
            onRefreshAll={refreshAll}
            onOpenDriveAuth={setDriveAuthRuntime}
          />
        )}

        {activeTab === 'studio' && <StudioPage accounts={accounts} runtimes={runtimes} savedSecrets={savedSecrets}
          notebooks={notebooks} onRefresh={refreshLiveState} mock={authStatus.provider_mode === 'mock'} />}

        {activeTab === 'speech' && (
          <SpeechPage conversations={conversations} notebooks={notebooks} onNavigate={setActiveTab} />
        )}

        {activeTab === 'conversations' && (
          <ConversationsPage
            accounts={accounts}
            notebooks={notebooks}
            presets={presets}
            runtimes={runtimes}
            conversations={conversations}
            onRefreshAll={refreshAll}
            onOpenDriveAuth={setDriveAuthRuntime}
          />
        )}

        {activeTab === 'accounts' && (
          <AccountsPage
            accounts={accounts}
            providerMode={authStatus.provider_mode}
            onRefreshAll={refreshAll}
          />
        )}

        {activeTab === 'notebooks' && (
          <NotebooksPage
            accounts={accounts}
            notebooks={notebooks}
            presets={presets}
            savedSecrets={savedSecrets}
            lastConfigs={notebookLastConfigs}
            initialNotebookId={inspectNotebookId}
            onClearInitialNotebook={() => setInspectNotebookId(null)}
            onRefreshAll={refreshAll}
            onNavigate={setActiveTab}
          />
        )}

        {activeTab === 'runtimes' && (
          <RuntimesPage
            runtimes={runtimes}
            notebooks={notebooks}
            onRefreshAll={refreshAll}
            onOpenDriveAuth={setDriveAuthRuntime}
          />
        )}

        {activeTab === 'cloudflare' && <CloudflarePage onNavigate={setActiveTab} />}

        {activeTab === 'settings' && (
          <SettingsVaultPage secrets={savedSecrets} onRefreshAll={refreshAll} />
        )}
      </Layout>

      <DriveAuthModal
        runtime={driveAuthRuntime}
        providerMode={authStatus.provider_mode}
        onClose={() => setDriveAuthRuntime(null)}
        onSuccess={() => void refreshAll()}
      />
    </>
  );
};

export default App;
