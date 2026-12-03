import React, { useState } from 'react';
import { Cpu, KeyRound, Loader2, Lock, ShieldCheck, User } from 'lucide-react';
import { api, setToken } from '../lib/api';
import type { AuthStatusResponse } from '../types/api';
import { useToast } from '../components/Toast';

interface AuthScreenProps {
  authStatus: AuthStatusResponse;
  onAuthenticated: (username: string) => void;
}

export const AuthScreen: React.FC<AuthScreenProps> = ({ authStatus, onAuthenticated }) => {
  const isSetup = authStatus.needs_setup;
  const [username, setUsername] = useState(isSetup ? 'admin' : '');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const toast = useToast();

  const isMock = authStatus.provider_mode === 'mock';

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg('');

    const trimmedUser = username.trim();
    if (trimmedUser.length < 3) {
      setErrorMsg('管理员用户名至少需要 3 个字符');
      return;
    }
    if (password.length < (isSetup ? 6 : 1)) {
      setErrorMsg(isSetup ? '管理员密码至少需要 6 个字符' : '请输入密码');
      return;
    }
    if (isSetup && password !== confirmPassword) {
      setErrorMsg('两次输入的密码不一致');
      return;
    }

    setSubmitting(true);
    try {
      const res = isSetup
        ? await api.authSetup({ username: trimmedUser, password })
        : await api.authLogin({ username: trimmedUser, password });

      setToken(res.access_token);
      toast.success(isSetup ? '管理员账户初始化完成' : '登录成功', `欢迎回来，${res.username}`);
      onAuthenticated(res.username);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '认证失败，请检查凭据';
      setErrorMsg(msg);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-canvas px-4 py-10">
      {/* Subtle ambient engineering grid & top glow */}
      <div className="pointer-events-none absolute inset-0 bg-grid-pattern opacity-40" />
      <div
        className="pointer-events-none absolute -top-40 left-1/2 h-96 w-[640px] -translate-x-1/2 rounded-full opacity-25 blur-3xl"
        style={{
          background:
            'radial-gradient(circle, rgba(6,182,212,0.45) 0%, rgba(16,185,129,0.22) 45%, transparent 72%)',
        }}
      />

      <div className="relative z-10 w-full max-w-md">
        {/* Brand header */}
        <div className="mb-6 flex flex-col items-center text-center">
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-500/35 bg-gradient-to-br from-cyan-500/20 via-emerald-500/15 to-slate-900 shadow-glow">
            <Cpu className="h-6 w-6 text-cyan-300" />
          </div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-slate-50">Colab Web</h1>
            <span
              className={`rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${
                isMock
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
              }`}
            >
              {isMock ? 'MOCK 模拟' : 'REAL CLI'}
            </span>
          </div>
          <p className="mt-1.5 text-xs text-slate-400">
            多账户 Google Colab GPU 编排与 OpenAI / Anthropic 统一网关控制面
          </p>
        </div>

        {/* Auth card */}
        <div className="console-card overflow-hidden">
          <div className="border-b border-hairline bg-panel/80 px-6 py-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              {isSetup ? (
                <>
                  <ShieldCheck className="h-4 w-4 text-emerald-400" />
                  首次启动 · 初始化管理员账户
                </>
              ) : (
                <>
                  <KeyRound className="h-4 w-4 text-cyan-400" />
                  登录控制面控制台
                </>
              )}
            </div>
            <p className="mt-1 text-xs text-slate-400">
              {isSetup
                ? '所有 Colab OAuth 凭证与 Cloudflare Token 将由本地 Master Key 加密存储。'
                : '请输入管理员凭据以管理多账户算力池、对话路由与隧道域名。'}
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4 p-6">
            {errorMsg && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
                {errorMsg}
              </div>
            )}

            <div>
              <label className="field-label" htmlFor="auth-username">
                管理员用户名
              </label>
              <div className="relative">
                <User className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  id="auth-username"
                  type="text"
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="admin"
                  className="console-input pl-9"
                  autoFocus
                />
              </div>
            </div>

            <div>
              <label className="field-label" htmlFor="auth-password">
                密码
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  id="auth-password"
                  type="password"
                  autoComplete={isSetup ? 'new-password' : 'current-password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={isSetup ? '至少 6 位字符' : '请输入管理员密码'}
                  className="console-input pl-9"
                />
              </div>
            </div>

            {isSetup && (
              <div>
                <label className="field-label" htmlFor="auth-confirm-password">
                  确认密码
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                  <input
                    id="auth-confirm-password"
                    type="password"
                    autoComplete="new-password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="再次输入管理员密码"
                    className="console-input pl-9"
                  />
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className={`mt-2 w-full py-2.5 ${isSetup ? 'btn-primary' : 'btn-cyan'}`}
            >
              {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
              {isSetup ? '完成初始化并进入控制台' : '登录控制台'}
            </button>
          </form>
        </div>

        <p className="mt-4 text-center font-mono text-[11px] text-slate-500">
          JWT Bearer · Fernet Encrypted Vault · Local Control Plane
        </p>
      </div>
    </div>
  );
};
