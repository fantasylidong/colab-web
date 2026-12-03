import React, { useState } from 'react';
import { ExternalLink, HardDrive, KeyRound, Loader2 } from 'lucide-react';
import { api } from '../lib/api';
import type { RuntimeResponse } from '../types/api';
import { CopyButton } from './CopyButton';
import { Modal } from './Modal';
import { useToast } from './Toast';

interface DriveAuthModalProps {
  runtime: RuntimeResponse | null;
  providerMode: string;
  onClose: () => void;
  onSuccess: (updated: RuntimeResponse) => void;
}

export const DriveAuthModal: React.FC<DriveAuthModalProps> = ({
  runtime,
  providerMode,
  onClose,
  onSuccess,
}) => {
  const [code, setCode] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const toast = useToast();

  if (!runtime) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!code.trim()) {
      toast.warning('请粘贴 Google Drive 授权码');
      return;
    }
    setSubmitting(true);
    try {
      const updated = await api.submitDriveMountCode(runtime.id, { code: code.trim() });
      toast.success('已提交 Google Drive 授权码', '实例正在继续挂载并启动笔记服务');
      setCode('');
      onSuccess(updated);
      onClose();
    } catch (err) {
      toast.error('提交授权码失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Modal
      open={Boolean(runtime)}
      onClose={onClose}
      title="授权挂载 Google Drive"
      subtitle={`实例 ${runtime.session_name} (${runtime.account_name || runtime.account_id}) 正在等待 Drive 挂载授权`}
      size="md"
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-xs leading-relaxed text-amber-100">
          <div className="flex items-center gap-2 font-medium text-amber-200">
            <HardDrive className="h-4 w-4 shrink-0" />
            需要完成一次性远程 Drive 授权
          </div>
          <p className="mt-1.5 text-amber-200/85">
            点击下方链接并在该 Colab 账户对应的浏览器会话中确认权限，复制页面返回的授权码粘贴到下方输入框即可继续拉起服务。
          </p>
          {providerMode === 'mock' && (
            <p className="mt-1.5 rounded bg-amber-500/15 px-2 py-1 font-mono text-[11px] text-amber-100">
              MOCK 模拟模式提示：输入任意不少于 2 字符的授权码（如 mock-drive-code）即可放行！
            </p>
          )}
        </div>

        <div>
          <label className="field-label">第 1 步：打开 Google Drive 授权链接</label>
          {runtime.drive_auth_url ? (
            <div className="flex items-center gap-2 rounded-lg border border-hairline bg-well p-2.5">
              <code className="min-w-0 flex-1 truncate font-mono text-xs text-cyan-300">
                {runtime.drive_auth_url}
              </code>
              <CopyButton text={runtime.drive_auth_url} label="复制链接" />
              <a
                href={runtime.drive_auth_url}
                target="_blank"
                rel="noopener noreferrer"
                className="btn-cyan px-2.5 py-1 text-xs"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                打开授权
              </a>
            </div>
          ) : (
            <p className="rounded-lg border border-hairline bg-well px-3 py-2 text-xs text-slate-400">
              暂未捕获到授权 URL，可在实例日志中查看或稍等片刻刷新。
            </p>
          )}
        </div>

        <div>
          <label className="field-label" htmlFor="drive-auth-code">
            第 2 步：粘贴授权码 (Authorization Code)
          </label>
          <div className="relative">
            <KeyRound className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
            <input
              id="drive-auth-code"
              type="text"
              value={code}
              onChange={(e) => setCode(e.target.value)}
              placeholder={providerMode === 'mock' ? '例如：mock-drive-123' : '4/0A...'}
              className="console-input pl-9 font-mono"
              autoFocus
            />
          </div>
        </div>

        <div className="flex justify-end gap-2 pt-2">
          <button type="button" onClick={onClose} className="btn-secondary">
            取消
          </button>
          <button type="submit" disabled={submitting} className="btn-primary">
            {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
            提交授权并继续启动
          </button>
        </div>
      </form>
    </Modal>
  );
};
