import React, { useCallback, useEffect, useState } from 'react';
import { Bot, Eye, KeyRound, Loader2, Plus, Trash2, Wrench } from 'lucide-react';
import { api } from '../lib/api';
import { formatDateTime, getOrigin } from '../lib/format';
import type { AgentApiKeyResponse, McpToolsListResponse } from '../types/api';
import { CopyButton } from './CopyButton';
import { StatusBadge } from './StatusBadge';
import { useToast } from './Toast';

const SCOPE_OPTIONS = [
  { id: 'read', label: 'read（只读状态/日志）' },
  { id: 'control', label: 'control（开关机/语义动作/对话）' },
  { id: 'exec', label: 'exec（远程执行代码/单 Cell）' },
  { id: 'comfyui', label: 'comfyui（工作流改参/队列出片）' },
];

export const McpAccessPanel: React.FC = () => {
  const toast = useToast();
  const [keys, setKeys] = useState<AgentApiKeyResponse[]>([]);
  const [toolsInfo, setToolsInfo] = useState<McpToolsListResponse | null>(null);
  const [loading, setLoading] = useState(true);

  const [newName, setNewName] = useState('');
  const [selectedScopes, setSelectedScopes] = useState<string[]>([
    'read',
    'control',
    'exec',
    'comfyui',
  ]);
  const [creating, setCreating] = useState(false);
  const [revealedKey, setRevealedKey] = useState<{ name: string; plain_key: string } | null>(null);
  const [revealingId, setRevealingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [k, t] = await Promise.all([api.listAgentKeys(), api.listMcpTools()]);
      setKeys(k);
      setToolsInfo(t);
    } catch (err) {
      toast.error('加载 MCP 配置失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [toast]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const name = newName.trim() || `Agent-${new Date().toLocaleDateString('zh-CN')}`;
    if (selectedScopes.length === 0) {
      toast.warning('请至少勾选一个权限 Scope');
      return;
    }
    setCreating(true);
    try {
      const created = await api.createAgentKey({ name, scopes: selectedScopes });
      if (created.plain_key) {
        setRevealedKey({ name: created.name, plain_key: created.plain_key });
      }
      setNewName('');
      toast.success(`已签发 Agent 控制密钥「${created.name}」`, '已自动填入下方 MCP 配置片段');
      await loadData();
    } catch (err) {
      toast.error('创建 Agent Key 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleReveal = async (key: AgentApiKeyResponse) => {
    setRevealingId(key.id);
    try {
      const res = await api.revealAgentKey(key.id);
      setRevealedKey({ name: res.name, plain_key: res.plain_key });
      toast.success(`已解密「${key.name}」`, '已同步更新下方 MCP 配置片段');
    } catch (err) {
      toast.error('查看密钥失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRevealingId(null);
    }
  };

  const handleDelete = async (key: AgentApiKeyResponse) => {
    if (!window.confirm(`确定吊销 Agent 控制密钥「${key.name}」吗？`)) return;
    setDeletingId(key.id);
    try {
      await api.deleteAgentKey(key.id);
      if (revealedKey?.name === key.name) setRevealedKey(null);
      toast.success(`已吊销密钥「${key.name}」`);
      await loadData();
    } catch (err) {
      toast.error('吊销失败', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingId(null);
    }
  };

  const origin = getOrigin();
  const tokenPlaceholder = revealedKey?.plain_key || 'cwa_your_agent_control_key';

  const mcpJsonConfig = JSON.stringify(
    {
      mcpServers: {
        'colab-web': {
          url: `${origin}/mcp`,
          headers: {
            Authorization: `Bearer ${tokenPlaceholder}`,
          },
        },
      },
    },
    null,
    2
  );

  const claudeCodeCmd = `claude mcp add --transport http colab-web ${origin}/mcp --header "Authorization: Bearer ${tokenPlaceholder}"`;

  if (loading) {
    return (
      <div className="flex items-center justify-center py-12 text-xs text-slate-400">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-cyan-400" />
        加载 AI / MCP 控制面信息...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Revealed key callout */}
      {revealedKey && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4">
          <div className="flex items-center justify-between gap-2">
            <p className="text-sm font-semibold text-emerald-200">
              Agent 控制密钥（{revealedKey.name}）— 已自动填充至下方 MCP 配置
            </p>
            <button
              type="button"
              onClick={() => setRevealedKey(null)}
              className="text-xs text-emerald-300/70 hover:text-emerald-200"
            >
              收起
            </button>
          </div>
          <div className="mt-2.5 flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-well p-2.5">
            <code className="min-w-0 flex-1 break-all font-mono text-xs text-emerald-300">
              {revealedKey.plain_key}
            </code>
            <CopyButton text={revealedKey.plain_key} label="复制密钥" toastMessage="Agent Key 已复制" />
          </div>
        </div>
      )}

      {/* Create Agent Control Key */}
      <form onSubmit={(e) => void handleCreate(e)} className="console-card space-y-4 p-5">
        <div className="flex items-center gap-2.5 border-b border-hairline pb-3">
          <Bot className="h-5 w-5 text-cyan-400" />
          <div>
            <h4 className="text-sm font-semibold text-slate-100">
              内置 MCP Server（<code className="font-mono text-cyan-300">{origin}/mcp</code>）与 Agent 控制密钥
            </h4>
            <p className="text-xs text-slate-400">
              签发 <code className="font-mono text-cyan-300">cwa_...</code> 控制密钥后，Antigravity / Claude Code / Cursor 可直接操控多账户拉起笔记、执行运维动作、提交 ComfyUI 生视频并自动停机。
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="field-label">密钥名称</label>
            <input
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="例如：Antigravity-Main / Claude-Code"
              className="console-input"
            />
          </div>
          <div>
            <label className="field-label">授权权限 Scopes</label>
            <div className="flex flex-wrap gap-2 pt-1">
              {SCOPE_OPTIONS.map((opt) => {
                const checked = selectedScopes.includes(opt.id);
                return (
                  <label
                    key={opt.id}
                    className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] ${
                      checked
                        ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200'
                        : 'border-hairline bg-well text-slate-400'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(e) =>
                        setSelectedScopes((prev) =>
                          e.target.checked
                            ? [...prev, opt.id]
                            : prev.filter((s) => s !== opt.id)
                        )
                      }
                      className="h-3 w-3 rounded border-slate-600 bg-slate-900 text-cyan-500"
                    />
                    <span>{opt.label}</span>
                  </label>
                );
              })}
            </div>
          </div>
        </div>

        <div className="flex justify-end">
          <button type="submit" disabled={creating} className="btn-primary text-xs">
            {creating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
            生成 cwa_ Agent 控制密钥
          </button>
        </div>
      </form>

      {/* Issued Agent Keys */}
      <div className="console-card overflow-hidden">
        <div className="border-b border-hairline bg-panel/80 px-5 py-3 text-xs font-semibold text-slate-200">
          已签发的 Agent 控制密钥 ({keys.length})
        </div>
        {keys.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-500">
            暂未签发 Agent 控制密钥，点击上方「生成 cwa_ Agent 控制密钥」即可接入外部 AI。
          </div>
        ) : (
          <div className="divide-y divide-hairline">
            {keys.map((k) => (
              <div
                key={k.id}
                className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-xs"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <KeyRound className="h-3.5 w-3.5 text-cyan-400" />
                    <span className="font-medium text-slate-100">{k.name}</span>
                    <code className="rounded bg-well px-1.5 py-0.5 font-mono text-[11px] text-cyan-300">
                      {k.key_prefix}••••••••
                    </code>
                    <StatusBadge status={k.is_active ? 'active' : 'inactive'} size="xs" />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
                    {k.scopes.map((sc) => (
                      <span
                        key={sc}
                        className="rounded border border-hairline bg-well px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                      >
                        {sc}
                      </span>
                    ))}
                    <span>· 创建于 {formatDateTime(k.created_at)}</span>
                    <span>· 最近调用 {k.last_used_at ? formatDateTime(k.last_used_at) : '未使用'}</span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {k.can_reveal && (
                    <button
                      type="button"
                      disabled={revealingId === k.id}
                      onClick={() => void handleReveal(k)}
                      className="btn-secondary px-2.5 py-1 text-xs"
                    >
                      {revealingId === k.id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Eye className="h-3.5 w-3.5 text-cyan-300" />
                      )}
                      查看密钥
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={deletingId === k.id}
                    onClick={() => void handleDelete(k)}
                    className="btn-danger px-2.5 py-1 text-xs"
                  >
                    {deletingId === k.id ? (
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

      {/* Ready-to-copy MCP Client Configs */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="console-card p-4">
          <div className="mb-2.5 flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-slate-200">
              Antigravity / Cursor / Cline MCP 配置 (JSON)
            </span>
            <CopyButton text={mcpJsonConfig} label="复制 JSON" toastMessage="MCP JSON 配置已复制" />
          </div>
          <pre className="overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-slate-200">
            {mcpJsonConfig}
          </pre>
        </div>

        <div className="console-card flex flex-col justify-between p-4">
          <div>
            <div className="mb-2.5 flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-200">
                Claude Code 一行接入命令
              </span>
              <CopyButton text={claudeCodeCmd} label="复制命令" toastMessage="Claude Code 命令已复制" />
            </div>
            <pre className="overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-emerald-300">
              {claudeCodeCmd}
            </pre>
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-slate-400">
            仓库根目录同时提供 <code className="font-mono text-slate-200">SKILL.md</code>，即使客户端不支持 MCP 也可直接读取 Skill 使用相同密钥调用 REST 控制接口。
          </p>
        </div>
      </div>

      {/* Built-in MCP Tools Catalog */}
      {toolsInfo && (
        <div className="console-card overflow-hidden">
          <div className="flex items-center justify-between border-b border-hairline bg-panel/80 px-5 py-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <Wrench className="h-4 w-4 text-emerald-400" />
              内置 MCP 工具清单 ({toolsInfo.tools.length})
            </div>
            <span className="font-mono text-[11px] text-slate-500">
              {toolsInfo.server.name} v{toolsInfo.server.version} · {toolsInfo.protocol_version}
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 p-4 md:grid-cols-2">
            {toolsInfo.tools.map((tool) => (
              <div
                key={tool.name}
                className="rounded-lg border border-hairline bg-well/70 px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <code className="font-mono text-xs font-semibold text-cyan-300">{tool.name}</code>
                  <span className="rounded border border-hairline bg-panel px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                    {tool.scope}
                  </span>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                  {tool.description}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
