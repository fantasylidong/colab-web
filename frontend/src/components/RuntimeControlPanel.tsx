import React, { useEffect, useState } from 'react';
import {
  Clapperboard,
  Code2,
  ExternalLink,
  Loader2,
  Play,
  RefreshCw,
  Square,
  Zap,
} from 'lucide-react';
import { api } from '../lib/api';
import type {
  ComfyJobResultResponse,
  ComfyQueueStatusResponse,
  ComfyWorkflowInfo,
  NotebookInfo,
  RuntimeExecResponse,
  RuntimeResponse,
} from '../types/api';
import { useToast } from './Toast';

interface RuntimeControlPanelProps {
  runtime: RuntimeResponse;
  notebook?: NotebookInfo;
}

type PanelTab = 'actions' | 'code' | 'comfyui';

export const RuntimeControlPanel: React.FC<RuntimeControlPanelProps> = ({
  runtime,
  notebook,
}) => {
  const toast = useToast();
  const isComfy = runtime.service_type === 'comfyui';
  const actions = notebook?.actions ?? [];

  const [tab, setTab] = useState<PanelTab>(
    isComfy ? 'comfyui' : actions.length > 0 ? 'actions' : 'code'
  );

  // Action execution
  const [actionParamsText, setActionParamsText] = useState('{}');
  const [runningAction, setRunningAction] = useState<string | null>(null);
  const [execResult, setExecResult] = useState<RuntimeExecResponse | null>(null);

  // Ad-hoc code execution
  const [codeText, setCodeText] = useState('import torch; print("CUDA:", torch.cuda.is_available())');
  const [runningCode, setRunningCode] = useState(false);

  // ComfyUI bridge state
  const [workflows, setWorkflows] = useState<ComfyWorkflowInfo[]>([]);
  const [queueStatus, setQueueStatus] = useState<ComfyQueueStatusResponse | null>(null);
  const [loadingComfy, setLoadingComfy] = useState(false);
  const [selectedWorkflow, setSelectedWorkflow] = useState('');
  const [positivePrompt, setPositivePrompt] = useState('');
  const [negativePrompt, setNegativePrompt] = useState('blurry, lowres, watermark');
  const [seed, setSeed] = useState('');
  const [steps, setSteps] = useState('');
  const [submittingComfy, setSubmittingComfy] = useState(false);
  const [jobResult, setJobResult] = useState<ComfyJobResultResponse | null>(null);

  const loadComfyData = async () => {
    if (!isComfy) return;
    setLoadingComfy(true);
    try {
      const [wfs, q] = await Promise.all([
        api.listComfyWorkflows(runtime.id),
        api.getComfyQueue(runtime.id),
      ]);
      setWorkflows(wfs);
      setQueueStatus(q);
      if (!selectedWorkflow && wfs.length > 0) {
        setSelectedWorkflow(wfs[0].name);
      }
    } catch (err) {
      toast.error('获取 ComfyUI 状态失败', err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingComfy(false);
    }
  };

  useEffect(() => {
    if (isComfy && tab === 'comfyui' && workflows.length === 0) {
      void loadComfyData();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isComfy, tab, runtime.id]);

  const handleRunAction = async (actionName: string) => {
    let parsedParams: Record<string, unknown> = {};
    if (actionParamsText.trim()) {
      try {
        parsedParams = JSON.parse(actionParamsText) as Record<string, unknown>;
      } catch {
        toast.error('参数覆盖 JSON 格式不合法');
        return;
      }
    }
    setRunningAction(actionName);
    try {
      const res = await api.execRuntimeAction(runtime.id, actionName, parsedParams);
      setExecResult(res);
      if (res.ok) {
        toast.success(`动作 ${actionName} 执行完成`);
      } else {
        toast.warning(`动作 ${actionName} 返回非零退出码 (${res.exit_code})`);
      }
    } catch (err) {
      toast.error('执行动作失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRunningAction(null);
    }
  };

  const handleRunCode = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!codeText.trim()) return;
    setRunningCode(true);
    try {
      const res = await api.execRuntimeCode(runtime.id, codeText);
      setExecResult(res);
      toast.success(res.ok ? '远端代码执行完成' : `执行退出码 ${res.exit_code}`);
    } catch (err) {
      toast.error('执行代码失败', err instanceof Error ? err.message : String(err));
    } finally {
      setRunningCode(false);
    }
  };

  const handleQueueComfy = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmittingComfy(true);
    try {
      const queued = await api.queueComfyWorkflow(runtime.id, {
        workflow_name: selectedWorkflow || undefined,
        positive_prompt: positivePrompt.trim() || undefined,
        negative_prompt: negativePrompt.trim() || undefined,
        seed: seed.trim() ? parseInt(seed, 10) : undefined,
        steps: steps.trim() ? parseInt(steps, 10) : undefined,
      });
      toast.success(`已提交 ComfyUI 任务`, `prompt_id: ${queued.prompt_id}`);
      const res = await api.getComfyJobResult(runtime.id, queued.prompt_id);
      setJobResult(res);
    } catch (err) {
      toast.error('提交 ComfyUI 失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingComfy(false);
    }
  };

  const handleInterruptComfy = async () => {
    try {
      await api.interruptComfy(runtime.id);
      toast.info('已向 ComfyUI 发送中断信号');
      await loadComfyData();
    } catch (err) {
      toast.error('中断失败', err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="border-t border-hairline bg-panel/70 p-4 space-y-4">
      {/* Sub-tabs */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-lg border border-hairline bg-well p-1 text-xs">
          {isComfy && (
            <button
              type="button"
              onClick={() => setTab('comfyui')}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium ${
                tab === 'comfyui'
                  ? 'bg-emerald-500/15 text-emerald-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Clapperboard className="h-3.5 w-3.5" />
              ComfyUI 工作流桥接
            </button>
          )}
          <button
            type="button"
            onClick={() => setTab('actions')}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium ${
              tab === 'actions'
                ? 'bg-cyan-500/15 text-cyan-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Zap className="h-3.5 w-3.5" />
            快捷语义动作 ({actions.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('code')}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium ${
              tab === 'code'
                ? 'bg-violet-500/15 text-violet-200'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Code2 className="h-3.5 w-3.5" />
            远程代码执行
          </button>
        </div>

        <span className="font-mono text-[11px] text-slate-500">
          同能力已暴露至 /mcp 供 AI Agent 调用
        </span>
      </div>

      {/* TAB: Semantic Actions */}
      {tab === 'actions' && (
        <div className="space-y-3">
          {actions.length === 0 ? (
            <p className="text-xs text-slate-500">
              当前笔记未在 manifests.yaml 配置快捷动作，可切换到「远程代码执行」直接运行 Python。
            </p>
          ) : (
            <>
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                {actions.map((act) => (
                  <div
                    key={act.name}
                    className="flex items-start justify-between gap-3 rounded-xl border border-hairline bg-well/80 p-3"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-semibold text-slate-100">{act.label}</span>
                        <code className="rounded bg-panel px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                          {act.name}
                        </code>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-400">{act.description}</p>
                      <p className="mt-1 font-mono text-[10px] text-slate-500">
                        Cells: [{act.cells.join(', ')}]
                        {act.exposed_params.length > 0
                          ? ` · 可覆写: ${act.exposed_params.slice(0, 4).join(', ')}`
                          : ''}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={runningAction !== null}
                      onClick={() => void handleRunAction(act.name)}
                      className="btn-cyan shrink-0 px-2.5 py-1.5 text-xs"
                    >
                      {runningAction === act.name ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      执行
                    </button>
                  </div>
                ))}
              </div>

              <div>
                <label className="field-label">动作参数覆写 JSON（可选）</label>
                <input
                  type="text"
                  value={actionParamsText}
                  onChange={(e) => setActionParamsText(e.target.value)}
                  placeholder='例如：{"HF_REPO_ID": "owner/repo", "HF_FILE_PATH": "lora.safetensors"}'
                  className="console-input font-mono text-xs"
                />
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB: Remote Python Execution */}
      {tab === 'code' && (
        <form onSubmit={(e) => void handleRunCode(e)} className="space-y-2.5">
          <textarea
            rows={4}
            value={codeText}
            onChange={(e) => setCodeText(e.target.value)}
            placeholder="输入要在该 Colab VM 中执行的 Python 代码..."
            className="console-input font-mono text-xs"
          />
          <div className="flex justify-end">
            <button type="submit" disabled={runningCode} className="btn-primary text-xs">
              {runningCode ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              在远端 Colab 执行
            </button>
          </div>
        </form>
      )}

      {/* TAB: ComfyUI Workflow Bridge */}
      {tab === 'comfyui' && isComfy && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-hairline bg-well/80 px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-300">
              <span>队列运行中: {queueStatus?.queue_running ?? 0}</span>
              <span>排队中: {queueStatus?.queue_pending ?? 0}</span>
              {queueStatus?.gpu_name && <span className="text-emerald-300">{queueStatus.gpu_name}</span>}
              {queueStatus?.vram_free_mb != null && (
                <span>剩余显存 {queueStatus.vram_free_mb} MB</span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={loadingComfy}
                onClick={() => void loadComfyData()}
                className="btn-secondary px-2 py-1 text-[11px]"
              >
                <RefreshCw className={`h-3 w-3 ${loadingComfy ? 'animate-spin' : ''}`} />
                刷新
              </button>
              <button
                type="button"
                onClick={() => void handleInterruptComfy()}
                className="btn-danger px-2 py-1 text-[11px]"
              >
                <Square className="h-3 w-3" />
                中断当前生成
              </button>
            </div>
          </div>

          <form onSubmit={(e) => void handleQueueComfy(e)} className="space-y-3">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div>
                <label className="field-label">选择同步工作流 (.json)</label>
                <select
                  value={selectedWorkflow}
                  onChange={(e) => setSelectedWorkflow(e.target.value)}
                  className="console-select font-mono text-xs"
                >
                  {workflows.length === 0 ? (
                    <option value="">默认内置示例图</option>
                  ) : (
                    workflows.map((wf) => (
                      <option key={wf.name} value={wf.name}>
                        {wf.name}
                      </option>
                    ))
                  )}
                </select>
              </div>
              <div>
                <label className="field-label">Seed（可选）</label>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value)}
                  placeholder="留空保持工作流默认"
                  className="console-input font-mono text-xs"
                />
              </div>
              <div>
                <label className="field-label">Steps（可选）</label>
                <input
                  type="number"
                  value={steps}
                  onChange={(e) => setSteps(e.target.value)}
                  placeholder="留空保持默认"
                  className="console-input font-mono text-xs"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div>
                <label className="field-label">正向提示词（自动覆写 Positive 节点）</label>
                <textarea
                  rows={2}
                  value={positivePrompt}
                  onChange={(e) => setPositivePrompt(e.target.value)}
                  placeholder="输入画面与镜头描述..."
                  className="console-input text-xs"
                />
              </div>
              <div>
                <label className="field-label">反向提示词（自动覆写 Negative 节点）</label>
                <textarea
                  rows={2}
                  value={negativePrompt}
                  onChange={(e) => setNegativePrompt(e.target.value)}
                  className="console-input text-xs"
                />
              </div>
            </div>

            <div className="flex justify-end">
              <button type="submit" disabled={submittingComfy} className="btn-primary text-xs">
                {submittingComfy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Clapperboard className="h-3.5 w-3.5" />
                )}
                自动改参并提交 ComfyUI 队列
              </button>
            </div>
          </form>

          {jobResult && (
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs">
              <div className="flex items-center justify-between gap-2 font-mono">
                <span className="text-emerald-200">
                  Prompt: {jobResult.prompt_id} · 状态: {jobResult.status}
                </span>
                <button
                  type="button"
                  onClick={async () => {
                    const updated = await api.getComfyJobResult(runtime.id, jobResult.prompt_id);
                    setJobResult(updated);
                  }}
                  className="text-cyan-300 hover:text-cyan-200"
                >
                  刷新结果
                </button>
              </div>
              {jobResult.outputs.length > 0 && (
                <div className="mt-2 space-y-1">
                  {jobResult.outputs.map((out, idx) => (
                    <div key={idx} className="flex items-center justify-between gap-2 font-mono text-[11px]">
                      <span className="text-slate-200">
                        [{out.kind}] {out.filename}
                      </span>
                      <a
                        href={out.view_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-cyan-300 hover:text-cyan-200"
                      >
                        查看 / 下载
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Execution Output Box */}
      {execResult && (tab === 'actions' || tab === 'code') && (
        <div className="rounded-xl border border-hairline bg-well p-3">
          <div className="mb-1.5 flex items-center justify-between text-[11px] font-mono">
            <span className={execResult.ok ? 'text-emerald-300' : 'text-rose-300'}>
              {execResult.action ? `Action: ${execResult.action}` : 'Remote Exec'} · exit=
              {execResult.exit_code}
            </span>
            <button
              type="button"
              onClick={() => setExecResult(null)}
              className="text-slate-500 hover:text-slate-300"
            >
              清空输出
            </button>
          </div>
          <pre className="max-h-48 overflow-auto font-mono text-[11px] leading-relaxed text-slate-200">
            {execResult.output || '(无输出)'}
          </pre>
        </div>
      )}
    </div>
  );
};
