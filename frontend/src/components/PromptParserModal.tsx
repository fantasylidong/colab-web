import React, { useState } from 'react';
import { FileText, Loader2, Rocket, Sparkles, Trash2 } from 'lucide-react';
import { api } from '../lib/api';
import type { ParsedPromptShot, StudioTaskCreateRequest } from '../types/api';
import { Modal } from './Modal';
import { useToast } from './Toast';

interface PromptParserModalProps {
  open: boolean;
  onClose: () => void;
  workflowSlug: string;
  options?: Partial<StudioTaskCreateRequest>;
  projectId: string | null;
  runtimeId: string | null;
  accountId: string;
  onBatchSubmitted: () => Promise<void>;
}

const SAMPLE_STORYBOARD = `### 镜头 1 · 雨夜霓虹街道航拍
正向: cinematic cyberpunk alley in heavy rain, glowing neon kanji signs, wet asphalt reflections, 24fps film grain <lora:minimax_h3_fl2v_turbo:1.0>
负向: blurry, lowres, watermark, deformed
Size: 1280x736, Steps: 8, CFG: 5.0, Frames: 124

### 镜头 2 · 主角回头特写
正向: close-up portrait of a cyber detective turning back under cyan streetlight, rain drops on coat, shallow depth of field
负向: cartoon, bad anatomy, extra fingers
Size: 1280x736, Steps: 8, CFG: 5.0, Seed: 20261203`;

export const PromptParserModal: React.FC<PromptParserModalProps> = ({
  open,
  onClose,
  workflowSlug,
  options,
  projectId,
  runtimeId,
  accountId,
  onBatchSubmitted,
}) => {
  const toast = useToast();
  const [rawText, setRawText] = useState('');
  const [parsing, setParsing] = useState(false);
  const [shots, setShots] = useState<ParsedPromptShot[]>([]);
  const [submitting, setSubmitting] = useState(false);

  const handleParse = async () => {
    if (!rawText.trim()) {
      toast.warning('请粘贴 Markdown 分镜稿或提示词文本');
      return;
    }
    setParsing(true);
    try {
      const res = await api.parseStudioPrompts(rawText, workflowSlug);
      setShots(res.shots);
      if (res.shots.length === 0) {
        toast.warning('未能解析出镜头', res.warnings[0] || '请检查输入文本格式');
      } else {
        toast.success(`已拆解出 ${res.shots.length} 条待生成分镜`);
      }
    } catch (err) {
      toast.error('解析失败', err instanceof Error ? err.message : String(err));
    } finally {
      setParsing(false);
    }
  };

  const handleBatchSubmit = async () => {
    if (shots.length === 0) return;
    setSubmitting(true);
    try {
      const payload: StudioTaskCreateRequest[] = shots.map((s) => ({
        ...options,
        workflow_slug: workflowSlug,
        project_id: projectId,
        runtime_id: runtimeId,
        account_id: accountId || undefined,
        title: s.title,
        prompt: s.prompt,
        negative_prompt: s.negative_prompt,
        width: s.width ?? undefined,
        height: s.height ?? undefined,
        steps: s.steps ?? undefined,
        cfg: s.cfg ?? undefined,
        shift: s.shift ?? undefined,
        seed: s.seed ?? undefined,
        sampler: s.sampler ?? undefined,
        scheduler: s.scheduler ?? undefined,
        frames: s.frames ?? undefined,
        loras: s.loras,
        auto_dispatch: true,
      }));
      await api.createStudioTasksBatch(payload);
      toast.success(`已批量冻结并入队 ${payload.length} 条快照任务`);
      await onBatchSubmitted();
      onClose();
    } catch (err) {
      toast.error('批量提交失败', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="混排分镜 / 提示词批量解析器"
      subtitle="粘贴 LLM 编写的 Markdown 分镜稿、表格、NovelAI / WebUI 参数块，一键拆分为独立快照任务批量入队"
      size="lg"
    >
      <div className="space-y-4">
        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <label className="text-xs font-medium text-slate-300">原始分镜文稿 / 提示词</label>
            <button
              type="button"
              onClick={() => setRawText(SAMPLE_STORYBOARD)}
              className="text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              填入示例分镜稿
            </button>
          </div>
          <textarea
            rows={6}
            value={rawText}
            onChange={(e) => setRawText(e.target.value)}
            placeholder="支持 ### 标题分节、Markdown 表格、正向/负向标记、Steps/CFG/Size/Shift/Seed 参数行及 <lora:name:weight> 标签..."
            className="console-input font-mono text-xs"
          />
          <div className="mt-2 flex justify-end">
            <button
              type="button"
              disabled={parsing}
              onClick={() => void handleParse()}
              className="btn-cyan text-xs"
            >
              {parsing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              智能解析分镜
            </button>
          </div>
        </div>

        {shots.length > 0 && (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-semibold text-slate-200">
                <FileText className="h-4 w-4 text-emerald-400" />
                已拆解镜头 ({shots.length}) — 提交前可逐条微调
              </span>
              <span className="font-mono text-[11px] text-slate-400">
                目标工作流: {workflowSlug}
              </span>
            </div>

            <div className="max-h-72 space-y-2.5 overflow-y-auto pr-1">
              {shots.map((shot, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-hairline bg-well/80 p-3 text-xs space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <input
                      type="text"
                      value={shot.title}
                      onChange={(e) =>
                        setShots((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, title: e.target.value } : item
                          )
                        )
                      }
                      className="console-input py-1 text-xs font-semibold"
                    />
                    <button
                      type="button"
                      onClick={() => setShots((prev) => prev.filter((_, i) => i !== idx))}
                      className="btn-ghost px-2 py-1 text-rose-400 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <textarea
                    rows={2}
                    value={shot.prompt}
                    onChange={(e) =>
                      setShots((prev) =>
                        prev.map((item, i) =>
                          i === idx ? { ...item, prompt: e.target.value } : item
                        )
                      )
                    }
                    className="console-input py-1.5 text-xs"
                  />
                  <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-400">
                    {shot.width && shot.height && (
                      <span className="rounded bg-panel px-1.5 py-0.5 text-cyan-300">
                        {shot.width}×{shot.height}
                      </span>
                    )}
                    {shot.steps != null && <span className="rounded bg-panel px-1.5 py-0.5">Steps {shot.steps}</span>}
                    {shot.cfg != null && <span className="rounded bg-panel px-1.5 py-0.5">CFG {shot.cfg}</span>}
                    {shot.shift != null && <span className="rounded bg-panel px-1.5 py-0.5">Shift {shot.shift}</span>}
                    {shot.frames != null && <span className="rounded bg-panel px-1.5 py-0.5">Frames {shot.frames}</span>}
                    {shot.loras.length > 0 && (
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">
                        LoRA ×{shot.loras.length}
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="flex justify-end gap-2 border-t border-hairline pt-3">
          <button type="button" onClick={onClose} className="btn-secondary text-xs">
            取消
          </button>
          <button
            type="button"
            disabled={shots.length === 0 || submitting}
            onClick={() => void handleBatchSubmit()}
            className="btn-primary text-xs"
          >
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Rocket className="h-4 w-4" />}
            批量入队 ({shots.length} 条快照任务)
          </button>
        </div>
      </div>
    </Modal>
  );
};
