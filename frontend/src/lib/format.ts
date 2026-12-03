export const GPU_OPTIONS = [
  { value: 'H100', label: 'H100 (80GB · ~18.0 CU/h)' },
  { value: 'G4', label: 'G4 / RTX PRO 6000 (~8.7 CU/h)' },
  { value: 'A100', label: 'A100 (40/80GB · ~10.6 CU/h)' },
  { value: 'L4', label: 'L4 (24GB · ~4.8 CU/h)' },
  { value: 'T4', label: 'T4 (16GB · ~1.9 CU/h)' },
  { value: 'CPU', label: 'CPU (~0.1 CU/h)' },
] as const;

export const TIER_OPTIONS = [
  { value: 'ultra', label: 'Colab Ultra', defaultBudget: 1200 },
  { value: 'pro_plus', label: 'Colab Pro+', defaultBudget: 500 },
  { value: 'pro', label: 'Colab Pro', defaultBudget: 100 },
  { value: 'free', label: 'Free 免费版', defaultBudget: 20 },
] as const;

export const TIER_META: Record<string, { label: string; className: string }> = {
  ultra: {
    label: 'ULTRA',
    className: 'border-violet-500/40 bg-violet-500/15 text-violet-300',
  },
  pro_plus: {
    label: 'PRO+',
    className: 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300',
  },
  pro: {
    label: 'PRO',
    className: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
  },
  free: {
    label: 'FREE',
    className: 'border-slate-600/60 bg-slate-800 text-slate-300',
  },
};

export const SERVICE_TYPE_META: Record<string, { label: string; className: string }> = {
  comfyui: {
    label: 'ComfyUI',
    className: 'border-fuchsia-500/35 bg-fuchsia-500/10 text-fuchsia-300',
  },
  vllm: {
    label: 'vLLM',
    className: 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300',
  },
  llamacpp: {
    label: 'LlamaCPP',
    className: 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300',
  },
  ollama: {
    label: 'Ollama',
    className: 'border-sky-500/35 bg-sky-500/10 text-sky-300',
  },
  speaches: {
    label: 'Speaches',
    className: 'border-amber-500/35 bg-amber-500/10 text-amber-300',
  },
  infinity: {
    label: 'Infinity',
    className: 'border-violet-500/35 bg-violet-500/10 text-violet-300',
  },
  xinference: {
    label: 'Xinference',
    className: 'border-rose-500/35 bg-rose-500/10 text-rose-300',
  },
  generic: {
    label: 'Generic',
    className: 'border-slate-600/60 bg-slate-800/80 text-slate-300',
  },
};

/** Display names for notebook capabilities, in the order they should be listed. */
export const CAPABILITY_LABELS: Record<string, string> = {
  chat: '对话',
  vision: '看图',
  tools: '工具调用',
  completions: '补全',
  anthropic: 'Anthropic',
  responses: 'Responses',
  embeddings: '向量',
  rerank: '重排',
  stt: '语音转文字',
  tts: '文字转语音',
  image: '生图',
  video: '视频',
};

export function sortCapabilities(capabilities: string[] | undefined): string[] {
  const order = Object.keys(CAPABILITY_LABELS);
  return [...(capabilities ?? [])].sort((a, b) => {
    const ia = order.indexOf(a);
    const ib = order.indexOf(b);
    return (ia === -1 ? order.length : ia) - (ib === -1 ? order.length : ib);
  });
}

export const ACTIVE_RUNTIME_STATUSES = new Set([
  'running',
  'provisioning',
  'queuing_gpu',
  'waiting_drive_auth',
  'launching_notebook',
  'starting',
  'booting',
]);

export function isRuntimeActive(status: string): boolean {
  return ACTIVE_RUNTIME_STATUSES.has(status.toLowerCase());
}

export function formatCu(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '0.0';
  }
  if (value < 10) return value.toFixed(2);
  return value.toFixed(1);
}

export function parseUtcDate(iso: string | null | undefined): Date | null {
  if (!iso) return null;
  const normalized =
    /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/.test(iso) && !/([zZ]|[+-]\d{2}:?\d{2})$/.test(iso)
      ? `${iso.replace(' ', 'T')}Z`
      : iso;
  const date = new Date(normalized);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = parseUtcDate(iso);
  if (!date) return iso;
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });
}

export function formatRelativeTime(iso: string | null | undefined): string {
  if (!iso) return '从未';
  const date = parseUtcDate(iso);
  if (!date) return iso;
  const diffSec = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000));
  if (diffSec < 10) return '刚刚';
  if (diffSec < 60) return `${diffSec} 秒前`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin} 分钟前`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr} 小时前`;
  const diffDay = Math.floor(diffHr / 24);
  return `${diffDay} 天前`;
}

export function formatDurationSince(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = parseUtcDate(iso);
  if (!date) return '—';
  const sec = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through
  }
  try {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.style.position = 'fixed';
    textarea.style.left = '-9999px';
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

export function getOrigin(): string {
  return window.location.origin;
}
