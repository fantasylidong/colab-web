import React, { useEffect, useRef, useState } from 'react';
import { ArrowDownToLine, RefreshCw, Terminal, Wifi, WifiOff } from 'lucide-react';
import { api, buildLogsWebSocketUrl } from '../lib/api';

interface LogViewerProps {
  runtimeId: string;
  heightClass?: string;
  onStatusUpdate?: (status: string, driveAuthUrl?: string) => void;
}

export const LogViewer: React.FC<LogViewerProps> = ({
  runtimeId,
  heightClass = 'h-80',
  onStatusUpdate,
}) => {
  const [lines, setLines] = useState<string[]>([]);
  const [wsState, setWsState] = useState<'connecting' | 'connected' | 'polling'>('connecting');
  const [autoScroll, setAutoScroll] = useState(true);
  const [loading, setLoading] = useState(true);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const onStatusRef = useRef(onStatusUpdate);
  onStatusRef.current = onStatusUpdate;
  const lastStatusKeyRef = useRef<string>('');

  const notifyStatusIfChanged = (status?: string, driveAuthUrl?: string) => {
    if (!status) return;
    const key = `${status}|${driveAuthUrl ?? ''}`;
    if (lastStatusKeyRef.current && lastStatusKeyRef.current !== key) {
      onStatusRef.current?.(status, driveAuthUrl);
    }
    lastStatusKeyRef.current = key;
  };

  const fetchSnapshot = async () => {
    try {
      const res = await api.getRuntimeLogs(runtimeId);
      setLines(res.lines ?? []);
      notifyStatusIfChanged(res.status, res.drive_auth_url);
    } catch {
      // ignore transient error
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let pollTimer: number | null = null;

    setLines([]);
    setLoading(true);
    setWsState('connecting');
    lastStatusKeyRef.current = '';

    const startPolling = () => {
      if (!active) return;
      setWsState('polling');
      if (pollTimer !== null) return;
      pollTimer = window.setInterval(() => {
        if (active) {
          void fetchSnapshot();
        }
      }, 2500);
    };

    void fetchSnapshot();

    try {
      const wsUrl = buildLogsWebSocketUrl(runtimeId);
      ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        if (!active) return;
        setWsState('connected');
        if (pollTimer !== null) {
          window.clearInterval(pollTimer);
          pollTimer = null;
        }
      };

      ws.onmessage = (event) => {
        if (!active) return;
        const raw = typeof event.data === 'string' ? event.data : '';
        if (!raw) return;

        try {
          const parsed = JSON.parse(raw) as Record<string, unknown>;
          if (parsed.type === 'ping') {
            return;
          }
          if (typeof parsed.status === 'string') {
            notifyStatusIfChanged(
              parsed.status,
              typeof parsed.drive_auth_url === 'string' ? parsed.drive_auth_url : undefined
            );
          }
          if (Array.isArray(parsed.lines)) {
            const incoming = parsed.lines.map((l) => String(l));
            setLines(incoming);
            setLoading(false);
            return;
          }
          if (typeof parsed.line === 'string') {
            setLines((prev) => {
              if (prev.length > 0 && prev[prev.length - 1] === parsed.line) return prev;
              return [...prev.slice(-1500), parsed.line as string];
            });
            setLoading(false);
            return;
          }
          if (typeof parsed.message === 'string') {
            setLines((prev) => [...prev.slice(-1500), parsed.message as string]);
            setLoading(false);
            return;
          }
        } catch {
          // plain text line
          setLines((prev) => [...prev.slice(-1500), raw]);
          setLoading(false);
        }
      };

      ws.onerror = () => {
        startPolling();
      };

      ws.onclose = () => {
        if (active) {
          startPolling();
        }
      };
    } catch {
      startPolling();
    }

    return () => {
      active = false;
      if (ws && ws.readyState <= WebSocket.OPEN) {
        ws.close();
      }
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
      }
    };
  }, [runtimeId]);

  useEffect(() => {
    if (autoScroll && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [lines, autoScroll]);

  const colorizeLine = (line: string): string => {
    const lower = line.toLowerCase();
    if (lower.includes('error') || lower.includes('traceback') || lower.includes('failed')) {
      return 'text-rose-300';
    }
    if (lower.includes('warn') || lower.includes('drive') || lower.includes('auth')) {
      return 'text-amber-300';
    }
    if (
      lower.includes('running') ||
      lower.includes('ready') ||
      lower.includes('success') ||
      lower.includes('http://') ||
      lower.includes('https://')
    ) {
      return 'text-emerald-300';
    }
    return 'text-slate-300';
  };

  return (
    <div className="overflow-hidden rounded-xl border border-hairline bg-well">
      <div className="flex items-center justify-between border-b border-hairline bg-panel/90 px-3 py-2">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <Terminal className="h-3.5 w-3.5 text-cyan-400" />
          <span className="font-mono text-[11px] text-slate-400">runtime/{runtimeId.slice(0, 8)}</span>
          <span className="text-slate-600">·</span>
          {wsState === 'connected' ? (
            <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400">
              <Wifi className="h-3 w-3" />
              WebSocket 实时流
            </span>
          ) : wsState === 'polling' ? (
            <span className="inline-flex items-center gap-1 text-[11px] text-amber-300">
              <WifiOff className="h-3 w-3" />
              HTTP 轮询模式
            </span>
          ) : (
            <span className="text-[11px] text-slate-400">连接中...</span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setAutoScroll((v) => !v)}
            className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] transition-colors ${
              autoScroll
                ? 'bg-cyan-500/15 text-cyan-300'
                : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
            }`}
          >
            <ArrowDownToLine className="h-3 w-3" />
            自动滚底
          </button>
          <button
            type="button"
            onClick={() => void fetchSnapshot()}
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            title="刷新日志"
          >
            <RefreshCw className="h-3 w-3" />
            刷新
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        className={`${heightClass} overflow-y-auto p-3.5 font-mono text-xs leading-relaxed`}
      >
        {loading && lines.length === 0 ? (
          <p className="text-slate-500">正在加载运行日志...</p>
        ) : lines.length === 0 ? (
          <p className="text-slate-500">暂无日志输出，等待实例产生事件...</p>
        ) : (
          lines.map((line, idx) => (
            <div key={idx} className="flex gap-3 hover:bg-slate-900/60">
              <span className="w-8 shrink-0 select-none text-right text-[11px] text-slate-600">
                {idx + 1}
              </span>
              <span className={`min-w-0 flex-1 whitespace-pre-wrap break-all ${colorizeLine(line)}`}>
                {line}
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
