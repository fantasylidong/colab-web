import React, { createContext, useCallback, useContext, useState } from 'react';
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';

type ToastVariant = 'success' | 'error' | 'info' | 'warning';

interface ToastItem {
  id: number;
  variant: ToastVariant;
  title: string;
  description?: string;
}

interface ToastContextValue {
  pushToast: (toast: Omit<ToastItem, 'id'>) => void;
  success: (title: string, description?: string) => void;
  error: (title: string, description?: string) => void;
  info: (title: string, description?: string) => void;
  warning: (title: string, description?: string) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

let nextId = 1;

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const dismiss = useCallback((id: number) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const pushToast = useCallback(
    (toast: Omit<ToastItem, 'id'>) => {
      const id = nextId++;
      setToasts((prev) => [...prev.slice(-4), { ...toast, id }]);
      window.setTimeout(() => dismiss(id), toast.variant === 'error' ? 5500 : 3600);
    },
    [dismiss]
  );

  const value: ToastContextValue = {
    pushToast,
    success: (title, description) => pushToast({ variant: 'success', title, description }),
    error: (title, description) => pushToast({ variant: 'error', title, description }),
    info: (title, description) => pushToast({ variant: 'info', title, description }),
    warning: (title, description) => pushToast({ variant: 'warning', title, description }),
  };

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed top-16 right-4 z-[100] flex w-full max-w-sm flex-col gap-2.5 px-4 sm:px-0">
        {toasts.map((toast) => {
          const styles: Record<ToastVariant, string> = {
            success: 'border-emerald-500/35 bg-slate-900/95 text-emerald-100',
            error: 'border-rose-500/40 bg-slate-900/95 text-rose-100',
            warning: 'border-amber-500/40 bg-slate-900/95 text-amber-100',
            info: 'border-cyan-500/35 bg-slate-900/95 text-cyan-100',
          };
          const iconMap: Record<ToastVariant, React.ReactNode> = {
            success: <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />,
            error: <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />,
            warning: <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />,
            info: <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />,
          };

          return (
            <div
              key={toast.id}
              className={`pointer-events-auto flex items-start gap-2.5 rounded-xl border px-3.5 py-3 shadow-2xl backdrop-blur-md transition-all ${styles[toast.variant]}`}
            >
              {iconMap[toast.variant]}
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium leading-snug">{toast.title}</p>
                {toast.description && (
                  <p className="mt-0.5 break-words text-xs text-slate-400">{toast.description}</p>
                )}
              </div>
              <button
                type="button"
                onClick={() => dismiss(toast.id)}
                className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
                aria-label="关闭提示"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
};

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error('useToast must be used within ToastProvider');
  }
  return ctx;
}
