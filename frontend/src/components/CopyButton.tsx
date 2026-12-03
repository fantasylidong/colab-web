import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { copyToClipboard } from '../lib/format';
import { useToast } from './Toast';

interface CopyButtonProps {
  text: string;
  label?: string;
  toastMessage?: string;
  className?: string;
  size?: 'xs' | 'sm';
}

export const CopyButton: React.FC<CopyButtonProps> = ({
  text,
  label,
  toastMessage = '已复制到剪贴板',
  className = '',
  size = 'xs',
}) => {
  const [copied, setCopied] = useState(false);
  const toast = useToast();

  const handleCopy = async () => {
    const ok = await copyToClipboard(text);
    if (ok) {
      setCopied(true);
      toast.success(toastMessage);
      window.setTimeout(() => setCopied(false), 1800);
    } else {
      toast.error('复制失败，请手动选中复制');
    }
  };

  const sizeClass =
    size === 'xs' ? 'px-2 py-1 text-xs gap-1' : 'px-2.5 py-1.5 text-xs gap-1.5';

  return (
    <button
      type="button"
      onClick={handleCopy}
      className={`inline-flex items-center rounded-md border border-slate-700/80 bg-slate-800/80 font-medium text-slate-300 transition-colors hover:border-slate-600 hover:bg-slate-700/80 hover:text-white ${sizeClass} ${className}`}
      title="复制"
    >
      {copied ? (
        <Check className="h-3.5 w-3.5 text-emerald-400" />
      ) : (
        <Copy className="h-3.5 w-3.5" />
      )}
      {label && <span>{copied ? '已复制' : label}</span>}
    </button>
  );
};
