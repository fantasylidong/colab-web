import React from 'react';
import { SlidersHorizontal } from 'lucide-react';
import type { NotebookParamField } from '../types/api';

interface ParamFieldsEditorProps {
  fields: NotebookParamField[];
  values: Record<string, unknown>;
  onChange: (next: Record<string, unknown>) => void;
  compact?: boolean;
}

export const ParamFieldsEditor: React.FC<ParamFieldsEditorProps> = ({
  fields,
  values,
  onChange,
  compact = false,
}) => {
  if (!fields || fields.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-800 bg-well/60 px-4 py-5 text-center text-xs text-slate-500">
        该笔记未声明可配置的 <code className="font-mono text-slate-400">#@param</code> 参数字段。
      </div>
    );
  }

  // Group fields by section
  const grouped = new Map<string, NotebookParamField[]>();
  for (const field of fields) {
    const key = field.section?.trim() || `Cell #${field.cell_index} 参数`;
    const list = grouped.get(key) ?? [];
    list.push(field);
    grouped.set(key, list);
  }

  const updateField = (name: string, val: unknown) => {
    onChange({
      ...values,
      [name]: val,
    });
  };

  return (
    <div className="space-y-4">
      {Array.from(grouped.entries()).map(([section, items]) => (
        <div
          key={section}
          className="rounded-xl border border-hairline bg-panel/60 p-3.5"
        >
          <div className="mb-3 flex items-center gap-2 border-b border-hairline/70 pb-2">
            <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
            <h4 className="text-xs font-semibold tracking-wide text-slate-200">{section}</h4>
            <span className="ml-auto font-mono text-[11px] text-slate-500">
              {items.length} 项
            </span>
          </div>

          <div className={`grid gap-3 ${compact ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'}`}>
            {items.map((field) => {
              const current =
                values[field.name] !== undefined ? values[field.name] : field.default;

              if (field.param_type === 'boolean') {
                const checked = Boolean(current);
                return (
                  <label
                    key={`${field.cell_index}-${field.name}`}
                    className="flex cursor-pointer items-center justify-between gap-3 rounded-lg border border-hairline bg-well px-3 py-2.5 transition-colors hover:border-slate-700"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs font-medium text-slate-200">
                        {field.name}
                      </div>
                      {field.description && (
                        <div className="mt-0.5 truncate text-[11px] text-slate-500">
                          {field.description}
                        </div>
                      )}
                    </div>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(e) => updateField(field.name, e.target.checked)}
                      className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-emerald-500 focus:ring-emerald-500/30"
                    />
                  </label>
                );
              }

              if (field.choices && field.choices.length > 0) {
                const strVal = current === null || current === undefined ? '' : String(current);
                return (
                  <div key={`${field.cell_index}-${field.name}`}>
                    <label className="field-label flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-slate-200">{field.name}</span>
                      <span className="font-mono text-[10px] text-slate-500">
                        Cell {field.cell_index}
                      </span>
                    </label>
                    <select
                      value={strVal}
                      onChange={(e) => {
                        const raw = e.target.value;
                        const matched = field.choices.find((c) => String(c) === raw);
                        updateField(field.name, matched !== undefined ? matched : raw);
                      }}
                      className="console-select font-mono text-xs"
                    >
                      {!field.choices.some((c) => String(c) === strVal) && strVal !== '' && (
                        <option value={strVal}>{strVal}</option>
                      )}
                      {field.choices.map((choice, idx) => (
                        <option key={idx} value={String(choice)}>
                          {String(choice)}
                        </option>
                      ))}
                    </select>
                  </div>
                );
              }

              if (field.param_type === 'integer' || field.param_type === 'number') {
                return (
                  <div key={`${field.cell_index}-${field.name}`}>
                    <label className="field-label flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-slate-200">{field.name}</span>
                      <span className="font-mono text-[10px] text-slate-500">
                        {field.param_type}
                      </span>
                    </label>
                    <input
                      type="number"
                      step={field.param_type === 'integer' ? 1 : 'any'}
                      value={current === null || current === undefined ? '' : String(current)}
                      onChange={(e) => {
                        const raw = e.target.value;
                        if (raw === '') {
                          updateField(field.name, '');
                          return;
                        }
                        const num =
                          field.param_type === 'integer'
                            ? parseInt(raw, 10)
                            : parseFloat(raw);
                        updateField(field.name, Number.isNaN(num) ? raw : num);
                      }}
                      className="console-input font-mono text-xs"
                    />
                  </div>
                );
              }

              return (
                <div key={`${field.cell_index}-${field.name}`}>
                  <label className="field-label flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-slate-200">{field.name}</span>
                    <span className="font-mono text-[10px] text-slate-500">
                      Cell {field.cell_index}
                    </span>
                  </label>
                  <input
                    type="text"
                    value={current === null || current === undefined ? '' : String(current)}
                    onChange={(e) => updateField(field.name, e.target.value)}
                    className="console-input font-mono text-xs"
                    placeholder={field.description || `默认值: ${String(field.default ?? '')}`}
                  />
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
};
