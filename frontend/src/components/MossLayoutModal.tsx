import React, { useMemo, useRef, useState } from 'react';
import { Check, Grid, LayoutTemplate, Plus, Trash2 } from 'lucide-react';
import { Modal } from './Modal';
import { useToast } from './Toast';

export interface MossBox {
  id: string;
  role: 'character' | 'object' | 'text';
  label: string;
  description: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface MossLayoutModalProps {
  open: boolean;
  onClose: () => void;
  canvasWidth: number;
  canvasHeight: number;
  onApply: (compiledJsonPrompt: string, stripTextConflictNegatives: boolean) => void;
}

const snap16 = (v: number) => Math.max(0, Math.round(v / 16) * 16);

function makePresetBoxes(presetId: string, cw: number, ch: number): MossBox[] {
  const s = (ratio: number, dim: number) => Math.max(64, snap16(ratio * dim));
  const p = (ratio: number, dim: number) => snap16(ratio * dim);
  switch (presetId) {
    case 'guochao_poster':
      return [
        { id: 'b1', role: 'text', label: '书法主标题', description: '竖排毛笔狂草大字“山海长明”', x: p(0.06, cw), y: p(0.06, ch), w: s(0.24, cw), h: s(0.56, ch) },
        { id: 'b2', role: 'character', label: '主视觉人物', description: '古风侠客执剑立于云雾松枝之上', x: p(0.32, cw), y: p(0.16, ch), w: s(0.62, cw), h: s(0.76, ch) },
        { id: 'b3', role: 'object', label: '朱红印章', description: '左下角传统篆刻朱砂方印', x: p(0.08, cw), y: p(0.72, ch), w: s(0.16, cw), h: s(0.16, ch) },
      ];
    case 'cinema_key_visual':
      return [
        { id: 'b1', role: 'character', label: '主角半身像', description: '电影级明暗对比侧脸特写，冷暖双色轮廓光', x: p(0.22, cw), y: p(0.1, ch), w: s(0.56, cw), h: s(0.64, ch) },
        { id: 'b2', role: 'text', label: '电影片名', description: '金属拉丝电影片名标题“HORIZON ZERO”', x: p(0.12, cw), y: p(0.76, ch), w: s(0.76, cw), h: s(0.16, ch) },
      ];
    case 'magazine_cover':
      return [
        { id: 'b1', role: 'text', label: '刊头大字', description: '顶部极简无衬线时尚杂志刊头“VOGUE NEO”', x: p(0.08, cw), y: p(0.04, ch), w: s(0.84, cw), h: s(0.16, ch) },
        { id: 'b2', role: 'character', label: '封面模特', description: '赛博潮流机能风穿搭全身封面姿势', x: p(0.18, cw), y: p(0.22, ch), w: s(0.64, cw), h: s(0.74, ch) },
        { id: 'b3', role: 'text', label: '侧栏导语', description: '左侧杂志专题导语与期号排版', x: p(0.05, cw), y: p(0.45, ch), w: s(0.24, cw), h: s(0.28, ch) },
      ];
    case 'burst_three_panel':
      return [
        { id: 'b1', role: 'character', label: '顶格全景', description: '屋顶暴雨对峙宽幅全景分镜', x: p(0.04, cw), y: p(0.04, ch), w: s(0.92, cw), h: s(0.28, ch) },
        { id: 'b2', role: 'character', label: '破框爆裂主格', description: '主角拔刀冲破漫画格边框的动态特写', x: p(0.08, cw), y: p(0.34, ch), w: s(0.84, cw), h: s(0.34, ch) },
        { id: 'b3', role: 'text', label: '底格台词气泡', description: '底部收尾特写与手写漫画台词“到此为止！”', x: p(0.04, cw), y: p(0.7, ch), w: s(0.92, cw), h: s(0.26, ch) },
      ];
    case 'left_tall_four_panel':
      return [
        { id: 'b1', role: 'character', label: '左侧通栏立绘', description: '角色全高张力立绘，贯穿整页高度', x: p(0.04, cw), y: p(0.04, ch), w: s(0.4, cw), h: s(0.92, ch) },
        { id: 'b2', role: 'object', label: '右上细节格', description: '手部紧握怀表的特写镜头', x: p(0.48, cw), y: p(0.04, ch), w: s(0.48, cw), h: s(0.28, ch) },
        { id: 'b3', role: 'character', label: '右中表情格', description: '眼神骤变微表情特写', x: p(0.48, cw), y: p(0.36, ch), w: s(0.48, cw), h: s(0.28, ch) },
        { id: 'b4', role: 'text', label: '右下台词格', description: '爆发动作格配拟声词特效字', x: p(0.48, cw), y: p(0.68, ch), w: s(0.48, cw), h: s(0.28, ch) },
      ];
    case 'dual_contrast_cover':
    default:
      return [
        { id: 'b1', role: 'character', label: '左侧暖色角色', description: '左侧暖橘光影主角半身像', x: p(0.04, cw), y: p(0.08, ch), w: s(0.44, cw), h: s(0.76, ch) },
        { id: 'b2', role: 'character', label: '右侧冷色对手', description: '右侧青蓝冷光对手背身回眸', x: p(0.52, cw), y: p(0.08, ch), w: s(0.44, cw), h: s(0.76, ch) },
        { id: 'b3', role: 'text', label: '居中撞色标题', description: '中央高对比双色封面主标题', x: p(0.18, cw), y: p(0.78, ch), w: s(0.64, cw), h: s(0.16, ch) },
      ];
  }
}

const PRESETS = [
  { id: 'guochao_poster', label: '国潮书法海报' },
  { id: 'cinema_key_visual', label: '电影主视觉海报' },
  { id: 'magazine_cover', label: '潮流杂志封面' },
  { id: 'burst_three_panel', label: '破框爆裂三格' },
  { id: 'left_tall_four_panel', label: '左通栏四格张力' },
  { id: 'dual_contrast_cover', label: '撞色双格封面' },
];

const ROLE_STYLES: Record<MossBox['role'], string> = {
  character: 'border-cyan-400 bg-cyan-500/20 text-cyan-100',
  object: 'border-emerald-400 bg-emerald-500/20 text-emerald-100',
  text: 'border-amber-400 bg-amber-500/20 text-amber-100',
};

export const MossLayoutModal: React.FC<MossLayoutModalProps> = ({
  open,
  onClose,
  canvasWidth,
  canvasHeight,
  onApply,
}) => {
  const toast = useToast();
  const cw = Math.max(256, snap16(canvasWidth || 896));
  const ch = Math.max(256, snap16(canvasHeight || 1344));

  const [layoutMode, setLayoutMode] = useState<'single' | 'multi_panel'>('single');
  const [sceneSummary, setSceneSummary] = useState('高质量插画风格，精致光影与构图');
  const [boxes, setBoxes] = useState<MossBox[]>(() => makePresetBoxes('cinema_key_visual', cw, ch));
  const [selectedId, setSelectedId] = useState<string>('b1');
  const [stripNegConflict, setStripNegConflict] = useState(true);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const dragStateRef = useRef<{
    id: string;
    startClientX: number;
    startClientY: number;
    origX: number;
    origY: number;
  } | null>(null);

  const selectedBox = boxes.find((b) => b.id === selectedId) ?? boxes[0] ?? null;

  const hasOverflow = boxes.some((b) => b.x + b.w > cw || b.y + b.h > ch);

  const handleRescaleFit = () => {
    const maxX = Math.max(cw, ...boxes.map((b) => b.x + b.w));
    const maxY = Math.max(ch, ...boxes.map((b) => b.y + b.h));
    const sx = cw / maxX;
    const sy = ch / maxY;
    setBoxes((prev) =>
      prev.map((b) => ({
        ...b,
        x: snap16(b.x * sx),
        y: snap16(b.y * sy),
        w: Math.max(64, snap16(b.w * sx)),
        h: Math.max(64, snap16(b.h * sy)),
      }))
    );
    toast.success('已按当前画布比例等比缩放全部包围盒');
  };

  const compiledJson = useMemo(() => {
    const payload = {
      coord_mode: 'abs_centralized',
      layout_mode: layoutMode,
      canvas: { width: cw, height: ch },
      scene: sceneSummary,
      regions: boxes.map((b) => ({
        role: b.role,
        label: b.label,
        prompt: b.description,
        bbox_yxyx: [b.y, b.x, Math.min(ch, b.y + b.h), Math.min(cw, b.x + b.w)],
        center_wh: [
          Math.round(b.x + b.w / 2),
          Math.round(b.y + b.h / 2),
          b.w,
          b.h,
        ],
      })),
    };
    return JSON.stringify(payload);
  }, [boxes, cw, ch, layoutMode, sceneSummary]);

  const handlePointerDown = (e: React.PointerEvent, box: MossBox) => {
    e.stopPropagation();
    setSelectedId(box.id);
    dragStateRef.current = {
      id: box.id,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX: box.x,
      origY: box.y,
    };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    const drag = dragStateRef.current;
    const stage = stageRef.current;
    if (!drag || !stage) return;
    const rect = stage.getBoundingClientRect();
    const dx = ((e.clientX - drag.startClientX) / rect.width) * cw;
    const dy = ((e.clientY - drag.startClientY) / rect.height) * ch;
    setBoxes((prev) =>
      prev.map((b) => {
        if (b.id !== drag.id) return b;
        const nx = Math.min(Math.max(0, snap16(drag.origX + dx)), Math.max(0, cw - b.w));
        const ny = Math.min(Math.max(0, snap16(drag.origY + dy)), Math.max(0, ch - b.h));
        return { ...b, x: nx, y: ny };
      })
    );
  };

  const handlePointerUp = () => {
    dragStateRef.current = null;
  };

  const addBox = (role: MossBox['role']) => {
    const id = `b_${Date.now().toString(36)}`;
    const newBox: MossBox = {
      id,
      role,
      label: role === 'character' ? '新角色' : role === 'text' ? '新文字框' : '新物体',
      description: '',
      x: snap16(cw * 0.15),
      y: snap16(ch * 0.15),
      w: Math.max(96, snap16(cw * 0.4)),
      h: Math.max(96, snap16(ch * 0.3)),
    };
    setBoxes((prev) => [...prev, newBox]);
    setSelectedId(id);
  };

  const hasTextBoxes = boxes.some((b) => b.role === 'text');

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="MOSS 可视化坐标排版编辑器"
      subtitle={`画布 ${cw}×${ch}（自动 16px 吸附）· 编译为 OpenMOSS abs_centralized 单行 JSON`}
      size="lg"
    >
      <div className="space-y-4">
        {/* Preset strip */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 text-xs text-slate-400">
              <LayoutTemplate className="h-3.5 w-3.5 text-cyan-400" />
              6 套预设：
            </span>
            {PRESETS.map((pr) => (
              <button
                key={pr.id}
                type="button"
                onClick={() => {
                  const next = makePresetBoxes(pr.id, cw, ch);
                  setBoxes(next);
                  setSelectedId(next[0]?.id ?? '');
                  setLayoutMode(pr.id.includes('panel') ? 'multi_panel' : 'single');
                }}
                className="rounded-lg border border-hairline bg-well px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/45 hover:text-cyan-200"
              >
                {pr.label}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-lg border border-hairline bg-well p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setLayoutMode('single')}
              className={`rounded px-2 py-0.5 ${layoutMode === 'single' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'}`}
            >
              单页海报
            </button>
            <button
              type="button"
              onClick={() => setLayoutMode('multi_panel')}
              className={`rounded px-2 py-0.5 ${layoutMode === 'multi_panel' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'}`}
            >
              多格分镜
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Interactive Canvas */}
          <div className="lg:col-span-6 space-y-2">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span className="inline-flex items-center gap-1">
                <Grid className="h-3.5 w-3.5 text-slate-500" />
                拖拽包围盒调整构图位置
              </span>
              {hasOverflow && (
                <button
                  type="button"
                  onClick={handleRescaleFit}
                  className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300 hover:bg-amber-500/25"
                >
                  检测到越界 · 一键等比缩放
                </button>
              )}
            </div>

            <div className="flex items-center justify-center rounded-xl border border-hairline bg-well p-3">
              <div
                ref={stageRef}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                style={{ aspectRatio: `${cw} / ${ch}` }}
                className="relative max-h-[380px] w-full max-w-[360px] select-none overflow-hidden rounded-lg border border-slate-700 bg-slate-950 bg-[radial-gradient(#1f2937_1px,transparent_1px)] [background-size:16px_16px]"
              >
                {boxes.map((box) => {
                  const isSel = box.id === selectedBox?.id;
                  return (
                    <div
                      key={box.id}
                      onPointerDown={(e) => handlePointerDown(e, box)}
                      style={{
                        left: `${(box.x / cw) * 100}%`,
                        top: `${(box.y / ch) * 100}%`,
                        width: `${(box.w / cw) * 100}%`,
                        height: `${(box.h / ch) * 100}%`,
                      }}
                      className={`absolute cursor-move rounded border-2 p-1.5 text-[10px] leading-tight transition-shadow ${
                        ROLE_STYLES[box.role]
                      } ${isSel ? 'z-20 ring-2 ring-white/70 shadow-lg' : 'z-10 opacity-85'}`}
                    >
                      <div className="truncate font-semibold">{box.label}</div>
                      <div className="truncate font-mono text-[9px] opacity-80">
                        {box.x},{box.y} ({box.w}×{box.h})
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              <button type="button" onClick={() => addBox('character')} className="btn-secondary px-2.5 py-1 text-[11px]">
                <Plus className="h-3 w-3 text-cyan-400" /> + 角色框
              </button>
              <button type="button" onClick={() => addBox('object')} className="btn-secondary px-2.5 py-1 text-[11px]">
                <Plus className="h-3 w-3 text-emerald-400" /> + 物体框
              </button>
              <button type="button" onClick={() => addBox('text')} className="btn-secondary px-2.5 py-1 text-[11px]">
                <Plus className="h-3 w-3 text-amber-400" /> + 文字/气泡框
              </button>
            </div>
          </div>

          {/* Right Inspector */}
          <div className="lg:col-span-6 space-y-3">
            <div>
              <label className="field-label">全局画风与场景总述</label>
              <input
                type="text"
                value={sceneSummary}
                onChange={(e) => setSceneSummary(e.target.value)}
                className="console-input text-xs"
              />
            </div>

            {selectedBox && (
              <div className="rounded-xl border border-hairline bg-panel/80 p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-200">
                    编辑区域：{selectedBox.label}
                  </span>
                  <button
                    type="button"
                    onClick={() => setBoxes((prev) => prev.filter((b) => b.id !== selectedBox.id))}
                    className="btn-ghost px-2 py-0.5 text-xs text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> 删除
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="field-label">类型</label>
                    <select
                      value={selectedBox.role}
                      onChange={(e) =>
                        setBoxes((prev) =>
                          prev.map((b) =>
                            b.id === selectedBox.id
                              ? { ...b, role: e.target.value as MossBox['role'] }
                              : b
                          )
                        )
                      }
                      className="console-select py-1.5 text-xs"
                    >
                      <option value="character">character (角色)</option>
                      <option value="object">object (物体/特写)</option>
                      <option value="text">text (文字/标题/气泡)</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label">区域名称</label>
                    <input
                      type="text"
                      value={selectedBox.label}
                      onChange={(e) =>
                        setBoxes((prev) =>
                          prev.map((b) =>
                            b.id === selectedBox.id ? { ...b, label: e.target.value } : b
                          )
                        )
                      }
                      className="console-input py-1.5 text-xs"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-4 gap-2">
                  {(['x', 'y', 'w', 'h'] as const).map((dim) => (
                    <div key={dim}>
                      <label className="field-label uppercase">{dim}</label>
                      <input
                        type="number"
                        step={16}
                        value={selectedBox[dim]}
                        onChange={(e) =>
                          setBoxes((prev) =>
                            prev.map((b) =>
                              b.id === selectedBox.id
                                ? { ...b, [dim]: snap16(parseInt(e.target.value, 10) || 0) }
                                : b
                            )
                          )
                        }
                        className="console-input py-1 font-mono text-xs"
                      />
                    </div>
                  ))}
                </div>

                <div>
                  <label className="field-label">区域画面 / 台词描述</label>
                  <textarea
                    rows={2}
                    value={selectedBox.description}
                    onChange={(e) =>
                      setBoxes((prev) =>
                        prev.map((b) =>
                          b.id === selectedBox.id ? { ...b, description: e.target.value } : b
                        )
                      )
                    }
                    className="console-input text-xs"
                  />
                </div>
              </div>
            )}

            <div>
              <label className="field-label">编译后的 OpenMOSS 单行 JSON</label>
              <pre className="max-h-24 overflow-auto rounded-lg border border-hairline bg-well p-2.5 font-mono text-[10px] text-cyan-200">
                {compiledJson}
              </pre>
            </div>

            {hasTextBoxes && (
              <label className="flex cursor-pointer items-center gap-2 text-xs text-amber-300">
                <input
                  type="checkbox"
                  checked={stripNegConflict}
                  onChange={(e) => setStripNegConflict(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-amber-500"
                />
                自动剔除负向提示词中的文字抑制词（text / speech bubbles / watermark）
              </label>
            )}
          </div>
        </div>

        <div className="flex justify-end gap-2 border-t border-hairline pt-3">
          <button type="button" onClick={onClose} className="btn-secondary text-xs">
            取消
          </button>
          <button
            type="button"
            onClick={() => {
              onApply(compiledJson, hasTextBoxes && stripNegConflict);
              toast.success('已将 MOSS 坐标排版 JSON 填入创作台');
              onClose();
            }}
            className="btn-primary text-xs"
          >
            <Check className="h-4 w-4" />
            应用排版到创作台
          </button>
        </div>
      </div>
    </Modal>
  );
};
