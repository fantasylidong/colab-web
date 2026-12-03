import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AudioLines, Download, Loader2, Trash2 } from 'lucide-react';
import { api } from '../lib/api';
import { formatDateTime } from '../lib/format';
import { StatusBadge } from '../components/StatusBadge';
import type {
  ConversationResponse,
  ConversationSpeechOptionsResponse,
  NavTab,
  NotebookInfo,
  SpeechVoiceOption,
} from '../types/api';

interface SpeechPageProps {
  conversations: ConversationResponse[];
  notebooks: NotebookInfo[];
  onNavigate: (tab: NavTab) => void;
}

interface SpeechClip {
  id: string;
  url: string;
  text: string;
  voice: string;
  model: string;
  extension: string;
  playable: boolean;
  bytes: number;
  seconds: number;
  autoWoke: boolean;
  createdAt: string;
}

const MAX_CLIPS = 20;
const MAX_TEXT_LENGTH = 20000;

const LANGUAGE_LABELS: Record<string, string> = {
  zh: '中文',
  'en-us': '英语（美式）',
  'en-gb': '英语（英式）',
  ja: '日语',
  es: '西班牙语',
  'fr-fr': '法语',
  hi: '印地语',
  it: '意大利语',
  'pt-br': '葡萄牙语',
};

const FORMAT_LABELS: Record<string, string> = {
  mp3: 'MP3（体积小）',
  wav: 'WAV（无损）',
  flac: 'FLAC（无损压缩）',
  pcm: 'PCM（原始数据）',
};

const MIME_EXTENSIONS: Record<string, string> = {
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/wave': 'wav',
  'audio/flac': 'flac',
  'audio/ogg': 'ogg',
  'audio/opus': 'opus',
  'audio/aac': 'aac',
};

function languageLabel(code: string): string {
  return LANGUAGE_LABELS[code] ?? code;
}

function voiceLabel(voice: SpeechVoiceOption): string {
  const parts = [
    voice.language ? languageLabel(voice.language) : '',
    voice.gender === 'female' ? '女声' : voice.gender === 'male' ? '男声' : '',
  ].filter(Boolean);
  return parts.join(' · ');
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function timestampSlug(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}` +
    `-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  );
}

export const SpeechPage: React.FC<SpeechPageProps> = ({ conversations, notebooks, onNavigate }) => {
  const formId = useId();
  const ids = {
    title: `${formId}-title`,
    conversation: `${formId}-conversation`,
    text: `${formId}-text`,
    textHelp: `${formId}-text-help`,
    language: `${formId}-language`,
    voice: `${formId}-voice`,
    voiceList: `${formId}-voice-list`,
    voiceHelp: `${formId}-voice-help`,
    model: `${formId}-model`,
    modelList: `${formId}-model-list`,
    speed: `${formId}-speed`,
  };

  // Conversations bound to a notebook that can synthesize speech.
  const speechConversations = useMemo(() => {
    const capable = new Set(
      notebooks.filter((n) => n.capabilities?.includes('tts')).map((n) => n.id)
    );
    return conversations.filter((c) => capable.has(c.notebook_id));
  }, [conversations, notebooks]);

  const [conversationId, setConversationId] = useState('');
  const [options, setOptions] = useState<ConversationSpeechOptionsResponse | null>(null);
  const [text, setText] = useState('');
  const [language, setLanguage] = useState('');
  const [voice, setVoice] = useState('');
  const [model, setModel] = useState('');
  const [format, setFormat] = useState('mp3');
  const [speed, setSpeed] = useState(1);
  const [pending, setPending] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');
  const [errorMessage, setErrorMessage] = useState('');
  const [clips, setClips] = useState<SpeechClip[]>([]);

  const selected = speechConversations.find((c) => c.id === conversationId) ?? null;
  const isRunning = selected?.runtime_status === 'running';

  useEffect(() => {
    if (!selected && speechConversations.length > 0) {
      setConversationId(speechConversations[0].id);
    }
  }, [selected, speechConversations]);

  // Models / voices of the selected conversation; refreshed once its machine is up, because the
  // running server knows what is actually installed.
  useEffect(() => {
    if (!conversationId) {
      setOptions(null);
      return;
    }
    let cancelled = false;
    api
      .getConversationSpeechOptions(conversationId)
      .then((result) => {
        if (cancelled) return;
        setOptions(result);
        setModel((current) => current || result.default_model);
        setVoice((current) => current || result.default_voice);
      })
      .catch(() => {
        if (!cancelled) setOptions(null);
      });
    return () => {
      cancelled = true;
    };
  }, [conversationId, isRunning]);

  const voices = useMemo(() => {
    const all = options?.models.flatMap((m) => m.voices) ?? [];
    const seen = new Set<string>();
    return all.filter((v) => (seen.has(v.name) ? false : (seen.add(v.name), true)));
  }, [options]);
  const languages = useMemo(
    () => Array.from(new Set(voices.map((v) => v.language).filter(Boolean))),
    [voices]
  );
  const visibleVoices = language ? voices.filter((v) => v.language === language) : voices;
  const selectedVoice = voices.find((v) => v.name === voice.trim());

  // A voice reads text in its own language: flag Chinese text paired with a non-Chinese voice.
  // Text containing kana is Japanese (which also uses Han characters), so it is not flagged.
  const hasChineseText = /[一-鿿]/.test(text) && !/[぀-ヿ]/.test(text);
  const chineseVoice = voices.find((v) => v.language === 'zh');
  const voiceMismatch =
    hasChineseText &&
    selectedVoice !== undefined &&
    selectedVoice.language !== '' &&
    !selectedVoice.language.startsWith('zh');

  // Object URLs keep the audio in memory until revoked.
  const clipsRef = useRef<SpeechClip[]>([]);
  clipsRef.current = clips;
  useEffect(() => () => clipsRef.current.forEach((clip) => URL.revokeObjectURL(clip.url)), []);

  const removeClip = useCallback((id: string) => {
    setClips((current) => {
      current.filter((c) => c.id === id).forEach((c) => URL.revokeObjectURL(c.url));
      return current.filter((c) => c.id !== id);
    });
  }, []);

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!selected || pending) return;
    setPending(true);
    setErrorMessage('');
    setStatusMessage(
      isRunning
        ? '正在生成语音…'
        : '正在生成语音：实例尚未运行，会先自动开机并加载模型，可能需要几分钟…'
    );
    const startedAt = performance.now();
    try {
      const { blob, headers } = await api.synthesizeConversationSpeech(selected.id, {
        input: text,
        model: model.trim(),
        voice: voice.trim(),
        response_format: format,
        speed,
      });
      const seconds = (performance.now() - startedAt) / 1000;
      const mime = (blob.type || headers.get('content-type') || '').split(';')[0].trim();
      const extension = MIME_EXTENSIONS[mime] ?? format;
      const now = new Date();
      const clip: SpeechClip = {
        id: `${now.getTime()}-${Math.random().toString(36).slice(2, 8)}`,
        url: URL.createObjectURL(blob),
        text,
        voice: voice.trim(),
        model: model.trim(),
        extension,
        playable: extension !== 'pcm',
        bytes: blob.size,
        seconds,
        autoWoke: headers.get('X-Colab-Auto-Woke') === 'true',
        createdAt: now.toISOString(),
      };
      setClips((current) => {
        const next = [clip, ...current];
        next.slice(MAX_CLIPS).forEach((old) => URL.revokeObjectURL(old.url));
        return next.slice(0, MAX_CLIPS);
      });
      setStatusMessage(`已生成语音（${formatBytes(blob.size)}，用时 ${seconds.toFixed(1)} 秒）。`);
    } catch (err) {
      setStatusMessage('');
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setPending(false);
    }
  };

  if (speechConversations.length === 0) {
    return (
      <div className="console-card mx-auto max-w-2xl p-8 text-center">
        <AudioLines className="mx-auto h-9 w-9 text-slate-600" aria-hidden="true" />
        <h3 className="mt-3 text-sm font-semibold text-slate-100">还没有可用于语音生成的对话</h3>
        <p className="mt-2 text-xs leading-relaxed text-slate-400">
          语音生成需要一个绑定了语音服务笔记的对话。在「对话与路由」里新建对话，笔记选择
          <strong className="text-slate-200"> Speaches 语音工作站</strong>
          （或 Ollama、Xinference 等带「文字转语音」能力的笔记）即可。
        </p>
        <button type="button" onClick={() => onNavigate('conversations')} className="btn-cyan mt-4">
          去创建对话
        </button>
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,4fr)]">
      <form
        onSubmit={(e) => void handleSubmit(e)}
        aria-labelledby={ids.title}
        className="speech-form console-card space-y-5 p-5"
      >
        <div>
          <h3 id={ids.title} className="text-sm font-semibold text-slate-100">
            文字转语音
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            输入文字，由所选对话绑定的语音服务合成音频；实例停着时会自动开机。
          </p>
        </div>

        <div>
          <label htmlFor={ids.conversation} className="field-label">
            使用的对话
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <select
              id={ids.conversation}
              name="conversation"
              value={conversationId}
              onChange={(e) => {
                setConversationId(e.target.value);
                setModel('');
                setVoice('');
                setLanguage('');
              }}
              className="console-select min-w-0 flex-1 text-base sm:text-sm"
            >
              {speechConversations.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.title}（{c.account_name}）
                </option>
              ))}
            </select>
            {selected && <StatusBadge status={selected.runtime_status} size="xs" />}
          </div>
          {selected && !isRunning && !selected.auto_wake && (
            <p className="mt-1.5 text-xs text-amber-300">
              这个对话关闭了自动唤醒，需要先在「对话与路由」里手动启动实例。
            </p>
          )}
        </div>

        <div>
          <label htmlFor={ids.text} className="field-label">
            要朗读的文字 <span aria-hidden="true">*</span>
          </label>
          <textarea
            id={ids.text}
            name="input"
            required
            rows={7}
            maxLength={MAX_TEXT_LENGTH}
            value={text}
            onChange={(e) => setText(e.target.value)}
            aria-describedby={ids.textHelp}
            placeholder="例如：大家好，欢迎收听今天的节目。"
            className="console-input resize-y text-base leading-relaxed sm:text-sm"
          />
          <p id={ids.textHelp} className="mt-1 text-xs text-slate-500">
            必填。已输入 {text.length} / {MAX_TEXT_LENGTH} 字。
          </p>
        </div>

        <fieldset className="space-y-3">
          <legend className="field-label">音色</legend>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {languages.length > 1 && (
              <div>
                <label htmlFor={ids.language} className="mb-1 block text-xs text-slate-400">
                  按语言筛选
                </label>
                <select
                  id={ids.language}
                  name="language"
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  className="console-select text-base sm:text-sm"
                >
                  <option value="">全部语言</option>
                  {languages.map((code) => (
                    <option key={code} value={code}>
                      {languageLabel(code)}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div>
              <label htmlFor={ids.voice} className="mb-1 block text-xs text-slate-400">
                音色名称
              </label>
              <input
                id={ids.voice}
                name="voice"
                type="text"
                list={ids.voiceList}
                value={voice}
                onChange={(e) => setVoice(e.target.value)}
                aria-describedby={ids.voiceHelp}
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                placeholder={voices.length > 0 ? '从列表选择或直接输入' : '留空使用服务默认音色'}
                className="console-input font-mono text-base sm:text-sm"
              />
              <datalist id={ids.voiceList}>
                {visibleVoices.map((v) => (
                  <option key={v.name} value={v.name} label={voiceLabel(v)} />
                ))}
              </datalist>
            </div>
          </div>
          <p id={ids.voiceHelp} className="text-xs text-slate-500">
            {voices.length > 0
              ? `可选 ${visibleVoices.length} 个音色${
                  selectedVoice && voiceLabel(selectedVoice) ? `；当前：${voiceLabel(selectedVoice)}` : ''
                }。音色决定朗读语言。`
              : '这个服务没有提供音色列表，可直接填写它支持的音色名，或留空。'}
            {options?.source === 'defaults' && voices.length > 0 && ' 实例启动后会更新为实际安装的音色。'}
          </p>
          {voiceMismatch && (
            <p className="flex flex-wrap items-center gap-2 text-xs text-amber-300">
              <span>
                文字里有中文，但当前音色是{languageLabel(selectedVoice?.language ?? '')}音色，读出来会不准。
              </span>
              {chineseVoice && (
                <button
                  type="button"
                  onClick={() => {
                    setVoice(chineseVoice.name);
                    setLanguage('');
                  }}
                  className="rounded border border-amber-400/40 px-2 py-0.5 text-amber-200 hover:bg-amber-500/15"
                >
                  改用 {chineseVoice.name}
                </button>
              )}
            </p>
          )}
        </fieldset>

        <div>
          <label htmlFor={ids.model} className="field-label">
            语音模型
          </label>
          <input
            id={ids.model}
            name="model"
            type="text"
            list={ids.modelList}
            value={model}
            onChange={(e) => setModel(e.target.value)}
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            placeholder="留空使用服务默认模型"
            className="console-input font-mono text-base sm:text-sm"
          />
          <datalist id={ids.modelList}>
            {(options?.models ?? []).map((m) => (
              <option key={m.id} value={m.id} />
            ))}
          </datalist>
        </div>

        <fieldset>
          <legend className="field-label">音频格式</legend>
          <div className="flex flex-wrap gap-x-5 gap-y-2">
            {(options?.formats?.length ? options.formats : Object.keys(FORMAT_LABELS)).map((value) => (
              <span key={value} className="inline-flex items-center gap-1.5">
                <input
                  type="radio"
                  id={`${formId}-format-${value}`}
                  name="response_format"
                  value={value}
                  checked={format === value}
                  onChange={() => setFormat(value)}
                  className="h-4 w-4 accent-cyan-400"
                />
                <label htmlFor={`${formId}-format-${value}`} className="text-xs text-slate-300">
                  {FORMAT_LABELS[value] ?? value.toUpperCase()}
                </label>
              </span>
            ))}
          </div>
        </fieldset>

        <div>
          <label htmlFor={ids.speed} className="field-label">
            语速：<output htmlFor={ids.speed}>{speed.toFixed(2)}</output> 倍
          </label>
          <input
            id={ids.speed}
            name="speed"
            type="range"
            min={0.5}
            max={2}
            step={0.05}
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            style={{ '--progress': `${((speed - 0.5) / 1.5) * 100}%` } as React.CSSProperties}
            className="speech-range w-full"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3 border-t border-hairline pt-4">
          {/* Stays enabled so the browser can point at a missing field; disabled only while a
              request is in flight, to avoid queueing the same clip twice. */}
          <button type="submit" disabled={pending} className="btn-primary min-h-12 sm:min-h-0">
            {pending ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <AudioLines className="h-4 w-4" aria-hidden="true" />
            )}
            {pending ? '生成中…' : '生成语音'}
          </button>
          <p role="status" aria-live="polite" className="min-w-0 flex-1 text-xs text-slate-400">
            {statusMessage}
          </p>
        </div>
        {errorMessage && (
          <p role="alert" className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
            生成失败：{errorMessage}
          </p>
        )}
      </form>

      <section aria-label="生成结果" className="console-card flex min-h-0 flex-col p-5">
        <div className="flex items-baseline justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-100">生成结果</h3>
          <span className="text-xs text-slate-500">
            {clips.length > 0 ? `本次打开页面共 ${clips.length} 条，最多保留 ${MAX_CLIPS} 条` : ''}
          </span>
        </div>
        {clips.length === 0 ? (
          <p className="mt-6 text-center text-xs leading-relaxed text-slate-500">
            生成的音频会出现在这里，可以直接试听和下载。
            <br />
            音频只保存在当前页面里，刷新后会清空，需要的请及时下载。
          </p>
        ) : (
          <ul className="mt-4 space-y-3 overflow-y-auto">
            {clips.map((clip) => {
              const filename = `speech-${timestampSlug(new Date(clip.createdAt))}.${clip.extension}`;
              return (
                <li key={clip.id} className="rounded-lg border border-hairline bg-well/60 p-3">
                  <p className="line-clamp-3 text-xs leading-relaxed text-slate-200">{clip.text}</p>
                  <p className="mt-1.5 font-mono text-[11px] text-slate-500">
                    {[
                      clip.voice || '默认音色',
                      clip.model || '默认模型',
                      clip.extension.toUpperCase(),
                      formatBytes(clip.bytes),
                      `用时 ${clip.seconds.toFixed(1)}s`,
                      clip.autoWoke ? '含自动开机' : '',
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </p>
                  {clip.playable ? (
                    <audio controls preload="metadata" src={clip.url} className="mt-2 h-10 w-full">
                      你的浏览器不支持在线播放，请下载后收听。
                    </audio>
                  ) : (
                    <p className="mt-2 text-xs text-slate-400">PCM 是原始音频数据，浏览器无法直接播放，请下载后使用。</p>
                  )}
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <span className="text-[11px] text-slate-500">{formatDateTime(clip.createdAt)}</span>
                    <div className="flex items-center gap-2">
                      <a href={clip.url} download={filename} className="btn-secondary px-2.5 py-1 text-xs">
                        <Download className="h-3.5 w-3.5" aria-hidden="true" />
                        下载
                      </a>
                      <button
                        type="button"
                        onClick={() => removeClip(clip.id)}
                        className="btn-ghost px-2 py-1 text-xs"
                        aria-label={`删除这条音频：${clip.text.slice(0, 20)}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        删除
                      </button>
                    </div>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
};
