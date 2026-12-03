import React from 'react';
import { Layers } from 'lucide-react';
import { CAPABILITY_LABELS, sortCapabilities } from '../lib/format';
import { CopyButton } from './CopyButton';

interface MultimodalApiPanelProps {
  origin: string;
  apiKey: string;
  modelName: string;
  capabilities: string[];
}

interface ApiExample {
  /** Shown when the notebook has any of these capabilities. */
  needs: string[];
  title: string;
  route: string;
  note: string;
  snippet: string;
}

function buildExamples(origin: string, apiKey: string, modelName: string): ApiExample[] {
  const base = `${origin}/gateway/v1`;
  const auth = `-H "Authorization: Bearer ${apiKey}"`;
  const json = '-H "Content-Type: application/json"';
  return [
    {
      needs: ['vision'],
      title: '看图对话',
      route: 'POST /v1/chat/completions',
      note: '图片用 image_url 传入（公网地址或 data: Base64）；加 "stream": true 可流式输出。',
      snippet: `curl ${base}/chat/completions \\
  ${auth} \\
  ${json} \\
  -d '{
    "model": "${modelName}",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "这张图里有什么？"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}}
      ]
    }]
  }'`,
    },
    {
      needs: ['embeddings'],
      title: '文本向量',
      route: 'POST /v1/embeddings',
      note: 'model 填启动时加载的向量模型 ID；OpenAI SDK 的 embeddings.create 可直接使用。',
      snippet: `curl ${base}/embeddings \\
  ${auth} \\
  ${json} \\
  -d '{"model": "${modelName}", "input": ["第一段文本", "第二段文本"]}'`,
    },
    {
      needs: ['rerank'],
      title: '文档重排',
      route: 'POST /v1/rerank',
      note: 'Cohere / Jina 风格；model 填启动时加载的重排模型 ID。',
      snippet: `curl ${base}/rerank \\
  ${auth} \\
  ${json} \\
  -d '{
    "model": "BAAI/bge-reranker-v2-m3",
    "query": "如何部署向量模型？",
    "documents": ["文档一的内容", "文档二的内容"],
    "top_n": 2
  }'`,
    },
    {
      needs: ['tts'],
      title: '文字转语音',
      route: 'POST /v1/audio/speech',
      note: '返回音频文件；model 与 voice 以所部署的服务为准。Speaches 的音色决定语言：中文用 zf_xiaoxiao、zm_yunxi 等，英文用 af_heart 等。',
      snippet: `curl ${base}/audio/speech \\
  ${auth} \\
  ${json} \\
  -d '{"model": "tts-1", "voice": "zf_xiaoxiao", "input": "你好，这是一段测试语音。"}' \\
  --output speech.mp3`,
    },
    {
      needs: ['stt'],
      title: '语音转文字',
      route: 'POST /v1/audio/transcriptions',
      note: '以表单上传音频文件；翻译成英文用 /v1/audio/translations。',
      snippet: `curl ${base}/audio/transcriptions \\
  ${auth} \\
  -F "model=whisper-1" \\
  -F "file=@recording.wav"`,
    },
    {
      needs: ['image'],
      title: '生成图片',
      route: 'POST /v1/images/generations',
      note: '绑定 ComfyUI 时走创作工坊工作流（可用 comfy.workflow_id 指定）；返回的 url 一小时内有效。',
      snippet: `curl ${base}/images/generations \\
  ${auth} \\
  ${json} \\
  -d '{"prompt": "雨夜霓虹街头的一只猫", "size": "1024x1024"}'`,
    },
    {
      needs: ['video'],
      title: '生成视频（异步）',
      route: 'POST /v1/videos',
      note: '提交后返回任务 id，轮询到 status 为 completed 再下载；model 可填创作工坊的视频工作流标识。',
      snippet: `# 1. 提交任务
curl ${base}/videos \\
  ${auth} \\
  ${json} \\
  -d '{"model": "wan22-t2v-14b", "prompt": "纸船顺着雨后的街道漂流", "seconds": "5", "size": "1280x720"}'

# 2. 查询进度（把 VIDEO_ID 换成上一步返回的 id）
curl ${base}/videos/VIDEO_ID ${auth}

# 3. 完成后下载
curl ${base}/videos/VIDEO_ID/content ${auth} --output video.mp4`,
    },
  ];
}

/** Capability-aware API examples for a key bound to a non-chat (or multimodal) notebook. */
export const MultimodalApiPanel: React.FC<MultimodalApiPanelProps> = ({
  origin,
  apiKey,
  modelName,
  capabilities,
}) => {
  const examples = buildExamples(origin, apiKey, modelName).filter((example) =>
    example.needs.some((cap) => capabilities.includes(cap))
  );
  if (examples.length === 0) return null;

  return (
    <section className="rounded-xl border border-hairline bg-panel/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-violet-400" />
          <h4 className="text-xs font-semibold text-slate-100">多模态接口（OpenAI 兼容）</h4>
        </div>
        <ul className="flex flex-wrap gap-1.5" aria-label="此笔记支持的能力">
          {sortCapabilities(capabilities).map((cap) => (
            <li
              key={cap}
              className="rounded border border-hairline bg-well px-1.5 py-0.5 text-[10px] text-slate-300"
            >
              {CAPABILITY_LABELS[cap] ?? cap}
            </li>
          ))}
        </ul>
      </div>
      <p className="mt-2 text-[11px] text-slate-400">
        同一个 Key、同一个 Base URL（
        <code className="font-mono text-slate-200">{origin}/gateway/v1</code>
        ），按所绑定笔记的能力调用下列接口：
      </p>

      <div className="mt-3 space-y-2">
        {examples.map((example, index) => (
          <details
            key={example.route}
            open={index === 0}
            className="group rounded-lg border border-hairline bg-well/60"
          >
            {/* summary stays display:list-item so the native disclosure marker remains visible */}
            <summary className="cursor-pointer px-3 py-2 text-xs text-slate-200 marker:text-slate-500">
              <span className="inline-flex w-[calc(100%-1.25rem)] items-center justify-between gap-3 align-middle">
                <span className="font-medium">{example.title}</span>
                <code className="font-mono text-[11px] text-slate-400">{example.route}</code>
              </span>
            </summary>
            <div className="border-t border-hairline px-3 pb-3 pt-2">
              <div className="mb-1.5 flex items-start justify-between gap-3">
                <p className="text-[11px] leading-relaxed text-slate-400">{example.note}</p>
                <CopyButton text={example.snippet} label="复制" />
              </div>
              <pre className="overflow-x-auto rounded-lg border border-hairline bg-well p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                {example.snippet}
              </pre>
            </div>
          </details>
        ))}
      </div>
    </section>
  );
};
