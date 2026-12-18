import { useId, useRef, useState } from 'react';
import { api } from '../lib/api';
import type {
  AccountResponse,
  RuntimeResponse,
  SavedSecretResponse,
  StudioWorkflowResponse,
} from '../types/api';
import { useToast } from './Toast';

export const STATION = 'ComfyUI_PRO6000_Video_Studio';
const STATES: Record<string, string> = {
  running: '就绪',
  queuing_gpu: '抢卡中',
  provisioning: '分配中',
  launching_notebook: '准备环境',
  waiting_drive_auth: '等待 Drive 授权',
};
export const isStudioRuntime = (r: RuntimeResponse) =>
  r.service_type === 'comfyui' && Boolean(STATES[r.status]);

type Props = {
  workflows: StudioWorkflowResponse[];
  account?: AccountResponse;
  savedSecrets: SavedSecretResponse[];
  stationAvailable: boolean;
  runtime?: RuntimeResponse;
  auto: boolean;
  setAuto: (value: boolean) => void;
  onStarting: (busy: boolean) => void;
  validate: () => boolean | undefined;
  onStart: (runtime: RuntimeResponse, submit: boolean) => void;
  mock: boolean;
};

export function StudioExecution({
  workflows,
  savedSecrets,
  stationAvailable,
  runtime,
  account,
  auto,
  setAuto,
  onStart,
  onStarting,
  validate,
  mock,
}: Props) {
  const toast = useToast();
  const confirmation = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [starting, setStarting] = useState(false);
  const [submit, setSubmit] = useState(true);
  const [secret, setSecret] = useState('');
  const [install, setInstall] = useState(false);
  const [drive, setDrive] = useState(false);
  const [gpu, setGpu] = useState('');
  const [wf] = workflows;
  const prep = wf.preparation;
  const models = [
    ...new Set(workflows.flatMap((w) => w.required_models?.map((m) => `${m.folder}/${m.name}`) ?? [])),
  ];
  const plugins = [...new Set(workflows.flatMap((w) => w.preparation?.plugins ?? []))];
  const extra = [...new Set(workflows.flatMap((w) => w.preparation?.extra_plugins ?? []))];
  const gated = [...new Set(workflows.flatMap((w) => w.preparation?.gated_repos ?? []))];
  const cards = ['G4', 'H100', 'A100', 'L4'];
  if (workflows.every((w) => w.preparation?.t4_candidate)) cards.push('T4');
  const target = cards.includes(gpu) ? gpu : '';
  const hfSecrets = savedSecrets.filter((s) => s.env_key === 'HF_TOKEN');
  const hasToken = !!secret || hfSecrets.some((s) => s.auto_inject);
  const requiresInstall = extra.length > 0 && !drive && !install;
  const launch = async () => {
    if (starting || !account || runtime || !stationAvailable || requiresInstall) return;
    confirmation.current?.close();
    setStarting(true);
    onStarting(true);
    try {
      const rt = await api.launchRuntime({
        account_id: account.id,
        notebook_id: STATION,
        gpu_type: target || cards[0],
        gpu_strategy: target ? 'strict' : 'fallback',
        gpu_candidates: target ? [target] : cards,
        max_queue_minutes: 30,
        auto_retry_on_busy: true,
        idle_timeout_minutes: 15,
        remember_config: false,
        mount_drive: drive,
        cf_mode: 'none',
        studio_workflows: workflows.map((w) => w.slug),
        studio_auto_precision: auto,
        studio_install_plugins: Boolean(extra.length && install),
        secret_ids: secret ? [secret] : [],
        params: { CACHE_MODELS_ON_DRIVE: drive, ENABLE_ENV_SNAPSHOT: drive },
      });
      onStarting(false);
      onStart(rt, submit);
      if (!submit) toast.success('已绑定新实例', '现在可以提交任务，实例就绪后会自动派发。');
    } catch (e) {
      onStarting(false);
      toast.error('启动未成功', e instanceof Error ? e.message : String(e));
    } finally {
      setStarting(false);
    }
  };
  return (
    <div className="space-y-3 text-xs leading-relaxed text-slate-300">
      {prep?.precision_pair && (
        <label className="flex items-start gap-2">
          <input
            type="checkbox"
            className="mt-0.5"
            checked={auto}
            onChange={(e) => setAuto(e.target.checked)}
          />
          <span>
            按实际显卡切换精度
            <br />
            <span className="text-slate-400">
              {auto
                ? '优先大显存 BF16，L4 和未判定容量的 A100 用 INT8。'
                : `锁定模板精度 ${wf.slug.endsWith('int8') ? 'INT8' : 'BF16'}`}
            </span>
          </span>
        </label>
      )}
      {prep?.size_step && (
        <details>
          <summary className="cursor-pointer text-cyan-200">
            模板依赖：{models.length} 个模型{plugins.length ? `，${plugins.length} 个插件` : ''}
          </summary>
          {auto && <p>以下为所选模板的文件名，实际精度可能切换。</p>}
          <ul className="mt-1 space-y-1 break-all font-mono text-[11px] text-slate-400">
            {[...plugins, ...models].map((name) => (
              <li key={name}>{name}</li>
            ))}
          </ul>
        </details>
      )}
      {runtime ? (
        <p role="status">
          已选 {runtime.session_name}（{STATES[runtime.status]}）。
          {runtime.status === 'waiting_drive_auth'
            ? '请前往实例管理完成 Drive 授权。'
            : runtime.status === 'running'
              ? '派发前检查节点与模型，不会给现有实例补装依赖。'
              : '可以先入队，实例就绪后由后台派发。'}
        </p>
      ) : (
        <>
          <p className="text-slate-400">
            {mock
              ? '模拟模式只生成示意图，不会消耗积分。'
              : '没有可用实例。仅提交任务不会开机，之后需在队列手动派发。'}
          </p>
          {prep?.size_step && (
            <details className="rounded-lg border border-hairline bg-well/50 p-3">
              <summary className="cursor-pointer font-medium text-amber-200">
                按工作流准备新实例{mock ? '（模拟）' : '（消耗 Colab 积分）'}
              </summary>
              {!stationAvailable ? (
                <p className="pt-2">未发现视频工作站。请在笔记本目录配置 {STATION}.ipynb。</p>
              ) : !account ? (
                <p className="pt-2">请先添加 Colab 账户。</p>
              ) : (
                <fieldset className="mt-3 min-w-0 space-y-3" disabled={starting}>
                  <legend className="mb-2">{account.name} · 只准备所选模板和追加后期所需的模型</legend>
                  <label className="block">
                    抢卡策略
                    <select
                      className="console-select mt-1 text-xs"
                      value={target}
                      onChange={(e) => setGpu(e.target.value)}
                    >
                      <option value="">自动回退：{cards.join(' → ')}</option>
                      {cards.map((card) => (
                        <option value={card} key={card}>
                          仅 {card}
                        </option>
                      ))}
                    </select>
                  </label>
                  <p className="text-slate-400">
                    最多排队 30 分钟，空闲 15 分钟后关机。模型下载和空闲时间也可能计费。
                    {cards.includes('T4') && 'T4 为试验候选，可能因精度或显存不兼容失败。'}
                  </p>
                  <label className="block">
                    Hugging Face 密钥
                    <select
                      className="console-select mt-1 text-xs"
                      value={secret}
                      onChange={(e) => setSecret(e.target.value)}
                    >
                      <option value="">
                        {hfSecrets.some((s) => s.auto_inject)
                          ? '使用密钥库的自动注入'
                          : '不额外注入 HF_TOKEN'}
                      </option>
                      {hfSecrets
                        .filter((s) => !s.auto_inject)
                        .map((s) => (
                          <option key={s.id} value={s.id}>
                            {s.name}
                          </option>
                        ))}
                    </select>
                  </label>
                  {gated.length > 0 && (
                    <div className="space-y-1 break-all text-amber-200">
                      <p>
                        以下仓库需分别申请访问。
                        {!hasToken && '若无缓存或工作站登录，请先在密钥库添加 HF_TOKEN。'}
                      </p>
                      {gated.map((repo) => (
                        <a
                          key={repo}
                          className="block underline"
                          target="_blank"
                          rel="noreferrer"
                          href={`https://huggingface.co/${repo}`}
                        >
                          {repo}
                        </a>
                      ))}
                    </div>
                  )}
                  <label className="block">
                    <input
                      type="checkbox"
                      checked={drive}
                      onChange={(e) => setDrive(e.target.checked)}
                    />{' '}
                    使用 Drive 缓存模型（可能需要授权）
                  </label>
                  {extra.length > 0 && (
                    <label className="block break-words">
                      <input
                        type="checkbox"
                        checked={install}
                        onChange={(e) => setInstall(e.target.checked)}
                      />{' '}
                      允许在工作站安装并运行第三方插件及依赖：{extra.join('、')}。仅已预装插件的 Drive
                      快照可跳过安装。
                    </label>
                  )}
                  <label className="block">
                    <input
                      type="checkbox"
                      checked={submit}
                      onChange={(e) => setSubmit(e.target.checked)}
                    />{' '}
                    同时提交当前任务，抢到卡后自动执行
                  </label>
                  <button
                    type="button"
                    disabled={requiresInstall}
                    className="btn-amber w-full text-xs"
                    onClick={(e) => {
                      if (submit && (!e.currentTarget.form?.reportValidity() || !validate())) return;
                      confirmation.current?.showModal();
                    }}
                  >
                    {starting
                      ? '正在申请…'
                      : `${mock ? '启动模拟实例' : '启动计费 GPU'}${submit ? '并提交任务' : '并准备模型'}`}
                  </button>
                  <dialog
                    ref={confirmation}
                    aria-labelledby={titleId}
                    className="m-auto w-[min(92vw,28rem)] space-y-4 rounded-xl border border-hairline bg-surface p-5 text-left text-sm leading-relaxed text-slate-200 backdrop:bg-black/75"
                  >
                    <h3 id={titleId} className="font-semibold">
                      {mock ? '确认启动模拟实例？' : '确认使用 Colab 积分？'}
                    </h3>
                    <p>
                      {account.name} · {target || cards.join(' → ')}
                    </p>
                    <ul className="list-disc space-y-1 pl-5">
                      {workflows.map((w) => (
                        <li key={w.slug}>{w.name}</li>
                      ))}
                    </ul>
                    {gated.length > 0 && !hasToken && !mock && (
                      <p className="text-amber-200">
                        未选密钥。如工作站没有访问权限，下载会失败，已分配的 GPU 仍可能计费。
                      </p>
                    )}
                    {auto && <p>已开启自动精度，按抢到的卡改用 BF16 或 INT8。</p>}
                    {install && extra.length > 0 && (
                      <p className="text-amber-200">将安装第三方插件及依赖：{extra.join('、')}</p>
                    )}
                    <p>
                      {drive ? '使用 Drive 缓存。' : '模型暂存于实例磁盘。'}
                      {submit ? '将同时创建任务，就绪后自动执行。' : '仅启动实例，需单独提交任务。'}空闲
                      15 分钟后关机。
                    </p>
                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => confirmation.current?.close()}
                      >
                        取消
                      </button>
                      <button type="button" className="btn-amber" onClick={() => void launch()}>
                        {mock ? '确认模拟启动' : '确认启动计费 GPU'}
                      </button>
                    </div>
                  </dialog>
                </fieldset>
              )}
            </details>
          )}
        </>
      )}
    </div>
  );
}
