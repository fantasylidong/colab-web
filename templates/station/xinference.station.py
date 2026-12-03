# station: Xinference_AllInOne_Station
# %% [markdown]
# # 🧩 Xinference 全模态一体工作站（LLM / 向量 / 重排 / 生图 / 语音 / 视频）
#
# [Xinference](https://github.com/xorbitsai/inference) 一个服务管所有模态，自带模型库与 Web 管理界面，接口全部 OpenAI 兼容：
#
# | 模态 | 接口 |
# | --- | --- |
# | 对话 / 多模态 LLM | `/v1/chat/completions` |
# | 向量 / 重排 | `/v1/embeddings` · `/v1/rerank` |
# | 生图 | `/v1/images/generations` · `/v1/images/variations` |
# | 语音 | `/v1/audio/speech` · `/v1/audio/transcriptions` |
# | 视频 | `/v1/video/generations` |
#
# 每个模型首次启动时，Xinference 会为它自动准备独立虚拟环境并安装所需引擎，所以**首次拉起某个模型会比较慢**。
# 本笔记关闭了 Xinference 自带的账号体系，改由前置的 **API Key 鉴权代理**统一把守端口；
# 浏览器访问管理界面时打开 `http://<地址>/?cw_token=<API Key>` 即可。

# %%
#@title 2️⃣ 安装 Xinference（独立虚拟环境） { display-mode: "form" }
#@markdown 留空安装最新版；需要固定版本时填版本号。
XINFERENCE_VERSION = "" #@param {type:"string"}

# @@BOOTSTRAP
venv = cw.ensure_venv(cw.HOME / "venvs" / "xinference", python_version="3.12")
spec = "xinference" + (f"=={XINFERENCE_VERSION.strip()}" if XINFERENCE_VERSION.strip() else "")
# aiohttp 供前置鉴权代理使用
cw.venv_pip_install(venv, [spec, "aiohttp"])

cw.write_state("xinference_install", {"venv": str(venv)})
cw.emit("install_done", station="xinference", package=spec)
print(f"✅ Xinference 已安装到 {venv}")

# %%
#@title 3️⃣ 启动 Xinference 并拉起模型 { display-mode: "form" }
#@markdown ### 要自动拉起的模型：每个模型一段 `xinference launch` 参数，多个模型用 `;` 分隔
#@markdown 例：`--model-name bge-m3 --model-type embedding --model-engine sentence_transformers; --model-name whisper-large-v3 --model-type audio`
#@markdown 模型名与可用引擎以 Xinference 模型库为准，也可以留空，启动后在 Web 界面里点选。
LAUNCH_SPECS = "--model-name bge-m3 --model-type embedding --model-engine sentence_transformers" #@param {type:"string"}
#@markdown 模型下载源
MODEL_SOURCE = "huggingface" #@param ["huggingface", "modelscope"]
#@markdown ### 对外端口与鉴权（API_KEY 留空自动生成；由 Colab Web 拉起时自动使用控制面下发的 Key）
PORT = 9997 #@param {type:"integer"}
API_KEY = "" #@param {type:"string"}
ENABLE_PUBLIC_TUNNEL = True #@param {type:"boolean"}
WAIT_TIMEOUT_MINUTES = 30 #@param {type:"integer"}

# @@BOOTSTRAP
import os
import shlex
import subprocess

install = cw.read_state("xinference_install")
if not install.get("venv"):
    raise RuntimeError("❌ 请先运行第 2️⃣ 步安装 Xinference。")
venv = install["venv"]

api_key = cw.resolve_api_key(API_KEY, "xinference")
internal_port = int(PORT) + 1  # Xinference 只听内部端口，对外端口由鉴权代理把守

for old_pid in (cw.read_state("xinference").get("pids") or {}).values():
    cw.stop_pid(old_pid)
subprocess.run(["pkill", "-f", "xinference-local"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
cw.free_port(internal_port)

home = cw.HOME / "xinference_home"
home.mkdir(parents=True, exist_ok=True)
env = dict(
    os.environ,
    PATH=f"{venv}/bin:" + os.environ.get("PATH", ""),
    XINFERENCE_HOME=str(home),
    XINFERENCE_MODEL_SRC=MODEL_SOURCE,
    # 关闭内置账号体系：鉴权统一交给前置代理（否则首次启动需要在网页上手动创建管理员）
    XINFERENCE_AUTH_ADVANCED="false",
)
log_path = cw.STATE_DIR / "xinference_server.log"
server = cw.start_background(
    [f"{venv}/bin/xinference-local", "--host", "127.0.0.1", "--port", str(internal_port)], log_path, env=env
)
internal_base = f"http://127.0.0.1:{internal_port}"
cw.wait_http(f"{internal_base}/v1/models", timeout_minutes=5, proc=server, log_path=log_path, label="Xinference")

launched, failed = [], []
for raw_spec in [s.strip() for s in LAUNCH_SPECS.split(";") if s.strip()]:
    print(f"\n🚀 xinference launch {raw_spec}")
    result = cw.run(
        [f"{venv}/bin/xinference", "launch", "--endpoint", internal_base, *shlex.split(raw_spec)],
        env=env,
        check=False,
    )
    (launched if result.returncode == 0 else failed).append(raw_spec)
    if result.returncode != 0:
        print("⚠️ 该模型拉起失败（模型名 / 引擎是否正确？），已跳过，可稍后在 Web 界面重试。")

proxy = cw.start_auth_proxy(PORT, internal_port, api_key, python=f"{venv}/bin/python")
cw.wait_http(
    f"http://127.0.0.1:{PORT}/v1/models",
    headers=cw.auth_headers(api_key),
    timeout_minutes=2,
    proc=proxy,
    log_path=cw.STATE_DIR / f"auth_proxy_{PORT}.log",
    label="鉴权代理",
)

public_url = cw.open_public_tunnel(PORT, enabled=ENABLE_PUBLIC_TUNNEL)
cw.announce(
    "xinference",
    PORT,
    api_key,
    public_url=public_url,
    routes=[
        "POST /v1/chat/completions · /v1/embeddings · /v1/rerank",
        "POST /v1/images/generations · /v1/audio/speech · /v1/audio/transcriptions · /v1/video/generations",
        "Web 管理界面：/?cw_token=<API Key>",
    ],
    extra={
        "pids": {"server": server.pid, "proxy": proxy.pid},
        "internal_port": internal_port,
        "launched": launched,
        "failed": failed,
    },
)

# %%
#@title 4️⃣ 查看已拉起的模型并做接口自检 { display-mode: "form" }

# @@BOOTSTRAP
import json

rt = cw.read_state("xinference")
if not rt.get("port"):
    raise RuntimeError("❌ 请先运行第 3️⃣ 步启动服务。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])

status, body = cw.http_request(f"{base}/v1/models", headers=headers)
if status != 200:
    raise RuntimeError(f"❌ 无法访问 Xinference HTTP {status}: {body[:300]!r}")
models = cw.model_list(body)
if not models:
    print("（尚未拉起任何模型，可在 Web 界面或第 5️⃣ 步追加）")
for item in models:
    print(f"  · {item.get('id')}  [{item.get('model_type', '?')}]")

embedding = next((m for m in models if m.get("model_type") == "embedding"), None)
if embedding:
    status, body = cw.http_request(
        f"{base}/v1/embeddings", method="POST", headers=headers, json_body={"model": embedding["id"], "input": "hello colab"}
    )
    if status == 200:
        print(f"🧮 向量自检通过：{embedding['id']} 维度 {len(json.loads(body)['data'][0]['embedding'])}")
    else:
        print(f"⚠️ 向量自检失败 HTTP {status}: {body[:200]!r}")
cw.emit("benchmark", station="xinference", models=[m.get("id") for m in models])

# %%
#@title 5️⃣ 运维面板：状态 / 追加模型 / 日志 / 停止 { display-mode: "form" }
ACTION = "查看状态与已拉起模型" #@param ["查看状态与已拉起模型", "追加拉起模型", "查看最近 60 行日志", "停止 Xinference 服务"]
#@markdown 「追加拉起模型」时填写（格式同第 3️⃣ 步的 LAUNCH_SPECS，多个用 `;` 分隔）
EXTRA_LAUNCH_SPECS = "" #@param {type:"string"}

# @@BOOTSTRAP
import json
import os
import shlex
import subprocess

rt = cw.read_state("xinference")
if not rt.get("port"):
    raise RuntimeError("❌ 服务尚未启动，请先运行第 3️⃣ 步。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])
venv = cw.read_state("xinference_install").get("venv", "")
internal_base = f"http://127.0.0.1:{rt['internal_port']}"

if ACTION == "查看状态与已拉起模型":
    print("🖥️ GPU:", cw.gpu_summary() or "未检测到")
    alive = cw.pid_alive((rt.get("pids") or {}).get("server"))
    print("🟢 Xinference 运行中" if alive else "🔴 Xinference 未运行")
    status, body = cw.http_request(f"{base}/v1/models", headers=headers)
    if status == 200:
        for item in cw.model_list(body):
            print(f"  · {item.get('id')}  [{item.get('model_type', '?')}]")
    cw.emit("status", station="xinference", alive=alive)
elif ACTION == "追加拉起模型":
    specs = [s.strip() for s in EXTRA_LAUNCH_SPECS.split(";") if s.strip()]
    if not specs:
        raise ValueError("请在 EXTRA_LAUNCH_SPECS 填写 xinference launch 参数。")
    env = dict(os.environ, PATH=f"{venv}/bin:" + os.environ.get("PATH", ""))
    for raw_spec in specs:
        cw.run([f"{venv}/bin/xinference", "launch", "--endpoint", internal_base, *shlex.split(raw_spec)], env=env, check=False)
    cw.emit("models_launched", station="xinference", specs=specs)
elif ACTION == "查看最近 60 行日志":
    print(cw.tail(cw.STATE_DIR / "xinference_server.log", 60))
else:
    for pid in (rt.get("pids") or {}).values():
        cw.stop_pid(pid)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cw.emit("service_stopped", station="xinference")
    print("🛑 Xinference 与鉴权代理已停止（Colab VM 仍在运行，记得断开运行时以停止计费）。")
