# station: Universal_App_Launcher
# %% [markdown]
# # 🚀 通用应用启动器（把任意 GitHub 项目部署到 Colab GPU）
#
# 没有专用笔记的项目用这个：填 **仓库地址 + 安装命令 + 启动命令 + 端口**，即可把任意带 HTTP 接口或网页界面的项目
# （各类 TTS / 音乐 / 3D / OCR 服务、Gradio / Streamlit 演示、自己写的 FastAPI 服务……）拉起来并接入 Colab Web 网关。
#
# * 默认在**独立虚拟环境**里安装依赖，不污染 Colab 自带环境
# * 应用自己没有鉴权时，可在前面自动架一层 **API Key 鉴权代理**（支持流式响应与 WebSocket）
# * 启动命令里可用占位符：`{PORT}`（应用应监听的端口）、`{API_KEY}`、`{APP_DIR}`
#
# 不填仓库地址时会启动一个最小演示服务，方便先验证链路。部署后通过网关的
# `/gateway/proxy/<实例名>/...` 访问应用的任意路径；若应用实现了 OpenAI 兼容路由，`/gateway/v1/*` 也可直接使用。

# %%
#@title 2️⃣ 拉取代码并安装依赖 { display-mode: "form" }
#@markdown ### 代码来源（留空则使用内置演示服务）
GIT_REPO_URL = "" #@param {type:"string"}
#@markdown 分支 / 标签 / 提交（留空用默认分支）
GIT_REF = "" #@param {type:"string"}
#@markdown ### 依赖安装
USE_ISOLATED_VENV = True #@param {type:"boolean"}
PYTHON_VERSION = "3.12" #@param ["3.10", "3.11", "3.12", "3.13"]
#@markdown 需要的系统包（空格分隔，如 `ffmpeg espeak-ng`，可留空）
APT_PACKAGES = "" #@param {type:"string"}
#@markdown 安装命令（在仓库目录内执行，多条用 `&&` 连接；虚拟环境里的 pip 请写 `uv pip install ...`）
SETUP_COMMANDS = "" #@param {type:"string"}

# @@BOOTSTRAP
import os
import re

app_dir = cw.HOME / "app"
repo_url = GIT_REPO_URL.strip()
if repo_url:
    if not re.match(r"^(https://|git@)[\w.@:/~-]+$", repo_url):
        raise ValueError("GIT_REPO_URL 请填写 https:// 或 git@ 开头的仓库地址。")
    if (app_dir / ".git").exists():
        cw.run(["git", "fetch", "--tags", "origin"], cwd=str(app_dir))
    else:
        cw.run(["git", "clone", repo_url, str(app_dir)])
    if GIT_REF.strip():
        cw.run(["git", "checkout", GIT_REF.strip()], cwd=str(app_dir))
else:
    app_dir.mkdir(parents=True, exist_ok=True)
    print("ℹ️ 未填写仓库地址，将使用内置演示服务。")

if APT_PACKAGES.strip():
    packages = APT_PACKAGES.split()
    if not all(re.match(r"^[a-z0-9][a-z0-9+.-]*$", p) for p in packages):
        raise ValueError("APT_PACKAGES 只能填写以空格分隔的软件包名。")
    cw.run("apt-get update -qq")
    cw.run(["apt-get", "install", "-y", "-qq", *packages])

env = dict(os.environ)
venv_dir = ""
if USE_ISOLATED_VENV:
    venv_dir = str(cw.ensure_venv(cw.HOME / "venvs" / "app", python_version=PYTHON_VERSION))
    env["VIRTUAL_ENV"] = venv_dir
    env["PATH"] = f"{venv_dir}/bin:" + env.get("PATH", "")

if SETUP_COMMANDS.strip():
    cw.run(SETUP_COMMANDS.strip(), env=env, cwd=str(app_dir))

cw.write_state("app_install", {"app_dir": str(app_dir), "venv": venv_dir, "repo": repo_url})
cw.emit("install_done", station="app", repo=repo_url)
print(f"✅ 代码目录：{app_dir}" + (f" ｜ 虚拟环境：{venv_dir}" if venv_dir else ""))

# %%
#@title 3️⃣ 启动应用 { display-mode: "form" }
#@markdown ### 启动命令（在仓库目录内执行；`{PORT}` 会替换成应用应监听的端口）
#@markdown 例：`python app.py --host 127.0.0.1 --port {PORT}`、`uvicorn main:app --port {PORT}`、`python demo.py --server-port {PORT}`
START_COMMAND = "python -m http.server {PORT} --bind 127.0.0.1" #@param {type:"string"}
#@markdown 就绪检查路径（应用启动完成后该路径应返回 200）
HEALTH_PATH = "/" #@param {type:"string"}
#@markdown 额外环境变量，`KEY=VALUE` 用 `;` 分隔（敏感值建议放 Colab Web 的「密钥与配置库」自动注入）
EXTRA_ENV = "" #@param {type:"string"}
#@markdown ### 鉴权方式
AUTH_MODE = "前置 API Key 鉴权代理（应用本身没有鉴权时选这个）" #@param ["前置 API Key 鉴权代理（应用本身没有鉴权时选这个）", "应用自带鉴权（直接暴露，启动命令里用 {API_KEY}）"]
#@markdown ### 对外端口（API_KEY 留空自动生成；由 Colab Web 拉起时自动使用控制面下发的 Key）
PORT = 7860 #@param {type:"integer"}
API_KEY = "" #@param {type:"string"}
ENABLE_PUBLIC_TUNNEL = True #@param {type:"boolean"}
WAIT_TIMEOUT_MINUTES = 20 #@param {type:"integer"}

# @@BOOTSTRAP
import os

install = cw.read_state("app_install")
if not install.get("app_dir"):
    raise RuntimeError("❌ 请先运行第 2️⃣ 步。")
app_dir, venv_dir = install["app_dir"], install.get("venv", "")

api_key = cw.resolve_api_key(API_KEY, "app")
use_proxy = AUTH_MODE.startswith("前置")
app_port = int(PORT) + 1 if use_proxy else int(PORT)

for old_pid in (cw.read_state("app").get("pids") or {}).values():
    cw.stop_pid(old_pid)
cw.free_port(app_port)

env = dict(os.environ, PORT=str(app_port), API_KEY=api_key)
if venv_dir:
    env["VIRTUAL_ENV"] = venv_dir
    env["PATH"] = f"{venv_dir}/bin:" + env.get("PATH", "")
for pair in [p.strip() for p in EXTRA_ENV.split(";") if p.strip()]:
    key, sep, value = pair.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"EXTRA_ENV 格式错误：{pair!r}（应为 KEY=VALUE）")
    env[key.strip()] = value.strip()

command = (
    START_COMMAND.strip()
    .replace("{PORT}", str(app_port))
    .replace("{API_KEY}", api_key)
    .replace("{APP_DIR}", app_dir)
)
if not command:
    raise ValueError("请填写 START_COMMAND。")

log_path = cw.STATE_DIR / "app_server.log"
print("▶ 启动命令:", command.replace(api_key, cw.mask(api_key)))
server = cw.start_background(command, log_path, env=env, cwd=app_dir)

health_path = "/" + HEALTH_PATH.strip().lstrip("/")
app_headers = {} if use_proxy else cw.auth_headers(api_key)
cw.wait_http(
    f"http://127.0.0.1:{app_port}{health_path}",
    headers=app_headers,
    timeout_minutes=max(1, int(WAIT_TIMEOUT_MINUTES)),
    proc=server,
    log_path=log_path,
    label="应用",
)

pids = {"server": server.pid}
if use_proxy:
    proxy = cw.start_auth_proxy(PORT, app_port, api_key)
    pids["proxy"] = proxy.pid
    cw.wait_http(
        f"http://127.0.0.1:{PORT}{health_path}",
        headers=cw.auth_headers(api_key),
        timeout_minutes=2,
        proc=proxy,
        log_path=cw.STATE_DIR / f"auth_proxy_{PORT}.log",
        label="鉴权代理",
    )

public_url = cw.open_public_tunnel(PORT, enabled=ENABLE_PUBLIC_TUNNEL)
cw.announce(
    "app",
    PORT,
    api_key,
    public_url=public_url,
    routes=[
        "任意路径：经 Colab Web 网关 /gateway/proxy/<实例名>/... 访问",
        "浏览器访问网页界面：/?cw_token=<API Key>" if use_proxy else "鉴权由应用自身负责",
    ],
    extra={"pids": pids, "app_port": app_port, "auth_proxy": use_proxy, "health_path": health_path},
)

# %%
#@title 4️⃣ 运维面板：状态 / 日志 / 停止 { display-mode: "form" }
ACTION = "查看状态" #@param ["查看状态", "查看最近 80 行日志", "停止应用"]

# @@BOOTSTRAP
import subprocess

rt = cw.read_state("app")
if not rt.get("port"):
    raise RuntimeError("❌ 应用尚未启动，请先运行第 3️⃣ 步。")

if ACTION == "查看状态":
    print("🖥️ GPU:", cw.gpu_summary() or "未检测到")
    alive = cw.pid_alive((rt.get("pids") or {}).get("server"))
    print("🟢 应用运行中" if alive else "🔴 应用未运行")
    status, _ = cw.http_request(
        f"{rt['local_base_url']}{rt.get('health_path', '/')}", headers=cw.auth_headers(rt["api_key"]), timeout=5
    )
    print(f"🌡️ 就绪检查 HTTP {status}")
    cw.emit("status", station="app", alive=alive, http_status=status)
elif ACTION == "查看最近 80 行日志":
    print(cw.tail(cw.STATE_DIR / "app_server.log", 80))
else:
    for pid in (rt.get("pids") or {}).values():
        cw.stop_pid(pid)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cw.emit("service_stopped", station="app")
    print("🛑 应用已停止（Colab VM 仍在运行，记得断开运行时以停止计费）。")
