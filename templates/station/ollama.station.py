# station: Ollama_Multimodal_Station
# %% [markdown]
# # 🦙 Ollama 多模态模型工作站（聊天 / 看图 / 工具调用 / 向量 / 语音）
#
# 用 [Ollama](https://github.com/ollama/ollama) 在 Colab GPU 上一键拉起任意模型库里的模型，对外提供：
#
# * **OpenAI 兼容**：`/v1/chat/completions`（流式、看图、工具调用）、`/v1/completions`、`/v1/responses`、`/v1/embeddings`、`/v1/audio/speech`、`/v1/audio/transcriptions`
# * **Anthropic 兼容**：`/v1/messages`（可直接给 Claude Code 用）
# * **Ollama 原生 API**：`/api/*`
#
# Ollama 本身没有鉴权，本笔记会在它前面架一层 **API Key 鉴权代理**，公网端口只有带 Key 才能访问。
#
# > 多个模型用逗号分隔，按需自动加载/卸载；语音合成与转写需要拉取支持对应能力的模型（见 Ollama 模型库的能力标签）。
#
# > **新架构模型**（例如 `qwen4`）需要较新的 Ollama：第 2️⃣ 步留空即安装最新版。模型权重超过显卡显存时，
# > 超出的部分会由 CPU 计算，速度明显变慢，第 3️⃣ 步会给出提醒；`qwen4`（约 37 GB）建议用 A100 / H100 / G4。

# %%
#@title 2️⃣ 安装 Ollama { display-mode: "form" }
#@markdown 留空安装最新稳定版；需要固定版本时填版本号（如 `0.40.12`）。
OLLAMA_VERSION = "" #@param {type:"string"}

# @@BOOTSTRAP
import os
import shutil

# 官方安装脚本解压 .tar.zst 需要 zstd；pciutils 用于识别显卡
cw.run("apt-get install -y -qq zstd pciutils > /dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq zstd pciutils)")

install_env = dict(os.environ, OLLAMA_NO_START="1")
if OLLAMA_VERSION.strip():
    install_env["OLLAMA_VERSION"] = OLLAMA_VERSION.strip()
cw.run("curl -fsSL https://ollama.com/install.sh | sh", env=install_env)

ollama_bin = shutil.which("ollama")
if not ollama_bin:
    raise RuntimeError("❌ Ollama 安装失败：未找到 ollama 可执行文件，请查看上方安装日志。")
cw.write_state("ollama_install", {"bin": ollama_bin})
cw.emit("install_done", station="ollama", bin=ollama_bin)
print(f"✅ Ollama 已安装：{ollama_bin}")

# %%
#@title 3️⃣ 启动 Ollama 服务并拉取模型 { display-mode: "form" }
#@markdown ### 要拉取的模型（逗号分隔，名称见 https://ollama.com/library ；也可写 `hf.co/<用户>/<GGUF 仓库>:<量化>`）
MODELS = "gemma3:12b, nomic-embed-text" #@param {type:"string"}
#@markdown ### 运行参数
CONTEXT_LENGTH = 16384 #@param {type:"integer"}
KEEP_ALIVE = "30m" #@param {type:"string"}
MAX_LOADED_MODELS = 2 #@param {type:"integer"}
NUM_PARALLEL = 2 #@param {type:"integer"}
#@markdown ### 对外端口与鉴权（API_KEY 留空自动生成；由 Colab Web 拉起时自动使用控制面下发的 Key）
PORT = 11434 #@param {type:"integer"}
API_KEY = "" #@param {type:"string"}
#@markdown 手动运行时是否开一个临时公网地址（Colab Web 托管时由控制面负责公网接入）
ENABLE_PUBLIC_TUNNEL = True #@param {type:"boolean"}
WAIT_TIMEOUT_MINUTES = 30 #@param {type:"integer"}

# @@BOOTSTRAP
import json
import os
import subprocess

install = cw.read_state("ollama_install")
if not install.get("bin"):
    raise RuntimeError("❌ 请先运行第 2️⃣ 步安装 Ollama。")
ollama_bin = install["bin"]

api_key = cw.resolve_api_key(API_KEY, "ollama")
internal_port = int(PORT) + 1  # Ollama 只听内部端口，对外端口由鉴权代理把守

# 清理上一次运行留下的进程
previous = cw.read_state("ollama")
for old_pid in (previous.get("pids") or {}).values():
    cw.stop_pid(old_pid)
subprocess.run(["pkill", "-f", "ollama serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
cw.free_port(internal_port)

models_dir = cw.HOME / "ollama_models"
models_dir.mkdir(parents=True, exist_ok=True)
serve_env = dict(
    os.environ,
    OLLAMA_HOST=f"127.0.0.1:{internal_port}",
    OLLAMA_MODELS=str(models_dir),
    OLLAMA_KEEP_ALIVE=KEEP_ALIVE.strip() or "30m",
    OLLAMA_CONTEXT_LENGTH=str(int(CONTEXT_LENGTH)),
    OLLAMA_MAX_LOADED_MODELS=str(int(MAX_LOADED_MODELS)),
    OLLAMA_NUM_PARALLEL=str(int(NUM_PARALLEL)),
    OLLAMA_FLASH_ATTENTION="1",
)
server_log = cw.STATE_DIR / "ollama_server.log"
server = cw.start_background([ollama_bin, "serve"], server_log, env=serve_env)
internal_base = f"http://127.0.0.1:{internal_port}"
cw.wait_http(f"{internal_base}/api/version", timeout_minutes=3, proc=server, log_path=server_log, label="Ollama")

status, body = cw.http_request(f"{internal_base}/api/version")
ollama_version = (json.loads(body).get("version") if status == 200 else "") or "未知"
print(f"🦙 Ollama {ollama_version}")


def explain_pull_failure(model, error, version):
    """Turn the server's reason for a failed pull into what to do about it."""
    low = (error or "").lower()
    if "newer version of ollama" in low:
        return (
            f"模型 {model} 需要比 {version} 更新的 Ollama。把第 2️⃣ 步的 OLLAMA_VERSION 留空（安装最新版）"
            "后重新运行第 2️⃣、3️⃣ 步。"
        )
    if any(hint in low for hint in ("file does not exist", "not found", "manifest unknown")):
        return f"模型库里没有 {model}：请到 https://ollama.com/library 核对名称和标签。"
    if "no space left" in low:
        return f"磁盘空间不足，放不下 {model}：换更小的量化，或先删掉不用的模型。"
    return f"模型 {model} 拉取失败：{(error or '原因未知，见上方输出').strip()[:300]}"


def vram_fit_warnings(sizes, vram_gib):
    """Models whose weights alone do not fit the GPU: the overflow runs on the CPU, much slower."""
    warnings = []
    for name, size_bytes in sizes:
        size_gib = size_bytes / 1024**3
        if vram_gib > 0 and size_gib > vram_gib * 0.92:
            warnings.append(
                f"{name} 的权重约 {size_gib:.1f} GB，当前显卡只有 {vram_gib:.0f} GB 显存：超出部分会放进内存由 CPU "
                "计算，速度明显变慢。建议换显存更大的显卡（A100 / H100 / G4），或拉取更小的量化版本。"
            )
    return warnings


models = cw.split_list(MODELS)
failed = []
pull_errors = {}
for model in models:
    print(f"\n⬇️ 正在拉取模型 {model} ...")
    result = cw.run([ollama_bin, "pull", model], env=serve_env, check=False)
    if result.returncode != 0:
        failed.append(model)
        # The CLI streams its progress to the log; ask the server once more for the actual reason.
        status, body = cw.http_request(
            f"{internal_base}/api/pull", method="POST", json_body={"model": model, "stream": False}, timeout=20
        )
        try:
            reason = json.loads(body).get("error", "") if status else ""
        except ValueError:
            reason = ""
        pull_errors[model] = explain_pull_failure(model, reason, ollama_version)
        print("⚠️", pull_errors[model], "已跳过。")
ready_models = [m for m in models if m not in failed]

status, body = cw.http_request(f"{internal_base}/api/tags")
pulled_sizes = [(m.get("name", ""), int(m.get("size") or 0)) for m in json.loads(body).get("models", [])] if status == 200 else []
fit_warnings = vram_fit_warnings(pulled_sizes, cw.gpu_memory_gib())
for warning in fit_warnings:
    print("⚠️", warning)

proxy = cw.start_auth_proxy(PORT, internal_port, api_key)
cw.wait_http(
    f"http://127.0.0.1:{PORT}/api/version",
    headers=cw.auth_headers(api_key),
    timeout_minutes=max(1, int(WAIT_TIMEOUT_MINUTES)),
    proc=proxy,
    log_path=cw.STATE_DIR / f"auth_proxy_{PORT}.log",
    label="鉴权代理",
)

public_url = cw.open_public_tunnel(PORT, enabled=ENABLE_PUBLIC_TUNNEL)
cw.announce(
    "ollama",
    PORT,
    api_key,
    public_url=public_url,
    routes=[
        "POST /v1/chat/completions   （OpenAI，支持流式 / 看图 / 工具调用）",
        "POST /v1/messages           （Anthropic，可接 Claude Code）",
        "POST /v1/embeddings · /v1/responses · /v1/completions",
        "POST /v1/audio/speech · /v1/audio/transcriptions   （需拉取语音模型）",
    ],
    extra={
        "pids": {"server": server.pid, "proxy": proxy.pid},
        "internal_port": internal_port,
        "models": ready_models,
        "failed_models": failed,
        "pull_errors": pull_errors,
        "fit_warnings": fit_warnings,
        "ollama_version": ollama_version,
    },
)

# %%
#@title 4️⃣ 连通性与速度测试 { display-mode: "form" }
#@markdown 留空则自动选用第一个已拉取的对话模型。
TEST_MODEL = "" #@param {type:"string"}
TEST_PROMPT = "用三句话介绍一下你自己，并说明你能处理哪些类型的输入。" #@param {type:"string"}

# @@BOOTSTRAP
import json
import time

rt = cw.read_state("ollama")
if not rt.get("port"):
    raise RuntimeError("❌ 请先运行第 3️⃣ 步启动服务。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])

status, body = cw.http_request(f"{base}/v1/models", headers=headers)
served = [m["id"] for m in cw.model_list(body)] if status == 200 else []
print("📦 已就绪模型:", ", ".join(served) or "（无）")

model = TEST_MODEL.strip() or next((m for m in served if "embed" not in m.lower()), "")
if not model:
    raise RuntimeError("❌ 没有可用于对话的模型，请在第 3️⃣ 步的 MODELS 中加入一个对话模型。")

t0 = time.perf_counter()
status, body = cw.http_request(
    f"{base}/v1/chat/completions",
    method="POST",
    headers=headers,
    # 思考型模型（qwen4、deepseek-r1 等）先输出思考再作答，额度要留够
    json_body={"model": model, "messages": [{"role": "user", "content": TEST_PROMPT}], "max_tokens": 2048},
    timeout=900,
)
elapsed = time.perf_counter() - t0
if status != 200:
    raise RuntimeError(f"❌ 对话测试失败 HTTP {status}: {body[:400]!r}")
data = json.loads(body)
tokens = (data.get("usage") or {}).get("completion_tokens") or 0
message = data["choices"][0]["message"]
answer = message.get("content") or ""
thinking = message.get("reasoning") or message.get("reasoning_content") or ""
if thinking:
    print(f"\n💭 {model} 先思考了约 {len(thinking)} 个字符（接口里在 message.reasoning 字段）。")
if not answer and thinking:
    print("⚠️ 输出额度全部用在了思考上，还没开始作答：调用时请调大 max_tokens，或降低 reasoning_effort。")
print(f"\n🧪 {model} 回复：\n{answer}\n")
print(f"⏱️ 用时 {elapsed:.1f}s（含首次加载），生成 {tokens} tokens，约 {tokens / max(elapsed, 0.01):.1f} tok/s")
cw.emit("benchmark", station="ollama", model=model, seconds=round(elapsed, 2), completion_tokens=tokens)

# %%
#@title 5️⃣ 运维面板：状态 / 追加模型 / 日志 / 停止 { display-mode: "form" }
ACTION = "查看状态与已加载模型" #@param ["查看状态与已加载模型", "追加拉取模型", "查看最近 60 行日志", "停止 Ollama 服务"]
#@markdown 「追加拉取模型」时填写（逗号分隔）
EXTRA_MODELS = "" #@param {type:"string"}

# @@BOOTSTRAP
import json
import os
import subprocess

rt = cw.read_state("ollama")
if not rt.get("port"):
    raise RuntimeError("❌ 服务尚未启动，请先运行第 3️⃣ 步。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])
cli_env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{rt['internal_port']}")
ollama_bin = cw.read_state("ollama_install").get("bin", "ollama")

if ACTION == "查看状态与已加载模型":
    print("🖥️ GPU:", cw.gpu_summary() or "未检测到")
    alive = cw.pid_alive((rt.get("pids") or {}).get("server"))
    print("🟢 Ollama 运行中" if alive else "🔴 Ollama 未运行")
    subprocess.run([ollama_bin, "list"], env=cli_env)
    subprocess.run([ollama_bin, "ps"], env=cli_env)
    cw.emit("status", station="ollama", alive=alive)
elif ACTION == "追加拉取模型":
    wanted = cw.split_list(EXTRA_MODELS)
    if not wanted:
        raise ValueError("请在 EXTRA_MODELS 填写要拉取的模型名。")
    for model in wanted:
        cw.run([ollama_bin, "pull", model], env=cli_env, check=False)
    rt["models"] = sorted(set(rt.get("models", [])) | set(wanted))
    cw.write_state("ollama", rt)
    cw.emit("models_pulled", station="ollama", models=wanted)
elif ACTION == "查看最近 60 行日志":
    print(cw.tail(cw.STATE_DIR / "ollama_server.log", 60))
else:
    for pid in (rt.get("pids") or {}).values():
        cw.stop_pid(pid)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cw.emit("service_stopped", station="ollama")
    print("🛑 Ollama 与鉴权代理已停止（Colab VM 仍在运行，记得断开运行时以停止计费）。")
