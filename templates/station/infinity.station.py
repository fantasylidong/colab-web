# station: Infinity_Embedding_Rerank_Station
# %% [markdown]
# # ♾️ Infinity 向量与重排工作站（Embedding / Rerank，给 RAG 用）
#
# 基于 [Infinity](https://github.com/michaelfeil/infinity)（Python v2 服务端，无需 Docker）同时部署多个向量模型与重排模型：
#
# * **向量**：`POST /v1/embeddings`（OpenAI 兼容，支持任意 sentence-transformers / BGE / Qwen3-Embedding 等 Hugging Face 模型）
# * **重排**：`POST /v1/rerank`（Cohere / Jina 风格）
# * `GET /v1/models` 列出已加载模型
#
# Infinity 原生支持 API Key，安装在独立虚拟环境里。小模型用 T4 即可，大模型（如 8B 级向量模型）建议 L4 / A100。

# %%
#@title 2️⃣ 安装 Infinity（独立虚拟环境） { display-mode: "form" }
#@markdown 留空安装最新版 `infinity-emb`；需要固定版本时填版本号。
INFINITY_VERSION = "" #@param {type:"string"}

# @@BOOTSTRAP
venv = cw.ensure_venv(cw.HOME / "venvs" / "infinity", python_version="3.12")
spec = "infinity-emb[all]" + (f"=={INFINITY_VERSION.strip()}" if INFINITY_VERSION.strip() else "")
cw.venv_pip_install(venv, [spec])

cw.write_state("infinity_install", {"venv": str(venv)})
cw.emit("install_done", station="infinity", package=spec)
print(f"✅ Infinity 已安装到 {venv}")

# %%
#@title 3️⃣ 启动向量 / 重排服务 { display-mode: "form" }
#@markdown ### 向量模型（Hugging Face 仓库 ID，逗号分隔可多个）
EMBEDDING_MODELS = "BAAI/bge-m3" #@param {type:"string"}
#@markdown ### 重排模型（逗号分隔，可留空）
RERANK_MODELS = "BAAI/bge-reranker-v2-m3" #@param {type:"string"}
#@markdown ### 推理设置
ENGINE = "torch" #@param ["torch", "optimum"]
BATCH_SIZE = 32 #@param {type:"integer"}
#@markdown ### 对外端口与鉴权（API_KEY 留空自动生成；由 Colab Web 拉起时自动使用控制面下发的 Key）
PORT = 7997 #@param {type:"integer"}
API_KEY = "" #@param {type:"string"}
ENABLE_PUBLIC_TUNNEL = True #@param {type:"boolean"}
WAIT_TIMEOUT_MINUTES = 20 #@param {type:"integer"}

# @@BOOTSTRAP
import os

install = cw.read_state("infinity_install")
if not install.get("venv"):
    raise RuntimeError("❌ 请先运行第 2️⃣ 步安装 Infinity。")
venv = install["venv"]

embedding_models = cw.split_list(EMBEDDING_MODELS)
rerank_models = cw.split_list(RERANK_MODELS)
all_models = list(dict.fromkeys(embedding_models + rerank_models))
if not all_models:
    raise ValueError("请至少填写一个向量模型或重排模型。")

api_key = cw.resolve_api_key(API_KEY, "infinity")
for old_pid in (cw.read_state("infinity").get("pids") or {}).values():
    cw.stop_pid(old_pid)
cw.free_port(PORT)

device = "cuda" if cw.gpu_summary() else "cpu"
cmd = [f"{venv}/bin/infinity_emb", "v2"]
for model_id in all_models:
    cmd += ["--model-id", model_id]
cmd += [
    "--engine", ENGINE,
    "--device", device,
    "--batch-size", str(int(BATCH_SIZE)),
    "--host", "127.0.0.1",
    "--port", str(int(PORT)),
    "--url-prefix", "/v1",  # 让路由变成 OpenAI 风格的 /v1/embeddings、/v1/rerank
]

hf_home = cw.HOME / "hf_cache"
hf_home.mkdir(parents=True, exist_ok=True)
env = dict(
    os.environ,
    INFINITY_API_KEY=api_key,  # 走环境变量，避免 Key 出现在进程命令行里
    HF_HOME=str(hf_home),
    LD_LIBRARY_PATH=cw.nvidia_library_path(venv),
    INFINITY_ANONYMOUS_USAGE_STATS="0",
    DO_NOT_TRACK="1",
)
log_path = cw.STATE_DIR / "infinity_server.log"
print(f"🚀 设备 {device}，加载模型：{', '.join(all_models)}")
server = cw.start_background(cmd, log_path, env=env)

base = f"http://127.0.0.1:{PORT}"
cw.wait_http(
    [f"{base}/v1/models", f"{base}/v1/health", f"{base}/health"],
    headers=cw.auth_headers(api_key),
    timeout_minutes=max(1, int(WAIT_TIMEOUT_MINUTES)),
    proc=server,
    log_path=log_path,
    label="Infinity",
)

public_url = cw.open_public_tunnel(PORT, enabled=ENABLE_PUBLIC_TUNNEL)
cw.announce(
    "infinity",
    PORT,
    api_key,
    public_url=public_url,
    routes=[
        f"POST /v1/embeddings   （model: {', '.join(embedding_models) or '—'}）",
        f"POST /v1/rerank       （model: {', '.join(rerank_models) or '—'}）",
        "GET  /v1/models",
    ],
    extra={
        "pids": {"server": server.pid},
        "embedding_models": embedding_models,
        "rerank_models": rerank_models,
        "device": device,
    },
)

# %%
#@title 4️⃣ 测试向量与重排接口 { display-mode: "form" }
TEST_QUERY = "如何在 Colab 上部署向量模型？" #@param {type:"string"}

# @@BOOTSTRAP
import json
import time

rt = cw.read_state("infinity")
if not rt.get("port"):
    raise RuntimeError("❌ 请先运行第 3️⃣ 步启动服务。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])
documents = [
    "Infinity 可以在一个进程里同时部署多个向量模型与重排模型。",
    "今天的天气很适合出门散步。",
    "在 Colab 上用 uv 创建独立虚拟环境后安装 infinity-emb 即可启动服务。",
]

if rt.get("embedding_models"):
    model = rt["embedding_models"][0]
    t0 = time.perf_counter()
    status, body = cw.http_request(
        f"{base}/v1/embeddings", method="POST", headers=headers, json_body={"model": model, "input": [TEST_QUERY, *documents]}
    )
    if status != 200:
        raise RuntimeError(f"❌ 向量接口失败 HTTP {status}: {body[:300]!r}")
    vectors = json.loads(body)["data"]
    print(f"🧮 {model}: {len(vectors)} 条向量，维度 {len(vectors[0]['embedding'])}，用时 {time.perf_counter() - t0:.2f}s")

if rt.get("rerank_models"):
    model = rt["rerank_models"][0]
    status, body = cw.http_request(
        f"{base}/v1/rerank", method="POST", headers=headers, json_body={"model": model, "query": TEST_QUERY, "documents": documents}
    )
    if status != 200:
        raise RuntimeError(f"❌ 重排接口失败 HTTP {status}: {body[:300]!r}")
    print(f"🏆 {model} 重排结果：")
    for item in json.loads(body)["results"]:
        print(f"   {item['relevance_score']:.4f}  {documents[item['index']]}")
cw.emit("benchmark", station="infinity", ok=True)

# %%
#@title 5️⃣ 运维面板：状态 / 日志 / 停止 { display-mode: "form" }
ACTION = "查看状态与已加载模型" #@param ["查看状态与已加载模型", "查看最近 60 行日志", "停止 Infinity 服务"]

# @@BOOTSTRAP
import json
import subprocess

rt = cw.read_state("infinity")
if not rt.get("port"):
    raise RuntimeError("❌ 服务尚未启动，请先运行第 3️⃣ 步。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])

if ACTION == "查看状态与已加载模型":
    print("🖥️ GPU:", cw.gpu_summary() or "未检测到（CPU 模式）")
    alive = cw.pid_alive((rt.get("pids") or {}).get("server"))
    print("🟢 Infinity 运行中" if alive else "🔴 Infinity 未运行")
    status, body = cw.http_request(f"{base}/v1/models", headers=headers)
    if status == 200:
        for item in cw.model_list(body):
            print("  ·", item.get("id"))
    cw.emit("status", station="infinity", alive=alive)
elif ACTION == "查看最近 60 行日志":
    print(cw.tail(cw.STATE_DIR / "infinity_server.log", 60))
else:
    for pid in (rt.get("pids") or {}).values():
        cw.stop_pid(pid)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cw.emit("service_stopped", station="infinity")
    print("🛑 Infinity 已停止（Colab VM 仍在运行，记得断开运行时以停止计费）。")
