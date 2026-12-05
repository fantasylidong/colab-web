# station: Speaches_Audio_Station
# %% [markdown]
# # 🎙️ Speaches 语音工作站（语音转文字 + 文字转语音）
#
# 基于 [Speaches](https://github.com/speaches-ai/speaches)（原 faster-whisper-server）的 OpenAI 兼容语音服务：
#
# * **语音转文字**：`POST /v1/audio/transcriptions`、`/v1/audio/translations`（faster-whisper，支持流式）
# * **文字转语音**：`POST /v1/audio/speech`（Kokoro / Piper，输出 mp3 / wav / flac / pcm）
# * 兼容 OpenAI SDK 的别名：`whisper-1`、`tts-1`、`tts-1-hd`
#
# Speaches 原生支持 API Key，且安装在独立虚拟环境里，不会动 Colab 自带的 Python 环境。T4 即可流畅运行。

# %%
#@title 2️⃣ 安装 Speaches（独立虚拟环境） { display-mode: "form" }
#@markdown Git 分支 / 标签 / 提交，默认跟随主分支。
SPEACHES_REF = "master" #@param {type:"string"}

# @@BOOTSTRAP
import subprocess

# gradio 处理 mp3 等格式依赖 ffmpeg
cw.run("apt-get install -y -qq ffmpeg > /dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq ffmpeg)")

repo_dir = cw.HOME / "speaches"
ref = SPEACHES_REF.strip() or "master"
if not (repo_dir / ".git").exists():
    cw.run(["git", "clone", "https://github.com/speaches-ai/speaches.git", str(repo_dir)])
cw.run(["git", "fetch", "--tags", "origin"], cwd=str(repo_dir))
cw.run(["git", "checkout", ref], cwd=str(repo_dir))
subprocess.run(["git", "pull", "--ff-only"], cwd=str(repo_dir), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# 官方安装方式：uv 自动准备 Python 3.12 并按锁文件安装依赖到 speaches/.venv
uv = cw.ensure_uv()
cw.run([uv, "sync", "--frozen", "--no-dev"], cwd=str(repo_dir))

# Kokoro's Mandarin voices are tagged "zh", but the espeak-ng phonemizer that kokoro-onnx uses only
# knows Mandarin as "cmn": every zf_*/zm_* request fails mid-stream with "language zh is not
# supported". Translate the code where Speaches hands it to the synthesizer (checked on a T4: the
# result transcribes back correctly). Idempotent, and a no-op once upstream fixes it.
kokoro_py = repo_dir / "src" / "speaches" / "executors" / "kokoro.py"
source = kokoro_py.read_text(encoding="utf-8")
marker = "voice_language = next(v.language for v in VOICES if v.name == request.voice)"
if marker in source and "colab-web: espeak" not in source:
    indent = source[: source.index(marker)].rsplit("\n", 1)[-1]
    patched = source.replace(
        marker,
        marker + "\n" + indent + 'voice_language = {"zh": "cmn"}.get(voice_language, voice_language)  # colab-web: espeak names Mandarin "cmn"',
        1,
    )
    kokoro_py.write_text(patched, encoding="utf-8")
    print("🔧 已修正中文音色的发音语言代码（zh → cmn）")

cw.write_state("speaches_install", {"repo_dir": str(repo_dir), "venv": str(repo_dir / ".venv")})
cw.emit("install_done", station="speaches", ref=ref)
print(f"✅ Speaches 已安装到 {repo_dir}")

# %%
#@title 3️⃣ 启动语音服务并下载模型 { display-mode: "form" }
#@markdown ### 语音转文字模型（Hugging Face 仓库 ID，需为 faster-whisper / CTranslate2 格式）
STT_MODEL = "Systran/faster-whisper-large-v3" #@param {type:"string"}
#@markdown ### 文字转语音模型
TTS_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX" #@param {type:"string"}
#@markdown 额外要预下载的模型（逗号分隔，可留空）
EXTRA_MODELS = "" #@param {type:"string"}
#@markdown ### 推理设置
COMPUTE_TYPE = "default" #@param ["default", "float16", "int8_float16", "int8"]
#@markdown 模型空闲多少秒后卸载释放显存（-1 表示常驻）
MODEL_TTL_SECONDS = -1 #@param {type:"integer"}
ENABLE_WEB_UI = False #@param {type:"boolean"}
#@markdown ### 对外端口与鉴权（API_KEY 留空自动生成；由 Colab Web 拉起时自动使用控制面下发的 Key）
PORT = 8000 #@param {type:"integer"}
API_KEY = "" #@param {type:"string"}
ENABLE_PUBLIC_TUNNEL = True #@param {type:"boolean"}
WAIT_TIMEOUT_MINUTES = 20 #@param {type:"integer"}

# @@BOOTSTRAP
import json
import os
import urllib.parse

install = cw.read_state("speaches_install")
if not install.get("repo_dir"):
    raise RuntimeError("❌ 请先运行第 2️⃣ 步安装 Speaches。")
repo_dir, venv = install["repo_dir"], install["venv"]

# OpenAI SDKs send "whisper-1" / "tts-1". Speaches maps them through model_aliases.json, which ships
# pointing at faster-whisper-large-v3; with any other STT_MODEL that alias names a model that was never
# downloaded (404 "not installed locally"). Point the aliases at the models chosen here.
aliases_path = cw.Path(repo_dir) / "model_aliases.json"
try:
    aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
except (OSError, ValueError):
    aliases = {}
if STT_MODEL.strip():
    aliases["whisper-1"] = STT_MODEL.strip()
if TTS_MODEL.strip():
    aliases["tts-1"] = aliases["tts-1-hd"] = TTS_MODEL.strip()
aliases_path.write_text(json.dumps(aliases, ensure_ascii=False, indent=2), encoding="utf-8")

api_key = cw.resolve_api_key(API_KEY, "speaches")
for old_pid in (cw.read_state("speaches").get("pids") or {}).values():
    cw.stop_pid(old_pid)
cw.free_port(PORT)

hf_home = cw.HOME / "hf_cache"
hf_home.mkdir(parents=True, exist_ok=True)
ttl = str(int(MODEL_TTL_SECONDS))
env = dict(
    os.environ,
    UVICORN_HOST="127.0.0.1",
    UVICORN_PORT=str(int(PORT)),
    API_KEY=api_key,
    LOG_LEVEL="info",
    ENABLE_UI="true" if ENABLE_WEB_UI else "false",
    STT_MODEL_TTL=ttl,
    TTS_MODEL_TTL=ttl,
    WHISPER__COMPUTE_TYPE=COMPUTE_TYPE,
    HF_HOME=str(hf_home),
    # ctranslate2 / onnxruntime 需要能找到 pip 安装的 CUDA 动态库
    LD_LIBRARY_PATH=cw.nvidia_library_path(venv),
    DO_NOT_TRACK="1",
    GRADIO_ANALYTICS_ENABLED="False",
    HF_HUB_DISABLE_TELEMETRY="1",
    PYANNOTE_METRICS_ENABLED="0",
)
log_path = cw.STATE_DIR / "speaches_server.log"
server = cw.start_background(
    [f"{venv}/bin/uvicorn", "--factory", "speaches.main:create_app"], log_path, env=env, cwd=repo_dir
)
base = f"http://127.0.0.1:{PORT}"
cw.wait_http(f"{base}/health", timeout_minutes=5, proc=server, log_path=log_path, label="Speaches")

# 通过官方接口 POST /v1/models/{id} 下载模型；单个模型失败不影响服务
headers = cw.auth_headers(api_key)
wanted = [m for m in [STT_MODEL.strip(), TTS_MODEL.strip(), *cw.split_list(EXTRA_MODELS)] if m]
ready, failed = [], []
for model_id in dict.fromkeys(wanted):
    print(f"⬇️ 正在下载模型 {model_id} ...")
    quoted = urllib.parse.quote(model_id, safe="/")
    status, body = cw.http_request(
        f"{base}/v1/models/{quoted}", method="POST", headers=headers, timeout=max(60, int(WAIT_TIMEOUT_MINUTES) * 60)
    )
    if status in (200, 201):
        ready.append(model_id)
    else:
        failed.append(model_id)
        print(f"⚠️ 模型 {model_id} 下载失败 HTTP {status}: {body[:200]!r}")

public_url = cw.open_public_tunnel(PORT, enabled=ENABLE_PUBLIC_TUNNEL)
cw.announce(
    "speaches",
    PORT,
    api_key,
    public_url=public_url,
    routes=[
        f"POST /v1/audio/transcriptions   （model: {STT_MODEL.strip() or 'whisper-1'}）",
        f"POST /v1/audio/speech           （model: {TTS_MODEL.strip() or 'tts-1'}，voice 例如 af_heart）",
        "POST /v1/audio/translations · GET /v1/models · GET /v1/registry",
    ],
    extra={
        "pids": {"server": server.pid},
        "stt_model": STT_MODEL.strip(),
        "tts_model": TTS_MODEL.strip(),
        "models": ready,
        "failed_models": failed,
    },
)

# %%
#@title 4️⃣ 回环测试：先合成语音，再把它转写回文字 { display-mode: "form" }
TEST_TEXT = "Hello from Colab Web, this is a speech synthesis and recognition round trip test." #@param {type:"string"}
TEST_VOICE = "af_heart" #@param {type:"string"}

# @@BOOTSTRAP
import json
import time

rt = cw.read_state("speaches")
if not rt.get("port"):
    raise RuntimeError("❌ 请先运行第 3️⃣ 步启动服务。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])

t0 = time.perf_counter()
status, audio = cw.http_request(
    f"{base}/v1/audio/speech",
    method="POST",
    headers=headers,
    json_body={"model": rt["tts_model"], "voice": TEST_VOICE, "input": TEST_TEXT, "response_format": "wav"},
    timeout=600,
)
if status != 200:
    raise RuntimeError(f"❌ 语音合成失败 HTTP {status}: {audio[:300]!r}")
tts_seconds = time.perf_counter() - t0
wav_path = cw.HOME / "speaches_test.wav"
wav_path.write_bytes(audio)
print(f"🔊 语音合成完成：{wav_path}（{len(audio) / 1024:.0f} KB，用时 {tts_seconds:.1f}s）")

t0 = time.perf_counter()
body, content_type = cw.multipart_body(
    {"model": rt["stt_model"], "response_format": "json"}, {"file": ("speaches_test.wav", audio, "audio/wav")}
)
status, result = cw.http_request(
    f"{base}/v1/audio/transcriptions",
    method="POST",
    headers={**headers, "Content-Type": content_type},
    data=body,
    timeout=600,
)
if status != 200:
    raise RuntimeError(f"❌ 语音转写失败 HTTP {status}: {result[:300]!r}")
stt_seconds = time.perf_counter() - t0
text = json.loads(result).get("text", "")
print(f"📝 转写结果：{text}\n⏱️ 转写用时 {stt_seconds:.1f}s")
cw.emit("benchmark", station="speaches", tts_seconds=round(tts_seconds, 2), stt_seconds=round(stt_seconds, 2))

# %%
#@title 5️⃣ 运维面板：状态 / 追加模型 / 日志 / 停止 { display-mode: "form" }
ACTION = "查看状态与已下载模型" #@param ["查看状态与已下载模型", "追加下载模型", "查看最近 60 行日志", "停止语音服务"]
#@markdown 「追加下载模型」时填写（逗号分隔的 Hugging Face 仓库 ID）
MORE_MODELS = "" #@param {type:"string"}

# @@BOOTSTRAP
import json
import subprocess
import urllib.parse

rt = cw.read_state("speaches")
if not rt.get("port"):
    raise RuntimeError("❌ 服务尚未启动，请先运行第 3️⃣ 步。")
base, headers = rt["local_base_url"], cw.auth_headers(rt["api_key"])

if ACTION == "查看状态与已下载模型":
    print("🖥️ GPU:", cw.gpu_summary() or "未检测到（CPU 模式）")
    alive = cw.pid_alive((rt.get("pids") or {}).get("server"))
    print("🟢 Speaches 运行中" if alive else "🔴 Speaches 未运行")
    status, body = cw.http_request(f"{base}/v1/models", headers=headers)
    if status == 200:
        for item in cw.model_list(body):
            print("  ·", item.get("id"), f"[{item.get('task', '')}]")
    cw.emit("status", station="speaches", alive=alive)
elif ACTION == "追加下载模型":
    wanted = cw.split_list(MORE_MODELS)
    if not wanted:
        raise ValueError("请在 MORE_MODELS 填写要下载的模型 ID。")
    for model_id in wanted:
        quoted = urllib.parse.quote(model_id, safe="/")
        status, body = cw.http_request(f"{base}/v1/models/{quoted}", method="POST", headers=headers, timeout=1800)
        print(("✅" if status in (200, 201) else f"⚠️ HTTP {status}"), model_id)
    cw.emit("models_pulled", station="speaches", models=wanted)
elif ACTION == "查看最近 60 行日志":
    print(cw.tail(cw.STATE_DIR / "speaches_server.log", 60))
else:
    for pid in (rt.get("pids") or {}).values():
        cw.stop_pid(pid)
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cw.emit("service_stopped", station="speaches")
    print("🛑 Speaches 已停止（Colab VM 仍在运行，记得断开运行时以停止计费）。")
