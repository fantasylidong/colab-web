# Colab Web

自托管的多账户 Google Colab GPU 编排控制台与多模态 AI 网关。

在一个 WebUI 里管理多个 Google Colab 账户，把 `.ipynb` 笔记本一键拉起成 GPU 服务（大模型、语音、向量、生图、视频，或任意 GitHub 项目），再通过统一的 OpenAI / Anthropic 兼容网关对外提供接口。每个对话和 API Key 都固定绑定到一个 Colab 账户，机器停着时收到请求会自动开机，空闲后自动关机。

---

## 目录

- [支持的功能](#支持的功能)
- [快速开始](#快速开始)
- [五分钟上手流程](#五分钟上手流程)
- [使用说明](#使用说明)
  - [1. Colab 账户](#1-colab-账户)
  - [2. 笔记模板与启动](#2-笔记模板与启动)
    - [部署 Qwen4](#部署-qwen4)
  - [3. 运行实例](#3-运行实例)
  - [4. 对话与 API Key](#4-对话与-api-key)
  - [5. 多模态网关](#5-多模态网关)
  - [6. 语音生成页面](#6-语音生成页面)
  - [7. 创作工坊与图库](#7-创作工坊与图库)
  - [8. 部署任意 GitHub 项目](#8-部署任意-github-项目)
  - [9. Cloudflare 固定域名](#9-cloudflare-固定域名)
  - [10. 密钥与配置库](#10-密钥与配置库)
  - [11. AI Agent 与 MCP 接入](#11-ai-agent-与-mcp-接入)
  - [12. 编写自己的工作站笔记](#12-编写自己的工作站笔记)
- [配置项](#配置项)
- [开发与测试](#开发与测试)
- [已知限制](#已知限制)
- [目录结构](#目录结构)
- [开源协议与免责声明](#开源协议与免责声明)

---

## 支持的功能

### 能部署什么

| 笔记本 | 部署内容 | 能力 | 建议 GPU |
| --- | --- | --- | --- |
| `Ollama_Multimodal_Station` | [Ollama](https://github.com/ollama/ollama) 模型库里的任意模型 | 对话、看图、工具调用、向量、语音 | L4 起 |
| `Speaches_Audio_Station` | [Speaches](https://github.com/speaches-ai/speaches)：faster-whisper + Kokoro / Piper | 语音转文字、文字转语音 | T4 |
| `Infinity_Embedding_Rerank_Station` | [Infinity](https://github.com/michaelfeil/infinity)：任意 Hugging Face 向量与重排模型 | 向量、重排 | T4 |
| `Xinference_AllInOne_Station` | [Xinference](https://github.com/xorbitsai/inference)：自带模型库与 Web 管理界面 | 对话、向量、重排、生图、语音、视频 | A100 |
| `Universal_App_Launcher` | 任意 GitHub 项目 | 取决于项目 | 按需 |
| `hello_gpu_test` | 最小连通性测试服务 | — | T4 |
| `vLLM_H100_Coding_Station` ¹ | vLLM 超长上下文编程工作站（任意 Hugging Face 仓库，含 Qwen4） | 对话、看图、工具调用 | H100 |
| `LlamaCPP_H100_GGUF_Station` ¹ | llama.cpp GGUF 工作站（任意 GGUF，含 Qwen4） | 对话、看图、工具调用、向量 | H100 |
| `ComfyUI_PRO6000_Video_Studio` ¹ | ComfyUI 视频工作站（Wan 2.2、MiniMax H3、LTX-2.5、HunyuanVideo 1.5） | 生图、视频 | G4 |

¹ 这三个笔记维护在独立仓库里，不随本仓库分发。把它们所在的目录填进 `EXTRA_NOTEBOOKS_DIRS` 后会一并出现，见[外部笔记目录](#外部笔记目录)。

### 真机验证结果

以下结果来自在 Colab 上逐个实际启动（2026 年 12 月，T4 / CPU），每一项都经网关实际调用：

| 笔记本 | 机型 | 从开机到就绪 | 验证内容 |
| --- | --- | --- | --- |
| `Universal_App_Launcher` | CPU | 约 25 秒 | 鉴权代理、反向代理访问、状态动作 |
| `Infinity_Embedding_Rerank_Station` | T4 | 约 4 分钟 | `bge-m3` 向量（1024 维）、`bge-reranker-v2-m3` 重排，占显存约 8 GB |
| `Speaches_Audio_Station` | T4 | 约 6 分钟 | 英文、中文合成后再用 Whisper 转写回原句，语音页面生成与保存 |
| `Ollama_Multimodal_Station` | T4 | 约 3 分钟 | `gemma3:12b` 对话、流式、Anthropic 协议，`nomic-embed-text` 向量，占显存约 11.6 GB |
| `Xinference_AllInOne_Station` | T4 | 约 4 分钟 | `bge-m3` 向量（1024 维）、状态动作 |

就绪时间主要花在安装依赖和下载模型上。大模型第一次对话时还要载入显存（`gemma3:12b` 约 3 分钟），之后是秒级响应。

### 平台功能

| 功能 | 说明 | 入口 |
| --- | --- | --- |
| 多 Colab 账户隔离 | 同时接入多个 Google 账户，凭证加密存储，每次调用都使用独立的临时凭据目录 | 「Colab 账户」 |
| 笔记解析与一键启动 | 自动解析 `#@param` 表单字段，在临时副本里覆写参数后执行，不修改原始笔记 | 「笔记模板」 |
| GPU 抢卡与防降级 | 严格只要指定显卡，或按最低显存下限轮询候选卡；没卡时可自动排队 | 「笔记模板」启动面板 |
| Google Drive 挂载 | 需要挂载时在 WebUI 里弹出授权引导；可用另一个账户的网盘做存储 | 启动面板、「运行实例」 |
| 空闲自动停机 | 超过设定分钟数没有请求就关机，并按显卡费率估算已消耗的计算单元 | 启动面板 |
| 对话级账户绑定与自动唤醒 | 对话绑定账户、笔记和显卡；收到请求时自动把机器拉起来 | 「对话与路由」 |
| 多模态网关 | OpenAI / Anthropic 兼容：对话、向量、重排、语音、生图、异步视频，对话类接口支持流式 | `/gateway/v1/*` |
| 语音生成页面 | 输入文字，选音色，在线试听并下载 | 「语音生成」 |
| 创作工坊与图库 | 图像 / 视频任务队列、分镜批量解析、离线图库、打包下载 | 「创作工坊与图库」 |
| Cloudflare 固定域名 | 自动创建命名隧道和 DNS 记录，给每台机器一个固定的 HTTPS 子域名 | 「Cloudflare 域名」 |
| 密钥库与备份 | 集中保存 `HF_TOKEN` 等密钥并自动注入；加密导出 / 导入全部配置 | 「密钥与配置库」 |
| AI Agent 控制 | 内置 25 个工具的 MCP Server，可让 Claude Code、Cursor 等直接开机、改参、出片 | `/mcp` |
| 本地模拟模式 | 不需要 Google 账号和 GPU 就能完整体验所有流程 | `COLAB_PROVIDER=mock` |

---

## 快速开始

### 方式一：Docker Compose（推荐）

```bash
cd colab-web
cp .env.example .env
```

编辑 `.env`，至少设置一个随机的 `MASTER_KEY`（用于加密凭证和签发登录令牌，丢失后已保存的凭证无法解密）：

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

构建并启动：

```bash
docker compose up -d --build
```

浏览器打开 `http://localhost:8000`。首次访问会引导你创建管理员账号（也可以在 `.env` 里用 `ADMIN_USERNAME` / `ADMIN_PASSWORD` 预先指定）。

如果要通过 Cloudflare Tunnel 把控制面自身暴露到公网，在 `.env` 里填好 `CF_CONTROL_PLANE_TUNNEL_TOKEN`，然后：

```bash
docker compose --profile tunnel up -d
```

### 方式二：本地模拟模式

不需要 Google 账号和 GPU，所有上游服务都由内置的模拟实现代替，适合先熟悉界面和接口。需要 Python 3.10+ 和 Node.js 20+。

```bash
cd colab-web
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

cd frontend && npm install && npm run build && cd ..

cd backend
COLAB_PROVIDER=mock uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell 下把最后一行换成 `$env:COLAB_PROVIDER="mock"; uvicorn app.main:app --host 127.0.0.1 --port 8000`。

打开 `http://127.0.0.1:8000`，顶部状态栏会显示 `MOCK 模拟`。此模式下：

- 添加账户时，OAuth 授权码填任意字符串（例如 `mock-code-123`）即可。
- Drive 授权弹窗里填任意验证码即可继续。
- 网关的每个接口都会返回可用的模拟数据（对话回显、确定性的向量、一段测试音、占位图片），可以直接拿来联调客户端。

---

## 五分钟上手流程

1. **添加账户**：「Colab 账户」→「添加 Colab 账户」，按引导完成 Google 授权。
2. **启动一个笔记**：「笔记模板」里点一张卡片，选账户和显卡，点启动。日志在「运行实例」里实时滚动，状态变为「运行中」即就绪。
3. **建对话、签 Key**：「对话与路由」里新建对话，选刚才的账户和笔记；在「外部接入 API Key」页签签发一个 `cw_` 开头的 Key。
4. **调用**：

```bash
curl http://127.0.0.1:8000/gateway/v1/chat/completions \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{"model": "default", "messages": [{"role": "user", "content": "你好"}]}'
```

第 2 步可以跳过：只要对话开着「自动唤醒」，第 4 步的请求会自己把机器拉起来。

---

## 使用说明

### 1. Colab 账户

在「Colab 账户」页面添加，两种方式任选：

**方式 A：OAuth 远程授权（推荐）**

1. 点「添加 Colab 账户」，选「OAuth 远程授权登录」。
2. 填账户备注名（如 `pro-plus-a`）、套餐等级（`free` / `pro` / `pro_plus` / `ultra`）和月度计算单元预算，生成授权链接。
3. 在浏览器的**无痕窗口**（或独立的浏览器配置文件）里打开链接，登录目标 Google 账户并同意授权。多个账户就重复这一步，每次用新的无痕窗口。
4. 把跳转页面上显示的授权码粘贴回 WebUI 提交。

**方式 B：导入 ADC 凭证文件**

如果本机已经执行过 `gcloud auth application-default login` 或 `colab auth login`，把生成的凭证文件内容粘贴到「导入 ADC JSON」页签：

- Windows：`%APPDATA%\gcloud\application_default_credentials.json`
- Linux / macOS：`~/.config/gcloud/application_default_credentials.json`

文件里需要有 `refresh_token`、`client_id`、`client_secret`（或者是合法的服务账号 JSON）。

添加后可以点「验证凭证」检查是否仍然有效。凭证用 `MASTER_KEY` 派生的密钥加密后存在本地 SQLite 里。

**查询实际余额：** 在指定账户的「Google Colab 付费 CU」卡片点「查询余额」。真实模式通过官方 Colab CLI 的 `usage`，使用这个账户的已有授权读取付费 CU 余额和当前消耗速率，不会启动 GPU 或轮询。该功能需要支持 `usage` 命令的 CLI（例如 `0.7.5`）；模拟模式不显示真实余额。`0 CU` 只表示 Google 报告付费余额为零，不代表免费版动态 GPU 配额已经用完。「本地估算用量 / 手填预算」仍是项目自己的记录，不会被余额查询覆盖。

### 2. 笔记模板与启动

「笔记模板」页面列出所有被发现的笔记，卡片上标有服务类型、默认显卡、端口和能力标签。

**启动一个笔记**

点卡片进入配置面板：

| 选项 | 说明 |
| --- | --- |
| Colab 账户 | 这台机器算在哪个账户头上 |
| GPU 类型 | `H100` / `G4` / `A100` / `L4` / `T4` / `CPU` |
| GPU 抢卡与防降级策略 | 「严格仅抢指定卡」：拿不到就失败，绝不降级。「候选卡轮询」：在不低于「最低显存安全下限」的显卡里依次尝试 |
| 无空闲卡自动排队抢卡 | 所有候选卡都忙时，每隔几秒重试，直到拿到或超过最长排队时间 |
| 挂载 Google Drive | 开启后启动过程中会要求授权；可指定用另一个账户的网盘 |
| Cloudflare 固定子域名 | 填了就给这台机器分配 `<子域名>.<你的域名>`，见[第 9 节](#9-cloudflare-固定域名) |
| 空闲自动停机 | 多少分钟没有请求后关机，填 `0` 关闭 |
| 笔记参数 | 笔记里所有 `#@param` 字段，按单元格分组，可逐项覆写 |
| 密钥 | 设为「自动注入」的密钥每次都会带上；其余的在这里按需勾选 |

启动后的参数会被记住，下次打开同一个笔记时自动填好（面板里可以一键恢复成笔记默认值）。常用的一组配置可以存成**预设**，对话也可以直接引用预设。

**上传自己的笔记**

点页面右上角上传 `.ipynb` 文件即可，`#@param` 字段会被自动解析。服务类型、启动哪些单元格、语义动作等可以在 `templates/manifests.yaml` 里补充，见[第 12 节](#12-编写自己的工作站笔记)。

#### 外部笔记目录

笔记从这些地方发现：仓库的 `notebooks/` 目录、上传目录，以及 `EXTRA_NOTEBOOKS_DIRS` 列出的目录（逗号分隔，只扫描目录本身，不递归）。

如果 ComfyUI / vLLM / llama.cpp 笔记放在同级的 `my-colab` 仓库里：

- 直接运行：`.env` 里写 `EXTRA_NOTEBOOKS_DIRS=/path/to/my-colab`
- Docker：取消 `docker-compose.yml` 里 `../my-colab:/app/extra-notebooks:ro` 的注释，并在 `.env` 里写 `EXTRA_NOTEBOOKS_DIRS=/app/extra-notebooks`

#### 部署 Qwen4

`Qwen/Qwen4-35B-A3B`（2026 年 12 月发布）用的是全新的架构：35B 主模型每次只激活 3B，另带一张约 20B 的 N-gram 嵌入表和 MTP 多 token 预测头，原生 100 万 token 上下文，默认开启思考。各推理引擎都是在它发布之后才加上支持的，所以**引擎版本必须够新**：

| 笔记本 | 怎么填 | 引擎最低版本 | 建议显卡 | 备注 |
| --- | --- | --- | --- | --- |
| `Ollama_Multimodal_Station` | `MODELS` 填 `qwen4` | Ollama 0.40.21（笔记默认装最新版） | A100 / H100 / G4 | 权重约 37 GB。显存放不下时启动日志会提醒；版本过旧时拉取会失败并提示重装 |
| `LlamaCPP_H100_GGUF_Station` ¹ | `MODEL_PRESET` 选 Qwen4 官方 GGUF 的 `Q4_K_M`（32.9 GB）或 `Q8_0`（49 GB） | 2026-12-03 之后的 llama.cpp | A100 40GB 起（Q4），H100 / G4（Q8） | 缓存的 `llama-server` 不认识 `qwen4exp` 架构时自动重新编译。约 11 GB 的 N-gram 表按需从磁盘读，不占显存 |
| `vLLM_H100_Coding_Station` ¹ | `MODEL_INPUT` 填 `Qwen/Qwen4-35B-A3B` | vLLM nightly（稳定版 0.34.0 还不支持，笔记会自动升级） | H100 / G4，申请标准规格，不传 `--high-mem` | 自动量化模式下，支持 FP8 且显存低于 90 GiB 时会尝试官方 `-FP8` 权重；也可直接指定 FP8 仓库。FP8 配方仍需约 40 GB 显存和约 20 GB 主机内存，启动前应检查实际可用容量 |
| `Xinference_AllInOne_Station` | — | — | — | Xinference 5.0 的模型库里有 `qwen4-35b-a3b`，但它要求运行在带 Qwen4 支持的 vLLM 环境里，本笔记的安装方式满足不了，暂不建议 |

调用时的注意点：

- **思考**：Qwen4 默认以 `reasoning_effort="high"` 思考后再作答，思考内容在 `message.reasoning`（vLLM、Ollama）或 `message.reasoning_content`（llama.cpp）里，不在 `content` 里。`max_tokens` 给得太小，额度会全花在思考上，`content` 为空。想更快就在请求里传 `"reasoning_effort": "low"`（vLLM、Ollama）。完全关闭思考的写法各引擎不同：vLLM 传 `"reasoning_effort": "none"`，Ollama 传 `"reasoning_effort": "off"`，llama.cpp 传 `"chat_template_kwargs": {"enable_thinking": false}`。网关原样转发这些字段。
- **采样参数**（官方建议）：思考模式 `temperature=1.0, top_p=0.95, top_k=20`；关闭思考时 `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`。
- **llama.cpp 的稳定配置**：llama.cpp 的 CUDA 后端目前对 Qwen4 还有未修复的崩溃（开 Flash Attention 时，约 2 万 token 以上的提示词会随机报非法内存访问，上游 issue #33871）。笔记的 `QWEN4_PROFILE` 默认选 `stable`：关闭 Flash Attention、KV Cache 用 f16。上游修好后可以改成 `fast`。

### 3. 运行实例

「运行实例」页面列出每台机器的状态：

| 状态 | 含义 |
| --- | --- |
| 排队抢卡中 | 没有空闲显卡，正在按间隔重试，可手动取消 |
| 分配算力中 | 正在创建 Colab 会话 |
| 待授权 Drive | 需要你打开授权链接并把验证码填回来 |
| 拉起笔记服务 | 正在执行笔记的启动单元格 |
| 运行中 | 服务已就绪，可以接受请求 |
| 异常 | 启动失败，错误原因显示在卡片上 |
| 已停止 | 已关机，不再消耗计算单元 |

每台机器可以：

- **看日志**：实时滚动，包括笔记输出和结构化事件。
- **执行语义动作**：笔记在清单里声明的操作，不重启整台机器。例如 Ollama 的「追加拉取模型」、Speaches 的「追加下载语音模型」、vLLM 的「热切换模型」、各工作站的「查看状态」「查看日志」「停止服务」。
- **采集 GPU 指标**：显存占用和利用率。
- **停止**：关机并清理这台机器的隧道和 DNS 记录。

页面上的计算单元消耗是按显卡费率（`templates/manifests.yaml` 里的 `cu_rates_per_hour`）估算的，仅供参考。

### 4. 对话与 API Key

一个**对话**把「哪个账户、哪个笔记、哪种显卡、什么参数」固定下来。之后无论从 WebUI 聊天还是外部程序调接口，流量都只会走到这个账户的机器上。

**创建对话**（「对话与路由」→ 新建）：

| 选项 | 说明 |
| --- | --- |
| Colab 账户、笔记、GPU | 绑定关系，创建后流量严格按此路由 |
| 预设 | 可选，沿用某个预设的参数和密钥 |
| 模型名 | 发给上游的默认模型名。留 `default` 表示用上游实际加载的第一个模型 |
| 系统提示词 | 请求里没有系统消息时自动加上 |
| 自动唤醒 | 机器停着时，收到请求自动开机 |

对话详情里有三个页签：

- **内置对话**：直接在页面里聊天，用来验证模型是否正常。
- **外部接入 API Key**：签发、查看、吊销虚拟 Key（`cw_` 开头），并按这个对话所绑笔记的能力给出现成的调用示例。
- **机器日志**：当前机器的实时日志。

**自动唤醒的行为**

- 机器停着：请求会触发开机，并在这一次请求里最多等待 540 秒（`GATEWAY_WAKE_TIMEOUT_SECONDS`）。
- 等待期间机器还没就绪：返回 503 并带 `Retry-After: 30`，机器继续启动。OpenAI 和 Anthropic 的官方 SDK 遇到这种响应会自动重试，所以大模型首次加载较慢时，调用方通常不需要做任何处理。
- 机器正在启动或排队抢卡：请求会等待这一次启动，不会再开第二台。
- 对话需要挂载 Drive：无法无人值守授权，返回 409，需要先在 WebUI 里手动启动一次。
- 关闭了自动唤醒：返回 503。

### 5. 多模态网关

所有接口的 Base URL 都是：

```text
http://<控制面地址>:8000/gateway/v1
```

**鉴权**：`Authorization: Bearer cw_...` 或 `x-api-key: cw_...`。Key 决定了路由到哪个对话、哪个账户。

**响应头**：`X-Colab-Account`（账户名）、`X-Colab-Runtime`（实例名）、`X-Colab-Auto-Woke`（这次请求是否触发了开机）。

#### 接口一览

| 接口 | 用途 | 需要的能力 |
| --- | --- | --- |
| `GET /models` | 模型列表；机器运行时列出上游实际加载的模型，并附 `x_colab_capabilities` | — |
| `POST /chat/completions` | OpenAI 对话，支持流式、看图、工具调用 | 对话 |
| `POST /messages`、`/messages/count_tokens` | Anthropic 对话，支持流式 | 对话 |
| `POST /responses`、`/completions` | Responses API、文本补全 | 对话 |
| `POST /embeddings` | 文本向量 | 向量 |
| `POST /rerank`、`/score` | 文档重排、相似度打分 | 重排 |
| `POST /audio/speech` | 文字转语音，返回音频 | 文字转语音 |
| `POST /audio/transcriptions`、`/audio/translations` | 语音转文字、翻译成英文 | 语音转文字 |
| `POST /images/generations`、`/images/edits` | 生图、改图 | 生图 |
| `POST /videos`、`GET /videos/{id}`、`GET /videos/{id}/content` | 异步视频 | 视频 |
| `/gateway/proxy/{实例名}/...` | 原样反向代理到机器上的任意路径 | — |

调用所绑笔记不支持的接口时，上游会返回 404 之类的错误，网关原样透传。

**关于 `model` 参数**：填 `default`、不填，或填对话里设置的模型名时，网关会换成上游实际加载的模型。填上游认识的具体模型名则原样传递。

**关于错误**：上游返回的错误（状态码和错误体）会原样透传，OpenAI / Anthropic 的 SDK 能正常解析。

#### 对话

```bash
curl http://127.0.0.1:8000/gateway/v1/chat/completions \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "stream": true,
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}]
  }'
```

看图：把图片放进消息内容里（公网地址或 `data:` 开头的 Base64）。

```json
{
  "model": "default",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "这张图里有什么？"},
      {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}}
    ]
  }]
}
```

用 OpenAI 的 Python SDK：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/gateway/v1", api_key="cw_你的Key")

stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "你好"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

#### 接入 VS Code（Cline / Roo Code）

在扩展设置里选 **OpenAI Compatible**：

- **Base URL**：`http://<控制面地址>:8000/gateway/v1`
- **API Key**：`cw_` 开头的虚拟 Key
- **Model ID**：对话里设置的模型名，或 `default`

#### 接入 Claude Code

网关提供 Anthropic Messages 协议（`/gateway/v1/messages`）。上游自己支持该协议时直接转发；只支持 OpenAI 协议时自动转译，图片和工具调用都会保留。

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000/gateway"
export ANTHROPIC_AUTH_TOKEN="cw_你的Key"
export ANTHROPIC_MODEL="default"
claude
```

Windows PowerShell 下用 `$env:ANTHROPIC_BASE_URL = "..."` 的写法。

#### 向量与重排

绑定 `Infinity_Embedding_Rerank_Station`（或其他带向量能力的笔记）。`model` 填启动时加载的模型 ID。

```bash
curl http://127.0.0.1:8000/gateway/v1/embeddings \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{"model": "BAAI/bge-m3", "input": ["第一段文本", "第二段文本"]}'
```

```bash
curl http://127.0.0.1:8000/gateway/v1/rerank \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-reranker-v2-m3",
    "query": "如何部署向量模型？",
    "documents": ["文档一的内容", "文档二的内容"],
    "top_n": 2
  }'
```

#### 文字转语音

绑定 `Speaches_Audio_Station`。返回的是音频文件本身。

```bash
curl http://127.0.0.1:8000/gateway/v1/audio/speech \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{"model": "tts-1", "voice": "zf_xiaoxiao", "input": "你好，这是一段测试语音。"}' \
  --output speech.mp3
```

| 参数 | 说明 |
| --- | --- |
| `model` | `tts-1`（Speaches 里指向 Kokoro），或具体的模型 ID |
| `voice` | 音色。**音色决定朗读语言**：中文用 `zf_xiaoxiao`、`zf_xiaobei`、`zf_xiaoni`、`zf_xiaoyi`（女声）或 `zm_yunxi`、`zm_yunjian`、`zm_yunxia`、`zm_yunyang`（男声）；英文用 `af_heart`、`am_michael` 等 |
| `response_format` | `mp3`（默认）、`wav`、`flac`、`pcm` |
| `speed` | 语速，0.5 到 2.0 |

```python
with client.audio.speech.with_streaming_response.create(
    model="tts-1", voice="zf_xiaoxiao", input="你好，这是一段测试语音。"
) as response:
    response.stream_to_file("speech.mp3")
```

#### 语音转文字

以表单上传音频文件。

```bash
curl http://127.0.0.1:8000/gateway/v1/audio/transcriptions \
  -H "Authorization: Bearer cw_你的Key" \
  -F "model=whisper-1" \
  -F "file=@recording.wav"
```

`whisper-1` 在 Speaches 里指向 `Systran/faster-whisper-large-v3`。加 `-F "response_format=text"` 直接得到纯文本；翻译成英文用 `/audio/translations`。

#### 生图

```bash
curl http://127.0.0.1:8000/gateway/v1/images/generations \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "雨夜霓虹街头的一只猫", "size": "1024x1024"}'
```

- 对话绑定的是 **ComfyUI**：走创作工坊的工作流，请求会等到出图（默认最多 300 秒）。可以加一个 `comfy` 对象细调：

  ```json
  {
    "prompt": "雨夜霓虹街头的一只猫",
    "size": "1024x1024",
    "response_format": "b64_json",
    "comfy": {
      "workflow_id": "moss-image-sft",
      "negative_prompt": "模糊, 水印",
      "steps": 30,
      "seed": 42,
      "wait_seconds": 600
    }
  }
  ```

  返回里的 `url` 是带签名的下载链接，一小时内有效，不需要再带 Key。超时仍未出图时 `data` 为空，`x_studio_task_id` 是任务编号，可以稍后在创作工坊里查看。

- 对话绑定的是**其他服务**（如 Xinference）：请求原样转发给它自己的 `/v1/images/generations`。

#### 视频（异步）

接口形态与 OpenAI 的 Videos API 一致，底层是创作工坊的视频工作流。

```bash
# 1. 提交任务，返回里的 id 形如 video_xxxxxxxx
curl http://127.0.0.1:8000/gateway/v1/videos \
  -H "Authorization: Bearer cw_你的Key" \
  -H "Content-Type: application/json" \
  -d '{"model": "wan22-t2v-14b", "prompt": "纸船顺着雨后的街道漂流", "seconds": "5", "size": "1280x720"}'

# 2. 查询进度，直到 status 为 completed（失败时为 failed，error 里有原因）
curl http://127.0.0.1:8000/gateway/v1/videos/video_xxxxxxxx \
  -H "Authorization: Bearer cw_你的Key"

# 3. 下载成片
curl http://127.0.0.1:8000/gateway/v1/videos/video_xxxxxxxx/content \
  -H "Authorization: Bearer cw_你的Key" --output video.mp4
```

| 参数 | 说明 |
| --- | --- |
| `model` | 创作工坊里视频工作流的标识（见[第 7 节](#7-创作工坊与图库)的表）。填不认识的名字会回落到默认的 `wan22-t2v-14b` |
| `prompt` | 必填 |
| `seconds` | 时长，按工作流的帧率换算成帧数 |
| `size` | 如 `1280x720` |
| `input_reference` | 参考图。用表单（`multipart/form-data`）提交时作为文件字段上传 |
| `comfy` | 可选：`fps`、`frames`、`steps`、`cfg`、`seed`、`negative_prompt`、`workflow_id` |

`GET /videos` 列出当前账户的视频任务，`DELETE /videos/{id}` 取消未完成的任务。一个账户的 Key 看不到其他账户的任务。

#### 反向代理

需要访问机器上网关没有专门封装的路径时：

```bash
curl http://127.0.0.1:8000/gateway/proxy/<实例名>/api/tags \
  -H "Authorization: Bearer cw_你的Key"
```

实例名在「运行实例」页面和响应头 `X-Colab-Runtime` 里。Key 只能访问自己账户的机器；响应是流式转发的，调用方的 Key 不会被传给上游。浏览器里没法加请求头时，可以用 `?token=cw_...`。

### 6. 语音生成页面

不想写代码时，直接用左侧导航的「语音生成」：

1. 先在「对话与路由」里建一个绑定了语音服务笔记的对话（如 `Speaches_Audio_Station`）。页面只列出带「文字转语音」能力的对话。
2. 输入要朗读的文字（最多 2 万字）。
3. 选音色：可以按语言筛选，从列表选或直接输入。机器没开机时列出的是 Speaches 自带的音色，开机后会换成实际安装的。文字里有中文而音色不是中文音色时，页面会提示并提供一键切换。
4. 选音频格式和语速，点「生成语音」。机器停着时会自动开机，页面会提示需要等几分钟。
5. 结果出现在右侧，可以试听、下载、删除。

生成的音频保存在服务端（`data/speech/`），刷新页面或换一台设备登录都还在。最多保留最近 200 条，更早的会自动清理。

### 7. 创作工坊与图库

「创作工坊与图库」有四个页签：

- **创作台**：按用途筛选工作流，按表单选择首帧、尾帧、原视频、遮罩视频或音频。可直接上传、从图库选取或复制语音记录。还可用分镜解析器批量创建任务，或使用 MOSS 排版器和蒙版编辑器。
- **快照队列**：提交时冻结参数和已有节点图，记录尺寸、帧数对齐及实际选用的精度。绑定到抢卡中、准备中或等待 Drive 授权的实例后，后台会在就绪时自动派发；关闭网页不影响执行。没有绑定实例的离线任务须等开机后手动点「派发执行」。
- **离线图库**：浏览、收藏、按项目归档、打包下载、剪辑视频，或用「以此素材创作」把作品送入另一个兼容工作流。通过私有 SSH 转发收取的图片、音频、视频和 GLB 等文件会保存到控制端的 `data/studio/media/`，成功归档后不依赖 GPU。仅有公网链接的作品仍依赖原站；归档失败时请在关机前从 ComfyUI 下载。
- **工作流库**：查看模板来源、模型文件和节点图，或导入自己的工作流。

#### 从创作台启动工作站

**普通提交不会新开计费 GPU**。已有同账户的 ComfyUI 实例时，创作台可直接绑定它，不会往里面补装模型或插件。模拟模式只生成示意图。

1. 添加 Colab 账户并配置外部笔记 `ComfyUI_PRO6000_Video_Studio.ipynb`。选择本项目未修改的模板，例如 Wan 2.2 5B 文生视频；需要补帧时再追加 FILM。展开「模板依赖」可核对模型和插件。
2. 没有活动实例时，展开「按工作流准备新实例」。默认用临时 SSD，停机后模型会丢失；也可选择 Drive 缓存并在实例管理中完成授权。新实例只按所选模板和追加后期的清单准备模型，不会为替换的 LoRA 或自定义节点下载文件。
3. 选择抢卡策略及密钥，确认是否同时提交当前任务，再确认启动。**启动和提交是两次请求**；如果启动后提交失败或网页断开，请检查实例和队列，避免空转或重复提交。下载、启动失败前的已分配时间和空闲时间都可能计费。
4. 默认最多排队 30 分钟，按 G4 → H100 → A100 → L4 回退，也可锁定单卡。仅当所有所选模板都支持试验候选时才列出 T4（如 RIFE、FILM、RelayVSR、SeedVR2 3B INT8、BiRefNet）；T4 做超分请先用低分辨率短片，LTX 不选 T4。实例就绪后使用私有转发，默认空闲 15 分钟关机，不是在最后一个任务结束时立即关机。

**LTX 自动精度**按实际分配的卡选择同一模式的 Distilled 权重：G4/H100 优先 BF16，A100 探测到至少 70,000 MiB 显存时用 BF16，容量不足或探测失败时用 INT8，L4 用 INT8 和低显存模式。取消「按实际显卡切换精度」可锁定模板精度。不会把 Dev 当成 Distilled，也不会跨引擎替换用户选择的算法。

**模型访问权限**：先在 Hugging Face 登录并按需分别申请 [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)、[Ingredients](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients)、[In/Outpainting](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting) 的访问权限。将有读取权限的 `HF_TOKEN` 放在密钥库并在启动时选择，或使用已有的工作站授权。不要把令牌写进普通参数、模板或代码。列出的仓库是已知限制，不代表已验证当前账户权限。

**插件**：视频站按需启用已有的 LTXVideo、KJNodes、VideoHelperSuite 安装开关。pi-H3 和 MMAudio 另需第三方插件，新装默认关闭，必须明确允许或使用已预装的 Drive 快照。固定版本及来源见[模板维护说明](templates/studio_workflows/README.md)。MMAudio 首次执行还可能下载 BigVGAN 权重。

#### 内置工作流

全新安装共 **101 个条目**：本项目维护的 60 张 API 节点图、从 [Drawing Studio](https://github.com/TizenryA/drawing-studio-release) 同步的 31 张 API 节点图，以及 10 个引擎预设。前 91 张图不依赖工作站的模板文件，但仍需要匹配的模型和节点包。引擎预设通常在派发时查找节点图，`sdxl-inpaint` 例外，内嵌一张只用核心节点的图。

**本项目维护的 60 张图**支持按模板准备工作站：

| 数量 | 模式 | 选用说明 |
| ---: | --- | --- |
| 26 | LTX-2.5 Distilled，13 种模式各有 BF16 / INT8 | 两阶段文生、图生；单阶段文生、图生预览；首尾帧、音频驱动、图音驱动、文生音频、运动轨迹、Ingredients、Union Control、修补、扩画 |
| 9 | Wan 2.2 | 5B 文生、图生、Fun Control、Fun Inpaint（首尾图引导）；14B 图生、首尾帧、单段 S2V、Animate（已有姿态视频或从原视频提取姿态） |
| 7 | 视频后期 | SeedVR2 3B INT8、RelayVSR 2× / 4×、RIFE、FILM、SAM3 黑白遮罩视频、Depth Anything 3 深度视频 |
| 3 | H3 视频 | pi-H3 1.5 INT8 两步 / 四步，H3 姿态控制 |
| 2 | 音乐与音效 | ACE-Step 1.5 Turbo（歌词、BPM、时长，导出 FLAC）、MMAudio 44k（视频配音效，最长 8 秒） |
| 11 | 生图与编辑 | FLUX.2 Klein 4B 文生 / 单图 / 双图、Z-Image Turbo INT8、Qwen Edit 2511 / Layered、BiRefNet、MiniMax H3 修图、MOSS 色彩 / 深度 / MoGe 自动深度控制 |
| 2 | 物体移除与 3D | VOID 用文字指定移除对象及保留场景；Hunyuan3D 2 从单图生成几何模型，在图库下载 GLB |

**素材示例**：LTX `i2v` 使用首帧，`flf2v` 另需尾帧；`ai2v` 需要图片和音频。运动轨迹可在图片上拖画，也可按百分比逐点输入。Ingredients 接收一张参考拼图，可在浏览器用 2～9 张本地图片合成。修补需要时间对齐的原片和黑白遮罩视频，可先用 SAM3 生成遮罩。标准两阶段文生 / 图生默认 1280×704、121 帧（24 fps，约 5.04 秒），宽高按 64 对齐；单阶段、首尾帧及 Ingredients 按 32 对齐。可调帧数的 LTX 模板按 `8k+1` 对齐。

**手动启动旧版流程**：不使用按模板准备时，运行两阶段 LTX 需在视频站勾选 `DOWNLOAD_LTX25` 和 `DOWNLOAD_LTX25_UPSCALER`，注入有权限的密钥，并选择与已下载权重匹配的 `ltx25-{t2v,i2v}-distilled-{bf16,int8}`。工作站保留默认选项时按显卡应用预设，手动指定的非默认参数优先；A100 容量探测属于上面的按模板启动流程。

**Drawing Studio 的 31 张图**需要自行准备模型和节点包：

| 引擎 | 工作流 | 说明 |
| --- | --- | --- |
| MiniMax H3 参考图 / 文生 | `h3-studio-fast8-mystic-v5`、`h3-studio-hq20-mystic-v5`、`h3-studio-refine8-mystic-v5`（各有 `-int8` 版），`h3-full-mystic-v5-reference`、`h3-full-mystic-v5-text` | 8 步 Turbo、20 步高画质、8 步 + 1.2× 潜空间精修；BF16 全量底模或 INT8 裁剪底模 |
| MiniMax H3 多关键帧 | `h3-fl2va-keyframes-{8step,hq20}-{bf16,int8}` | 1 张图是首帧，2 张是首尾帧，3～9 张沿时间轴均匀锚定 |
| MiniMax H3 尾段续写 | `h3-fl2va-continue-{8step,hq20}-{bf16,int8}` | 取上一段视频末尾 5 / 22 / 39 帧衔接运动和声音，可再加图片指定后续走向 |
| MOSS Image | `moss-base`、`moss-sft`、`krea2-moss-dual`、`moss-civitai-*`（6 个 LoRA 配方） | Base / SFT 通用配置；Krea2 Turbo 构图 + MOSS 重绘的双采 |
| Anima | `anima-base`、`hsr-style-3066017`、`hsr-style-3069004`、`pack-anima-seedvr2` | 基础文生图、画风 LoRA 配方、出图后接 SeedVR2 精修 |
| Illustrious (SDXL) | `hsr-style-1852115`、`pack-illustrious-seedvr2` | 同上 |

#### 后期、剪辑与归档

- **GPU 串联**：在支持的视频模板中按顺序追加最多 3 个不同的超分或补帧步骤，例如「Wan 5B → RelayVSR 2× → FILM」。各步在同一张图里传递视频，只保存最终成片，沿用原音轨。独立 RIFE / FILM 支持 2～16 倍补帧，提高帧率而不改变目标时长。
- **GPU 分段**：独立超分或补帧可设起点、总时长和每段时长（1～120 秒，最多 32 段）。不分段时时长 0 表示直到结尾；分段时必须填写正的总时长且源文件覆盖整个区间。各段独立处理后自动合并，边界可能不连贯。仍是一次 ComfyUI 提交，不能逐段断点续跑，也不保证小显存一定能跑。
- **离线 CPU 剪辑**：在图库点「剪辑 / 变速」或多选后点「本地剪辑 / 合并」。支持控制端已保存的 1～12 个 MP4、MOV、WebM 或 MKV，按顺序裁切、拼接，统一选择 0.5×、原速或 2×；音频同步变速，缺音轨时补静音。按首段画幅和帧率适配，最长边 1920、最高 60 fps、成片最多 10 分钟。另存为 H.264/AAC MP4，保留原片。本机运行需安装支持 `libx264` 的 FFmpeg 和 `ffprobe`，Docker 用户需重建镜像。

#### 队列和用量

同一实例按入队顺序派发自动任务，不同实例可并行。后台不会自行开机。任务超过 6 小时、提交状态长时间不明或持续失联约 10 分钟时，控制端会结束跟踪并标记失败；不会自动重复提交。**重试前先核对 ComfyUI 历史**，避免重复计算。取消运行中任务只停止 Studio 跟踪与归档，不会中断整台 ComfyUI；要结束计费请确认实例状态。

任务详情按可用数据展示实际 GPU、任务耗时和启动耗时（从分配到就绪，不含排队）。`estimated_cu` 只按任务耗时和配置费率估算，不含整段开机成本，不是账单。`sampled_device_peak_mb` 是约每 20 秒采样的整卡显存用量最大值，不是进程精确峰值；`station_model_bytes` 是本次工作站准备的模型文件总大小，包含缓存命中，不是下载流量。

#### 参数映射与扩展

这些工作流各带一份**参数映射**，写明每个参数控制哪些节点输入，例如双采工作流的 `steps` 只写第二段采样器、`seed` 同时写两段。提交任务时只改映射里列出的输入，映射里没有的参数（比如 H3 没有 CFG 和负向提示词）不会被套用，任务记录里会注明。其余节点用 `node_overrides` 改。

本项目的模板按表单中的素材角色接线；Drawing Studio 的 H3 工作流按加入顺序使用参考素材（图库里点「加入参考」，最多 9 个）：

- **H3 参考图**：依次接成 `<Picture 1>`～`<Picture 9>`；一张都不给就按纯文生视频执行。
- **H3 多关键帧**：按上表的规则自动算出每张图锚定的帧号，记录在任务里。
- **H3 尾段续写**：需要一段视频（上一段成片）作为参考素材，重叠帧数在创作台选；没给视频时任务直接失败并说明原因。
- 「RIFE 补帧」选 48fps 时，会在合成前插入 2× 补帧节点（需要 ComfyUI-Frame-Interpolation 节点包）；「CRF 画质」在那台 ComfyUI 的 `SaveVideo` 支持重新编码时生效。

LoRA 槽位按节点对应：工作流自带的 LoRA 可以换文件、调权重或关掉；额外添加的 LoRA 会接进模型链路（接在已有 LoRA 之后，没有 LoRA 时接在模型加载节点之后；双采工作流接在 MOSS 那一支上）。

派发前会用那台 ComfyUI 的节点定义检查一遍：缺节点包时任务直接失败并列出缺的节点；SeedVR2 节点的参数会按已安装的版本调整。

更新 Drawing Studio 同步记录，或离线重建 LTX 派生图，见[模板维护说明](templates/studio_workflows/README.md#维护)。

重启后，没被你改过节点图的内置工作流会自动更新；你替换过节点图的保持不变。想恢复某个内置工作流出厂的节点图，在「导入节点图」里提交空对象 `{}`。

导入自己的 API 格式工作流时也可以带上映射（`POST /api/studio/workflows` 的 `param_mapping` 字段），写法是「节点编号.输入名」，一个参数可以对应多个输入：

```json
{"param_mapping": {"prompt": "6.text", "steps": "30.steps", "seed": ["11.seed", "30.seed"]}}
```

#### 工作流在真实 ComfyUI 上怎么跑

任务派发到真实 ComfyUI 时，按以下顺序取得可执行的节点图，取到即止：

1. **工作流自带的节点图**。上面的 91 张图属于这一类。其他工作流可以在「工作流库」里点「导入节点图」，粘贴 ComfyUI 编辑器「保存」的 JSON，或「导出 (API)」的 JSON，两种都可以。
2. **那台 ComfyUI 上已保存的工作流文件**。手动启动视频工作站并启用官方模板同步时，笔记会尝试按已下载的模型改好文件名。按模板准备实例时默认关闭该同步。
3. **ComfyUI 自带的官方模板**。
4. **已安装节点包自带的示例工作流**。

引擎预设与它们要找的工作流：

| 内置工作流 | 已保存的文件名（第 2 步） | 官方模板 / 节点包示例（第 3、4 步） |
| --- | --- | --- |
| `wan22-t2v-14b` | `01_Wan2.2_14B_T2V_PRO6000.json` | `video_wan2_2_14B_t2v` |
| `ltx25-av-22b` | `04_LTX2.5_T2V_AudioVideo.json` | `video_ltx2_5_t2v` |
| `hunyuan15-720p` | `06_Hunyuan1.5_720p_T2V_PRO6000.json` | `video_hunyuan_video_1.5_720p_t2v` |
| `minimax-h3-fl2va-t2v` | `08_MiniMaxH3_T2V_AudioVideo.json` | `video_minimax_h3_t2v` |
| `minimax-h3-continue` | `10_MiniMaxH3_I2V_Continuation.json` | `video_minimax_h3_i2v_continuation` |
| `minimax-h3-ref2va` | `11_MiniMaxH3_R2V_Reference.json` | `video_minimax_h3_r2v` |
| `minimax-h3-2k-regen` | `12_MiniMaxH3_OpenRegenerate2K_IC.json` | `open_h3_regenerate_2k_ic`（节点包示例） |
| `moss-image-sft` | — | `image_moss_image_t2i`；选 Base 变体时用 `image_moss_image_base_t2i` |
| `seedvr2-upscale` | — | `utility_seedvr2_video_upscale` |
| `sdxl-inpaint` | — | 内置节点图（仅用 ComfyUI 核心节点） |

`sdxl-inpaint` 的内置节点图默认加载 `sd_xl_base_1.0.safetensors`。用别的模型时，在任务里加 `"node_overrides": {"1.ckpt_name": "你的模型.safetensors"}`。官方模板里写的是模板默认的模型文件名，和你下载的不一致时，ComfyUI 会报出是哪个节点缺哪个文件。

「工作流库」里每张卡片都会标明它的节点图来源。编辑器格式的工作流（包括子图、旁路和静音节点）会在派发时按那台 ComfyUI 的节点定义转换成可执行格式。没有参数映射的工作流，任务参数按下表自动填入：

| 参数 | 填入方式 |
| --- | --- |
| 提示词、反向提示词 | 按节点连到采样器的 `positive` / `negative` 输入来识别，不依赖节点标题 |
| 种子、宽高、帧数 | 写到对应节点。输入由常量节点提供时改常量；由分辨率选择器或数学节点算出时，直接替换为指定值 |
| 步数 | 只在是固定值时覆盖。由工作流内部开关或分段逻辑决定的步数不会被改动 |
| CFG、重绘幅度、蒙版扩边、采样器、调度器 | 只写入内置节点图。官方模板保留它自己调好的数值 |
| 参考图、参考视频 | 上传到 ComfyUI，并按顺序接到工作流里的 `LoadImage` / `LoadVideo` 节点 |
| 蒙版 | 上传到 ComfyUI，接到 `LoadImageMask` 节点，或标题里带 mask / 蒙版 的 `LoadImage` 节点。工作流里没有这样的节点时，任务记录里会注明蒙版未使用 |

需要改其他节点时用 `node_overrides`，键是「节点编号.输入名」，子图里的节点编号形如 `子图实例:节点`：

```json
{"node_overrides": {"128:129.value": true, "128:117.value": 6}}
```

ComfyUI 校验不通过时（缺模型文件、缺节点包等），任务的错误信息会指出具体节点和原因。

### 8. 部署任意 GitHub 项目

没有专用笔记的项目用 `Universal_App_Launcher`。在「笔记模板」里点它，填这些参数：

| 参数 | 说明 |
| --- | --- |
| `GIT_REPO_URL`、`GIT_REF` | 仓库地址和分支 / 标签。留空会启动一个内置的演示服务，可以先验证整条链路 |
| `USE_ISOLATED_VENV`、`PYTHON_VERSION` | 默认在独立虚拟环境里安装，不影响 Colab 自带环境 |
| `APT_PACKAGES` | 需要的系统包，空格分隔，如 `ffmpeg espeak-ng` |
| `SETUP_COMMANDS` | 安装命令，在仓库目录内执行，多条用 `&&` 连接。虚拟环境里装包写 `uv pip install ...` |
| `START_COMMAND` | 启动命令。`{PORT}` 会被替换成应用应监听的端口，另有 `{API_KEY}`、`{APP_DIR}` |
| `HEALTH_PATH` | 应用就绪后应返回 200 的路径 |
| `EXTRA_ENV` | 额外环境变量，`KEY=VALUE` 用 `;` 分隔 |
| `AUTH_MODE` | 应用自己没有鉴权时选「前置 API Key 鉴权代理」；应用自带鉴权时选另一项，并在启动命令里用 `{API_KEY}` |

一个典型的填法（以一个带 `requirements.txt` 的 Web 服务为例）：

```text
GIT_REPO_URL   = https://github.com/<owner>/<repo>.git
SETUP_COMMANDS = uv pip install -r requirements.txt
START_COMMAND  = python app.py --host 127.0.0.1 --port {PORT}
HEALTH_PATH    = /
```

部署后的访问方式：

- 任意路径：`/gateway/proxy/<实例名>/<应用路径>`
- 应用实现了 OpenAI 兼容路由时，`/gateway/v1/*` 也可以直接用
- 用浏览器打开带鉴权代理的网页界面：访问 `http://<地址>/?cw_token=<API Key>` 一次，之后凭 Cookie 访问

改了代码或启动命令后，在「运行实例」里用「更新代码并重装依赖」「重启应用」动作即可，不用重开整台机器。

### 9. Cloudflare 固定域名

让每台机器自动获得一个稳定的 HTTPS 子域名（如 `vllm.yourdomain.com`）。

**申请最小权限的 API Token**

1. 登录 [Cloudflare Dashboard](https://dash.cloudflare.com/)，右上角头像 → **My Profile** → **API Tokens** → **Create Token** → **Create Custom Token**。
2. 权限只加两项：
   - **Account** | **Cloudflare Tunnel** | **Edit**
   - **Zone** | **DNS** | **Edit**
3. 把 **Account Resources** 和 **Zone Resources** 限定到目标账号和目标域名。
4. 记下 Token，以及域名 Overview 页面右侧的 **Account ID** 和 **Zone ID**。

**配置**

把 Token、Account ID、Zone ID 和根域名填到「Cloudflare 域名」页面（或写进 `.env`），点「测试连接」确认 Token、Zone 和隧道列表都能读写。

**使用**

启动笔记或创建对话时填「Cloudflare 固定子域名」。系统会创建命名隧道、配置入口规则、写入 CNAME 记录；机器停止后自动清理隧道和记录。

| 接入模式 | 说明 | 适用场景 |
| --- | --- | --- |
| `direct_tunnel`（推荐） | 隧道直接在 Colab 机器里运行，流量不经过控制面 | 大图 / 视频流、高吞吐推理、控制面带宽有限 |
| `control_plane_proxy` | 控制面通过 SSH 端口转发连到机器，再由控制面对外暴露 | 希望集中转发，或需要调试本地上游端口 |

不配置 Cloudflare 也能用：网关通过 SSH 端口转发访问机器，只是机器没有自己的公网地址。

### 10. 密钥与配置库

「密钥与配置库」页面：

- **密钥库**：保存 `HF_TOKEN`、`NGROK_AUTHTOKEN`、`CIVITAI_API_KEY` 或任意自定义密钥，加密存储。勾选「启动机器时默认自动注入」后，每次启动都会作为环境变量注入，不用再手动填。
- **加密备份**：用你设定的口令把账户凭据、Cloudflare 配置、密钥库、预设、对话绑定打包导出成一个文件；在另一台机器上用同一口令导入，可选「合并」或「覆盖」。
- **导出 `.env` 片段**：生成可直接放进 Docker 部署的环境变量片段。
- **AI / MCP 接入**：签发 Agent 控制密钥，见下一节。

已签发的虚拟 Key 和已保存的密钥都可以随时解密查看原文。

### 11. AI Agent 与 MCP 接入

让 Claude Code、Cursor 之类的 AI 助手直接操作这个控制台。

1. 在「密钥与配置库」的「AI / MCP 接入」里签发一个 Agent 控制密钥（`cwa_` 开头），勾选需要的权限：

   | 权限 | 允许的操作 |
   | --- | --- |
   | `read` | 查看账户、笔记、实例状态和日志 |
   | `control` | 开关机、执行语义动作、在对话里聊天 |
   | `exec` | 在机器上执行任意 Python 代码或单个单元格 |
   | `comfyui` | 改参提交 ComfyUI 工作流、提交创作工坊任务 |

2. 接入。Claude Code：

   ```bash
   claude mcp add --transport http colab-web http://127.0.0.1:8000/mcp --header "Authorization: Bearer cwa_你的密钥"
   ```

   其他支持 MCP 的客户端，在配置里加：

   ```json
   {
     "mcpServers": {
       "colab-web": {
         "url": "http://127.0.0.1:8000/mcp",
         "headers": {"Authorization": "Bearer cwa_你的密钥"}
       }
     }
   }
   ```

3. 之后就可以用自然语言让助手「用 pro-plus-a 账户在 H100 上启动 vLLM」「给正在运行的 Ollama 追加拉取一个模型」「把这段分镜拆成任务提交到创作工坊」。

MCP Server 提供 25 个工具，分三组：

- **机器与笔记**：`colab_list_accounts`、`colab_list_notebooks`、`colab_get_notebook_schema`、`colab_list_presets`、`colab_launch_notebook`、`colab_list_runtimes`、`colab_get_runtime_status`、`colab_get_runtime_logs`、`colab_submit_drive_code`、`colab_stop_runtime`、`colab_exec_action`、`colab_exec_cells`、`colab_exec_code`、`colab_list_conversations`、`colab_chat_conversation`
- **ComfyUI**：`comfyui_list_workflows`、`comfyui_queue_workflow`、`comfyui_get_result`、`comfyui_interrupt`
- **创作工坊**：`studio_list_workflows`、`studio_list_projects`、`studio_list_gallery`、`studio_list_tasks`、`studio_parse_prompts`、`studio_submit_task`

不支持 MCP 的程序可以用同一个密钥调用 `/api/agent/*` 下的 REST 接口。仓库根目录的 `SKILL.md` 是给 AI 助手读的操作手册。

### 12. 编写自己的工作站笔记

任何 `.ipynb` 都能上传使用。想让它和控制面配合得更好，遵循这几条约定：

- **`API_KEY` 和 `PORT` 表单字段由控制面托管**。笔记里暴露这两个 `#@param` 字段：`API_KEY` 留空时会被填入这台机器的服务密钥，网关转发时用的是同一把；`PORT` 改了网关也会跟着走。
- **不要等待交互输入**。无人值守运行时调用 `input()` 或 `getpass()` 会立即报错。需要的值走表单参数，或者放进密钥库以环境变量注入。
- **服务监听 `127.0.0.1`**。公网入口由控制面的隧道或端口转发负责。服务自己没有鉴权时，在它前面加一层鉴权，不要直接暴露。
- **可用的环境变量**：`COLAB_WEB_MANAGED=1`（表示由控制面拉起）、`API_KEY`、`COLAB_WEB_PORT`、`COLAB_WEB_SESSION`，以及密钥库里注入的密钥。
- **上报事件**（可选）：打印一行 `@@COLAB_WEB_EVENT:{"event": "...", "data": {...}}`，会出现在机器的事件流里。

在 `templates/manifests.yaml` 里给笔记登记元信息：

```yaml
notebooks:
  My_Station.ipynb:
    title: "我的工作站"
    description: "一句话说明"
    default_gpu: T4
    default_port: 8000
    service_type: generic
    capabilities: [chat, embeddings]   # 决定界面上的能力标签和示例
    health_path: /health
    requires_drive: false
    startup_cells: [1, 2, 3]           # 启动时执行哪些单元格（从 0 数）
    actions:                           # 不重启机器就能执行的操作
      - name: view_logs
        label: "查看服务日志"
        cells: [5]
        default_params:
          ACTION: "查看最近 60 行日志"
        exposed_params: []
```

能力标签可用的值：`chat`、`vision`、`tools`、`completions`、`anthropic`、`responses`、`embeddings`、`rerank`、`stt`、`tts`、`image`、`video`。

**仓库内置的工作站笔记是生成出来的。** 源码在 `templates/station/*.station.py`，共用的辅助库（`cw_station.py`）和 API Key 鉴权代理（`colab_web_auth_proxy.py`）也在那里，生成时会原样嵌进每个笔记的第一个单元格，所以笔记可以脱离控制面在 Colab 网页里手动运行。修改源码后重新生成：

```bash
python templates/station/build_notebooks.py
```

加 `--check` 只检查 `notebooks/` 是否与源码一致，不写文件。

---

## 配置项

通过环境变量或 `.env` 设置。Cloudflare 相关的几项也可以在 WebUI 里配置。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MASTER_KEY` | 自动生成到 `data/.master_key` | 加密凭证、签发登录令牌的主密钥。生产环境请手动固定 |
| `ADMIN_USERNAME`、`ADMIN_PASSWORD` | 空 | 首次启动时自动创建的管理员。留空则在页面上引导创建 |
| `COLAB_PROVIDER` | `real` | `real` 调用真实的 `google-colab-cli`；`mock` 为本地模拟 |
| `EXTRA_NOTEBOOKS_DIRS` | 空 | 额外的笔记目录，逗号分隔，不递归 |
| `DEFAULT_IDLE_TIMEOUT_MINUTES` | `25` | 默认的空闲停机时间，`0` 表示不自动停机 |
| `RUNTIME_BOOT_TIMEOUT_SECONDS` | `900` | 等待机器启动的最长时间 |
| `GATEWAY_WAKE_TIMEOUT_SECONDS` | `540` | 一次网关请求等待机器开机的最长时间，超过后返回可重试的 503 |
| `COLAB_EXEC_IDLE_TIMEOUT_SECONDS` | `1800` | 执行笔记时允许多久没有任何输出，`0` 表示不限。装依赖、下模型时常常几分钟没有输出 |
| `GATEWAY_UPSTREAM_TIMEOUT_SECONDS` | `600` | 网关等待上游响应的最长时间 |
| `GATEWAY_IMAGE_WAIT_SECONDS` | `300` | 生图接口同步等待 ComfyUI 出图的最长时间 |
| `WATCHDOG_INTERVAL_SECONDS` | `30` | 空闲检查的间隔 |
| `JWT_EXPIRE_HOURS` | `168` | 管理员登录的有效期 |
| `CORS_ORIGINS` | `*` | 允许跨域访问的来源，逗号分隔 |
| `DATA_DIR` | `./data` | 数据库、上传文件、图库文件的存放目录 |
| `HOST`、`PORT`、`LOG_LEVEL` | `0.0.0.0`、`8000`、`INFO` | 服务监听与日志 |
| `CF_API_TOKEN`、`CF_ACCOUNT_ID`、`CF_ZONE_ID`、`CF_BASE_DOMAIN` | 空 | Cloudflare 的初始配置 |
| `CF_DEFAULT_MODE` | `direct_tunnel` | 默认的公网接入模式 |
| `CF_CONTROL_PLANE_TUNNEL_TOKEN` | 空 | 暴露控制面自身用的隧道令牌（配合 `--profile tunnel`） |

请妥善保管 `data/` 目录和 `.env` 文件，不要提交到代码仓库。

---

## 开发与测试

```bash
# 后端（改动自动重载）
cd backend
COLAB_PROVIDER=mock uvicorn app.main:app --reload --port 8000

# 前端开发服务器（接口会代理到 8000 端口）
cd frontend
npm run dev
```

运行测试前先构建一次前端（有一项用例会检查静态资源）：

```bash
cd frontend && npm run build
cd ../backend && python -m pytest
```

测试覆盖：模拟模式下的全链路、针对真实 HTTP 上游的网关转发（流式、音频、表单上传、错误透传、协议转译）、工作流格式转换、鉴权代理，以及通用启动器笔记在本机的端到端执行。

涉及 ComfyUI / vLLM / llama.cpp 笔记的用例会在同级的 `my-colab` 目录或 `COLAB_WEB_TEST_NOTEBOOKS_DIR` 指向的目录里寻找这些笔记，找不到时自动跳过。

---

## 已知限制

- 工作站笔记都已在真实的 Colab T4 上实跑验证（开机、安装、经网关调用、执行动作、关机），但上游项目更新后安装命令可能失效。默认安装的是各项目最新版，需要稳定时请在笔记参数里固定版本号。
- Kokoro 的中文音色可用但自然度一般（实测把“很好”听写成“热闹”），对中文音质要求高时建议用 Xinference 部署 IndexTTS2、CosyVoice 等中文语音模型。
- 编辑器格式工作流的转换依赖那台 ComfyUI 的节点定义。节点包如果用了非标准的自定义控件，转换出的参数可能错位；这时 ComfyUI 会报出具体节点，改用「导出 (API)」的 JSON 导入即可。
- 已实际出片：Colab L4 上的 **LTX-2.5 两阶段 INT8 文生视频、图生视频**，以及 Colab G4 上的 **Wan 2.2 5B 文生视频 → FILM 2×**。后者在 ComfyUI 0.49.0 上按模板准备 4 个权重，960×544、20 步、81 帧 / 24 fps，经补帧输出 162 帧 / 48 fps 的无声 H.264 MP4，时长 3.375 秒。该次冷启动约 144 秒、任务派发至归档约 32 秒；这是单次观测，不代表其他卡型、独立 FILM 文件输入或分段模式已验证。
- 图片工作流实测：在同一张 Colab **L4**（ComfyUI 0.49.0，`--lowvram`）上串行运行 **FLUX.2 Klein 4B 文生图**（4 步）、**Z-Image Turbo INT8**（8 步）、**Qwen Image Edit 2511 INT8**（Lightning 4 步）和 **BiRefNet V2**。四张 1024×1024 PNG 均已归档。后两项分别复用图库中的 FLUX 原图，核对了输入文件字节一致、红壶改为蓝壶、抠图保留原 RGB 且背景透明。此次准备 11 个权重（56.23 GB），冷启动约 379 秒，四项从派发到归档分别约 57、57、122、14 秒；不代表 FLUX 单图编辑、双图融合或 Qwen 分层已实测。
- **LTX-2.5 单阶段 INT8**：在同一张 Colab **A100 40 GB**（ComfyUI 0.49.0）上串行完成文生视频（960×544）、图生视频和首尾帧视频（均为 768×768）。三条均为 8 步、81 帧、24 fps，H.264 + AAC，已完整解码。图生视频保留了原图的纸雕灯塔，首尾帧视频中红壶经紫色渐变为蓝壶，首帧和尾帧与各自参考图的 SSIM 分别为 0.990 和 0.989。此次启动时显存探测超时，按保守策略选用 INT8，随后由 ComfyUI 确认卡型。共用 4 个权重（38.71 GB），冷启动约 212 秒，三项从派发到归档分别约 91、35、48 秒。这次未验证 BF16 版本。
- **独立视频后期**：在 Colab **Tesla T4**（ComfyUI 0.49.0，`--lowvram`）上用带声 MP4 从 0.5 秒处截取 1.5 秒。RIFE、FILM 将 640×384 的 36 帧 / 24 fps 变为 72 帧 / 48 fps；RelayVSR 2×、SeedVR2 3B INT8 2× 将 320×192 放大到 640×384，RelayVSR 4× 输出 1280×768，均为 36 帧 / 24 fps。五条成片均保留对应原声。共用 8 个权重（14.63 GB），冷启动约 215 秒。仅验证了这些短片，长片、高分辨率输入和多步串联可能超出 T4 显存。超分会重建细节，不保证比普通放大更接近原片。
- **音乐、3D、视频音效与 pi-H3**：在同一张 Colab **L4**（ComfyUI 0.49.0，`--lowvram`）上串行执行，12 个主权重合计 64.53 GB，冷启动约 294 秒。启用了 VideoHelperSuite 和固定版本的 MMAudio、piFlow；未挂载 Drive。五项均核对了实际执行图、输入和图库归档。
  - **ACE-Step 1.5 Turbo**：生成 16 秒 48 kHz 立体声 FLAC，约 60 秒归档。原始音频有少量采样点触顶，混音前应检查峰值。
  - **Hunyuan3D 2**：从白底茶壶图生成无贴图 GLB，约 69 秒归档。实测模型有 131,376 个顶点、263,208 个三角面，能渲染，但存在非流形边和开边，打印前需修复网格。
  - **MMAudio 44k**：从第 0.25 秒起取 3 秒帆船视频，约 65 秒归档。两个输入节点共用同一份原片，图库只新增一条成片。保留 960×544、72 帧 / 24 fps，画面与对应原片的 SSIM 为 0.991，原声替换为新生成的 44.1 kHz 单声道音效，不是对白配音。
  - **pi-H3 1.5 DWD INT8**：同一提示词和种子分别用两步、四步适配器生成 576×320、56 帧 / 24 fps 的短片，均带 32 kHz 立体声。首次两步任务约 152 秒，紧接的四步任务约 28 秒；模型已有缓存，不能用来比较步数的速度。仅验证了这一短片规格，不能据此推断 L4 可运行默认 864×480、124 帧或姿态控制图。
- 60 张本项目节点图已测试快照、素材接线和模拟提交；开发时从 34 个 Hugging Face 仓库的公开目录核对了 79 个权重文件路径。这不验证下载权限、节点版本、实际画质或显存是否足够，也不涵盖插件运行时的额外下载。
- Drawing Studio 同步的 31 张图按上游文件名加载模型，不纳入本项目的按需下载。名称不一致时用 `node_overrides` 改，或替换节点图。更改出厂图或映射后，创作台不再为该图提供按模板启动。
- 旧版 H3 面板的「RIFE 补帧」只做 2×（48 fps）；选 60 fps 时也按 48 fps 处理，并在任务记录里说明。独立 RIFE / FILM 模板不受此限制。
- Qwen4 的部署参数（Ollama、llama.cpp、vLLM）是对照各引擎的官方文档和模型的真实配置文件写的，尚未在真实 Colab 的 H100 / G4 上实跑。各引擎对 Qwen4 的支持都只有几天，仍在快速修 bug，遇到问题先把引擎升到最新。
- Google Colab 付费 CU 余额和当前消耗速率可按账户手动查询；它不包含免费版的动态使用限制，也不替代账单。本项目记录的运行消耗仍按费率表估算。

---

## 目录结构

```text
colab-web/
├── Dockerfile                  # 多阶段镜像：构建前端 + Python 后端 + cloudflared
├── docker-compose.yml          # 主服务，以及可选的控制面隧道（tunnel profile）
├── .env.example                # 环境变量模板
├── SKILL.md                    # 给 AI 助手读的操作手册
├── notebooks/                  # 内置部署笔记本（由 templates/station 生成）
├── templates/
│   ├── manifests.yaml          # 笔记元信息、能力标签、启动单元、动作、显卡费率
│   ├── station/                # 工作站笔记源码、共用辅助库、鉴权代理、生成脚本
│   └── studio_workflows/       # 自带节点图的内置工作流与同步脚本
├── frontend/                   # React + TypeScript + Vite + Tailwind
└── backend/
    ├── requirements.txt
    ├── app/
    │   ├── main.py             # 应用入口与静态资源托管
    │   ├── config.py           # 配置项
    │   ├── models.py           # 数据模型
    │   ├── schemas.py          # 请求与响应结构
    │   ├── security.py         # 密码哈希、凭证加解密、令牌与 Key 生成
    │   ├── routers/            # 接口：账户、笔记、实例、对话、网关、创作工坊、MCP 等
    │   └── services/           # 编排器、网关、协议转换、ComfyUI、工作流转换、语音等
    └── tests/
```

---

## 开源协议与免责声明

- 本项目采用 **[GNU Affero General Public License v3.0 (AGPL-3.0)](./LICENSE)** 发布。基于本项目提供网络服务的修改版本，需要按该协议公开对应的源代码。
- `templates/studio_workflows/` 中 31 张图来自 [Drawing Studio](https://github.com/TizenryA/drawing-studio-release)（AGPL-3.0），同步版本记录在 [SOURCE](templates/studio_workflows/SOURCE)。H3 多关键帧、尾段续写和额外 LoRA 串接也参照了该项目。另 60 张图由本项目维护，参考来源见[模板维护说明](templates/studio_workflows/README.md)。插件、模型权重及其使用须遵守各自的许可，项目协议不授予受限模型的访问权。
- 本项目是独立的开源管理工具，与 Google LLC、Google Colaboratory、Cloudflare, Inc. 没有官方关联。
- 请遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/faq.html)和所在地区的法律法规，合理使用自己订阅的算力，不要用于滥用、挖矿或未经授权的用途。
- 生产环境请设置强密码和固定的 `MASTER_KEY`。
