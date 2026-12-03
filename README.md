# Colab Web

自托管的多账户 Google Colab GPU 编排控制台与 AI 推理网关。通过统一的 WebUI 管理多个 Google Colab 账户、可视化解析并一键拉起 `.ipynb` 笔记本（支持 ComfyUI / vLLM / Llama.cpp 等）、自动配置 Cloudflare 固定域名隧道，并提供「按对话 / 虚拟 API Key 严格绑定 Colab 账户」的 OpenAI & Anthropic 兼容网关。

---

## 核心特性

- **多 Colab 账户强隔离**：支持同时接入多个 Google 账户（Free / Pro / Pro+ / Ultra），凭证经 `MASTER_KEY` 派生的 Fernet 密钥加密存储于本地 SQLite；每次调用 `google-colab-cli` 时均在独立目录生成临时 `adc.json` 与独立的 `sessions.json`，任务结束后立即清理，杜绝串号与凭据泄漏。
- **按对话 / 虚拟 API Key 绑定账户**：每个对话（Conversation）固定绑定一个 Colab 账户、一个笔记本模板及 GPU 规格；为对话签发的虚拟 API Key（`cw_...`）会自动路由至对应账户的运行实例，支持 **Auto-Wake 空闲唤醒**（收到消息或外部 API 请求时自动拉起该账户对应的 GPU 机器）。
- **自动解析 `#@param` 笔记并无损拉起**：自动发现 `notebooks/`、上传目录及扩展目录（如上级仓库的 `ComfyUI_PRO6000_Video_Studio.ipynb`、`LlamaCPP_H100_GGUF_Station.ipynb`、`vLLM_H100_Coding_Station.ipynb`）中的所有 `.ipynb` 文件，动态解析 Colab `#@param` 表单字段与 `#@title` 分组；启动时在临时副本中覆写参数并注入环境变量（如 `HF_TOKEN`、`CLOUDFLARED_TUNNEL_TOKEN`），**绝不修改原始 `.ipynb` 文件**。
- **交互式 Google Drive 挂载**：当实例启用 `mount_drive` 且远程触发授权时，系统自动识别授权链接并在 WebUI 弹出授权引导框，粘贴验证码即可无缝继续执行。
- **Cloudflare 固定域名（直连 / 反代双模式）**：内置 Cloudflare API v4 自动化，一键创建 Named Tunnel、配置 Ingress 并自动 Upsert `CNAME` 解析至 `<tunnel_id>.cfargotunnel.com`；支持 `direct_tunnel`（Colab 内直连隧道，低延迟）与 `control_plane_proxy`（控制面 SSH 隧道反代）双模式，实例停止后自动清理隧道与 DNS 记录。
- **空闲自动停机省 CU**：内置后台 Watchdog 按 `idle_timeout_minutes` 监控活跃度，超时自动关停实例并按 GPU 费率（H100 / G4 / A100 / L4 / T4 / CPU）累计估算 Compute Units（CU）消耗。
- **全局密钥库、上次配置记忆与加密备份复用**：在「密钥与配置库」一次保存 `HF_TOKEN`、`NGROK_AUTHTOKEN` 或任意自定义 Key（加密存库并支持开机自动注入），笔记页自动记忆上次启动参数，已签发的 `cw_...` Virtual API Key 支持随时解密复查，并支持用自定义口令导出/导入跨机器便携加密备份包（`.json`）与 `.env` 片段。
- **AI 原生控制（内置 25 工具 MCP Server + ComfyUI 工作流桥接 + `SKILL.md`）**：内置 Streamable HTTP MCP Server（`/mcp`），支持签发带细粒度权限 Scope（`read`/`control`/`exec`/`comfyui`）的 `cwa_...` Agent 控制密钥，一键接入 Antigravity / Claude Code / Cursor；支持直接执行 `manifests.yaml` 语义化动作（下 LoRA、保存插件快照、热切换模型、测速）、远端单步 Python 执行、结构化事件遥测（`@@COLAB_WEB_EVENT`）、ComfyUI 工作流改参队列以及创作工坊工具集。
- **离线创作工坊与图库（参考 Drawing Studio 深度融合）**：新增「创作工坊与图库」工作台与 PWA 手机端支持，内置 10 套视频/图像/精修工作流（MiniMax H3 `32 倍数 & 5+17k` 帧数硬约束自动对齐、MOSS Base/SFT 变体防呆、SeedVR2 三档预设、多 LoRA 独立槽位），支持 **提交即快照** 持久化任务队列、**混排分镜批量解析器**、**MOSS 可视化坐标排版器（含 6 套预设）**、**涂鸦蒙版编辑器**、**零算力离线图库 / 项目文件夹 / ZIP+JSON 旁车打包下载**、**GPU 防降级抢卡队列 & 独立 Drive 存储账号解耦**。
- **OpenAI & Anthropic 全能兼容网关**：原生暴露 `/gateway/v1/models`、`/gateway/v1/chat/completions`、`/gateway/v1/messages`、**`/gateway/v1/images/generations`（OpenAI SDK 生图/视频直出）** 以及反向代理 `/gateway/proxy/{session_name}/...`，无缝接入 VS Code Cline / Roo Code 与 Claude Code。

---

## 快速开始

### 方式一：Docker Compose 一键部署（推荐）

1. 进入项目目录并准备环境变量文件：

```bash
cd colab-web
cp .env.example .env
```

2. 编辑 `.env`，建议至少设置一个随机的 `MASTER_KEY`：

```bash
# 生成 48 字节高强度随机主密钥
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

> 如需直接读取仓库上级目录中的 ComfyUI / vLLM / LlamaCPP 笔记本，请取消 `docker-compose.yml` 中 `../:/app/extra-notebooks:ro` 的注释，并在 `.env` 中设置 `EXTRA_NOTEBOOKS_DIRS=/app/extra-notebooks`。

3. 构建并启动服务：

```bash
docker compose up -d --build
```

4. 浏览器访问 `http://localhost:8000`：
   - 首次访问若未在 `.env` 中配置 `ADMIN_USERNAME` / `ADMIN_PASSWORD`，页面将引导创建管理员账号。
   - 若需通过 Cloudflare Tunnel 暴露控制面本身，请在 `.env` 中填写 `CF_CONTROL_PLANE_TUNNEL_TOKEN`，然后使用 `tunnel` profile 启动：

```bash
docker compose --profile tunnel up -d
```

---

### 方式二：本地模拟模式体验（`COLAB_PROVIDER=mock`）

无需 Google 账号、无需 GPU 配额即可在本地完整体验多账户绑定、Drive 挂载授权交互、Auto-Wake 自动唤醒与 API 网关路由：

```bash
cd colab-web

# 1. 创建 Python 虚拟环境并安装后端依赖
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. 构建前端静态资源（需 Node.js >= 20）
cd frontend
npm install
npm run build
cd ..

# 3. 以模拟模式启动后端服务
# Windows PowerShell:
$env:COLAB_PROVIDER="mock"
# Linux / macOS:
# export COLAB_PROVIDER=mock
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

打开浏览器访问 `http://127.0.0.1:8000`，顶部状态栏将显示 `MOCK 模拟` 标识：
- 在「Colab 账户」页面点击「添加 Colab 账户」，使用 OAuth 流程时输入任意授权码（例如 `mock-code-123`）即可秒级完成账户模拟接入。
- 在「运行实例」中拉起带 Drive 挂载的实例，可在弹窗输入任意验证码体验完整挂载流转。

---

## 获取与配置 Google Colab 多账户

进入 WebUI 的 **「Colab 账户」** 页面，支持两种方式添加多个相互隔离的 Google 账户：

### 方式 A：OAuth 远程授权码（推荐，浏览器无痕窗口即可多号登录）

1. 点击 **「添加 Colab 账户」** -> 选择 **「OAuth 远程授权登录」**。
2. 填写账户备注名（如 `pro-plus-a`）、套餐等级（`free` / `pro` / `pro_plus` / `ultra`）与月度 CU 预算，点击生成授权链接。
3. **在浏览器无痕/隐私窗口**（或独立的 Chrome Profile）中打开生成的 Google OAuth 链接，登录目标 Google 账户并同意授权。
4. 页面跳转至 Google Cloud SDK 授权码页面后，复制返回的 `authorization code` 粘贴回 WebUI 并提交。
5. 后端将自动向 Google Token Endpoint 换取离线 `refresh_token`，使用 `MASTER_KEY` 加密落库，并在「验证凭证」时自动刷新检验有效性。

### 方式 B：导入本地 ADC JSON（`application_default_credentials.json`）

如果你已在本地通过 `gcloud auth application-default login` 或 `colab auth login` 生成了 ADC 凭证文件：

- Windows 默认路径：`%APPDATA%\gcloud\application_default_credentials.json`
- Linux / macOS 默认路径：`~/.config/gcloud/application_default_credentials.json`

在 **「导入 ADC JSON」** 标签页中直接粘贴该 JSON 内容（需包含 `refresh_token`、`client_id`、`client_secret`，或合法的 `service_account` JSON），提交后系统会校验格式并加密存储。

---

## 申请最小权限 Cloudflare API Token

如需让每个 GPU 实例自动获得稳定的 HTTPS 固定子域名（如 `vllm.yourdomain.com`、`comfy.yourdomain.com`），请按以下步骤申请**最小权限** Token：

1. 登录 [Cloudflare Dashboard](https://dash.cloudflare.com/) -> 右上角头像 -> **My Profile（我的个人资料）** -> **API Tokens** -> **Create Token（创建令牌）**。
2. 选择底部 **Create Custom Token（创建自定义令牌）**。
3. 在 **Permissions（权限）** 中仅添加以下两项：
   - **Account** | **Cloudflare Tunnel** | **Edit**
   - **Zone** | **DNS** | **Edit**
4. 在 **Account Resources** 与 **Zone Resources** 中分别限定为目标账号与目标根域名（最小权限原则）。
5. 创建后复制生成的 API Token，并记录：
   - **Account ID**：进入任意域名的 Overview 页面，右侧边栏可见。
   - **Zone ID**：同一 Overview 页面右侧边栏可见。
   - **Base Domain**：托管在 Cloudflare 的根域名（如 `example.com`）。
6. 将以上信息填入 WebUI 的 **「Cloudflare 域名」** 页面（或写入 `.env`），点击 **「测试连接」** 验证 Token、Zone 与 Tunnel 列表读写均通过。

### 两种公网接入模式说明

| 模式 | 说明 | 适用场景 |
| --- | --- | --- |
| `direct_tunnel`（推荐） | 为实例创建独立 Named Tunnel，并将 `CLOUDFLARED_TUNNEL_TOKEN` 注入 Colab 运行时内部直接拉起隧道，流量不经控制面中转 | ComfyUI 大图/视频流、高吞吐 LLM 推理、自建低配 VPS 控制面 |
| `control_plane_proxy` | 控制面通过 `colab ssh` 建立本地端口转发，再由控制面或隧道反代至公网 | 希望由控制面集中转发或调试本地上游端口 |

---

## 对接 VS Code（Cline / Roo Code）与 Claude Code

在 WebUI **「对话与路由」** 页面创建一个绑定好目标 Colab 账户与 LLM 笔记（如 `vLLM_H100_Coding_Station.ipynb` 或 `LlamaCPP_H100_GGUF_Station.ipynb`）的对话，切换到 **「外部接入 API Key」** 标签页签发一个虚拟 API Key（形如 `cw_xxxxxxxx...`）。

> 提示：只要请求携带该 Key，网关就会**严格路由至该对话绑定的 Colab 账户实例**；若开启了 `Auto-Wake`，实例处于停机状态时也会自动拉起。

### 对接 VS Code（Cline / Roo Code）

在扩展设置中选择 **OpenAI Compatible** 提供商：

- **Base URL**：`http://<你的控制面地址>:8000/gateway/v1`（若绑定了域名则为 `https://colab.yourdomain.com/gateway/v1`）
- **API Key**：填写刚创建的虚拟 Key（`cw_...`）
- **Model ID**：填写对话绑定的模型名称，或点击获取 `/gateway/v1/models` 列表自动发现

快速 `curl` 验证：

```bash
curl http://127.0.0.1:8000/gateway/v1/chat/completions \
  -H "Authorization: Bearer cw_your_virtual_key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Hello from Cline!"}]
  }'
```

### 对接 Claude Code

Colab Web 内置 Anthropic Messages 协议兼容端点（`/gateway/v1/messages`），直接配置环境变量即可使用：

```bash
# Linux / macOS
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000/gateway"
export ANTHROPIC_API_KEY="cw_your_virtual_key"
claude
```

```powershell
# Windows PowerShell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8000/gateway"
$env:ANTHROPIC_API_KEY = "cw_your_virtual_key"
claude
```

快速 `curl` 验证 Anthropic 协议端点：

```bash
curl http://127.0.0.1:8000/gateway/v1/messages \
  -H "x-api-key: cw_your_virtual_key" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "你好，请介绍一下当前绑定的 GPU 节点"}]
  }'
```

---

## 目录结构

```text
colab-web/
├── Dockerfile                  # 多阶段生产镜像（Node 20 构建前端 + Python 3.12 + cloudflared）
├── docker-compose.yml          # 主服务 + 可选 cloudflared 控制面隧道（tunnel profile）
├── .env.example                # 环境变量配置模板
├── .gitignore                  # 忽略敏感配置、运行数据与构建产物
├── LICENSE                     # GNU AGPL-3.0 开源协议
├── README.md                   # 项目文档
├── notebooks/                  # 内置示例笔记本（如 hello_gpu_test.ipynb）
├── templates/
│   └── manifests.yaml          # 笔记本元信息、启动单元索引、端口、健康检查与 GPU CU 费率表
├── frontend/                   # React + TypeScript + Vite + Tailwind 控制面前端源码
└── backend/
    ├── pyproject.toml          # 项目与 pytest 配置
    ├── requirements.txt        # Python 依赖清单
    ├── app/
    │   ├── main.py             # FastAPI 应用入口、生命周期管理与 SPA 静态托管
    │   ├── config.py           # Pydantic Settings 配置与路径解析
    │   ├── db.py               # SQLAlchemy 异步 SQLite 引擎与会话工厂
    │   ├── models.py           # ORM 数据模型（账户、实例、预设、对话、虚拟 Key、Cloudflare）
    │   ├── schemas.py          # 请求/响应 Pydantic 模型
    │   ├── security.py         # PBKDF2 密码哈希、Fernet 凭证加解密、JWT 与虚拟 Key 生成
    │   ├── deps.py             # Bearer/Query JWT 认证依赖
    │   ├── routers/            # REST/WebSocket/Gateway 路由（auth/accounts/notebooks/cloudflare/runtimes/conversations/gateway）
    │   └── services/           # 核心业务服务（oauth/notebook_engine/cloudflare/colab_provider/orchestrator/gateway）
    └── tests/                  # Pytest 异步自动化测试套件（Mock 模式全链路覆盖）
```

---

## 开源协议与免责声明

- **开源协议**：本项目采用 **[GNU Affero General Public License v3.0 (AGPL-3.0)](./LICENSE)** 开源发布。任何基于本项目提供网络服务的修改版本均需遵循 AGPL-3.0 条款公开对应源代码。
- **免责声明**：
  1. 本项目为独立开源管理工具，与 Google LLC、Google Colaboratory 及 Cloudflare, Inc. 无任何官方关联或背书。
  2. 请严格遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/faq.html) 与所在地区的法律法规，合理使用个人已订阅的算力资源，勿用于滥用、违规挖矿或未经授权的用途。
  3. 生产环境部署时请务必设置强密码与自定义 `MASTER_KEY`，妥善保管 `./data/` 目录与 `.env` 文件，切勿将真实凭证提交至代码仓库。
