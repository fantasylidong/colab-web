# Studio 内置工作流

本目录有 **91 张 ComfyUI API 节点图**：60 张由本项目维护，31 张从 [Drawing Studio](https://github.com/TizenryA/drawing-studio-release)（AGPL-3.0）同步，上游版本见 [SOURCE](SOURCE)。另外 10 个引擎预设由后端定义，不计入这里的 JSON 数量。使用方法、显卡选择和验证范围见[创作工坊与图库](../../README.md#7-创作工坊与图库)。

## 记录格式

文件名为 `<id>.json`，根对象是一条 Studio 记录，不是直接提交给 `/prompt` 的请求。只有 `workflow` 字段是 API 节点图。

| 字段 | 用途 |
| --- | --- |
| `id`、`name`、`import_notes` | 唯一 slug、显示名称和使用说明 |
| `workflow` | 节点 ID → `{class_type, inputs}`；链接写作 `["节点编号", 输出端口]` |
| `mapping` | 参数 → `"节点编号.输入名"`、`{"node": …, "input": …}` 或列表；与导入 API 的 `param_mapping` 对应 |
| `engine_family`、`category`、`defaults`、`tags` | 可选的引擎约束、分类、默认值和标签；老记录可由节点图推断 |
| `mode`、`model_fields` | 同步时保留的上游字段；`model_fields` 不授权下载 |
| `source` | `colab-web` 标识本项目审查并随代码分发的模板，不是普通分类标签 |
| `downloads` | 可选的 `模型目录/文件名` → Hugging Face 精确文件 URL；LTX 基础模型按加载器路径补齐，IC-LoRA 单独声明 |
| `plugins`、`reference`、`upstream` | 可选插件清单及设计参考；参考地址不是安装或下载指令 |

素材按 `image`、`last_image`、`source_video`、`mask_video`、`audio` 映射到对应加载节点。一个参数可连接多个输入；同一素材在一次派发中只上传一次。`tracks` 是归一化的二维轨迹点数组，提交快照时按对齐后的宽高换成像素坐标。修改映射时同时检查默认值、素材角色、模型加载器和输出类型。

启动时 [studio_library.py](../../backend/app/services/studio_library.py) 解析记录，[studio_service.py](../../backend/app/services/studio_service.py) 同步内置工作流。未改过的内置图随版本更新；用户替换过的图保留。恢复出厂图可在「导入节点图」提交 `{}`。

## 模型与插件的信任边界

[studio_profiles.py](../../backend/app/services/studio_profiles.py) 只从随项目分发的 `source: colab-web` 记录构建准备清单。创作台仅对匹配出厂节点图和映射摘要的内置记录显示按需启动。启动接口只接受清单内的 slug，不接受工作流提供的任意下载或插件地址。**不要把未审查的外部 JSON 标记为 `colab-web`**；个人工作流请在界面导入。

- 权重地址必须是 `https://huggingface.co/<owner>/<repo>/resolve/main/<path>.safetensors`，文件名与加载器一致。按目录和文件名去重，同一目标来源冲突时拒绝启动。固定路径不等于锁定文件内容；上游 `main` 和仓库权限可能变化。
- 视频工作站原有的 LTXVideo、KJNodes、VideoHelperSuite 开关按需启用。下列额外插件只在启动时明确允许后安装；已有目录会保留，不强制替换。插件依赖可能另行下载，固定插件提交不等于固定整套环境。
  - [Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow/tree/f259c78d494b16536626617104383ec0d88c0960) → `f259c78d494b16536626617104383ec0d88c0960`
  - [kijai/ComfyUI-MMAudio](https://github.com/kijai/ComfyUI-MMAudio/tree/8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2) → `8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2`
- 开发参考：[Comfy-Org/workflow_templates](https://github.com/Comfy-Org/workflow_templates/tree/9c8a4c6118b70478780197f17be9685503c6d5c5/templates)、[ComfyUI 原生节点](https://github.com/Comfy-Org/ComfyUI/tree/e904625/comfy_extras)、[ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo/tree/ced6bad)。模板不包含模型权重。节点包和模型各自的许可、申请条件及使用限制仍然适用。

## 维护

在项目根目录执行。先检查工作区，避免覆盖正在编辑的记录。同步脚本仅提取上游允许的字段，不执行上游脚本；会删除上游已移除的非本项目记录、更新 `SOURCE`，跳过本项目模板并拒绝同名覆盖。

```bash
git clone --depth 1 https://github.com/TizenryA/drawing-studio-release /tmp/drawing-studio
```

```bash
python3 -I templates/studio_workflows/sync.py /tmp/drawing-studio
```

[build_ltx.py](build_ltx.py) 以已有的 4 张两阶段文生 / 图生图为基础，离线重建另外 11 种模式 × 2 种精度的 22 张图。修改派生图时应改生成器，再核对生成结果。

```bash
python3 -I templates/studio_workflows/build_ltx.py
```

```bash
python -m pytest backend/tests/test_studio_library.py backend/tests/test_ltx_modes.py backend/tests/test_post_graphs.py backend/tests/test_audio_pi_graphs.py backend/tests/test_studio_composition.py backend/tests/test_studio_preparation.py backend/tests/test_studio_dispatch.py backend/tests/test_studio_media.py
```

需要外部视频站的用例在找不到笔记时会跳过。离线测试覆盖图结构、映射、准备清单、模拟提交、队列和归档，不能代替实际 GPU 推理或模型访问授权。新模板不要仅凭模拟成功就加入 `verified_on`。
