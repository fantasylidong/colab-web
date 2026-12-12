# Studio 内置工作流

这里的每个 `*.json` 都是一个自带节点图的创作工坊工作流，来自
[Drawing Studio](https://github.com/TizenryA/drawing-studio-release)（AGPL-3.0）。所同步的上游版本记录在 `SOURCE` 里。

文件格式：

| 字段 | 含义 |
| --- | --- |
| `id` | 工作流标识（创作工坊里的 slug） |
| `name` | 显示名称 |
| `workflow` | ComfyUI API 格式的节点图 |
| `mapping` | 参数映射：每个参数控制哪些节点输入，写作 `"节点编号.输入名"`、`{"node": …, "input": …}`，或它们的列表 |
| `model_fields` | 映射里哪些参数是模型文件（上游用它做模型同步，这里只保留不使用） |
| `import_notes` | 说明文字，显示为工作流描述 |

启动时这些文件会作为内置工作流写入数据库；文件有变化时，没被用户改过节点图的工作流自动更新
（见 `backend/app/services/studio_library.py` 和 `studio_service.sync_builtin_workflows`）。

更新到上游的新版本：

```bash
git clone --depth 1 https://github.com/TizenryA/drawing-studio-release /tmp/drawing-studio
python3 templates/studio_workflows/sync.py /tmp/drawing-studio
```

也可以把自己的工作流按同样的格式放进来。
