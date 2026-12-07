# 运行指南

## 输入

`--predictions`：外部分类器导出的 ZIP 或目录，包含 `predictions.json`、`config.json`、`EXPORT_VERIFIED.json`。适配器校验文件哈希、实例覆盖与五类别排名，不读取 `evaluation_only` 标签。保留导出格式标识 `pointnext-sampling-vote-r8-export-v1` 以读取已有文件，该标识不启用任何历史策略。

`--scene-root` 下每个场景目录需包含：

- `scene.npz`：`xyz`、`rgb`、`ids` 数组，必须与分类器所用点云一致。
- `scene_instances.json`：实例 ID 与包围框；补充实例的标注类别会被清除。
- `objects_gt.json`：仅供协调进程计算 IoU 的评估框。

`--manifest` 默认读取仓库 `data/queries/nr3d_val.json`；在仓库外使用已安装的包时，请显式指定该文件的绝对路径。

## 模型配置

从仓库根目录的 `model_config.example.json` 复制一份 `model_config.json`，填入自己的密钥。以下字段用在同一个 OpenAI 兼容的 Chat Completions 服务。

| 字段 | 用途 |
|---|---|
| `base_url` | API 根地址，以 `/v1` 结尾。请求自动附加 `/chat/completions`。 |
| `model` | 服务商的完整模型 ID。 |
| `api_key` | 本机密钥，通过 Bearer 认证发送。 |
| `token_parameter` | 响应 token 上限字段。硅基流动示例使用 `max_tokens`。 |
| `response_format` | `text` 省略服务端格式参数，应用仍检验生成的 JSON 结构。支持对应能力的端点可选 `json_object` 或 `json_schema`。 |
| `temperature` | 可选的采样温度。 |
| `read_timeout` | 等待响应的秒数。 |

## 检查与运行

```bash
eviground --model-config model_config.json --predictions /path/to/predictions.zip --scene-root /path/to/scenes \
  --output outputs/input_check --limit 10 --prepare-only

eviground --model-config model_config.json --predictions /path/to/predictions.zip --scene-root /path/to/scenes \
  --output outputs/top5_single_pass --category-top-k 5 \
  --workers 8 --api-concurrency 8 --review-limit 3
```

`workers` 控制本地并行样本；`api-concurrency` 控制进程之间共享的模型调用上限；`review-limit` 是每条描述的证据工具预算，另有最终决策。

继续同一运行时重复完全相同命令。切换代码、模型、Top-K、输入或工具预算时换新输出目录。`manifest.json` 会记录模型、接口地址和请求选项。

## 状态触发策略

运行命令前设置 `EVIGROUND_POLICY_MODE=state` 和 `EVIGROUND_DAG_MONITOR_ENABLED=1`。可设 `EVIGROUND_TERMINAL_VISUAL_SELECTION=1` 使用视觉兜底。对照实验可通过同一入口使用 `--category-top-k 1`，或在独立运行中禁用观察、测量等工具。

## 输出

- `manifest.json`：本次代码、输入和配置的身份。
- `category_inputs/`：从外部预测准备的类别假设。
- `qXXXXX/prediction.json`：推理结果及观察 / 测量轨迹。
- `qXXXXX/evaluation.json`：独立评估结果。
- `qXXXXX/run.json`：调用记录与诊断，不保存 API 密钥。
- `results.json`：固定分母汇总、分组及逐条结果。以 `summary.complete=true` 作为全量结束标志。

API 请求恢复文件仅限这次运行的失败阶段，不合并其他实验结果。更改源代码后需要新输出目录，不能直接续跑清理前产生的结果。
