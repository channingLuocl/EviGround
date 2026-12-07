# EviGround

EviGround 根据语言描述定位 3D 场景中的物体。它读取点云、实例几何和外部分类预测，并通过视觉与空间工具逐步核验候选。Nr3D 用实例 ID 评估，ScanRefer 用 3D IoU 评估。

## 安装与配置

需要 Python 3.10 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp model_config.example.json model_config.json
```

在本机的 `model_config.json` 中填写 `api_key`。示例使用硅基流动的 `https://api.siliconflow.cn/v1` 和 `Qwen/Qwen3-VL-32B-Instruct`。模型配置通过 OpenAI 兼容的 Chat Completions 同时用于文本解析和图像推理。默认读取仓库根目录的 `model_config.json`，也可用 `--model-config` 指定文件。默认配置文件和 `model_config.*.local.json` 已加入 Git 忽略规则。

## 运行

```bash
eviground --model-config model_config.json \
  --predictions /path/to/classifier_predictions.zip \
  --scene-root /path/to/prepared_scenes \
  --category-top-k 5 --workers 8 --api-concurrency 8 \
  --output outputs/nr3d
```

默认使用 `data/queries/nr3d_val.json`。评估 ScanRefer 时，使用 `--manifest /path/to/scanrefer_val_manifest.json`，并传入对应的场景和分类导出。可以用 `--limit 10 --prepare-only` 验证本地输入，预检无需密钥。

详细的输入格式、模型配置、状态触发策略和单次运行的断点恢复见 [运行指南](docs/usage.md)。方法结构见 [方法说明](docs/architecture.md)。

## 测试

```bash
pip install -e '.[scanrefer]'
PYTHONPATH=src python -m unittest discover -s tests/unit
```

依赖及来源见 [NOTICE](NOTICE)，许可见 [LICENSE](LICENSE)。
