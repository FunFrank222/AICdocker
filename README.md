# AICdocker

2025 年全球校园人工智能算法精英大赛「网络监督细粒度图像识别」参赛方案源码。项目覆盖 WebFG-400 和 WebiNat-5000，包括数据清洗、分类训练、推理和 CSV 导出。

## 项目结构

- `AIC-2025-26503312-源代码/数据预处理/` 包含近重复检测、坏图筛除和基于 ResNet-50 特征的 DBSCAN 聚类清洗。
- `AIC-2025-26503312-源代码/训练与推理/` 包含 Swin Transformer Base 模型、数据加载、训练、测试集推理和结果转换。
- `Dockerfile` 定义 PyTorch 2.1.0 和 CUDA 11.8 环境，`run.sh` 串联两套训练流程及 WebiNat-5000 测试集 B 的结果导出。

## 数据和本地权重

在主机准备训练集和测试集。构建镜像前，将以下文件放入项目的 `pretrained_models/` 目录。

- `resnet50-0676ba61.pth`
- `swin_base_patch4_window7_224.pth`

| 数据 | 容器挂载路径 |
| --- | --- |
| WebFG-400 训练集 | `/data/webfg400_train` |
| WebiNat-5000 训练集 | `/data/webfg5000/webinat5000_train` |
| WebFG-400 测试集 B | `/data/webfg400_test_B/test_B` |
| WebiNat-5000 测试集 B | `/data/webinat5000_test_B/test_B` |
| 输出目录 | `/project/output` |

## Docker

准备权重后运行 `docker build -t aic-submission:local .`。容器需要 CUDA GPU（`--gpus all`）。将上表输入目录以只读方式挂载后，容器内的复现入口为 `bash /project/run.sh`，预期生成清洗数据、模型检查点及 WebiNat-5000 的 `output/submission.csv`。

当前版本保留了参赛脚本。完整复现前需让 `run.sh` 在清洗后定位 WebFG-400 训练目录，让 `train-400.py` 使用传入的训练路径，并对齐 WebiNat-5000 检查点的写入与读取目录。数据集、权重和生成结果需自行准备。
