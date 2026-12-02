#!/bin/bash
# 在任何命令出错时立即退出
set -e

echo "=========================================================="
echo "Starting Full Reproduce Script (Patching Mode)"
echo "=========================================================="

# ==============================================================================
# 1. 变量定义
# ==============================================================================
DATA_ROOT="/data"
PROJECT_ROOT="/project/AIC-2025-26503312-源代码"
OUTPUT_ROOT="/project/output"

# --- 输入路径 ---
# !! 重要: 确保这里的名称与你挂载的数据集文件夹名称完全一致 !!
RAW_DATA_WEB400="${DATA_ROOT}/webfg400_train"
RAW_DATA_WEB5000="${DATA_ROOT}/webfg5000/webinat5000_train"
# 分别设置 400/5000 测试集容器路径（与 docker -v 的目标路径一致）
TEST_DATA_DIR_400="${DATA_ROOT}/webfg400_test_B/test_B"
TEST_DATA_DIR_5000="${DATA_ROOT}/webinat5000_test_B/test_B"

# --- 中间产物路径 ---
PROC_WEB400_OUT="${OUTPUT_ROOT}/processed/web400"
PROC_WEB5000_OUT="${OUTPUT_ROOT}/processed/web5000"

# --- 训练数据路径 (通过 find 动态查找) ---
FINAL_TRAIN_DATA_400=$(find ${PROC_WEB400_OUT} -type d -name "cluster_keep_*" | head -n 1)
FINAL_TRAIN_DATA_5000="${PROC_WEB5000_OUT}/keep_5000"

# --- 模型检查点路径 ---
CKPT_DIR_400="${OUTPUT_ROOT}/checkpoints/train_400"
CKPT_DIR_5000="${OUTPUT_ROOT}/checkpoints/train_5000"

# --- 最终输出路径 ---
INFERENCE_JSON_PATH="${CKPT_DIR_5000}/predictions.json" # 我们将使用5000类模型的预测结果
SUBMISSION_FILE="${OUTPUT_ROOT}/submission.csv"

# ==============================================================================
# 2. 数据预处理
# ==============================================================================
echo "===> [PHASE 1/5] Data Preprocessing for webfg400..."
python "${PROJECT_ROOT}/数据预处理/run_for_remove_bad_images_400.py" \
    --input_root "${RAW_DATA_WEB400}" \
    --output_root "${PROC_WEB400_OUT}" \
    --device cuda \
    --batch_size 64

echo "===> [PHASE 2/5] Data Preprocessing for webfg5000..."
python "${PROJECT_ROOT}/数据预处理/run_for_remove_bad_images_5000.py" \
    --input_root "${RAW_DATA_WEB5000}" \
    --output_root "${PROC_WEB5000_OUT}" \
    --device cuda \
    --auto_batch

# ==============================================================================
# 3. 模型训练
# ==============================================================================
echo "===> [PHASE 3/5] Model Training on webfg400..."
CHECKPOINT_DIR="${CKPT_DIR_400}" python "${PROJECT_ROOT}/训练与推理/train-400.py" \
    --train_dir "${FINAL_TRAIN_DATA_400}"

echo "===> [PHASE 4/5] Model Training on webfg5000..."
CHECKPOINT_DIR="${CKPT_DIR_5000}" python "${PROJECT_ROOT}/训练与推理/train-5000.py" \
    --train_dir "${FINAL_TRAIN_DATA_5000}"

# ==============================================================================
# 5. 模型推理与格式转换 (使用 webfg5000 训练的模型)
# ==============================================================================
echo "===> [PHASE 5/5] Inference and Submission using webfg5000 model..."

# --- 补丁 1: 动态修改 inference-5000.py 中的 test_dir ---
# !! 假设你的 test_dir 路径硬编码格式与 400 类的类似 !!
echo "---> Patching inference-5000.py to use correct test data path..."
HARDCODED_TEST_PATH_5000="/root/data/webfg5000/test_B/test_B" # 这是你代码里写死的路径
sed -i "s|${HARDCODED_TEST_PATH_5000}|${TEST_DATA_DIR_5000}|g" "${PROJECT_ROOT}/训练与推理/inference-5000.py"
echo "Patch applied successfully."

# --- 运行推理 ---
echo "---> Running inference..."
CHECKPOINT_DIR="${CKPT_DIR_5000}" python "${PROJECT_ROOT}/训练与推理/inference-5000.py"

# --- 补丁 2: 为 convert_predictions_to_csv-5000.py 创建“诱饵”目录 ---
HARDCODED_PATH_5000="/root/swinbase/checkpoints/good_by45" # 这是你代码里写死的路径
echo "---> Patching for convert_predictions_to_csv-5000.py by creating a honey-pot directory..."
mkdir -p "${HARDCODED_PATH_5000}"
cp "${INFERENCE_JSON_PATH}" "${HARDCODED_PATH_5000}/predictions.json"
echo "Honey-pot directory created and json file copied."

# --- 运行格式转换 ---
echo "---> Converting predictions to submission format..."
CHECKPOINT_DIR="${HARDCODED_PATH_5000}" python "${PROJECT_ROOT}/训练与推理/convert_predictions_to_csv-5000.py"

# --- 收获结果 ---
echo "---> Retrieving final submission file..."
# 从脚本硬编码的输出位置，将最终的 submission.csv 移动到我们的标准输出位置
# 你的convert脚本可能会生成两个csv，我们取submission.csv
mv "${HARDCODED_PATH_5000}/submission.csv" "${SUBMISSION_FILE}"
echo "Submission file retrieved and moved to final output directory."

# ==============================================================================
# 6. 完成
# ==============================================================================
echo "=========================================================="
echo "All processes are complete. Patches applied successfully."
echo "Final submission file is located at: ${SUBMISSION_FILE}"
echo "=========================================================="