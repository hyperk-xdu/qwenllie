#!/bin/bash
# Qwen-based Prior Extraction 快速启动脚本

set -e

echo "=========================================="
echo "Qwen-based Prior Extraction for GPP-LLIE"
echo "=========================================="

# 配置
INPUT_DIR="${1:-data/LOLv1/Test}"
OUTPUT_DIR="${2:-data/LOLv1_qwen_priors/Test}"
MODEL_PATH="${3:-Qwen/Qwen2.5-VL-7B-Instruct}"
LORA_PATH="${4:-/root/LLaMA-Factory/saves/Qwen2.5-VL-7B-Instruct/lora/train_2026-02-27-07-02-43}"

echo ""
echo "配置信息:"
echo "  输入目录: $INPUT_DIR"
echo "  输出目录: $OUTPUT_DIR"
echo "  模型路径: $MODEL_PATH"
echo "  LoRA路径: $LORA_PATH"
echo ""

# 检查输入目录
if [ ! -d "$INPUT_DIR/low" ]; then
    echo "❌ 错误: $INPUT_DIR/low 不存在"
    echo "   请确保输入目录包含 low/ 子目录"
    exit 1
fi

# 运行提取
python extract_qwen_priors.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --model-path "$MODEL_PATH" \
    --lora-path "$LORA_PATH" \
    --verbose

echo ""
echo "=========================================="
echo "✅ 先验提取完成！"
echo "=========================================="
echo ""
echo "下一步：创建符号链接用于推理"
echo ""
echo "mkdir -p data/LOLv1_qwen_merged/Test"
echo "cd data/LOLv1_qwen_merged/Test"
echo "ln -s ../../LOLv1/Test/input low"
echo "ln -s ../../LOLv1/Test/target high"
echo "ln -s ../../LOLv1_qwen_priors/Test/global_score global_score"
echo "ln -s ../../LOLv1_qwen_priors/Test/local_prior local_prior"
echo ""
echo "然后修改 test_adjust.py 第112行:"
echo "input_dir = 'data/LOLv1_qwen_merged/Test'"
