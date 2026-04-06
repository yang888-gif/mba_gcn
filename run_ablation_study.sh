#!/bin/bash

# MBAGCN消融实验运行脚本
# 此脚本自动化执行消融实验并分析结果

# 添加执行权限
chmod +x run_ablation_study.py
chmod +x analyze_ablation_results.py

set -e  # 遇到错误立即退出

# 默认参数
DATA_DIR="./data"
DATASET_NAME="CVC-ClinicDB"
SAVE_DIR="./checkpoints/ablation_study"
IMAGE_SIZE=256
BATCH_SIZE=8
EPOCHS=50
LEARNING_RATE=1e-4
BASE_CHANNELS=32
STATE_SIZE=16

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --dataset_name)
            DATASET_NAME="$2"
            shift 2
            ;;
        --save_dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --image_size)
            IMAGE_SIZE="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --base_channels)
            BASE_CHANNELS="$2"
            shift 2
            ;;
        --state_size)
            STATE_SIZE="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "MBAGCN消融实验运行脚本"
echo "========================="
echo "数据目录: $DATA_DIR"
echo "数据集: $DATASET_NAME"
echo "保存目录: $SAVE_DIR"
echo "图像尺寸: $IMAGE_SIZE"
echo "批次大小: $BATCH_SIZE"
echo "训练轮数: $EPOCHS"
echo "学习率: $LEARNING_RATE"
echo "基础通道数: $BASE_CHANNELS"
echo "状态大小: $STATE_SIZE"
echo ""

# 创建保存目录
mkdir -p "$SAVE_DIR"

echo "开始运行MBAGCN消融实验..."

# 运行完整的Python脚本（更可靠）
python run_ablation_study.py \
    --data_dir "$DATA_DIR" \
    --dataset_name "$DATASET_NAME" \
    --save_dir "$SAVE_DIR" \
    --image_size $IMAGE_SIZE \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LEARNING_RATE \
    --base_channels $BASE_CHANNELS \
    --state_size $STATE_SIZE

echo ""
echo "消融实验完成！正在分析结果..."

# 等待一段时间确保所有日志写入完成
sleep 5

# 分析结果
python analyze_ablation_results.py

echo ""
echo "所有实验和分析已完成！"
echo "结果摘要: ./analysis_results/ablation_summary.csv"
echo "详细报告: ./analysis_results/ablation_report.txt"
echo "分析图表: ./analysis_results/ablation_analysis.png"
echo ""
echo "各实验详细日志可在 $SAVE_DIR 目录下查看"