# MBAGCN消融实验

此项目包含用于MBAGCN（Message Aggregation and Graph Convolution Network）模型消融研究的脚本。

## 项目结构

- `run_ablation_study.py`: 主要的消融实验执行脚本
- `analyze_ablation_results.py`: 结果分析和可视化脚本  
- `run_ablation_study.sh`: 自动化运行脚本
- `model/mbagcn/`: MBAGCN模型源代码
- `train_mbagcn.py`: MBAGCN模型训练脚本

## 消融实验配置

实验包括以下配置：

1. **完整模型**: 包含NSPL和S3TL组件的完整MBAGCN模型
2. **移除NSPL**: 仅保留S3TL组件的模型
3. **移除S3TL**: 仅保留NSPL组件的模型
4. **无两个组件**: 仅保留MAL（消息聚合层）的模型
5. **无图结构**: 不使用邻接矩阵的模型（移除图卷积部分）
6. **较小状态大小**: 使用state_size=8而非默认的16
7. **更深网络**: 使用更深的网络结构(depths=[2,3,3,3])

## 运行方法

### 方法1: 使用shell脚本（推荐）

```bash
bash run_ablation_study.sh
```

可选参数：
```bash
bash run_ablation_study.sh --epochs 100 --batch_size 4 --lr 1e-3
```

### 方法2: 直接运行Python脚本

```bash
python run_ablation_study.py --epochs 50 --batch_size 8
```

## 输出结果

- **实验结果**: 保存在 `./checkpoints/ablation_study/` 目录下
- **分析报告**: 生成在 `./analysis_results/` 目录下
  - `ablation_summary.csv`: 结果汇总表
  - `ablation_report.txt`: 详细文本报告
  - `ablation_analysis.png`: 可视化图表

## 依赖项

- Python 3.7+
- PyTorch
- pandas
- matplotlib
- seaborn

## 注意事项

- 确保数据集路径正确配置
- 根据GPU内存调整批次大小
- 实验可能需要较长时间运行（取决于配置）