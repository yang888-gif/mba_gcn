"""
MBAGCN消融实验结果分析脚本
此脚本用于解析训练日志并生成结果比较报告
"""

import os
import re
import json
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def parse_training_log(log_path):
    """
    解析训练日志文件，提取关键指标
    """
    if not os.path.exists(log_path):
        return None
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    # 提取训练指标
    metrics = {
        'train_losses': [],
        'val_losses': [],
        'val_dices': [],
        'best_dice': 0.0,
        'final_train_loss': 0.0,
        'final_val_loss': 0.0,
        'final_val_dice': 0.0
    }
    
    # 提取每轮的训练/验证损失和Dice分数
    train_pattern = r'Train Loss: ([\d.]+) \| Val Loss: ([\d.]+) \| Val Dice: ([\d.]+)'
    matches = re.findall(train_pattern, content)
    
    for match in matches:
        train_loss = float(match[0])
        val_loss = float(match[1])
        val_dice = float(match[2])
        
        metrics['train_losses'].append(train_loss)
        metrics['val_losses'].append(val_loss)
        metrics['val_dices'].append(val_dice)
    
    # 提取最佳Dice分数
    best_dice_pattern = r'Best Dice: ([\d.]+)'
    best_dice_matches = re.findall(best_dice_pattern, content)
    if best_dice_matches:
        metrics['best_dice'] = float(best_dice_matches[-1])
    
    # 设置最终指标
    if metrics['train_losses']:
        metrics['final_train_loss'] = metrics['train_losses'][-1]
    if metrics['val_losses']:
        metrics['final_val_loss'] = metrics['val_losses'][-1]
    if metrics['val_dices']:
        metrics['final_val_dice'] = metrics['val_dices'][-1]
    
    return metrics


def analyze_ablation_results(results_dir):
    """
    分析消融实验结果
    """
    # 获取所有实验目录
    exp_dirs = glob.glob(os.path.join(results_dir, 'exp*')) + \
               glob.glob(os.path.join(results_dir, '*model')) + \
               glob.glob(os.path.join(results_dir, '*structure')) + \
               glob.glob(os.path.join(results_dir, '*size')) + \
               glob.glob(os.path.join(results_dir, '*network'))
    
    results = {}
    
    for exp_dir in exp_dirs:
        exp_name = os.path.basename(exp_dir)
        log_path = os.path.join(exp_dir, 'experiment.log')
        
        # 如果没有experiment.log，尝试找到其他可能的日志文件
        if not os.path.exists(log_path):
            log_files = glob.glob(os.path.join(exp_dir, '*.log'))
            if log_files:
                log_path = log_files[0]
            else:
                # 如果没有日志文件，尝试检查checkpoint目录
                continue
        
        metrics = parse_training_log(log_path)
        if metrics:
            results[exp_name] = metrics
    
    return results


def generate_comparison_report(results, output_dir):
    """
    生成比较报告
    """
    # 创建汇总DataFrame
    summary_data = []
    
    for exp_name, metrics in results.items():
        summary_data.append({
            'Experiment': exp_name,
            'Best Dice': metrics['best_dice'],
            'Final Train Loss': metrics['final_train_loss'],
            'Final Val Loss': metrics['final_val_loss'],
            'Final Val Dice': metrics['final_val_dice'],
            'Num Epochs': len(metrics['train_losses'])
        })
    
    df = pd.DataFrame(summary_data)
    
    # 保存汇总表格
    csv_path = os.path.join(output_dir, 'ablation_summary.csv')
    df.to_csv(csv_path, index=False)
    
    # 生成文本报告
    report_path = os.path.join(output_dir, 'ablation_report.txt')
    with open(report_path, 'w') as f:
        f.write("MBAGCN消融实验结果报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("实验汇总:\n")
        f.write(df.to_string(index=False) + "\n\n")
        
        # 找出最佳实验
        best_exp = df.loc[df['Best Dice'].idxmax()]
        f.write(f"最佳实验: {best_exp['Experiment']} (Best Dice: {best_exp['Best Dice']:.4f})\n\n")
        
        f.write("实验排名 (按Best Dice):\n")
        ranked_df = df.sort_values('Best Dice', ascending=False)
        for idx, row in ranked_df.iterrows():
            f.write(f"{row['Experiment']}: {row['Best Dice']:.4f}\n")
    
    return df


def plot_results(results, output_dir):
    """
    绘制结果图表
    """
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 准备绘图数据
    exp_names = list(results.keys())
    best_dices = [results[exp]['best_dice'] for exp in results.values()]
    final_val_losses = [results[exp]['final_val_loss'] for exp in results.values()]
    
    # 1. Best Dice比较 (柱状图)
    axes[0, 0].bar(range(len(exp_names)), best_dices, color='skyblue', edgecolor='navy', alpha=0.7)
    axes[0, 0].set_xlabel('实验')
    axes[0, 0].set_ylabel('Best Dice Score')
    axes[0, 0].set_title('各实验Best Dice比较')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Final Validation Loss比较 (柱状图)
    axes[0, 1].bar(range(len(exp_names)), final_val_losses, color='lightcoral', edgecolor='darkred', alpha=0.7)
    axes[0, 1].set_xlabel('实验')
    axes[0, 1].set_ylabel('Final Validation Loss')
    axes[0, 1].set_title('各实验最终验证损失比较')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. 训练曲线比较 (第一个实验作为示例)
    if exp_names:
        first_exp = exp_names[0]
        if results[first_exp]['train_losses']:
            epochs = range(1, len(results[first_exp]['train_losses']) + 1)
            axes[1, 0].plot(epochs, results[first_exp]['train_losses'], label='Train Loss', marker='o')
            axes[1, 0].plot(epochs, results[first_exp]['val_losses'], label='Val Loss', marker='s')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title(f'{first_exp} 训练曲线')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Dice分数趋势 (第一个实验作为示例)
    if exp_names and results[first_exp]['val_dices']:
        epochs = range(1, len(results[first_exp]['val_dices']) + 1)
        axes[1, 1].plot(epochs, results[first_exp]['val_dices'], label='Val Dice', marker='^', color='green')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Dice Score')
        axes[1, 1].set_title(f'{first_exp} Dice分数趋势')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].axhline(y=max(results[first_exp]['val_dices']), color='red', linestyle='--', alpha=0.7, label='Max Dice')
        axes[1, 1].legend()
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'ablation_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"分析图表已保存至: {plot_path}")


def main():
    # 默认结果目录
    results_dir = './checkpoints/ablation_study'
    output_dir = './analysis_results'
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print("正在分析MBAGCN消融实验结果...")
    
    # 分析结果
    results = analyze_ablation_results(results_dir)
    
    if not results:
        print(f"未找到实验结果。请确保在 {results_dir} 目录中有实验结果。")
        return
    
    print(f"找到 {len(results)} 个实验结果")
    
    # 生成报告
    df = generate_comparison_report(results, output_dir)
    print(f"结果报告已保存至: {output_dir}")
    
    # 绘制图表
    plot_results(results, output_dir)
    
    # 打印简要总结
    print("\n实验结果简要总结:")
    print(df[['Experiment', 'Best Dice', 'Final Val Loss']].sort_values('Best Dice', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()