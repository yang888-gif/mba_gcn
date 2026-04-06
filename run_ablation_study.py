"""
MBAGCN模型消融实验脚本
此脚本用于系统性地评估MBAGCN模型中各个组件的贡献
"""

import os
import subprocess
import sys
import json
from datetime import datetime
import argparse


def run_experiment(exp_name, args_list, save_dir):
    """
    运行单个实验
    :param exp_name: 实验名称
    :param args_list: 参数列表
    :param save_dir: 保存目录
    """
    print(f"\n开始运行实验: {exp_name}")
    
    # 构建命令
    cmd = [sys.executable, "train_mbagcn.py"] + args_list
    
    # 创建实验保存目录
    exp_save_dir = os.path.join(save_dir, exp_name)
    os.makedirs(exp_save_dir, exist_ok=True)
    
    # 将输出重定向到日志文件
    log_file = os.path.join(exp_save_dir, "experiment.log")
    
    print(f"命令: {' '.join(cmd)}")
    print(f"日志文件: {log_file}")
    
    try:
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                cwd=os.path.dirname(os.path.abspath(__file__))
            )
            
            # 实时写入日志并显示进度
            for line in process.stdout:
                f.write(line)
                print(line.strip())
                
            process.wait()
            
        print(f"实验 {exp_name} 完成，返回码: {process.returncode}")
        return process.returncode == 0
    except Exception as e:
        print(f"实验 {exp_name} 执行失败: {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(description='MBAGCN模型消融实验')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--dataset_name', type=str, default='CVC-ClinicDB', help='数据集名称')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/ablation_study', help='保存目录')
    parser.add_argument('--image_size', type=int, default=256, help='图像尺寸')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--base_channels', type=int, default=32, help='基础通道数')
    parser.add_argument('--state_size', type=int, default=16, help='状态大小')
    
    args = parser.parse_args()
    
    # 创建主保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 记录实验配置
    config = {
        'data_dir': args.data_dir,
        'dataset_name': args.dataset_name,
        'image_size': args.image_size,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'base_channels': args.base_channels,
        'state_size': args.state_size,
        'timestamp': datetime.now().isoformat()
    }
    
    config_path = os.path.join(args.save_dir, 'experiment_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print("MBAGCN消融实验开始...")
    print(f"基本配置: {config}")
    
    # 定义不同的实验配置
    experiments = [
        {
            'name': 'full_model',
            'desc': '完整模型 (NSPL + S3TL)',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'full_model'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', str(args.state_size),
                '--use_nspl',
                '--use_s3tl',
                '--use_adj'
            ]
        },
        {
            'name': 'no_nspl',
            'desc': '移除NSPL组件 (仅S3TL)',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'no_nspl'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', str(args.state_size),
                '--use_nspl=False',
                '--use_s3tl',
                '--use_adj'
            ]
        },
        {
            'name': 'no_s3tl',
            'desc': '移除S3TL组件 (仅NSPL)',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'no_s3tl'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', str(args.state_size),
                '--use_nspl',
                '--use_s3tl=False',
                '--use_adj'
            ]
        },
        {
            'name': 'no_both_components',
            'desc': '同时移除NSPL和S3TL (仅MAL)',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'no_both_components'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', str(args.state_size),
                '--use_nspl=False',
                '--use_s3tl=False',
                '--use_adj'
            ]
        },
        {
            'name': 'no_graph_structure',
            'desc': '不使用邻接矩阵 (移除图结构)',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'no_graph_structure'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', str(args.state_size),
                '--use_nspl',
                '--use_s3tl',
                '--use_adj=False'
            ]
        },
        {
            'name': 'smaller_state_size',
            'desc': '较小的状态大小 (state_size=8)',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'smaller_state_size'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', '8',
                '--use_nspl',
                '--use_s3tl',
                '--use_adj'
            ]
        },
        {
            'name': 'deeper_network',
            'desc': '更深的网络结构 (depths=[2,3,3,3])',
            'args': [
                '--data_dir', args.data_dir,
                '--dataset_name', args.dataset_name,
                '--save_dir', os.path.join(args.save_dir, 'deeper_network'),
                '--image_size', str(args.image_size),
                '--batch_size', str(args.batch_size),
                '--epochs', str(args.epochs),
                '--lr', str(args.lr),
                '--base_channels', str(args.base_channels),
                '--state_size', str(args.state_size),
                '--depths', '2', '3', '3', '3',
                '--use_nspl',
                '--use_s3tl',
                '--use_adj'
            ]
        }
    ]
    
    # 运行所有实验
    results = {}
    for exp in experiments:
        success = run_experiment(exp['name'], exp['args'], args.save_dir)
        results[exp['name']] = {
            'description': exp['desc'],
            'success': success,
            'start_time': datetime.now().isoformat()
        }
        
        # 记录实验结果
        results_path = os.path.join(args.save_dir, 'results_summary.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    print("\n所有消融实验已完成!")
    print(f"结果摘要已保存至: {results_path}")
    print("实验详情请查看各实验子目录中的日志文件")


if __name__ == '__main__':
    main()