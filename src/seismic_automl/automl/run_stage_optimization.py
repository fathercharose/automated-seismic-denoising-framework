"""
分阶段运行超参数优化的脚本
使用方法：
python run_stage_optimization.py --stage 1    # 运行阶段1（损失函数优化）
python run_stage_optimization.py --stage 2    # 运行阶段2（Dropout优化）
python run_stage_optimization.py --stage 3    # 运行阶段3（学习率优化）
python run_stage_optimization.py --stage 4   # 运行阶段4（网络模块消融实验）
...
python run_stage_optimization.py --stage all  # 运行所有阶段
"""

import argparse
import os
import sys
from copy import deepcopy

# 添加项目路径以便导入
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, script_dir)

from .hyperparameter_optimizer import HyperparameterOptimizer


def main():
    parser = argparse.ArgumentParser(description='运行特定阶段的超参数优化')
    parser.add_argument('--stage', type=str, required=True, 
                       choices=['1', '2', '3', '4', 'all'],
                       help='要运行的优化阶段 (1-4 或 all)')
    parser.add_argument('--resume', action='store_true',
                       help='从已保存的最佳配置恢复，然后运行指定阶段')
    parser.add_argument('--train-samples', type=int, default=None,
                       help='临时覆盖训练样本数，用于快速验证单阶段流程')
    parser.add_argument('--validation-samples', type=int, default=None,
                       help='临时覆盖验证样本数，用于快速验证单阶段流程')
    
    args = parser.parse_args()
    
    # 创建优化器
    optimizer = HyperparameterOptimizer()
    
    # 如果指定了恢复，尝试加载最佳配置。连续运行时，必须使用此功能来恢复上一次的最佳配置，避免重复运行
    if args.resume:
        best_config_path = os.path.join(optimizer.OUTPUT_DIR, "best_config.json")
        if os.path.exists(best_config_path):
            import json
            try:
                with open(best_config_path, 'r') as f:
                    saved_config = json.load(f)
                    # 处理新的JSON格式（有current_config和current_best_snr字段）
                    if 'current_config' in saved_config:
                        optimizer.best_config = saved_config.get('current_config', {})
                        optimizer.best_snr = saved_config.get('current_best_snr', -float('inf'))
                    else:
                        # 处理旧的JSON格式（有best_config和best_snr字段）
                        optimizer.best_config = saved_config.get('best_config', {})
                        optimizer.best_snr = saved_config.get('best_snr', -float('inf'))

                print(f"已从 {best_config_path} 恢复最佳配置")
                print(f"当前最佳SNR: {optimizer.best_snr:.4f}")
                if 'loss_tactic' in optimizer.best_config:
                    print(f"当前最佳损失函数: {optimizer.best_config['loss_tactic']}")
                else:
                    print("警告: 配置中未找到损失函数信息")
            except json.JSONDecodeError as e:
                print(f"错误: JSON文件格式不正确 - {e}")
                print(f"请检查文件 {best_config_path} 的JSON格式")
                print("将从头开始运行")
                optimizer.best_config = None
                optimizer.best_snr = -float('inf')
            except Exception as e:
                print(f"错误: 加载配置文件时出现问题 - {e}")
                print("将从头开始运行")
                optimizer.best_config = None
                optimizer.best_snr = -float('inf')
        else:
            print(f"警告: 未找到最佳配置文件 {best_config_path}")
            print("将从头开始运行")
    
    if args.stage == 'all':
        # 运行所有阶段
        optimizer.run_full_optimization()
    else:
        # 运行指定阶段
        stage = int(args.stage)
        
        # 第二阶段及之后都依赖前序最佳配置
        if stage > 1 and not args.resume and (not hasattr(optimizer, 'best_config') or optimizer.best_config is None):
            print(f"\n警告: 运行阶段{stage}需要前一阶段的最佳配置")
            print("请先运行前序阶段，或使用 --resume 参数恢复已有配置")
            return
        
        if stage == 2:
            print(f"\n=== 开始运行第二阶段：Dropout优化 ===")
            print("此阶段将基于第一阶段确定的最佳损失函数及其参数")
            print("搜索最优的编码器/解码器Dropout比例")
            print("=" * 50)
        elif stage == 3:
            print(f"\n=== 开始运行第三阶段：学习率优化 ===")
            print("此阶段将基于第二阶段确定的最佳损失函数与Dropout配置")
            print("搜索最优的学习率，以提高模型训练效率和最终性能")
            print("=" * 50)
        elif stage == 4:
            print(f"\n=== 开始运行第四阶段：网络模块消融实验 ===")
            print("此阶段将基于第三阶段确定的最佳学习率配置")
            print("对网络的关键模块进行消融实验，逐步添加：")
            print("  1. use_downsample (下采样模块)")
            print("  2. use_upsample (上采样模块)")
            print("  3. use_cbam (CBAM注意力模块)")
            print("  4. use_multiscale (多尺度特征模块)")
            print("  5. use_soft_threshold (软阈值模块)")
            print("通过贪心策略逐步评估每个模块对SNR的影响")
            if args.train_samples is not None or args.validation_samples is not None:
                if optimizer.best_config is None:
                    print("警告: 未找到可覆盖的最佳配置，临时样本数参数将被忽略")
                else:
                    optimizer.best_config = deepcopy(optimizer.best_config)
                    if args.train_samples is not None:
                        optimizer.best_config['train_samples'] = int(args.train_samples)
                    if args.validation_samples is not None:
                        optimizer.best_config['validation_samples'] = int(args.validation_samples)
                    print("临时样本数覆盖已启用:")
                    print(f"  train_samples = {optimizer.best_config.get('train_samples')}")
                    print(f"  validation_samples = {optimizer.best_config.get('validation_samples')}")
            print("=" * 50)
        
        optimizer.run_stage(stage)
        
        if stage == 2:
            print(f"\n=== 第二阶段Dropout优化完成 ===")
            print(f"最佳编码器Dropout: {optimizer.best_config.get('encode_dropout_rate', 'N/A')}")
            print(f"最佳解码器Dropout: {optimizer.best_config.get('decode_dropout_rate', 'N/A')}")
            print(f"最佳损失函数: {optimizer.best_config.get('loss_tactic', 'N/A')}")
            print(f"最佳SNR: {optimizer.best_snr:.4f}")
            stage2_dir = os.path.join(optimizer.OUTPUT_DIR, "stage_2")
            dropout_plot_path = os.path.join(stage2_dir, "dropout_performance.png")
            dropout_analysis_path = os.path.join(stage2_dir, "dropout_analysis.txt")
            dropout_csv_path = os.path.join(stage2_dir, "dropout_performance.csv")

            if os.path.exists(dropout_plot_path):
                print(f"Dropout-性能关系图已保存到: {dropout_plot_path}")
            if os.path.exists(dropout_analysis_path):
                print(f"Dropout分析报告已保存到: {dropout_analysis_path}")
            if os.path.exists(dropout_csv_path):
                print(f"Dropout性能数据已保存到: {dropout_csv_path}")
        elif stage == 3:
            print(f"\n=== 第三阶段学习率优化完成 ===")
            print(f"最佳学习率: {optimizer.best_config.get('best_lr', optimizer.best_config.get('initial_lr', 'N/A'))}")
            print(f"最佳损失函数: {optimizer.best_config.get('loss_tactic', 'N/A')}")
            print(f"最佳SNR: {optimizer.best_snr:.4f}")

            stage3_dir = os.path.join(optimizer.OUTPUT_DIR, "stage_3")
            lr_plot_path = os.path.join(stage3_dir, "learning_rate_performance.png")
            lr_analysis_path = os.path.join(stage3_dir, "learning_rate_analysis.txt")
            lr_csv_path = os.path.join(stage3_dir, "learning_rate_performance.csv")

            if os.path.exists(lr_plot_path):
                print(f"学习率-性能关系图已保存到: {lr_plot_path}")
            if os.path.exists(lr_analysis_path):
                print(f"学习率分析报告已保存到: {lr_analysis_path}")
            if os.path.exists(lr_csv_path):
                print(f"学习率性能数据已保存到: {lr_csv_path}")
        elif stage == 4:
            print(f"\n=== 第四阶段网络模块消融实验完成 ===")
            module_flags = optimizer.best_config.get('module_ablation_flags', {})
            print("模块消融结果:")
            print(f"  use_downsample: {'启用' if module_flags.get('use_downsample', False) else '禁用'}")
            print(f"  use_upsample: {'启用' if module_flags.get('use_upsample', False) else '禁用'}")
            print(f"  use_cbam: {'启用' if module_flags.get('use_cbam', False) else '禁用'}")
            print(f"  use_multiscale: {'启用' if module_flags.get('use_multiscale', False) else '禁用'}")
            print(f"  use_soft_threshold: {'启用' if module_flags.get('use_soft_threshold', False) else '禁用'}")
            print(f"最佳损失函数: {optimizer.best_config.get('loss_tactic', 'N/A')}")
            print(f"最佳SNR: {optimizer.best_snr:.4f}")

            stage4_dir = os.path.join(optimizer.OUTPUT_DIR, "stage_4")
            ablation_report_path = os.path.join(stage4_dir, "module_ablation_analysis.md")
            structure_path = os.path.join(stage4_dir, "module_ablation_structure.txt")
            ablation_csv_path = os.path.join(stage4_dir, "stage_4_results.csv")

            if os.path.exists(ablation_report_path):
                print(f"模块消融分析报告已保存到: {ablation_report_path}")
            if os.path.exists(structure_path):
                print(f"网络结构对比文本已保存到: {structure_path}")
            if os.path.exists(ablation_csv_path):
                print(f"阶段4结果数据已保存到: {ablation_csv_path}")
        else:
            print(f"\n阶段 {stage} 优化完成!")
            print(f"最佳SNR: {optimizer.best_snr:.4f}")
        
        # 保存最佳配置
        optimizer.save_best_config(stage)
        print(f"最佳配置已保存到: {os.path.join(optimizer.OUTPUT_DIR, 'best_config.json')}")


if __name__ == "__main__":
    main()
