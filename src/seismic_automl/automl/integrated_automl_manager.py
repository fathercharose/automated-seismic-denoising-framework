"""
集成AutoML管理器
统一所有功能模块到主训练流程，提供完整的AutoML解决方案
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
import torch

# 导入所有功能模块
from .font_config import configure_chinese_font, test_chinese_font
from .model_manager import ModelManager
from .network_visualizer import NetworkVisualizationManager
from .logger_manager import get_stage_logger
from .backup_manager import backup_manager, stage_backup_manager
from ..project_paths import DEFAULT_AUTOML_OUTPUT_DIR

class IntegratedAutoMLManager:
    """集成AutoML管理器，统一管理所有功能模块"""
    
    def __init__(self, base_output_dir: str = None):
        """
        初始化集成AutoML管理器
        
        Args:
            base_output_dir: 基础输出目录
        """
        # 配置字体
        configure_chinese_font()
        
        # 设置基础目录
        self.base_output_dir = str(base_output_dir or DEFAULT_AUTOML_OUTPUT_DIR)
        
        # 初始化所有功能模块
        self.model_manager = ModelManager(self.base_output_dir)
        self.visualization_manager = NetworkVisualizationManager(
            self.model_manager, self.base_output_dir
        )
        self.backup_manager = backup_manager
        self.stage_backup_manager = stage_backup_manager
        
        # 当前阶段和日志器（将在运行阶段时初始化）
        self.current_stage = None
        self.logger = None
        
        # 全局配置
        self.global_config = {
            'font_configured': True,
            'auto_backup': True,
            'auto_visualization': True,
            'unified_logging': True
        }
    
    def initialize_stage(self, stage: int, description: str = ""):
        """
        初始化阶段
        
        Args:
            stage: 阶段编号
            description: 阶段描述
        """
        self.current_stage = stage
        self.logger = get_stage_logger(stage, "Integrated_AutoML_Manager")
        
        # 记录阶段开始
        self.logger.log_stage_start(stage, description)
        
        # 记录初始化信息
        self.logger.info("=== 集成AutoML管理器初始化 ===")
        self.logger.info(f"  - 字体配置: {'已启用' if self.global_config['font_configured'] else '未启用'}")
        self.logger.info(f"  - 自动备份: {'已启用' if self.global_config['auto_backup'] else '未启用'}")
        self.logger.info(f"  - 自动可视化: {'已启用' if self.global_config['auto_visualization'] else '未启用'}")
        self.logger.info(f"  - 统一日志: {'已启用' if self.global_config['unified_logging'] else '未启用'}")
        self.logger.info("=" * 40)
    
    def setup_stage_4_5_pretraining(self, stage: int, model: torch.nn.Module, config: Dict[str, Any]):
        """
        为阶段4和5设置预训练配置
        
        Args:
            stage: 阶段编号
            model: 模型实例
            config: 模型配置
        """
        if stage not in [4, 5]:
            return
        
        self.logger.info(f"设置阶段 {stage} 预训练配置...")
        
        # 确保原始模型已备份
        if self.global_config['auto_backup']:
            self.stage_backup_manager.ensure_original_model_backup(stage, model, config)
        
        # 捕获训练前网络结构
        if self.global_config['auto_visualization']:
            self.visualization_manager.capture_model_before_training(model, stage, config)
        
        self.logger.info(f"阶段 {stage} 预训练配置完成")
    
    def process_experiment_result(self, stage: int, experiment_id: int, 
                                model: torch.nn.Module, config: Dict[str, Any],
                                result: Dict[str, Any]):
        """
        处理实验结果
        
        Args:
            stage: 阶段编号
            experiment_id: 实验ID
            model: 模型实例
            config: 模型配置
            result: 实验结果
        """
        # 记录实验结果
        if self.global_config['unified_logging']:
            self.logger.log_experiment_result(experiment_id, result)
        
        # 为阶段4和5创建实验检查点
        if stage in [4, 5] and self.global_config['auto_backup']:
            metrics = {
                'avg_snr': result.get('avg_snr', 0),
                'avg_prediction_time': result.get('avg_prediction_time', 0),
                'training_time': result.get('training_time', 0),
                'model_stats': result.get('model_stats', {})
            }
            self.stage_backup_manager.create_experiment_checkpoint(
                stage, experiment_id, model, config, metrics
            )
    
    def finalize_stage(self, stage: int, best_model: torch.nn.Module, 
                     best_config: Dict[str, Any], best_result: Dict[str, Any]):
        """
        完成阶段处理
        
        Args:
            stage: 阶段编号
            best_model: 最佳模型
            best_config: 最佳配置
            best_result: 最佳结果
        """
        # 保存阶段最佳模型
        self.model_manager.save_stage_model(
            best_model, 
            stage, 
            best_config, 
            {'avg_snr': best_result.get('avg_snr', 0), 
             'train_time': best_result.get('training_time', 0)},
            best_result.get('experiment_id', 0)
        )
        
        # 为阶段4和5添加特殊处理
        if stage in [4, 5]:
            # 捕获训练后网络结构并生成比较图
            if self.global_config['auto_visualization']:
                self.visualization_manager.capture_model_after_training(
                    best_model, stage, best_config
                )
            
            # 阶段完成后的清理工作
            if self.global_config['auto_backup']:
                self.stage_backup_manager.cleanup_after_stage(stage)
        
        # 记录阶段总结
        summary = {
            '最佳SNR': best_result.get('avg_snr', 0),
            '训练时间': best_result.get('training_time', 0),
            '阶段最佳模型保存路径': self.model_manager.get_stage_model_path(stage)
        }
        
        # 添加特定阶段的参数
        if stage == 1:
            if 'loss_tactic' in best_config:
                summary['最佳损失函数'] = best_config['loss_tactic']
            if 'HybridLoss_alpha' in best_config:
                summary['最佳HybridLoss_alpha'] = best_config['HybridLoss_alpha']
        elif stage == 2:
            if 'best_lr' in best_config:
                summary['最佳学习率'] = best_config['best_lr']
        elif stage == 3:
            if 'encode_dropout_rate' in best_config:
                summary['最佳编码器Dropout率'] = best_config['encode_dropout_rate']
            if 'decode_dropout_rate' in best_config:
                summary['最佳解码器Dropout率'] = best_config['decode_dropout_rate']
        elif stage == 4:
            if 'network_depth' in best_config:
                summary['最佳网络深度'] = best_config['network_depth']
            summary['网络结构可视化图已保存'] = True
        elif stage == 5:
            if 'channel_multiplier' in best_config:
                summary['最佳通道乘数'] = best_config['channel_multiplier']
            summary['网络结构可视化图已保存'] = True
        
        # 记录阶段结束
        self.logger.log_stage_end(stage, summary)
        self.logger.log_best_config(stage, best_config, {'最佳SNR': summary['最佳SNR']})
        
        # 保存阶段总结报告
        self._save_stage_summary_report(stage, summary, best_config, best_result)
    
    def _save_stage_summary_report(self, stage: int, summary: Dict[str, Any], 
                                config: Dict[str, Any], result: Dict[str, Any]):
        """
        保存阶段总结报告
        
        Args:
            stage: 阶段编号
            summary: 阶段总结
            config: 最佳配置
            result: 最佳结果
        """
        stage_dir = os.path.join(self.base_output_dir, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        
        report_path = os.path.join(stage_dir, f"stage_{stage}_integrated_summary.json")
        
        report = {
            'stage': stage,
            'generation_time': datetime.now().isoformat(),
            'summary': summary,
            'config': config,
            'result': result,
            'automl_features': {
                'font_configured': self.global_config['font_configured'],
                'auto_backup': self.global_config['auto_backup'],
                'auto_visualization': self.global_config['auto_visualization'],
                'unified_logging': self.global_config['unified_logging']
            }
        }
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=str)
            self.logger.info(f"阶段 {stage} 集成总结报告已保存: {report_path}")
        except Exception as e:
            self.logger.error(f"保存阶段 {stage} 集成总结报告失败: {e}")
    
    def reset_stage_model(self, stage: int, model: torch.nn.Module) -> bool:
        """
        重置阶段模型为原始未训练状态
        
        Args:
            stage: 阶段编号
            model: 要重置的模型实例
            
        Returns:
            是否重置成功
        """
        success = self.stage_backup_manager.reset_to_original_model(stage, model)
        
        if success:
            self.logger.info(f"阶段 {stage} 模型已重置为原始未训练状态")
        else:
            self.logger.error(f"重置阶段 {stage} 模型失败")
        
        return success
    
    def test_all_features(self):
        """
        测试所有功能模块
        
        Returns:
            测试结果
        """
        self.logger.info("=== 集成AutoML功能测试 ===")
        
        results = {
            'font_config': test_chinese_font(),
            'model_manager': self.model_manager is not None,
            'visualization_manager': self.visualization_manager is not None,
            'backup_manager': self.backup_manager is not None,
            'stage_backup_manager': self.stage_backup_manager is not None
        }
        
        for feature, result in results.items():
            status = "成功" if result else "失败"
            self.logger.info(f"  {feature}: {status}")
        
        self.logger.info("=" * 40)
        return results
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        获取系统状态
        
        Returns:
            系统状态信息
        """
        status = {
            'base_output_dir': self.base_output_dir,
            'current_stage': self.current_stage,
            'global_config': self.global_config,
            'available_stages': list(range(1, 6)),
            'backup_count': len(self.backup_manager.list_backups()),
            'model_stages': len(self.model_manager.stage_models)
        }
        
        return status
    
    def generate_full_report(self) -> str:
        """
        生成完整报告
        
        Returns:
            报告文件路径
        """
        report_dir = os.path.join(self.base_output_dir, "full_reports")
        os.makedirs(report_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(report_dir, f"full_automl_report_{timestamp}.json")
        
        report = {
            'generation_time': datetime.now().isoformat(),
            'system_status': self.get_system_status(),
            'stage_summaries': {},
            'feature_tests': self.test_all_features()
        }
        
        # 收集所有阶段的总结
        for stage in range(1, 6):
            stage_dir = os.path.join(self.base_output_dir, f"stage_{stage}")
            if os.path.exists(stage_dir):
                summary_file = os.path.join(stage_dir, f"stage_{stage}_integrated_summary.json")
                if os.path.exists(summary_file):
                    try:
                        with open(summary_file, 'r', encoding='utf-8') as f:
                            report['stage_summaries'][f'stage_{stage}'] = json.load(f)
                    except Exception as e:
                        self.logger.warning(f"读取阶段 {stage} 总结失败: {e}")
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=str)
            
            self.logger.info(f"完整AutoML报告已生成: {report_path}")
            return report_path
            
        except Exception as e:
            self.logger.error(f"生成完整报告失败: {e}")
            return None

# 创建全局集成管理器实例
integrated_automl_manager = IntegratedAutoMLManager()

def get_integrated_manager(base_output_dir: str = None) -> IntegratedAutoMLManager:
    """
    获取集成AutoML管理器实例
    
    Args:
        base_output_dir: 基础输出目录
        
    Returns:
        集成AutoML管理器实例
    """
    return IntegratedAutoMLManager(base_output_dir)

# 便捷函数
def initialize_automl_features(base_output_dir: str = None) -> IntegratedAutoMLManager:
    """
    初始化所有AutoML功能的便捷函数
    
    Args:
        base_output_dir: 基础输出目录
        
    Returns:
        集成AutoML管理器实例
    """
    manager = get_integrated_manager(base_output_dir)
    
    # 测试所有功能
    test_results = manager.test_all_features()
    
    # 检查是否所有功能都正常
    all_passed = all(test_results.values())
    
    if all_passed:
        print("✅ 所有AutoML功能模块初始化成功！")
    else:
        print("⚠️ 部分AutoML功能模块初始化失败，请检查日志")
        for feature, result in test_results.items():
            status = "✅" if result else "❌"
            print(f"  {status} {feature}")
    
    return manager
