"""
日志管理模块
统一终端输出格式和日志管理，支持多层级日志、时间戳和关键指标展示
"""

import logging
import os
import sys
from datetime import datetime
from typing import Optional, Dict, Any
import json

from ..project_paths import DEFAULT_AUTOML_OUTPUT_DIR

class ColoredFormatter(logging.Formatter):
    """彩色日志格式化器"""
    
    # ANSI颜色代码
    COLORS = {
        'DEBUG': '\033[36m',      # 青色
        'INFO': '\033[32m',       # 绿色
        'WARNING': '\033[33m',    # 黄色
        'ERROR': '\033[31m',      # 红色
        'CRITICAL': '\033[35m',   # 紫色
        'RESET': '\033[0m'        # 重置
    }
    
    def format(self, record):
        # 添加颜色
        if record.levelname in self.COLORS:
            record.levelname = f"{self.COLORS[record.levelname]}{record.levelname}{self.COLORS['RESET']}"
        
        return super().format(record)

class UnifiedLogger:
    """统一日志管理器"""
    
    def __init__(self, name: str, log_dir: str = None, stage: int = None):
        """
        初始化统一日志管理器
        
        Args:
            name: 日志器名称
            log_dir: 日志目录
            stage: 当前阶段
        """
        self.name = name
        self.stage = stage
        self.log_dir = str(log_dir or DEFAULT_AUTOML_OUTPUT_DIR)
        
        # 创建日志器
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        
        # 清除现有处理器
        self.logger.handlers.clear()
        
        # 设置控制台处理器
        self._setup_console_handler()
        
        # 设置文件处理器
        if log_dir:
            self._setup_file_handler()
    
    def _setup_console_handler(self):
        """设置控制台日志处理器"""
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # 创建统一格式
        if self.stage:
            format_str = f"[%(asctime)s] [阶段{self.stage}] [%(levelname)s] %(message)s"
        else:
            format_str = "[%(asctime)s] [%(levelname)s] %(message)s"
        
        formatter = ColoredFormatter(format_str, datefmt='%Y-%m-%d %H:%M:%S')
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(console_handler)
    
    def _setup_file_handler(self):
        """设置文件日志处理器"""
        if self.stage:
            stage_log_dir = os.path.join(self.log_dir, f"stage_{self.stage}")
            os.makedirs(stage_log_dir, exist_ok=True)
            
            log_file = os.path.join(stage_log_dir, f"stage_{self.stage}_training.log")
        else:
            log_file = os.path.join(self.log_dir, f"{self.name}.log")
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        
        # 文件格式不包含颜色代码
        if self.stage:
            format_str = f"[%(asctime)s] [阶段{self.stage}] [%(levelname)s] %(message)s"
        else:
            format_str = "[%(asctime)s] [%(levelname)s] %(message)s"
        
        formatter = logging.Formatter(format_str, datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
    
    def debug(self, message: str):
        """调试日志"""
        self.logger.debug(message)
    
    def info(self, message: str):
        """信息日志"""
        self.logger.info(message)
    
    def warning(self, message: str):
        """警告日志"""
        self.logger.warning(message)
    
    def error(self, message: str):
        """错误日志"""
        self.logger.error(message)
    
    def critical(self, message: str):
        """严重错误日志"""
        self.logger.critical(message)
    
    def log_stage_start(self, stage: int, description: str = ""):
        """记录阶段开始"""
        separator = "=" * 60
        if description:
            self.info(f"\n{separator}\n开始阶段 {stage} 优化 - {description}\n{separator}")
        else:
            self.info(f"\n{separator}\n开始阶段 {stage} 优化\n{separator}")
    
    def log_stage_end(self, stage: int, summary: Dict[str, Any]):
        """记录阶段结束"""
        separator = "=" * 60
        self.info(f"\n{separator}\n阶段 {stage} 总结:")
        
        for key, value in summary.items():
            if isinstance(value, float):
                self.info(f"  {key}: {value:.4f}")
            else:
                self.info(f"  {key}: {value}")
        
        self.info(f"{separator}\n")
    
    def log_experiment_start(self, experiment_id: int, config: Dict[str, Any]):
        """记录实验开始"""
        self.info(f"--- 实验 #{experiment_id} 开始 ---")
        
        # 只记录关键配置参数
        key_params = ['loss_function', 'initial_lr', 'best_lr', 'network_depth', 
                     'channel_multiplier', 'encode_dropout_rate', 'decode_dropout_rate']
        
        for param in key_params:
            if param in config:
                self.info(f"  {param}: {config[param]}")
    
    def log_experiment_result(self, experiment_id: int, result: Dict[str, Any]):
        """记录实验结果"""
        metrics = []
        
        if 'avg_snr' in result:
            metrics.append(f"SNR: {result['avg_snr']:.4f}")
        if 'train_time' in result:
            metrics.append(f"训练时间: {result['train_time']:.2f}秒")
        if 'predict_time' in result:
            metrics.append(f"预测时间: {result['predict_time']:.3f}秒")
        
        metrics_str = ", ".join(metrics)
        self.info(f"--- 实验 #{experiment_id} 结果: {metrics_str} ---")
    
    def log_progress(self, current: int, total: int, description: str = ""):
        """记录进度"""
        percentage = (current / total) * 100
        if description:
            self.info(f"[进度 {current}/{total} ({percentage:.1f}%)] {description}")
        else:
            self.info(f"[进度 {current}/{total} ({percentage:.1f}%)]")
    
    def log_model_stats(self, stats: Dict[str, Any]):
        """记录模型统计信息"""
        self.info("=== 模型统计信息 ===")
        
        if 'params' in stats:
            self.info(f"参数量: {stats['params']:,}")
        if 'flops' in stats:
            self.info(f"FLOPs: {stats['flops']:,}")
        if 'memory' in stats:
            self.info(f"显存占用: {stats['memory']:.2f} GB")
        
        self.info("==================")
    
    def log_best_config(self, stage: int, config: Dict[str, Any], metrics: Dict[str, Any]):
        """记录最佳配置"""
        self.info(f"\n=== 阶段 {stage} 最佳配置 ===")
        
        for key, value in config.items():
            if key in ['loss_tactic', 'best_lr', 'network_depth', 'channel_multiplier',
                      'encode_dropout_rate', 'decode_dropout_rate', 'ssim_kernel_size',
                      'ssim_K1', 'ssim_K2', 'huber_threshold', 'HybridLoss_alpha',
                      'huber_ssim_alpha']:
                self.info(f"  {key}: {value}")
        
        self.info("\n=== 性能指标 ===")
        for key, value in metrics.items():
            if isinstance(value, float):
                self.info(f"  {key}: {value:.4f}")
            else:
                self.info(f"  {key}: {value}")
        
        self.info("==================\n")
    
    def log_analysis(self, stage: int, analysis_type: str, content: str):
        """记录分析结果"""
        self.info(f"\n=== 阶段 {stage} {analysis_type}分析 ===")
        self.info(content)
        self.info("=" * 40 + "\n")
    
    def log_error(self, error: Exception, context: str = ""):
        """记录错误"""
        if context:
            self.error(f"错误发生 - {context}: {str(error)}")
        else:
            self.error(f"错误发生: {str(error)}")
    
    def log_warning(self, message: str):
        """记录警告"""
        self.warning(f"警告: {message}")

class StageLoggerManager:
    """阶段日志管理器，用于统一管理各阶段的日志"""
    
    def __init__(self, base_log_dir: str = None):
        """
        初始化阶段日志管理器
        
        Args:
            base_log_dir: 基础日志目录
        """
        self.base_log_dir = str(base_log_dir or DEFAULT_AUTOML_OUTPUT_DIR)
        self.loggers = {}
        
        # 确保日志目录存在
        os.makedirs(self.base_log_dir, exist_ok=True)
    
    def get_logger(self, stage: int, name: str = None) -> UnifiedLogger:
        """
        获取指定阶段的日志器
        
        Args:
            stage: 阶段编号
            name: 日志器名称（可选）
            
        Returns:
            统一日志器实例
        """
        logger_name = name or f"Stage_{stage}_Logger"
        
        if logger_name not in self.loggers:
            self.loggers[logger_name] = UnifiedLogger(
                logger_name, 
                self.base_log_dir, 
                stage
            )
        
        return self.loggers[logger_name]
    
    def create_stage_summary_report(self, stage: int, results: Dict[str, Any]):
        """
        创建阶段总结报告
        
        Args:
            stage: 阶段编号
            results: 阶段结果
        """
        stage_dir = os.path.join(self.base_log_dir, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        
        report_path = os.path.join(stage_dir, f"stage_{stage}_summary_report.json")
        
        report = {
            'stage': stage,
            'generation_time': datetime.now().isoformat(),
            'results': results
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        return report_path

# 全局日志管理器实例
stage_logger_manager = StageLoggerManager()

def get_stage_logger(stage: int, name: str = None) -> UnifiedLogger:
    """
    获取阶段日志器的便捷函数
    
    Args:
        stage: 阶段编号
        name: 日志器名称（可选）
        
    Returns:
        统一日志器实例
    """
    return stage_logger_manager.get_logger(stage, name)

def log_with_stage(stage: int, level: str, message: str):
    """
    使用阶段特定日志记录信息的便捷函数
    
    Args:
        stage: 阶段编号
        level: 日志级别 (info, warning, error, debug)
        message: 日志消息
    """
    logger = get_stage_logger(stage)
    
    if level.lower() == 'info':
        logger.info(message)
    elif level.lower() == 'warning':
        logger.warning(message)
    elif level.lower() == 'error':
        logger.error(message)
    elif level.lower() == 'debug':
        logger.debug(message)
    else:
        logger.info(message)
