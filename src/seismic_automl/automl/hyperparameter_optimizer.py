import os
import sys
import json
import time
import shutil
import random
import hashlib
import math
import io
from contextlib import redirect_stdout
from datetime import datetime
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import warnings

from .font_config import configure_chinese_font, test_chinese_font
from .model_manager import ModelManager, StageModelWrapper
from .network_visualizer import NetworkVisualizationManager
from .logger_manager import UnifiedLogger, get_stage_logger
from .backup_manager import backup_manager, stage_backup_manager
from .integrated_automl_manager import get_integrated_manager, initialize_automl_features
from ..dataset_all_processes_clear import EnhancedDataset
from ..models import MSDAF_dropout_model as msdaf_module
from ..models import RSM_model as rsm_module
from ..models import U_RSM_model as u_rsm_module
from ..project_paths import DEFAULT_AUTOML_OUTPUT_DIR
from ..utils.tools_functions import EarlyStopping, HybridLoss, calculate_snr

configure_chinese_font()

try:
    import thop
    THOP_AVAILABLE = True
except ImportError:
    print("警告: thop库未安装，将无法计算FLOPs和参数量")
    THOP_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[3]


class HyperparameterOptimizer:
    """AutoML 框架用于地震数据去噪模型超参数优化。"""

    # 阶段常量定义
    STAGE_LOSS = 1  # 损失函数优化阶段
    STAGE_DROPOUT = 2  # Dropout优化阶段
    STAGE_LEARNING_RATE = 3  # 学习率优化阶段
    STAGE_MODULE_ABLATION = 4  # 网络模块消融实验阶段

    # 输出目录常量
    OUTPUT_DIR = str(DEFAULT_AUTOML_OUTPUT_DIR)

    def __init__(self):
        self.search_space = {
            'loss_function': {
                'type': 'categorical',
                'values': ['MSE', 'HybridLoss', 'HuberLoss', 'WelschLoss', 'WaveEquation']
            },
            'learning_rate': {
                'type': 'log_uniform',
                'min': 1e-5,
                'max': 1e-1,
                'num': 10,
            },
            'encode_dropout_rate': {
                'type': 'uniform',
                'min': 0.0,
                'max': 0.5,
                'num': 10,
            },
            'decode_dropout_rate': {
                'type': 'uniform',
                'min': 0.0,
                'max': 0.5,
                'num': 10,
            },
            'network_depth': {
                'type': 'categorical',
                'values': [3, 4, 5, 6],
            },
            'channel_multiplier': {
                'type': 'categorical',
                'values': [0.5, 0.75, 1.0, 1.25, 1.5],
            },
        }

        self.experiment_results = []
        self.best_config = None
        self.best_snr = -float('inf')
        self.stage_best_results = {}

        self.current_stage = None
        self.stage_results = defaultdict(list)
        self.previous_stage_anchor = None
        self.stage_name_map = {
            self.STAGE_LOSS: '损失函数优化',
            self.STAGE_DROPOUT: 'Dropout比例优化',
            self.STAGE_LEARNING_RATE: '学习率优化',
            self.STAGE_MODULE_ABLATION: '网络模块消融实验',
        }

        # 初始化备份管理器
        self.stage_backup_manager = stage_backup_manager
        
        # 初始化模型管理器
        self.model_manager = ModelManager(self.OUTPUT_DIR)
        
        self.experiment_id = 0
        self.global_seed = int(os.environ.get('AUTOML_GLOBAL_SEED', 42))
        self.set_global_seed(self.global_seed)
        self.optimize_cuda_config()

    def get_dropout_stage(self):
        return self.STAGE_DROPOUT

    def get_learning_rate_stage(self):
        return self.STAGE_LEARNING_RATE

    def get_stage_name(self, stage: int) -> str:
        return self.stage_name_map.get(stage, f'阶段 {stage}')
    
    def optimize_cuda_config(self):
        """优化CUDA配置以提高兼容性"""
        # 设置cuDNN相关参数以提高兼容性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # 禁用benchmark模式以避免不兼容的卷积算法
        
        # 禁用可能不兼容的cuDNN特性
        torch.backends.cudnn.enabled = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        
        # 尝试禁用特定的cuDNN算法
        try:
            torch.backends.cudnn.convolution_benchmark = False
            torch.backends.cudnn.convolution_fast_math = False
        except:
            pass  # 某些PyTorch版本可能没有这些属性

    def set_global_seed(self, seed: int, verbose: bool = True):
        """设置全局随机种子，确保实验可复现"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

        if verbose:
            print(f"[Seed] 全局随机种子已设置为 {seed}")

    def _seed_from_config(self, config: dict) -> int:
        """基于配置生成稳定随机种子，保证同配置同输出"""
        config_str = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.md5(config_str.encode('utf-8')).hexdigest()
        return int(digest[:8], 16)

    def _normalize_config_value(self, value):
        if isinstance(value, float):
            return round(value, 12)
        if isinstance(value, dict):
            return {k: self._normalize_config_value(v) for k, v in sorted(value.items())}
        if isinstance(value, list):
            return [self._normalize_config_value(v) for v in value]
        return value

    def _get_comparable_config(self, config: dict) -> dict:
        """提取用于跨阶段一致性判断的关键配置"""
        keys = [
            'loss_tactic', 'HybridLoss_alpha', 'huber_ssim_alpha',
            'ssim_kernel_size', 'ssim_K1', 'ssim_K2',
            'initial_lr', 'encode_dropout_rate', 'decode_dropout_rate',
            'network_depth', 'channel_multiplier'
        ]
        comparable = {}
        for key in keys:
            if key in config:
                comparable[key] = self._normalize_config_value(config[key])
        return comparable

    def _configs_match(self, config_a: dict, config_b: dict) -> bool:
        if config_a is None or config_b is None:
            return False
        return self._get_comparable_config(config_a) == self._get_comparable_config(config_b)

    def _load_previous_stage_best_result_from_csv(self, stage: int):
        """从上一阶段CSV恢复最佳结果（用于resume场景）"""
        previous_stage = stage - 1
        csv_path = os.path.join(self.OUTPUT_DIR, f"stage_{previous_stage}", f"stage_{previous_stage}_results.csv")
        if not os.path.exists(csv_path):
            return None
        try:
            df = pd.read_csv(csv_path)
            if df.empty or 'avg_snr' not in df.columns:
                return None
            best_row = df.sort_values('avg_snr', ascending=False).iloc[0]
            model_stats = {
                'params': int(best_row['model_params']) if 'model_params' in df.columns and not pd.isna(best_row['model_params']) else 0,
                'flops': float(best_row['model_flops']) if 'model_flops' in df.columns and not pd.isna(best_row['model_flops']) else 0.0,
                'memory': float(best_row['model_memory_gb']) if 'model_memory_gb' in df.columns and not pd.isna(best_row['model_memory_gb']) else 0.0,
                'params_readable': str(best_row['model_params_readable']) if 'model_params_readable' in df.columns else '',
                'flops_readable': str(best_row['model_flops_readable']) if 'model_flops_readable' in df.columns else '',
                'memory_readable': str(best_row['model_memory_readable']) if 'model_memory_readable' in df.columns else ''
            }
            return {
                'experiment_id': int(best_row['experiment_id']) if 'experiment_id' in df.columns and not pd.isna(best_row['experiment_id']) else -1,
                'avg_snr': float(best_row['avg_snr']),
                'avg_prediction_time': float(best_row['avg_prediction_time']) if 'avg_prediction_time' in df.columns and not pd.isna(best_row['avg_prediction_time']) else 0.0,
                'training_time': float(best_row['training_time']) if 'training_time' in df.columns and not pd.isna(best_row['training_time']) else 0.0,
                'train_losses': [],
                'val_losses': [],
                'model_stats': model_stats
            }
        except Exception as e:
            print(f"警告：读取上一阶段CSV失败，无法恢复锚点结果: {e}")
            return None

    def _prepare_previous_stage_anchor(self, stage: int):
        """准备上一阶段最佳配置与指标快照"""
        self.previous_stage_anchor = None
        if stage <= 1 or self.best_config is None:
            return

        previous_stage = stage - 1
        anchor_result = None

        if previous_stage in self.stage_results and len(self.stage_results[previous_stage]) > 0:
            anchor_result = max(self.stage_results[previous_stage], key=lambda x: x['avg_snr'])
        else:
            anchor_result = self._load_previous_stage_best_result_from_csv(stage)

        if anchor_result is None:
            anchor_result = {
                'experiment_id': -1,
                'avg_snr': float(self.best_snr),
                'avg_prediction_time': 0.0,
                'training_time': 0.0,
                'train_losses': [],
                'val_losses': [],
                'model_stats': {
                    'params': 0,
                    'flops': 0.0,
                    'memory': 0.0,
                    'params_readable': '',
                    'flops_readable': '',
                    'memory_readable': ''
                }
            }

        self.previous_stage_anchor = {
            'stage': previous_stage,
            'config': deepcopy(self.best_config),
            'result': deepcopy(anchor_result)
        }

    def _build_inherited_result(self, stage: int, config: dict, hyperparams: dict):
        """基于上一阶段最佳结果生成继承结果（不重复训练）"""
        if self.previous_stage_anchor is None:
            return None

        source = self.previous_stage_anchor['result']
        return {
            'experiment_id': self.experiment_id,
            'config': config,
            'train_losses': source.get('train_losses', []),
            'val_losses': source.get('val_losses', []),
            'avg_snr': float(source.get('avg_snr', self.best_snr)),
            'avg_prediction_time': float(source.get('avg_prediction_time', 0.0)),
            'training_time': float(source.get('training_time', 0.0)),
            'model_stats': deepcopy(source.get('model_stats', {
                'params': 0,
                'flops': 0.0,
                'memory': 0.0,
                'params_readable': '',
                'flops_readable': '',
                'memory_readable': ''
            })),
            'hyperparams': hyperparams,
            'inherited_from_stage': self.previous_stage_anchor['stage'],
            'inherited_experiment_id': source.get('experiment_id', -1),
            'is_inherited_result': True
        }

    def _maybe_inherit_previous_stage_result(self, stage: int, config: dict, hyperparams: dict):
        """若当前配置与上一阶段最优配置一致，直接继承结果"""
        if self.previous_stage_anchor is None:
            return None
        previous_config = self.previous_stage_anchor.get('config')
        if self._configs_match(config, previous_config):
            print(f"[阶段{stage}] 检测到与阶段{stage-1}最佳配置一致，直接继承指标，跳过重复训练")
            return self._build_inherited_result(stage, config, hyperparams)
        return None

    def _ensure_stage_anchor_point(self, stage: int, stage_results: list):
        """确保当前阶段结果中包含上一阶段最佳点"""
        if self.previous_stage_anchor is None:
            return

        anchor_config = self.previous_stage_anchor['config']
        if any(self._configs_match(result.get('config', {}), anchor_config) for result in stage_results):
            return

        if stage == self.STAGE_DROPOUT:
            hyperparams = {
                'encode_dropout_rate': anchor_config.get('encode_dropout_rate', 0.1),
                'decode_dropout_rate': anchor_config.get('decode_dropout_rate', 0.1)
            }
        elif stage == self.STAGE_LEARNING_RATE:
            hyperparams = {'learning_rate': anchor_config.get('initial_lr', 0.01)}
        elif False:  # 已移除的网络深度优化阶段
            hyperparams = {'network_depth': anchor_config.get('network_depth', 4)}
        elif False:  # 已移除的通道数优化阶段
            hyperparams = {'channel_multiplier': anchor_config.get('channel_multiplier', 1.0)}
        else:
            hyperparams = {}

        self.experiment_id += 1
        inherited_result = self._build_inherited_result(stage, deepcopy(anchor_config), hyperparams)
        if inherited_result is not None:
            inherited_result['is_stage_anchor'] = True
            stage_results.append(inherited_result)
            print(f"[阶段{stage}] 已补充上一阶段最佳点作为曲线锚点")
    
    def calculate_model_stats(self, model, input_shape=(1, 1, 224, 224)):
        """
        计算模型的参数量、计算量和显存占用

        参数:
            model: PyTorch模型
            input_shape: 输入张量形状 (batch_size, channels, height, width)

        返回:
            stats: 包含模型统计信息的字典
        """
        stats = {
            'params': 0,
            'flops': 0,
            'params_readable': '',
            'flops_readable': '',
            'memory': 0,
            'memory_readable': '',
            'train_gpu_memory_gb': 0,
            'train_gpu_memory_mb': 0,
            'inference_gpu_memory_gb': 0,
            'inference_gpu_memory_mb': 0
        }

        try:
            # 计算模型参数量
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            stats['params'] = total_params
            stats['trainable_params'] = trainable_params

            # 转换为可读格式
            if total_params >= 1e9:
                stats['params_readable'] = f"{total_params/1e9:.2f}B"
            elif total_params >= 1e6:
                stats['params_readable'] = f"{total_params/1e6:.2f}M"
            elif total_params >= 1e3:
                stats['params_readable'] = f"{total_params/1e3:.2f}K"
            else:
                stats['params_readable'] = f"{total_params}"

            # 计算FLOPs
            if THOP_AVAILABLE:
                try:
                    # 创建虚拟输入
                    device = next(model.parameters()).device
                    print(f"模型设备在calculate_model_stats中: {device}")
                    dummy_input = torch.randn(input_shape).to(device)
                    print(f"虚拟输入设备: {dummy_input.device}")

                    # 使用thop计算FLOPs和参数量
                    # 在评估模式下进行FLOPs统计，避免Dropout/BN引入不一致
                    was_training = model.training
                    model.eval()
                    flops, params = thop.profile(model, inputs=(dummy_input,), verbose=False)
                    # 恢复模型原始训练/评估状态
                    if was_training:
                        model.train()
                    stats['flops'] = flops

                    # 转换为可读格式
                    if flops >= 1e15:
                        stats['flops_readable'] = f"{flops/1e15:.2f}P"
                    elif flops >= 1e12:
                        stats['flops_readable'] = f"{flops/1e12:.2f}T"
                    elif flops >= 1e9:
                        stats['flops_readable'] = f"{flops/1e9:.2f}G"
                    elif flops >= 1e6:
                        stats['flops_readable'] = f"{flops/1e6:.2f}M"
                    elif flops >= 1e3:
                        stats['flops_readable'] = f"{flops/1e3:.2f}K"
                    else:
                        stats['flops_readable'] = f"{flops}"

                    # 清理内存
                    del dummy_input
                    torch.cuda.empty_cache() if device.type == 'cuda' else None
                except Exception as e:
                    print(f"计算FLOPs时出错: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print("thop库不可用，跳过FLOPs计算")

            # 测量实际GPU显存占用
            device = next(model.parameters()).device

            if device.type == 'cuda':
                # 清理缓存
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                # 测量推理时显存占用
                model.eval()
                with torch.no_grad():
                    dummy_input = torch.randn(input_shape).to(device)
                    torch.cuda.synchronize()

                    # 前向传播
                    output = model(dummy_input)
                    torch.cuda.synchronize()

                    # 获取推理时的显存占用
                    inference_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    stats['inference_gpu_memory_mb'] = inference_memory_mb
                    stats['inference_gpu_memory_gb'] = inference_memory_mb / 1024

                    # 清理
                    del dummy_input, output
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                # 测量训练时显存占用（BatchNorm1d需要batch>1）
                model.train()
                train_input_shape = (max(2, input_shape[0]), *input_shape[1:])
                dummy_input = torch.randn(train_input_shape).to(device)
                dummy_target = torch.randn(train_input_shape).to(device)

                # 创建优化器
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

                # 前向传播
                output = model(dummy_input)
                loss = torch.nn.MSELoss()(output, dummy_target)
                torch.cuda.synchronize()

                # 获取前向传播后的显存占用
                forward_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

                # 反向传播
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                torch.cuda.synchronize()

                # 获取训练时的显存占用
                train_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                stats['train_gpu_memory_mb'] = train_memory_mb
                stats['train_gpu_memory_gb'] = train_memory_mb / 1024

                # 设置memory和memory_readable字段（使用训练显存占用）
                stats['memory'] = stats['train_gpu_memory_gb']
                if stats['memory'] >= 1:
                    stats['memory_readable'] = f"{stats['memory']:.2f}GB"
                else:
                    stats['memory_readable'] = f"{stats['memory']*1024:.2f}MB"

                # 清理
                del dummy_input, dummy_target, output, loss
                del optimizer
                torch.cuda.empty_cache()

                print(f"模型参数量: {stats['params_readable']}, FLOPs: {stats['flops_readable']}")
                print(f"推理显存占用: {stats['inference_gpu_memory_gb']:.2f}GB ({stats['inference_gpu_memory_mb']:.2f}MB)")
                print(f"训练显存占用: {stats['train_gpu_memory_gb']:.2f}GB ({stats['train_gpu_memory_mb']:.2f}MB)")
            else:
                # CPU设备，无法测量显存占用
                print("使用CPU设备，无法测量GPU显存占用")
                stats['train_gpu_memory_gb'] = 0
                stats['train_gpu_memory_mb'] = 0
                stats['inference_gpu_memory_gb'] = 0
                stats['inference_gpu_memory_mb'] = 0
                stats['memory'] = 0
                stats['memory_readable'] = "N/A"

        except Exception as e:
            print(f"计算模型统计信息时出错: {e}")

        return stats
    
    def generate_config(self, stage: int, hyperparams: dict) -> dict:
        """根据阶段和超参数生成完整配置"""
        config = deepcopy(self.base_config)
        
        if stage == 1:  # 损失函数优化阶段
            loss_type = hyperparams.get('loss_function', 'MSE')
            config['loss_tactic'] = loss_type
            
            # 设置损失函数特定参数
            if loss_type == 'HybridLoss':
                config['HybridLoss_alpha'] = hyperparams.get('alpha', 0.5)
            elif loss_type == 'AdaptiveHuberLoss':
                # 自适应Huber损失不需要额外参数
                pass
            elif loss_type == 'SSIM_Loss':
                config['ssim_kernel_size'] = hyperparams.get('kernel_size', 11)
                config['ssim_K1'] = hyperparams.get('K1', 0.01)
                config['ssim_K2'] = hyperparams.get('K2', 0.03)
            elif loss_type == 'Huber_SSIM_Hybrid':
                config['huber_ssim_alpha'] = hyperparams.get('alpha', 0.5)
                # Huber部分使用固定阈值δ=1.345σ，由MAD自动估计
                # SSIM部分使用单独训练得到的最优参数
                # 优先使用独立缓存中的SSIM_Loss最优参数
                if 'SSIM_Loss' in self.loss_function_best_params:
                    ssim_params = self.loss_function_best_params['SSIM_Loss']
                    config['ssim_kernel_size'] = ssim_params['ssim_kernel_size']
                    config['ssim_K1'] = ssim_params['ssim_K1']
                    config['ssim_K2'] = ssim_params['ssim_K2']
                elif hasattr(self, 'best_config') and self.best_config is not None and 'ssim_kernel_size' in self.best_config:
                    # 备用：使用best_config中的参数
                    config['ssim_kernel_size'] = self.best_config['ssim_kernel_size']
                    config['ssim_K1'] = self.best_config['ssim_K1']
                    config['ssim_K2'] = self.best_config['ssim_K2']
                else:
                    # 使用默认值
                    config['ssim_kernel_size'] = 11  # 默认窗口大小
                    config['ssim_K1'] = 0.01  # 默认K1
                    config['ssim_K2'] = 0.03  # 默认K2
            
            # 使用默认学习率和dropout
            config['initial_lr'] = 0.01
            config['encode_dropout_rate'] = 0.1
            config['decode_dropout_rate'] = 0.1
            
        elif stage == self.STAGE_DROPOUT:  # Dropout比例优化阶段
            # 确保best_config不为None
            if self.best_config is None:
                raise ValueError("错误：best_config为None，无法进行Dropout比例优化")
            
            config['loss_tactic'] = self.best_config['loss_tactic']
            config['initial_lr'] = self.best_config.get('initial_lr', 0.01)
            
            # 复制最佳损失函数的参数
            if config['loss_tactic'] == 'HybridLoss':
                config['HybridLoss_alpha'] = self.best_config.get('HybridLoss_alpha', 0.5)
            elif config['loss_tactic'] == 'AdaptiveHuberLoss':
                # 自适应Huber损失不需要额外参数
                pass
            elif config['loss_tactic'] == 'Huber_SSIM_Hybrid':
                config['huber_ssim_alpha'] = self.best_config.get('huber_ssim_alpha', 0.5)
                # 优先使用独立缓存中的SSIM参数
                if 'SSIM_Loss' in self.loss_function_best_params:
                    ssim_params = self.loss_function_best_params['SSIM_Loss']
                    config['ssim_kernel_size'] = ssim_params['ssim_kernel_size']
                    config['ssim_K1'] = ssim_params['ssim_K1']
                    config['ssim_K2'] = ssim_params['ssim_K2']
                else:
                    # 备用：使用best_config中的参数
                    config['ssim_kernel_size'] = self.best_config.get('ssim_kernel_size', 11)
                    config['ssim_K1'] = self.best_config.get('ssim_K1', 0.01)
                    config['ssim_K2'] = self.best_config.get('ssim_K2', 0.03)
            
            config['encode_dropout_rate'] = hyperparams.get(
                'encode_dropout_rate',
                self.best_config.get('encode_dropout_rate', 0.1)
            )
            config['decode_dropout_rate'] = hyperparams.get(
                'decode_dropout_rate',
                self.best_config.get('decode_dropout_rate', 0.1)
            )
            # 继承参数打印与锁定
            self._log_inheritance(stage, config)
            config['inheritance_locked'] = True
            
        elif stage == self.STAGE_LEARNING_RATE:  # 学习率优化阶段
            # 确保best_config不为None
            if self.best_config is None:
                raise ValueError("错误：best_config为None，无法进行学习率优化")
            
            config['loss_tactic'] = self.best_config['loss_tactic']
            
            # 复制最佳损失函数的参数
            if config['loss_tactic'] == 'HybridLoss':
                config['HybridLoss_alpha'] = self.best_config.get('HybridLoss_alpha', 0.5)
            elif config['loss_tactic'] == 'AdaptiveHuberLoss':
                # 自适应Huber损失不需要额外参数
                pass
            elif config['loss_tactic'] == 'Huber_SSIM_Hybrid':
                config['huber_ssim_alpha'] = self.best_config.get('huber_ssim_alpha', 0.5)
                # 优先使用独立缓存中的SSIM参数
                if 'SSIM_Loss' in self.loss_function_best_params:
                    ssim_params = self.loss_function_best_params['SSIM_Loss']
                    config['ssim_kernel_size'] = ssim_params['ssim_kernel_size']
                    config['ssim_K1'] = ssim_params['ssim_K1']
                    config['ssim_K2'] = ssim_params['ssim_K2']
                else:
                    # 备用：使用best_config中的参数
                    config['ssim_kernel_size'] = self.best_config.get('ssim_kernel_size', 11)
                    config['ssim_K1'] = self.best_config.get('ssim_K1', 0.01)
                    config['ssim_K2'] = self.best_config.get('ssim_K2', 0.03)
            
            config['initial_lr'] = hyperparams.get('learning_rate', self.best_config.get('initial_lr', 0.01))
            config['encode_dropout_rate'] = self.best_config.get('encode_dropout_rate', 0.1)
            config['decode_dropout_rate'] = self.best_config.get('decode_dropout_rate', 0.1)
            # 继承参数打印与锁定
            self._log_inheritance(stage, config)
            config['inheritance_locked'] = True
            
        elif False:  # 已移除的网络深度优化阶段
            # 确保best_config不为None
            if self.best_config is None:
                raise ValueError("错误：best_config为None，无法进行网络深度优化")
            
            config['loss_tactic'] = self.best_config['loss_tactic']
            config['initial_lr'] = self.best_config.get('initial_lr', 0.01)
            config['encode_dropout_rate'] = self.best_config.get('encode_dropout_rate', 0.1)
            config['decode_dropout_rate'] = self.best_config.get('decode_dropout_rate', 0.1)
            
            # 复制最佳损失函数的参数
            if config['loss_tactic'] == 'HybridLoss':
                config['HybridLoss_alpha'] = self.best_config['HybridLoss_alpha']
            elif config['loss_tactic'] == 'AdaptiveHuberLoss':
                # 自适应Huber损失不需要额外参数
                pass
            elif config['loss_tactic'] == 'Huber_SSIM_Hybrid':
                config['huber_ssim_alpha'] = self.best_config['huber_ssim_alpha']
                # 优先使用独立缓存中的SSIM参数
                if 'SSIM_Loss' in self.loss_function_best_params:
                    ssim_params = self.loss_function_best_params['SSIM_Loss']
                    config['ssim_kernel_size'] = ssim_params['ssim_kernel_size']
                    config['ssim_K1'] = ssim_params['ssim_K1']
                    config['ssim_K2'] = ssim_params['ssim_K2']
                elif self.best_config is not None:
                    # 备用：使用best_config中的参数
                    config['ssim_kernel_size'] = self.best_config['ssim_kernel_size']
                    config['ssim_K1'] = self.best_config['ssim_K1']
                    config['ssim_K2'] = self.best_config['ssim_K2']
            
            config['network_depth'] = hyperparams.get('network_depth', 4)
            config['channel_multiplier'] = 1.0
            # 继承参数打印与锁定
            self._log_inheritance(stage, config)
            config['inheritance_locked'] = True
            
        elif False:  # 已移除的通道数优化阶段
            # 确保best_config不为None
            if self.best_config is None:
                raise ValueError("错误：best_config为None，无法进行通道数优化")
            
            config['loss_tactic'] = self.best_config['loss_tactic']
            config['initial_lr'] = self.best_config.get('initial_lr', 0.01)
            config['encode_dropout_rate'] = self.best_config.get('encode_dropout_rate', 0.1)
            config['decode_dropout_rate'] = self.best_config.get('decode_dropout_rate', 0.1)
            config['network_depth'] = self.best_config.get('network_depth', 4)
            
            # 复制最佳损失函数的参数
            if config['loss_tactic'] == 'HybridLoss':
                config['HybridLoss_alpha'] = self.best_config['HybridLoss_alpha']
            elif config['loss_tactic'] == 'AdaptiveHuberLoss':
                # 自适应Huber损失不需要额外参数
                pass
            elif config['loss_tactic'] == 'Huber_SSIM_Hybrid':
                config['huber_ssim_alpha'] = self.best_config['huber_ssim_alpha']
                # 优先使用独立缓存中的SSIM参数
                if 'SSIM_Loss' in self.loss_function_best_params:
                    ssim_params = self.loss_function_best_params['SSIM_Loss']
                    config['ssim_kernel_size'] = ssim_params['ssim_kernel_size']
                    config['ssim_K1'] = ssim_params['ssim_K1']
                    config['ssim_K2'] = ssim_params['ssim_K2']
                elif self.best_config is not None:
                    # 备用：使用best_config中的参数
                    config['ssim_kernel_size'] = self.best_config['ssim_kernel_size']
                    config['ssim_K1'] = self.best_config['ssim_K1']
                    config['ssim_K2'] = self.best_config['ssim_K2']
            
            config['channel_multiplier'] = hyperparams.get('channel_multiplier', 1.0)
            # 继承参数打印与锁定
            self._log_inheritance(stage, config)
            config['inheritance_locked'] = True
        
        return config

    def _log_inheritance(self, stage: int, config: dict):
        """打印并明确各阶段继承到的损失参数，便于审计与复现实验"""
        inherited = {
            'loss_tactic': config.get('loss_tactic'),
            'HybridLoss_alpha': config.get('HybridLoss_alpha'),
            'huber_ssim_alpha': config.get('huber_ssim_alpha'),
            'ssim_kernel_size': config.get('ssim_kernel_size'),
            'ssim_K1': config.get('ssim_K1'),
            'ssim_K2': config.get('ssim_K2')
        }
        # 构造简洁输出
        parts = [f"{k}={v}" for k, v in inherited.items() if v is not None]
        msg = f"阶段{stage} 参数继承锁定: " + (", ".join(parts) if parts else "无可继承项")
        print(msg)
    
    def create_loss_function(self, config):
        """根据配置创建损失函数"""
        loss_type = config['loss_tactic']
        
        if loss_type == 'MSE':
            return nn.MSELoss()
        elif loss_type == 'HybridLoss':
            alpha = config.get('HybridLoss_alpha', 0.5)
            return HybridLoss(alpha=alpha)
        elif loss_type == 'HuberLoss_TwoStage':
            threshold = config.get('huber_threshold', 1.0)
            # 创建自定义的HuberLoss，修复torch.min()的用法
            class FixedHuberLoss(nn.Module):
                def __init__(self, threshold=1.0):
                    super().__init__()
                    self.threshold = threshold
                
                def forward(self, pred, target):
                    error = pred - target
                    abs_error = torch.abs(error)
                    # 修复torch.min()的用法
                    quadratic = torch.where(abs_error < self.threshold, abs_error, 
                                         torch.full_like(abs_error, self.threshold))
                    linear = abs_error - quadratic
                    loss = 0.5 * quadratic ** 2 + self.threshold * linear
                    return loss.mean()
            
            return FixedHuberLoss(threshold=threshold)
        elif loss_type == 'SSIM_Loss':
            kernel_size = config.get('ssim_kernel_size', 11)
            K1 = config.get('ssim_K1', 0.01)
            K2 = config.get('ssim_K2', 0.03)
            
            # 创建自定义的SSIM损失
            class CustomSSIMLoss(nn.Module):
                def __init__(self, kernel_size=11, K1=0.01, K2=0.03):
                    super().__init__()
                    self.kernel_size = kernel_size
                    self.K1 = K1
                    self.K2 = K2
                
                def ssim_loss(self, x, y):
                    # 针对数据归一化到[-1,1]的SSIM计算，L=2（从-1到1的动态范围）
                    # C1 = (K1*L)^2
                    # C2 = (K2*L)^2
                    L = 2.0  # 数据动态范围，从-1到1
                    C1 = (self.K1 * L) ** 2
                    C2 = (self.K2 * L) ** 2

                    mu_x = F.avg_pool2d(x, self.kernel_size, 1)
                    mu_y = F.avg_pool2d(y, self.kernel_size, 1)

                    sigma_x = F.avg_pool2d(x ** 2, self.kernel_size, 1) - mu_x ** 2
                    sigma_y = F.avg_pool2d(y ** 2, self.kernel_size, 1) - mu_y ** 2
                    sigma_xy = F.avg_pool2d(x * y, self.kernel_size, 1) - mu_x * mu_y

                    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                           ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))

                    return 1 - ssim.mean()
                
                def forward(self, pred, target):
                    return self.ssim_loss(pred, target)
            
            return CustomSSIMLoss(kernel_size=kernel_size, K1=K1, K2=K2)
        elif loss_type == 'Huber_SSIM_Hybrid':
            alpha = config.get('huber_ssim_alpha', 0.5)
            kernel_size = config.get('ssim_kernel_size', 11)
            K1 = config.get('ssim_K1', 0.01)
            K2 = config.get('ssim_K2', 0.03)
            
            # 创建混合损失
            class HuberSSIMHybridLoss(nn.Module):
                def __init__(self, alpha=0.5, kernel_size=11, K1=0.01, K2=0.03):
                    super().__init__()
                    self.alpha = alpha
                    self.kernel_size = kernel_size
                    self.K1 = K1
                    self.K2 = K2
                    self.mse = nn.MSELoss()
                    self.delta_factor = 1.345  # δ = 1.345σ
                
                def ssim_loss(self, x, y):
                    # 针对数据归一化到[-1,1]的SSIM计算，L=2（从-1到1的动态范围）
                    L = 2.0  # 数据动态范围，从-1到1
                    C1 = (self.K1 * L) ** 2
                    C2 = (self.K2 * L) ** 2

                    mu_x = F.avg_pool2d(x, self.kernel_size, 1)
                    mu_y = F.avg_pool2d(y, self.kernel_size, 1)

                    sigma_x = F.avg_pool2d(x ** 2, self.kernel_size, 1) - mu_x ** 2
                    sigma_y = F.avg_pool2d(y ** 2, self.kernel_size, 1) - mu_y ** 2
                    sigma_xy = F.avg_pool2d(x * y, self.kernel_size, 1) - mu_x * mu_y

                    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                           ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))

                    return 1 - ssim.mean()
                
                def adaptive_huber_loss(self, pred, target):
                    error = pred - target
                    abs_error = torch.abs(error)
                    
                    # 使用MAD自动估计噪声标准差σ
                    flat_pred = pred.view(-1)
                    flat_target = target.view(-1)
                    flat_error = flat_pred - flat_target
                    
                    # 计算中位数绝对偏差
                    median_error = torch.median(flat_error)
                    mad = torch.median(torch.abs(flat_error - median_error))
                    
                    # 使用公式σ≈MAD/0.6745
                    sigma = mad / 0.6745
                    delta = self.delta_factor * sigma
                    
                    # Huber损失计算
                    # delta是一个标量张量，需要使用delta.item()获取标量值
                    delta_value = delta.item() if isinstance(delta, torch.Tensor) else delta
                    quadratic = torch.where(abs_error < delta, abs_error, 
                                         torch.full_like(abs_error, delta_value))
                    linear = abs_error - quadratic
                    loss = 0.5 * quadratic ** 2 + delta * linear
                    return loss.mean()
                
                def forward(self, pred, target):
                    huber = self.adaptive_huber_loss(pred, target)
                    ssim = self.ssim_loss(pred, target)
                    return self.alpha * huber + (1 - self.alpha) * ssim
            
            return HuberSSIMHybridLoss(alpha=alpha,
                                       kernel_size=kernel_size, K1=K1, K2=K2)
        elif loss_type == 'HuberLoss':
            threshold = config.get('huber_threshold', 1.0)
            # 创建自定义的HuberLoss，修复torch.min()的用法
            class FixedHuberLoss(nn.Module):
                def __init__(self, threshold=1.0):
                    super().__init__()
                    self.threshold = threshold
                
                def forward(self, pred, target):
                    error = pred - target
                    abs_error = torch.abs(error)
                    # 修复torch.min()的用法
                    quadratic = torch.where(abs_error < self.threshold, abs_error, 
                                         torch.full_like(abs_error, self.threshold))
                    linear = abs_error - quadratic
                    loss = 0.5 * quadratic ** 2 + self.threshold * linear
                    return loss.mean()
            
            return FixedHuberLoss(threshold=threshold)
        elif loss_type == 'AdaptiveHuberLoss':
            # 使用MAD自动估计噪声标准差的Huber损失
            class AdaptiveHuberLoss(nn.Module):
                def __init__(self, delta_factor=1.345):
                    super().__init__()
                    self.delta_factor = delta_factor  # δ = 1.345σ
                
                def forward(self, pred, target):
                    # 计算误差
                    error = pred - target
                    abs_error = torch.abs(error)
                    
                    # 使用中位数绝对偏差(MAD)估计噪声标准差σ
                    # 将pred和target展平为一维
                    flat_pred = pred.view(-1)
                    flat_target = target.view(-1)
                    flat_error = flat_pred - flat_target
                    
                    # 计算中位数绝对偏差
                    median_error = torch.median(flat_error)
                    mad = torch.median(torch.abs(flat_error - median_error))
                    
                    # 使用公式σ≈MAD/0.6745
                    sigma = mad / 0.6745
                    delta = self.delta_factor * sigma
                    
                    # Huber损失计算
                    # delta是一个标量张量，需要使用delta.item()获取标量值
                    delta_value = delta.item() if isinstance(delta, torch.Tensor) else delta
                    quadratic = torch.where(abs_error < delta, abs_error, 
                                         torch.full_like(abs_error, delta_value))
                    linear = abs_error - quadratic
                    loss = 0.5 * quadratic ** 2 + delta * linear
                    
                    return loss.mean()
            
            return AdaptiveHuberLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_type}")
    
    def create_model(self, config):
        """根据配置创建模型"""
        # 优化CUDA配置
        self.optimize_cuda_config()
        
        if self.current_stage == self.STAGE_MODULE_ABLATION:
            return self.create_module_ablation_model(config)

        # 其他阶段使用兼容模型
        return self.create_custom_model(config)
    
    def create_custom_model(self, config):
        """根据配置创建阶段1-3使用的基础模型"""
        
        # 优化CUDA配置
        self.optimize_cuda_config()
        
        # 获取模型参数
        encode_dropout_rate = config.get('encode_dropout_rate', 0.1)
        decode_dropout_rate = config.get('decode_dropout_rate', 0.1)
        
        # 导入兼容模型
        from .cuda_fix_v3 import create_simple_model
        SimpleModel = create_simple_model()
        
        # 创建模型
        model = SimpleModel(
            input_channels=1,
            output_channels=1,
            dropout_rate=max(encode_dropout_rate, decode_dropout_rate)  # 使用较大的dropout率
        )
        
        return model

    def _load_msdaf_dropout_module(self):
        """按需加载 MSDAF_dropout_model 中的可复用模块。"""
        return msdaf_module

    def create_module_ablation_model(self, config):
        """创建阶段4使用的模块消融U-Net。"""
        module = self._load_msdaf_dropout_module()
        flags = config.get('module_ablation_flags', {}) or {}

        class ModuleAblationUNet(nn.Module):
            """以基础U-Net为主干、支持逐步模块消融的模型。"""

            class ResidualConvBlock(nn.Module):
                def __init__(self, in_channels, out_channels, dropout_rate):
                    super().__init__()
                    self.conv = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        nn.Dropout2d(dropout_rate),
                    )
                    self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True) if in_channels != out_channels else nn.Identity()

                def forward(self, x):
                    return self.conv(x) + self.shortcut(x)

            def __init__(self, input_channels=1, output_channels=1,
                         encode_dropout_rate=0.1, decode_dropout_rate=0.1,
                         use_downsample=False, use_upsample=False,
                         use_cbam=False, use_multiscale=False, use_soft_threshold=False):
                super().__init__()
                self.use_downsample = use_downsample
                self.use_upsample = use_upsample

                base_channels = [64, 128, 256, 512]
                self.skip_channels = [64, 128, 256]

                self.enc1 = self._build_conv_block(input_channels, base_channels[0], encode_dropout_rate)
                self.enc2 = self._build_conv_block(base_channels[0], base_channels[1], encode_dropout_rate)
                self.enc3 = self._build_conv_block(base_channels[1], base_channels[2], encode_dropout_rate)
                self.bottleneck = self._build_conv_block(base_channels[2], base_channels[3], encode_dropout_rate)

                if self.use_upsample:
                    dec3_in = base_channels[2] * 2
                    dec2_in = base_channels[1] * 2
                    dec1_in = base_channels[0] * 2
                else:
                    dec3_in = base_channels[2] * 3
                    dec2_in = base_channels[1] * 3
                    dec1_in = base_channels[0] * 3

                self.dec3 = self._build_conv_block(dec3_in, base_channels[2], decode_dropout_rate)
                self.dec2 = self._build_conv_block(dec2_in, base_channels[1], decode_dropout_rate)
                self.dec1 = self._build_conv_block(dec1_in, base_channels[0], decode_dropout_rate)

                self.pool = nn.MaxPool2d(2, 2)
                self.down1 = module.DownSample(base_channels[0])
                self.down2 = module.DownSample(base_channels[1])
                self.down3 = module.DownSample(base_channels[2])

                self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
                self.up1 = module.UpSample(base_channels[3], base_channels[2], decode_dropout_rate)
                self.up2 = module.UpSample(base_channels[2], base_channels[1], decode_dropout_rate)
                self.up3 = module.UpSample(base_channels[1], base_channels[0], decode_dropout_rate)

                self.post_layers = nn.ModuleDict({
                    'enc1': self._build_post_layers(base_channels[0], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    'enc2': self._build_post_layers(base_channels[1], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    'enc3': self._build_post_layers(base_channels[2], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    'bottleneck': self._build_post_layers(base_channels[3], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    'dec3': self._build_post_layers(base_channels[2], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    'dec2': self._build_post_layers(base_channels[1], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    'dec1': self._build_post_layers(base_channels[0], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                })

                self.final = nn.Conv2d(base_channels[0], output_channels, kernel_size=1, stride=1, padding=0, bias=True)
                self._initialize_weights()

            def _build_conv_block(self, in_channels, out_channels, dropout_rate):
                return self.ResidualConvBlock(in_channels, out_channels, dropout_rate)

            def _build_post_layers(self, channels, dropout_rate, use_cbam, use_multiscale, use_soft_threshold):
                layers = []
                if use_cbam:
                    layers.append(module.CBAM(channels))
                if use_multiscale:
                    layers.append(module.MultiScaleConv(channels, channels, dropout_rate))
                if use_soft_threshold:
                    layers.append(module.SoftThreshold(channels))
                if not layers:
                    return nn.Identity()
                return nn.Sequential(*layers)

            def _initialize_weights(self):
                for mod in self.modules():
                    if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                        nn.init.kaiming_normal_(mod.weight, mode='fan_out', nonlinearity='relu')
                        if mod.bias is not None:
                            nn.init.zeros_(mod.bias)
                    elif isinstance(mod, nn.BatchNorm2d):
                        nn.init.ones_(mod.weight)
                        nn.init.zeros_(mod.bias)

            def _post(self, name, tensor):
                return self.post_layers[name](tensor)

            def _down(self, tensor, index):
                if self.use_downsample:
                    return getattr(self, f'down{index}')(tensor)
                return self.pool(tensor)

            def _up(self, tensor, skip, index):
                if self.use_upsample:
                    return getattr(self, f'up{index}')(tensor, skip)
                upsampled = self.upsample(tensor)
                return torch.cat((upsampled, skip), dim=1)

            def forward(self, x):
                enc1 = self._post('enc1', self.enc1(x))
                enc2 = self._post('enc2', self.enc2(self._down(enc1, 1)))
                enc3 = self._post('enc3', self.enc3(self._down(enc2, 2)))
                bottleneck = self._post('bottleneck', self.bottleneck(self._down(enc3, 3)))

                dec3 = self._post('dec3', self.dec3(self._up(bottleneck, enc3, 1)))
                dec2 = self._post('dec2', self.dec2(self._up(dec3, enc2, 2)))
                dec1 = self._post('dec1', self.dec1(self._up(dec2, enc1, 3)))
                return self.final(dec1)

        return ModuleAblationUNet(
            input_channels=1,
            output_channels=1,
            encode_dropout_rate=config.get('encode_dropout_rate', 0.1),
            decode_dropout_rate=config.get('decode_dropout_rate', 0.1),
            use_downsample=bool(flags.get('use_downsample', False)),
            use_upsample=bool(flags.get('use_upsample', False)),
            use_cbam=bool(flags.get('use_cbam', False)),
            use_multiscale=bool(flags.get('use_multiscale', False)),
            use_soft_threshold=bool(flags.get('use_soft_threshold', False)),
        )
    
    def _create_default_model(self, config):
        """创建默认模型"""
        model_name = config['model'][0]
        
        if model_name in ['MSDAF_Net', 'MSDAF_dropout_model']:
            MSDAF_Net = msdaf_module.MSDAF_Net
            
            encode_dropout_rate = config.get('encode_dropout_rate', 0.1)
            decode_dropout_rate = config.get('decode_dropout_rate', 0.1)
            
            return MSDAF_Net(
                final_output_channel=1,
                encode_dropout_rate=encode_dropout_rate,
                decode_dropout_rate=decode_dropout_rate
            )
        elif model_name == 'U_RSM':
            U_RSM = u_rsm_module.U_RSM
            
            dropout_rate = config.get('encode_dropout_rate', 0.1)
            
            return U_RSM(
                final_output_channel=1,
                dropout_rate=dropout_rate
            )
        elif model_name == 'DRSN_CS':
            DRSN_CS = rsm_module.DRSN_CS
            
            dropout_rate = config.get('encode_dropout_rate', 0.1)
            
            return DRSN_CS(
                final_output_channel=1,
                dropout_rate=dropout_rate
            )
        else:
            raise ValueError(f"Unsupported model type: {model_name}")
    
    def run_experiment(self, config, experiment_id, model=None):
        """运行单个实验
        
        Args:
            config: 实验配置
            experiment_id: 实验ID
            model: 可选的预创建模型（用于阶段4和5）
        """
        # 优化CUDA配置
        self.optimize_cuda_config()

        # 对相同配置使用相同随机种子，确保同配置同输出
        run_seed = self._seed_from_config(config)
        self.set_global_seed(run_seed, verbose=False)
        
        print(f"\n===== 开始实验 #{experiment_id} =====")
        print(f"损失函数: {config['loss_tactic']}")
        if 'HybridLoss_alpha' in config:
            print(f"HybridLoss_alpha: {config['HybridLoss_alpha']}")
        if 'huber_threshold' in config:
            print(f"HuberLoss阈值: {config['huber_threshold']}")
        if 'welsch_c' in config:
            print(f"WelschLoss参数c: {config['welsch_c']}")
        if 'initial_lr' in config:
            print(f"初始学习率: {config['initial_lr']}")
        if 'encode_dropout_rate' in config:
            print(f"编码器Dropout率: {config['encode_dropout_rate']}")
        if 'decode_dropout_rate' in config:
            print(f"解码器Dropout率: {config['decode_dropout_rate']}")
        if 'network_depth' in config:
            print(f"网络深度: {config['network_depth']}")
        if 'channel_multiplier' in config:
            print(f"通道乘数: {config['channel_multiplier']}")
        
        # 创建数据集
        train_dataset = EnhancedDataset(
            config['train_data']['input_dir'],
            config['train_data']['label_dir'],
            return_max_value=False  # 不返回max_val，因为我们不需要逆归一化
        )
        val_dataset = EnhancedDataset(
            config['validation_data']['input_dir'],
            config['validation_data']['label_dir'],
            return_max_value=False  # 不返回max_val，因为我们不需要逆归一化
        )
        
        # 限制数据集大小以加快搜索
        if len(train_dataset) > config['train_samples']:
            # 随机采样
            indices = np.random.choice(len(train_dataset), config['train_samples'], replace=False)
            train_dataset = torch.utils.data.Subset(train_dataset, indices)
        
        if len(val_dataset) > config['validation_samples']:
            # 随机采样
            indices = np.random.choice(len(val_dataset), config['validation_samples'], replace=False)
            val_dataset = torch.utils.data.Subset(val_dataset, indices)
        
        # 创建数据加载器
        data_loader_generator = torch.Generator()
        data_loader_generator.manual_seed(run_seed)
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, generator=data_loader_generator)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, generator=data_loader_generator)
        
        # 使用传入的模型或创建新模型
        if model is None:
            # 如果没有传入模型，创建新模型（阶段1-3）
            model = self.create_custom_model(config)
        else:
            # 使用传入的模型（阶段4和5）
            model = model
        
        criterion = self.create_loss_function(config)
        
        # 先将模型移动到设备
        device = config['device']
        # 强制使用GPU（如果可用）
        if torch.cuda.is_available() and device == 'cpu':
            print("警告：CUDA可用但配置为CPU，强制切换到CUDA")
            device = 'cuda'
            config['device'] = device
        
        print(f"配置的设备: {device}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA设备数量: {torch.cuda.device_count()}")
            print(f"当前CUDA设备: {torch.cuda.current_device()}")
            print(f"CUDA设备名称: {torch.cuda.get_device_name(0)}")
        model.to(device)
        print(f"模型设备: {next(model.parameters()).device}")
        
        # 计算模型统计信息（使用正确的深度模型）
        model_stats = self.calculate_model_stats(model)
        
        # 设置优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=config['initial_lr'])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config['step_size'], gamma=config['gamma'])
        
        # 早停机制
        early_stopping = EarlyStopping(
            patience=config['patience'],
            verbose=config['training_stopping_verbose'],
            delta=config['training_stopping_delta']
        )
        
        # 训练记录
        train_losses = []
        val_losses = []
        
        start_time = time.time()
        
        for epoch in range(config['num_epochs']):
            # 训练阶段
            model.train()
            train_loss = 0.0
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                # 前向传播
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            # 更新学习率
            scheduler.step()
            
            # 早停检查
            early_stopping(train_loss, val_loss, model, epoch)
            
            if early_stopping.early_stop:
                print(f"早停触发，在epoch {epoch+1}")
                break
        
        # 加载最佳模型
        early_stopping.load_best_model(model)
        
        # 在验证集上计算SNR和预测时间
        model.eval()
        total_snr = 0.0
        num_samples = 0
        total_prediction_time = 0.0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                # 记录预测时间
                start_pred_time = time.time()
                outputs = model(inputs)
                pred_time = time.time() - start_pred_time
                total_prediction_time += pred_time
                
                # 转换为numpy计算SNR
                for i in range(inputs.shape[0]):
                    input_np = inputs[i].cpu().numpy()
                    target_np = targets[i].cpu().numpy()
                    output_np = outputs[i].cpu().numpy()
                    
                    # 计算SNR
                    snr = calculate_snr(target_np, output_np)
                    
                    # 确保snr是标量
                    if isinstance(snr, np.ndarray):
                        snr = np.mean(snr)
                    
                    total_snr += snr
                    num_samples += 1
        
        avg_snr = total_snr / num_samples
        avg_prediction_time = total_prediction_time / num_samples
        training_time = time.time() - start_time
        
        print(f"实验 #{experiment_id} 完成，平均SNR: {avg_snr:.4f}，训练时间: {training_time:.2f}秒，平均预测时间: {avg_prediction_time:.6f}秒")
        print(f"模型参数量: {model_stats['params_readable']}，计算量: {model_stats['flops_readable']}，显存占用: {model_stats['memory_readable']}")
        
        # 返回结果
        result = {
            'experiment_id': experiment_id,
            'config': config,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'avg_snr': avg_snr,
            'avg_prediction_time': avg_prediction_time,
            'training_time': training_time,
            'model_stats': model_stats
        }
        
        # 为阶段4和5创建实验检查点
        if hasattr(self, 'current_stage') and self.current_stage in [4, 5]:
            metrics = {
                'avg_snr': avg_snr,
                'avg_prediction_time': avg_prediction_time,
                'training_time': training_time,
                'model_stats': model_stats
            }
            self.stage_backup_manager.create_experiment_checkpoint(
                self.current_stage, experiment_id, model, config, metrics
            )
        
        return result

    def _default_module_ablation_flags(self):
        return {
            'use_downsample': False,
            'use_upsample': False,
            'use_cbam': False,
            'use_multiscale': False,
            'use_soft_threshold': False,
        }

    def _module_ablation_step_name(self, flag_key):
        step_names = {
            'use_downsample': 'DownSample替换MaxPool2d',
            'use_upsample': 'UpSample替换bilinear上采样',
            'use_cbam': '在各层后添加CBAM',
            'use_multiscale': '在各层后添加MultiScaleConv',
            'use_soft_threshold': '在各层后添加SoftThreshold',
        }
        return step_names[flag_key]

    def _build_module_ablation_config(self, base_config, flags):
        config = deepcopy(base_config)
        config.pop('network_depth', None)
        config.pop('channel_multiplier', None)
        config['module_ablation_flags'] = deepcopy(flags)
        config['model'] = ['MSDAF_dropout_model']
        return config

    def _baseline_stage4_state(self):
        if self.STAGE_LEARNING_RATE in self.stage_results and self.stage_results[self.STAGE_LEARNING_RATE]:
            baseline_result = max(self.stage_results[self.STAGE_LEARNING_RATE], key=lambda x: x['avg_snr'])
            baseline_config = deepcopy(self.best_config)
        else:
            baseline_result = {
                'experiment_id': -1,
                'train_losses': [],
                'val_losses': [],
                'avg_snr': float(self.best_snr),
                'avg_prediction_time': 0.0,
                'training_time': 0.0,
                'model_stats': {
                    'params': 0,
                    'flops': 0.0,
                    'memory': 0.0,
                    'params_readable': 'N/A',
                    'flops_readable': 'N/A',
                    'memory_readable': 'N/A'
                }
            }
            baseline_config = deepcopy(self.best_config) if self.best_config is not None else {}

        return {
            'config': baseline_config,
            'result': baseline_result,
            'flags': self._default_module_ablation_flags(),
        }

    def _evaluate_module_ablation_step(self, step_index, flag_key, current_state):
        baseline_result = current_state['result']
        baseline_config = current_state['config']
        baseline_flags = deepcopy(current_state['flags'])

        candidate_flags = deepcopy(baseline_flags)
        candidate_flags[flag_key] = True
        candidate_config = self._build_module_ablation_config(baseline_config, candidate_flags)
        candidate_config['module_ablation_step'] = step_index
        candidate_config['module_ablation_step_name'] = self._module_ablation_step_name(flag_key)

        self.experiment_id += 1
        self.logger.log_experiment_start(self.experiment_id, candidate_config)
        candidate_model = self.create_model(candidate_config)
        candidate_result = self.run_experiment(candidate_config, self.experiment_id, model=candidate_model)
        self.logger.log_experiment_result(self.experiment_id, candidate_result)

        baseline_snr = float(baseline_result.get('avg_snr', self.best_snr))
        candidate_snr = float(candidate_result.get('avg_snr', baseline_snr))
        keep_candidate = candidate_snr >= baseline_snr

        selected_result = candidate_result if keep_candidate else baseline_result
        selected_config = candidate_config if keep_candidate else deepcopy(baseline_config)
        selected_flags = candidate_flags if keep_candidate else baseline_flags

        selected_config['module_ablation_flags'] = deepcopy(selected_flags)
        selected_config['module_ablation_step'] = step_index
        selected_config['module_ablation_step_name'] = self._module_ablation_step_name(flag_key)

        if keep_candidate and candidate_snr > self.best_snr:
            self.best_snr = candidate_snr
            self.best_config = deepcopy(selected_config)

        step_record = {
            'experiment_id': candidate_result['experiment_id'],
            'selected_experiment_id': selected_result.get('experiment_id', candidate_result['experiment_id']),
            'step_index': step_index,
            'step_name': self._module_ablation_step_name(flag_key),
            'operation': flag_key,
            'baseline_snr': baseline_snr,
            'candidate_snr': candidate_snr,
            'avg_snr': float(selected_result.get('avg_snr', candidate_snr)),
            'selected_version': 'candidate' if keep_candidate else 'baseline',
            'keep_module': bool(keep_candidate),
            'hyperparams': {
                'use_downsample': bool(selected_flags['use_downsample']),
                'use_upsample': bool(selected_flags['use_upsample']),
                'use_cbam': bool(selected_flags['use_cbam']),
                'use_multiscale': bool(selected_flags['use_multiscale']),
                'use_soft_threshold': bool(selected_flags['use_soft_threshold']),
            },
            'train_losses': selected_result.get('train_losses', []),
            'val_losses': selected_result.get('val_losses', []),
            'avg_prediction_time': selected_result.get('avg_prediction_time', 0.0),
            'training_time': selected_result.get('training_time', 0.0),
            'model_stats': selected_result.get('model_stats', {}),
            'module_ablation_flags': deepcopy(selected_flags),
            'selected_config': deepcopy(selected_config),
        }

        print(f"[{step_index}] {step_record['step_name']}")
        print(f"  当前基线 avg_snr: {baseline_snr:.4f}")
        print(f"  新模块版本 avg_snr: {candidate_snr:.4f}")
        print(f"  是否保留该模块: {'是' if keep_candidate else '否'}")

        return {'config': selected_config, 'result': selected_result, 'flags': selected_flags}, step_record

    def _generate_module_ablation_report(self, stage_results, stage_dir):
        report_path = os.path.join(stage_dir, 'module_ablation_analysis.md')
        best_record = max(stage_results, key=lambda x: x.get('avg_snr', float('-inf')))
        final_flags = best_record.get('module_ablation_flags', {})

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('# 阶段4网络模块消融实验报告\n\n')
            f.write('| 步骤 | 操作 | 当前基线SNR | 新模块SNR | 是否保留 |\n')
            f.write('|---|---|---:|---:|---|\n')
            for record in stage_results:
                f.write(
                    f"| {record.get('step_index', 0)} | {record.get('step_name', '')} | "
                    f"{record.get('baseline_snr', 0.0):.4f} | {record.get('candidate_snr', 0.0):.4f} | "
                    f"{'保留' if record.get('keep_module') else '撤销'} |\n"
                )

            f.write('\n## 最终保留模块\n\n')
            for key, value in final_flags.items():
                if value:
                    f.write(f'- {key}\n')

        print(f"阶段4模块消融报告已保存到: {report_path}")

        return report_path

    def _save_module_ablation_structure_text(self, stage_results, stage_dir):
        summary_path = os.path.join(stage_dir, 'module_ablation_structure.txt')
        sample_input = torch.randn(1, 1, 256, 256)

        with open(summary_path, 'w', encoding='utf-8') as f:
            for record in stage_results:
                config = deepcopy(record.get('selected_config', {}))
                model = self.create_model(config)
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    print(f"[{record.get('step_index', 0)}] {record.get('step_name', '')}")
                    print("Model architecture:")
                    print(model)
                    print("\nOutput shape:", model(sample_input).shape)
                f.write(buffer.getvalue())
                f.write("\n" + "=" * 80 + "\n\n")
                print(buffer.getvalue().rstrip())

        print(f"阶段4网络结构文本已保存到: {summary_path}")
        return summary_path

    def _run_module_ablation_stage(self, stage):
        """运行阶段4的网络模块消融实验。"""
        if not hasattr(self, 'best_config') or self.best_config is None:
            raise ValueError("错误：没有找到阶段3的结果，请先运行阶段1-3")

        stage_results = []
        stage_dir = os.path.join(self.OUTPUT_DIR, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)

        current_state = self._baseline_stage4_state()
        baseline_record = {
            'experiment_id': current_state['result'].get('experiment_id', -1),
            'selected_experiment_id': current_state['result'].get('experiment_id', -1),
            'step_index': 0,
            'step_name': '基础U-Net基线',
            'operation': 'baseline',
            'baseline_snr': float(current_state['result'].get('avg_snr', self.best_snr)),
            'candidate_snr': float(current_state['result'].get('avg_snr', self.best_snr)),
            'avg_snr': float(current_state['result'].get('avg_snr', self.best_snr)),
            'selected_version': 'baseline',
            'keep_module': False,
            'hyperparams': current_state['flags'],
            'train_losses': current_state['result'].get('train_losses', []),
            'val_losses': current_state['result'].get('val_losses', []),
            'avg_prediction_time': current_state['result'].get('avg_prediction_time', 0.0),
            'training_time': current_state['result'].get('training_time', 0.0),
            'model_stats': current_state['result'].get('model_stats', {}),
            'module_ablation_flags': deepcopy(current_state['flags']),
            'selected_config': deepcopy(current_state['config']),
        }
        stage_results.append(baseline_record)

        step_keys = [
            'use_downsample',
            'use_upsample',
            'use_cbam',
            'use_multiscale',
            'use_soft_threshold',
        ]

        for step_index, flag_key in enumerate(step_keys, start=1):
            current_state, step_record = self._evaluate_module_ablation_step(step_index, flag_key, current_state)
            stage_results.append(step_record)

        self.stage_results[stage] = stage_results
        self.best_config = deepcopy(current_state['config'])

        best_record = max(stage_results, key=lambda x: x.get('avg_snr', float('-inf')))
        best_config = deepcopy(best_record.get('selected_config', self.best_config))
        source_experiment_id = int(best_record.get('selected_experiment_id', best_record.get('experiment_id', -1)))
        source_checkpoint_name = f"stage_{stage}_exp_{source_experiment_id}_checkpoint.pth"
        source_checkpoint_path = os.path.join(
            self.stage_backup_manager.backup_manager.checkpoints_dir,
            f"stage_{stage}",
            source_checkpoint_name,
        )

        if not os.path.exists(source_checkpoint_path):
            raise FileNotFoundError(
                f"阶段 {stage} 最佳实验的检查点不存在: {source_checkpoint_path}"
            )

        best_model = self.create_model(best_config)
        if not self.stage_backup_manager.backup_manager.restore_from_checkpoint(source_checkpoint_path, best_model):
            raise RuntimeError(
                f"阶段 {stage} 最佳实验检查点恢复失败: {source_checkpoint_path}"
            )

        final_config = deepcopy(best_config)
        final_config['final_model_source_experiment_id'] = source_experiment_id
        final_config['final_model_source_checkpoint'] = source_checkpoint_path

        self.model_manager.save_stage_model(
            best_model,
            stage,
            final_config,
            {
                'avg_snr': best_record.get('avg_snr', self.best_snr),
                'train_time': best_record.get('training_time', 0),
                'source_experiment_id': source_experiment_id,
                'source_checkpoint_path': source_checkpoint_path,
            },
            source_experiment_id
        )

        self._save_module_ablation_structure_text(stage_results, stage_dir)
        self._generate_module_ablation_report(stage_results, stage_dir)

        print(f"\n=== 阶段 {stage} 总结 ===")
        print(f"最佳模块组合: {self.best_config.get('module_ablation_flags', {})}")
        print(f"最佳SNR: {self.best_snr:.4f}")
        print(f"阶段 {stage} 最佳模型已保存至: {self.model_manager.get_stage_model_path(stage)}")

        self.save_stage_results(stage)
        self.save_best_config(stage)
    
    def run_stage(self, stage):
        """运行特定阶段的优化"""
        # 初始化阶段日志管理器
        self.logger = get_stage_logger(stage, "AutoML_Stage_Optimizer")
        
        # 记录阶段开始
        self.logger.log_stage_start(stage)
        
        self.current_stage = stage
        self._prepare_previous_stage_anchor(stage)
        
        if stage == 1:  # 损失函数优化阶段
            loss_functions = self.search_space['loss_function']['values']
            stage_results = []
            
            for loss_func in loss_functions:
                if loss_func == 'AdaptiveHuberLoss':
                    # 自适应Huber损失函数优化（使用MAD自动估计噪声标准差）
                    self.logger.info("开始自适应Huber损失优化...")
                    
                    # 运行实验（不需要搜索参数，因为使用自适应阈值）
                    hyperparams = {'loss_function': loss_func}
                    config = self.generate_config(stage, hyperparams)
                    
                    # 运行实验
                    self.experiment_id += 1
                    self.logger.log_experiment_start(self.experiment_id, config)
                    result = self.run_experiment(config, self.experiment_id)
                    
                    # 记录结果
                    result['hyperparams'] = hyperparams
                    stage_results.append(result)
                    
                    self.logger.log_experiment_result(self.experiment_id, result)
                    
                    # 更新最佳结果
                    if result['avg_snr'] > self.best_snr:
                        self.best_snr = result['avg_snr']
                        self.best_config = deepcopy(config)
                    
                    self.logger.info(f"自适应Huber损失优化完成，SNR: {result['avg_snr']:.4f}")
                    
                elif loss_func == 'SSIM_Loss':
                    # SSIM损失函数参数优化
                    print(f"开始SSIM损失函数参数优化...")
                    
                    # 第一步：确定最佳窗口大小
                    kernel_sizes = self.search_space['loss_function']['params']['SSIM_Loss']['kernel_size']
                    best_kernel_size = 11  # 默认值
                    best_snr = -float('inf')
                    
                    for kernel_size in kernel_sizes:
                        hyperparams = {'loss_function': loss_func, 'kernel_size': kernel_size, 
                                     'K1': 0.01, 'K2': 0.03}  # 使用固定K1和K2
                        config = self.generate_config(stage, hyperparams)
                        
                        # 运行实验
                        self.experiment_id += 1
                        result = self.run_experiment(config, self.experiment_id)
                        
                        # 记录结果
                        result['hyperparams'] = hyperparams
                        stage_results.append(result)
                        
                        # 更新最佳结果
                        if result['avg_snr'] > best_snr:
                            best_snr = result['avg_snr']
                            best_kernel_size = kernel_size
                    
                    print(f"最佳窗口大小: {best_kernel_size}, SNR: {best_snr:.4f}")
                    
                    # 第二步：在最佳窗口大小下优化K1参数
                    K1_values = self.search_space['loss_function']['params']['SSIM_Loss']['K1']
                    best_K1 = 0.01  # 默认值
                    best_snr = -float('inf')
                    
                    for K1 in K1_values:
                        hyperparams = {'loss_function': loss_func, 'kernel_size': best_kernel_size, 
                                     'K1': K1, 'K2': 0.03}  # 使用固定K2
                        config = self.generate_config(stage, hyperparams)
                        
                        # 运行实验
                        self.experiment_id += 1
                        result = self.run_experiment(config, self.experiment_id)
                        
                        # 记录结果
                        result['hyperparams'] = hyperparams
                        stage_results.append(result)
                        
                        # 更新最佳结果
                        if result['avg_snr'] > best_snr:
                            best_snr = result['avg_snr']
                            best_K1 = K1
                    
                    print(f"最佳K1参数: {best_K1}, SNR: {best_snr:.4f}")
                    
                    # 第三步：在最佳窗口大小和K1下优化K2参数
                    K2_values = self.search_space['loss_function']['params']['SSIM_Loss']['K2']
                    best_K2 = 0.03  # 默认值
                    best_snr = -float('inf')
                    
                    for K2 in K2_values:
                        hyperparams = {'loss_function': loss_func, 'kernel_size': best_kernel_size, 
                                     'K1': best_K1, 'K2': K2}
                        config = self.generate_config(stage, hyperparams)
                        
                        # 运行实验
                        self.experiment_id += 1
                        result = self.run_experiment(config, self.experiment_id)
                        
                        # 记录结果
                        result['hyperparams'] = hyperparams
                        stage_results.append(result)
                        
                        # 更新最佳结果
                        if result['avg_snr'] > best_snr:
                            best_snr = result['avg_snr']
                            best_K2 = K2
                    
                    print(f"最佳K2参数: {best_K2}, SNR: {best_snr:.4f}")
                    
                    # 保存SSIM_Loss的最佳参数到独立缓存中
                    self.loss_function_best_params['SSIM_Loss'] = {
                        'ssim_kernel_size': best_kernel_size,
                        'ssim_K1': best_K1,
                        'ssim_K2': best_K2,
                        'snr': best_snr
                    }
                    print(f"SSIM_Loss最佳参数已保存到独立缓存: kernel_size={best_kernel_size}, K1={best_K1}, K2={best_K2}, SNR={best_snr:.4f}")
                    
                    # 同时更新全局最佳配置（如果SSIM_Loss表现最好）
                    if best_snr > self.best_snr:
                        self.best_snr = best_snr
                        # 创建最佳配置
                        ssim_best_config = self.generate_config(stage, {
                            'loss_function': 'SSIM_Loss',
                            'kernel_size': best_kernel_size,
                            'K1': best_K1,
                            'K2': best_K2
                        })
                        self.best_config = ssim_best_config
                        print(f"SSIM_Loss也是全局最佳，已保存到best_config")
                
                elif loss_func == 'Huber_SSIM_Hybrid':
                    # Huber-SSIM混合损失函数参数优化
                    print(f"开始Huber-SSIM混合损失函数参数优化...")
                    
                    # 优化alpha参数
                    alpha_values = self.search_space['loss_function']['params']['Huber_SSIM_Hybrid']['alpha']
                    
                    for alpha in alpha_values:
                        # 使用SSIM_Loss阶段得到的最优参数，从独立缓存中获取
                        if 'SSIM_Loss' in self.loss_function_best_params:
                            ssim_params = self.loss_function_best_params['SSIM_Loss']
                            ssim_kernel_size = ssim_params['ssim_kernel_size']
                            ssim_K1 = ssim_params['ssim_K1']
                            ssim_K2 = ssim_params['ssim_K2']
                            print(f"使用从SSIM_Loss缓存继承的参数: kernel_size={ssim_kernel_size}, K1={ssim_K1}, K2={ssim_K2}")
                        else:
                            # 使用默认值
                            ssim_kernel_size = 11
                            ssim_K1 = 0.01
                            ssim_K2 = 0.03
                            print(f"SSIM_Loss尚未训练，使用默认参数: kernel_size={ssim_kernel_size}, K1={ssim_K1}, K2={ssim_K2}")
                        
                        hyperparams = {'loss_function': loss_func, 'alpha': alpha, 
                                     'ssim_kernel_size': ssim_kernel_size,  # 使用SSIM_Loss的最优窗口大小
                                     'ssim_K1': ssim_K1,  # 使用SSIM_Loss的最优K1
                                     'ssim_K2': ssim_K2}  # 使用SSIM_Loss的最优K2
                        config = self.generate_config(stage, hyperparams)
                        
                        # 运行实验
                        self.experiment_id += 1
                        result = self.run_experiment(config, self.experiment_id)
                        
                        # 记录结果
                        result['hyperparams'] = hyperparams
                        stage_results.append(result)
                        
                        # 更新最佳结果
                        if result['avg_snr'] > self.best_snr:
                            self.best_snr = result['avg_snr']
                            self.best_config = deepcopy(config)
                    
                    if 'huber_ssim_alpha' in self.best_config:
                        print(f"最佳alpha参数: {self.best_config['huber_ssim_alpha']}, SNR: {self.best_snr:.4f}")
                    else:
                        print(f"最佳SNR: {self.best_snr:.4f}")
                    
                else:
                    # 其他损失函数的基础优化
                    hyperparams = {'loss_function': loss_func}
                    
                    # 如果有特定参数，测试最常见的
                    if loss_func in self.search_space['loss_function']['params']:
                        param_name = list(self.search_space['loss_function']['params'][loss_func].keys())[0]
                        param_values = self.search_space['loss_function']['params'][loss_func][param_name]
                        
                        # 测试中间值
                        mid_idx = len(param_values) // 2
                        hyperparams[param_name] = param_values[mid_idx]
                    
                    # 生成配置
                    config = self.generate_config(stage, hyperparams)
                    
                    # 运行实验
                    self.experiment_id += 1
                    result = self.run_experiment(config, self.experiment_id)
                    
                    # 记录结果
                    result['hyperparams'] = hyperparams
                    stage_results.append(result)
                    
                    # 更新最佳结果
                    if result['avg_snr'] > self.best_snr:
                        self.best_snr = result['avg_snr']
                        self.best_config = deepcopy(config)
            
            # 对最佳损失函数进行精细搜索（如果需要）
            best_loss_func = self.best_config['loss_tactic']
            if best_loss_func in ['HybridLoss', 'AdaptiveHuberLoss']:
                param_name = list(self.search_space['loss_function']['params'][best_loss_func].keys())[0]
                param_values = self.search_space['loss_function']['params'][best_loss_func][param_name]
                
                for param_val in param_values:
                    hyperparams = {'loss_function': best_loss_func, param_name: param_val}
                    config = self.generate_config(stage, hyperparams)
                    
                    # 运行实验
                    self.experiment_id += 1
                    result = self.run_experiment(config, self.experiment_id)
                    
                    # 记录结果
                    result['hyperparams'] = hyperparams
                    stage_results.append(result)
                    
                    # 更新最佳结果
                    if result['avg_snr'] > self.best_snr:
                        self.best_snr = result['avg_snr']
                        self.best_config = deepcopy(config)
            
            # 记录阶段结果
            self.stage_results[stage] = stage_results
            
            # 获取当前阶段最佳实验
            best_result = max(stage_results, key=lambda x: x['avg_snr'])
            
            # 创建最佳模型并保存
            best_config = self.generate_config(stage, best_result['hyperparams'])
            best_model = self.create_model(best_config)
            
            # 加载最佳模型权重（如果存在）
            if hasattr(best_result, 'best_model_state'):
                best_model.load_state_dict(best_result.best_model_state)
            
            # 保存阶段最佳模型
            self.model_manager.save_stage_model(
                best_model, 
                stage, 
                best_config, 
                {'avg_snr': best_result['avg_snr'], 
                 'train_time': best_result.get('train_time', 0)},
                best_result['experiment_id']
            )
            
            # 准备总结信息
            summary = {
                '最佳损失函数': self.best_config['loss_tactic'],
                '最佳SNR': self.best_snr,
                '阶段最佳模型保存路径': self.model_manager.get_stage_model_path(stage)
            }
            
            # 添加其他可选参数
            if 'HybridLoss_alpha' in self.best_config:
                summary['最佳HybridLoss_alpha'] = self.best_config['HybridLoss_alpha']
            if 'huber_threshold' in self.best_config:
                summary['最佳HuberLoss阈值'] = self.best_config['huber_threshold']
            if 'coarse_threshold' in self.best_config:
                summary['最佳HuberLoss_TwoStage阈值'] = self.best_config['coarse_threshold']
            if 'ssim_kernel_size' in self.best_config:
                summary['最佳SSIM窗口大小'] = self.best_config['ssim_kernel_size']
            if 'ssim_K1' in self.best_config:
                summary['最佳SSIM K1参数'] = self.best_config['ssim_K1']
            if 'ssim_K2' in self.best_config:
                summary['最佳SSIM K2参数'] = self.best_config['ssim_K2']
            if 'huber_ssim_alpha' in self.best_config:
                summary['最佳Huber-SSIM混合alpha'] = self.best_config['huber_ssim_alpha']
            
            # 记录阶段总结
            self.logger.log_stage_end(stage, summary)
            
            # 记录最佳配置
            self.logger.log_best_config(stage, self.best_config, {'最佳SNR': self.best_snr})
        
        elif stage == self.STAGE_DROPOUT:  # Dropout比例优化阶段
            # 验证是否有前阶段的结果
            if not hasattr(self, 'best_config') or self.best_config is None:
                raise ValueError("错误：没有找到阶段1的结果，请先运行阶段1（损失函数优化）")
            
            inherited_lr = self.best_config.get('initial_lr', 0.01)
            
            # 打印继承的参数
            print(f"\n=== 阶段2参数继承确认 ===")
            print(f"继承的最佳损失函数: {self.best_config['loss_tactic']}")
            if 'HybridLoss_alpha' in self.best_config:
                print(f"继承的最佳HybridLoss_alpha: {self.best_config['HybridLoss_alpha']}")
            if 'ssim_kernel_size' in self.best_config:
                print(f"继承的最佳SSIM窗口大小: {self.best_config['ssim_kernel_size']}")
            if 'ssim_K1' in self.best_config:
                print(f"继承的最佳SSIM K1参数: {self.best_config['ssim_K1']}")
            if 'ssim_K2' in self.best_config:
                print(f"继承的最佳SSIM K2参数: {self.best_config['ssim_K2']}")
            if 'huber_ssim_alpha' in self.best_config:
                print(f"继承的最佳Huber-SSIM混合alpha: {self.best_config['huber_ssim_alpha']}")
            print(f"继承的固定学习率: {inherited_lr}")
            print(f"继承的最佳SNR: {self.best_snr:.4f}")
            
            # 确保参数是数值类型
            encode_min = float(self.search_space['encode_dropout_rate']['min'])
            encode_max = float(self.search_space['encode_dropout_rate']['max'])
            encode_num = int(self.search_space['encode_dropout_rate']['num'])
            
            decode_min = float(self.search_space['decode_dropout_rate']['min'])
            decode_max = float(self.search_space['decode_dropout_rate']['max'])
            decode_num = int(self.search_space['decode_dropout_rate']['num'])
            
            # 使用指定的搜索点
            encode_dropouts = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
            decode_dropouts = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
            
            print(f"\n=== 开始Dropout比例优化 ===")
            print(f"编码器Dropout搜索范围: {encode_min:.2f} - {encode_max:.2f}")
            print(f"解码器Dropout搜索范围: {decode_min:.2f} - {decode_max:.2f}")
            print(f"搜索点数: 编码器{encode_num}个，解码器{decode_num}个")
            
            # 创建Dropout性能记录
            dropout_performance = []
            
            stage_results = []
            stage_best_snr = -float('inf')
            stage_best_encode_dropout = encode_dropouts[0]
            stage_best_decode_dropout = decode_dropouts[0]
            
            # 先优化编码器dropout率
            print(f"\n--- 编码器Dropout优化 ---")
            for i, encode_dropout in enumerate(encode_dropouts):
                hyperparams = {'encode_dropout_rate': encode_dropout}
                config = self.generate_config(stage, hyperparams)
                
                # 验证配置完整性
                if 'loss_tactic' not in config:
                    raise ValueError(f"配置中缺少损失函数类型: {config}")
                if 'initial_lr' not in config:
                    raise ValueError(f"配置中缺少初始学习率: {config}")
                
                print(f"\n编码器Dropout实验 {i+1}/{len(encode_dropouts)}")
                print(f"当前编码器Dropout率: {encode_dropout:.3f}")
                print(f"使用的损失函数: {config['loss_tactic']}")
                
                self.experiment_id += 1
                inherited_result = self._maybe_inherit_previous_stage_result(stage, config, hyperparams)
                if inherited_result is not None:
                    result = inherited_result
                else:
                    result = self.run_experiment(config, self.experiment_id)
                
                # 记录结果
                result['hyperparams'] = hyperparams
                stage_results.append(result)
                
                # 记录Dropout性能
                dropout_performance.append({
                    'dropout_type': 'encode',
                    'dropout_value': encode_dropout,
                    'snr': result['avg_snr'],
                    'training_time': result['training_time'],
                    'experiment_id': result['experiment_id'],
                    'model_params': result['model_stats']['params'],
                    'model_flops': result['model_stats']['flops'],
                    'model_memory_gb': result['model_stats']['memory']
                })
                
                # 更新阶段最佳结果
                if result['avg_snr'] > stage_best_snr:
                    stage_best_snr = result['avg_snr']
                    stage_best_encode_dropout = encode_dropout
                
                # 更新全局最佳结果
                if result['avg_snr'] > self.best_snr:
                    self.best_snr = result['avg_snr']
                    self.best_config = deepcopy(config)
                    self.best_config['initial_lr'] = inherited_lr
                
                print(f"实验结果 - 编码器Dropout: {encode_dropout:.3f}, SNR: {result['avg_snr']:.4f}, 训练时间: {result['training_time']:.2f}秒")
            
            # 再优化解码器dropout率
            print(f"\n--- 解码器Dropout优化 ---")
            for i, decode_dropout in enumerate(decode_dropouts):
                hyperparams = {'decode_dropout_rate': decode_dropout}
                config = self.generate_config(stage, hyperparams)
                
                # 验证配置完整性
                if 'loss_tactic' not in config:
                    raise ValueError(f"配置中缺少损失函数类型: {config}")
                if 'initial_lr' not in config:
                    raise ValueError(f"配置中缺少初始学习率: {config}")
                
                print(f"\n解码器Dropout实验 {i+1}/{len(decode_dropouts)}")
                print(f"当前解码器Dropout率: {decode_dropout:.3f}")
                print(f"使用的损失函数: {config['loss_tactic']}")
                
                self.experiment_id += 1
                inherited_result = self._maybe_inherit_previous_stage_result(stage, config, hyperparams)
                if inherited_result is not None:
                    result = inherited_result
                else:
                    result = self.run_experiment(config, self.experiment_id)
                
                # 记录结果
                result['hyperparams'] = hyperparams
                stage_results.append(result)
                
                # 记录Dropout性能
                dropout_performance.append({
                    'dropout_type': 'decode',
                    'dropout_value': decode_dropout,
                    'snr': result['avg_snr'],
                    'training_time': result['training_time'],
                    'experiment_id': result['experiment_id'],
                    'model_params': result['model_stats']['params'],
                    'model_flops': result['model_stats']['flops'],
                    'model_memory_gb': result['model_stats']['memory']
                })
                
                # 更新阶段最佳结果
                if result['avg_snr'] > stage_best_snr:
                    stage_best_snr = result['avg_snr']
                    stage_best_decode_dropout = decode_dropout
                
                # 更新全局最佳结果
                if result['avg_snr'] > self.best_snr:
                    self.best_snr = result['avg_snr']
                    self.best_config = deepcopy(config)
                    self.best_config['initial_lr'] = inherited_lr
                
                print(f"实验结果 - 解码器Dropout: {decode_dropout:.3f}, SNR: {result['avg_snr']:.4f}, 训练时间: {result['training_time']:.2f}秒")
            
            # 确保阶段曲线包含上一阶段最佳点（作为编码器/解码器两个维度的锚点）
            if self.previous_stage_anchor is not None:
                anchor_cfg = self.previous_stage_anchor['config']
                anchor_result = self.previous_stage_anchor['result']
                anchor_encode = float(anchor_cfg.get('encode_dropout_rate', 0.1))
                anchor_decode = float(anchor_cfg.get('decode_dropout_rate', 0.1))
                has_encode_anchor = any(
                    p['dropout_type'] == 'encode' and abs(float(p['dropout_value']) - anchor_encode) < 1e-12
                    for p in dropout_performance
                )
                has_decode_anchor = any(
                    p['dropout_type'] == 'decode' and abs(float(p['dropout_value']) - anchor_decode) < 1e-12
                    for p in dropout_performance
                )
                if not has_encode_anchor:
                    dropout_performance.append({
                        'dropout_type': 'encode',
                        'dropout_value': anchor_encode,
                        'snr': float(anchor_result.get('avg_snr', self.best_snr)),
                        'training_time': float(anchor_result.get('training_time', 0.0)),
                        'experiment_id': -1,
                        'model_params': int(anchor_result.get('model_stats', {}).get('params', 0)),
                        'model_flops': float(anchor_result.get('model_stats', {}).get('flops', 0.0)),
                        'model_memory_gb': float(anchor_result.get('model_stats', {}).get('memory', 0.0)),
                        'inherited_from_stage': self.previous_stage_anchor['stage'],
                        'is_stage_anchor': True
                    })
                if not has_decode_anchor:
                    dropout_performance.append({
                        'dropout_type': 'decode',
                        'dropout_value': anchor_decode,
                        'snr': float(anchor_result.get('avg_snr', self.best_snr)),
                        'training_time': float(anchor_result.get('training_time', 0.0)),
                        'experiment_id': -1,
                        'model_params': int(anchor_result.get('model_stats', {}).get('params', 0)),
                        'model_flops': float(anchor_result.get('model_stats', {}).get('flops', 0.0)),
                        'model_memory_gb': float(anchor_result.get('model_stats', {}).get('memory', 0.0)),
                        'inherited_from_stage': self.previous_stage_anchor['stage'],
                        'is_stage_anchor': True
                    })

            # 记录阶段结果
            self._ensure_stage_anchor_point(stage, stage_results)
            self.stage_results[stage] = stage_results
            
            # 获取当前阶段最佳实验
            best_result = max(stage_results, key=lambda x: x['avg_snr'])
            
            # 保存Dropout性能数据并获取最佳Dropout值
            best_encode, best_decode = self._save_dropout_performance(dropout_performance)
            
            # 使用最佳Dropout值更新配置
            if best_encode and best_decode:
                # 创建一个包含最佳Dropout值的新配置
                best_config = deepcopy(self.best_config)
                best_config['encode_dropout_rate'] = float(best_encode['dropout_value'])
                best_config['decode_dropout_rate'] = float(best_decode['dropout_value'])
                
                # 验证配置是否与分析结果一致
                print(f"\n=== 验证配置更新 ===")
                print(f"更新后的编码器Dropout率: {best_config['encode_dropout_rate']:.3f}")
                print(f"更新后的解码器Dropout率: {best_config['decode_dropout_rate']:.3f}")
                print(f"与分析结果一致: 编码器={best_encode['dropout_value']:.3f}, 解码器={best_decode['dropout_value']:.3f}")
                
                # 更新最佳配置
                self.best_config = best_config
                
                # 创建最佳模型并保存
                best_model = self.create_model(best_config)
                
                # 加载最佳模型权重（如果存在）
                if hasattr(best_result, 'best_model_state'):
                    best_model.load_state_dict(best_result.best_model_state)
                
                # 保存阶段最佳模型
                self.model_manager.save_stage_model(
                    best_model, 
                    stage, 
                    best_config, 
                    {'avg_snr': best_result['avg_snr'], 
                     'train_time': best_result.get('train_time', 0)},
                    best_result['experiment_id']
                )
                
                # 打印确认信息
                print(f"已使用分析结果中的最佳Dropout值更新配置！")
                print(f"编码器Dropout率: {best_config['encode_dropout_rate']:.3f} (SNR: {best_encode['snr']:.4f})")
                print(f"解码器Dropout率: {best_config['decode_dropout_rate']:.3f} (SNR: {best_decode['snr']:.4f})")
                print(f"阶段 {stage} 最佳模型已保存至: {self.model_manager.get_stage_model_path(stage)}")
            
            # 打印阶段总结
            print(f"\n=== 阶段 {stage} 总结 ===")
            print(f"最佳编码器Dropout率: {self.best_config.get('encode_dropout_rate', 'N/A')}")
            print(f"最佳解码器Dropout率: {self.best_config.get('decode_dropout_rate', 'N/A')}")
            print(f"最佳SNR: {stage_best_snr:.4f}")
            
            # Dropout优化效果分析
            print(f"\n=== Dropout优化分析 ===")
            print(f"编码器Dropout范围: {encode_dropouts[0]:.2f} - {encode_dropouts[-1]:.2f}")
            print(f"解码器Dropout范围: {decode_dropouts[0]:.2f} - {decode_dropouts[-1]:.2f}")
            
            # 分别分析编码器和解码器的Dropout效果
            encode_results = [p for p in dropout_performance if p['dropout_type'] == 'encode']
            decode_results = [p for p in dropout_performance if p['dropout_type'] == 'decode']
            
            if encode_results:
                encode_snr_values = [r['snr'] for r in encode_results]
                max_encode_idx = np.argmax(encode_snr_values)
                min_encode_idx = np.argmin(encode_snr_values)
                
                print(f"\n编码器Dropout分析:")
                print(f"最高SNR: {max(encode_snr_values):.4f} (Dropout率: {encode_results[max_encode_idx]['dropout_value']:.3f})")
                print(f"最低SNR: {min(encode_snr_values):.4f} (Dropout率: {encode_results[min_encode_idx]['dropout_value']:.3f})")
                print(f"SNR标准差: {np.std(encode_snr_values):.4f}")
            
            if decode_results:
                decode_snr_values = [r['snr'] for r in decode_results]
                max_decode_idx = np.argmax(decode_snr_values)
                min_decode_idx = np.argmin(decode_snr_values)
                
                print(f"\n解码器Dropout分析:")
                print(f"最高SNR: {max(decode_snr_values):.4f} (Dropout率: {decode_results[max_decode_idx]['dropout_value']:.3f})")
                print(f"最低SNR: {min(decode_snr_values):.4f} (Dropout率: {decode_results[min_decode_idx]['dropout_value']:.3f})")
                print(f"SNR标准差: {np.std(decode_snr_values):.4f}")
            
            # 创建Dropout-性能关系图
            self._plot_dropout_performance(encode_results, decode_results, 
                                         self.best_config.get('encode_dropout_rate', 0.1), 
                                         self.best_config.get('decode_dropout_rate', 0.1))

        elif stage == self.STAGE_LEARNING_RATE:  # 学习率优化阶段
            if not hasattr(self, 'best_config') or self.best_config is None:
                raise ValueError("错误：没有找到阶段2的结果，请先运行阶段2（Dropout比例优化）")

            base_lr = self.best_config.get('initial_lr', 0.01)

            print(f"\n=== 阶段3参数继承确认 ===")
            print(f"继承的最佳损失函数: {self.best_config['loss_tactic']}")
            print(f"继承的编码器Dropout: {self.best_config.get('encode_dropout_rate', 0.1)}")
            print(f"继承的解码器Dropout: {self.best_config.get('decode_dropout_rate', 0.1)}")
            print(f"继承的基准学习率: {base_lr}")
            print(f"继承的最佳SNR: {self.best_snr:.4f}")

            lr_values = [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]

            print(f"\n=== 开始学习率优化 ===")
            print(f"使用指定的学习率序列: {lr_values}")
            print(f"搜索点数: {len(lr_values)}")

            lr_performance = []
            stage_results = []
            stage_best_snr = -float('inf')
            stage_best_lr = base_lr

            for i, lr in enumerate(lr_values):
                hyperparams = {'learning_rate': lr}
                config = self.generate_config(stage, hyperparams)

                if 'loss_tactic' not in config:
                    raise ValueError(f"配置中缺少损失函数类型: {config}")
                if 'initial_lr' not in config:
                    raise ValueError(f"配置中缺少初始学习率: {config}")

                print(f"\n--- 学习率实验 {i+1}/{len(lr_values)} ---")
                print(f"当前学习率: {lr:.6e}")
                print(f"使用的损失函数: {config['loss_tactic']}")

                self.experiment_id += 1
                inherited_result = self._maybe_inherit_previous_stage_result(stage, config, hyperparams)
                if inherited_result is not None:
                    result = inherited_result
                else:
                    result = self.run_experiment(config, self.experiment_id)

                result['hyperparams'] = hyperparams
                stage_results.append(result)

                lr_performance.append({
                    'learning_rate': lr,
                    'snr': result['avg_snr'],
                    'training_time': result['training_time'],
                    'experiment_id': result['experiment_id'],
                    'is_inherited_result': bool(result.get('is_inherited_result', False)),
                    'is_stage_anchor': bool(result.get('is_stage_anchor', False))
                })

                if result['avg_snr'] > stage_best_snr:
                    stage_best_snr = result['avg_snr']
                    stage_best_lr = lr

                if result['avg_snr'] > self.best_snr:
                    self.best_snr = result['avg_snr']
                    self.best_config = deepcopy(config)
                    self.best_config['best_lr'] = lr
                    self.best_config['initial_lr'] = lr

                print(f"实验结果 - 学习率: {lr:.6e}, SNR: {result['avg_snr']:.4f}, 训练时间: {result['training_time']:.2f}秒")

            self._ensure_stage_anchor_point(stage, stage_results)
            self.stage_results[stage] = stage_results

            self._save_lr_performance(lr_performance)

            print(f"\n=== 阶段 {stage} 总结 ===")
            print(f"最佳学习率: {stage_best_lr:.6e}")
            print(f"最佳SNR: {stage_best_snr:.4f}")

            print(f"\n=== 学习率优化分析 ===")
            print(f"学习率范围: {lr_values[0]:.2e} - {lr_values[-1]:.2e}")
            print(f"最佳学习率: {stage_best_lr:.6e}")

            if self.STAGE_DROPOUT in self.stage_results and len(self.stage_results[self.STAGE_DROPOUT]) > 0:
                initial_snr = max(self.stage_results[self.STAGE_DROPOUT], key=lambda x: x['avg_snr'])['avg_snr']
                print(f"优化后SNR提升: {stage_best_snr - initial_snr:.4f}")
            else:
                print("无法获取上一阶段结果，跳过SNR提升比较")

            snr_values = [result['avg_snr'] for result in stage_results]
            max_snr_idx = np.argmax(snr_values)
            min_snr_idx = np.argmin(snr_values)

            print(f"最高SNR: {max(snr_values):.4f} (学习率: {lr_values[max_snr_idx]:.6e})")
            print(f"最低SNR: {min(snr_values):.4f} (学习率: {lr_values[min_snr_idx]:.6e})")
            print(f"SNR标准差: {np.std(snr_values):.4f}")

            if max_snr_idx == 0:
                print(f"注意：最佳学习率在搜索范围下限，建议进一步测试更低的学习率")
            elif max_snr_idx == len(lr_values) - 1:
                print(f"注意：最佳学习率在搜索范围上限，建议进一步测试更高的学习率")

            best_result = max(stage_results, key=lambda x: x['avg_snr'])

            best_config = self.generate_config(stage, {'learning_rate': stage_best_lr})
            best_model = self.create_model(best_config)

            if hasattr(best_result, 'best_model_state'):
                best_model.load_state_dict(best_result.best_model_state)

            self.model_manager.save_stage_model(
                best_model,
                stage,
                best_config,
                {'avg_snr': best_result['avg_snr'],
                 'train_time': best_result.get('train_time', 0)},
                best_result['experiment_id']
            )

            self._plot_learning_rate_performance(lr_values, snr_values, stage_best_lr)

            print(f"阶段 {stage} 最佳模型已保存至: {self.model_manager.get_stage_model_path(stage)}")

        elif stage == self.STAGE_MODULE_ABLATION:  # 网络模块消融实验阶段
            return self._run_module_ablation_stage(stage)

        elif False:  # 已移除的网络深度优化阶段
            depths = self.search_space['network_depth']['values']

            # 创建初始模型并捕获训练前状态（使用第一个深度）
            initial_config = self.generate_config(stage, {'network_depth': depths[0]})
            initial_model = self.create_model(initial_config)

            # 确保原始模型已备份（用于后续恢复）
            self.stage_backup_manager.ensure_original_model_backup(stage, initial_model, initial_config)

            # 捕获训练前网络结构（depth=1的初始结构）
            print(f"\n=== 捕获训练前网络结构（深度={depths[0]}） ===")
            self.visualization_manager.capture_model_before_training(
                initial_model, stage, initial_config
            )

            stage_results = []

            # 为每个深度保存网络结构图
            depth_models = {}

            for depth in depths:
                hyperparams = {'network_depth': depth}
                config = self.generate_config(stage, hyperparams)

                # 为每个深度创建独立的可视化
                depth_model = self.create_model(config)
                depth_models[depth] = depth_model

                # 保存该深度的网络结构图
                stage_dir = os.path.join(self.OUTPUT_DIR, f"stage_{stage}")
                os.makedirs(stage_dir, exist_ok=True)
                depth_structure_path = os.path.join(stage_dir, f"network_depth_{depth}_structure.png")

                # 使用可视化管理器保存网络结构
                self.visualization_manager.visualizer.visualize_network_architecture(
                    depth_model, stage, f"网络深度{depth}", f"depth_{depth}_structure.png"
                )

                print(f"网络深度 {depth} 的结构图已保存到: {depth_structure_path}")

                # 运行实验，传入已创建的深度模型
                self.experiment_id += 1
                inherited_result = self._maybe_inherit_previous_stage_result(stage, config, hyperparams)
                if inherited_result is not None:
                    result = inherited_result
                else:
                    result = self.run_experiment(config, self.experiment_id, model=depth_model)

                # 记录结果
                result['hyperparams'] = hyperparams
                result['network_depth'] = depth
                stage_results.append(result)

                # 更新最佳结果
                if result['avg_snr'] > self.best_snr:
                    self.best_snr = result['avg_snr']
                    self.best_config = deepcopy(config)

                # 清理模型以释放显存
                del depth_model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

            # 记录阶段结果
            self._ensure_stage_anchor_point(stage, stage_results)
            self.stage_results[stage] = stage_results

            # 获取当前阶段最佳实验
            best_result = max(stage_results, key=lambda x: x['avg_snr'])
            best_depth = best_result['hyperparams']['network_depth']

            print(f"\n=== 最佳网络深度: {best_depth} ===")

            # 创建最佳模型并保存
            best_config = self.generate_config(stage, best_result['hyperparams'])
            best_model = self.create_model(best_config)

            # 加载最佳模型权重（如果存在）
            if hasattr(best_result, 'best_model_state'):
                best_model.load_state_dict(best_result.best_model_state)

            # 保存阶段最佳模型
            self.model_manager.save_stage_model(
                best_model,
                stage,
                best_config,
                {'avg_snr': best_result['avg_snr'],
                 'train_time': best_result.get('train_time', 0)},
                best_result['experiment_id']
            )

            # 捕获训练后网络结构（最佳深度）
            print(f"=== 捕获训练后网络结构（最佳深度={best_depth}） ===")
            self.visualization_manager.capture_model_after_training(
                best_model, stage, best_config
            )

            # 打印阶段总结
            print(f"\n阶段 {stage} 总结:")
            print(f"最佳网络深度: {self.best_config.get('network_depth', 'N/A')}")
            print(f"最佳SNR: {self.best_snr:.4f}")
            print(f"阶段 {stage} 最佳模型已保存至: {self.model_manager.get_stage_model_path(stage)}")
            print(f"阶段 {stage} 网络结构可视化图已保存")
            print(f"- 训练前结构图: stage_{stage}/before_training.png (深度={depths[0]})")
            print(f"- 训练后结构图: stage_{stage}/after_training.png (深度={best_depth})")
            print(f"- 各深度结构图: stage_{stage}/depth_{{depth}}_structure.png (深度={', '.join(map(str, depths))})")

            # 旧的深度分析图与报告逻辑已移除，阶段4仅保留结构文本输出
        
        elif False:  # 已移除的通道数优化阶段
            multipliers = self.search_space['channel_multiplier']['values']
            
            # 创建初始模型并捕获训练前状态
            initial_config = self.generate_config(stage, {'channel_multiplier': multipliers[0]})
            initial_model = self.create_model(initial_config)
            
            # 确保原始模型已备份（用于后续恢复）
            self.stage_backup_manager.ensure_original_model_backup(stage, initial_model, initial_config)
            
            # 捕获训练前网络结构
            self.visualization_manager.capture_model_before_training(
                initial_model, stage, initial_config
            )
            
            stage_results = []
            
            for multiplier in multipliers:
                hyperparams = {'channel_multiplier': multiplier}
                config = self.generate_config(stage, hyperparams)
                
                # 为每个乘数创建独立的模型
                channel_model = self.create_model(config)
                
                # 运行实验，传入已创建的通道模型
                self.experiment_id += 1
                inherited_result = self._maybe_inherit_previous_stage_result(stage, config, hyperparams)
                if inherited_result is not None:
                    result = inherited_result
                else:
                    result = self.run_experiment(config, self.experiment_id, model=channel_model)
                
                # 记录结果
                result['hyperparams'] = hyperparams
                stage_results.append(result)
                
                # 更新最佳结果
                if result['avg_snr'] > self.best_snr:
                    self.best_snr = result['avg_snr']
                    self.best_config = deepcopy(config)
            
            # 记录阶段结果
            self._ensure_stage_anchor_point(stage, stage_results)
            self.stage_results[stage] = stage_results
            
            # 获取当前阶段最佳实验
            best_result = max(stage_results, key=lambda x: x['avg_snr'])
            
            # 创建最佳模型并保存
            best_config = self.generate_config(stage, best_result['hyperparams'])
            best_model = self.create_model(best_config)
            
            # 加载最佳模型权重（如果存在）
            if hasattr(best_result, 'best_model_state'):
                best_model.load_state_dict(best_result.best_model_state)
            
            # 保存阶段最佳模型
            self.model_manager.save_stage_model(
                best_model, 
                stage, 
                best_config, 
                {'avg_snr': best_result['avg_snr'], 
                 'train_time': best_result.get('train_time', 0)},
                best_result['experiment_id']
            )
            
            # 捕获训练后网络结构并生成比较图
            self.visualization_manager.capture_model_after_training(
                best_model, stage, best_config
            )
            
            # 打印阶段总结
            print(f"\n阶段 {stage} 总结:")
            print(f"最佳通道乘数: {self.best_config['channel_multiplier']}")
            print(f"最佳SNR: {self.best_snr:.4f}")
            print(f"阶段 {stage} 最佳模型已保存至: {self.model_manager.get_stage_model_path(stage)}")
            print(f"阶段 {stage} 网络结构可视化图已保存")
        
        # 保存阶段结果
        self.save_stage_results(stage)
        
        # 保存当前最佳配置
        self.save_best_config(stage)
    
    def save_stage_results(self, stage):
        """保存阶段结果到文件"""
        stage_dir = os.path.join(self.OUTPUT_DIR, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        
        # 保存结果为CSV
        results_df = pd.DataFrame()
        
        for result in self.stage_results[stage]:
            row = {
                'experiment_id': result['experiment_id'],
                'avg_snr': result['avg_snr'],
                'avg_prediction_time': result['avg_prediction_time'],
                'training_time': result['training_time'],
                'is_inherited_result': bool(result.get('is_inherited_result', False)),
                'is_stage_anchor': bool(result.get('is_stage_anchor', False)),
                'inherited_from_stage': result.get('inherited_from_stage', None)
            }
            
            # 添加模型统计信息
            if 'model_stats' in result:
                row['model_params'] = result['model_stats']['params']
                row['model_flops'] = result['model_stats']['flops']
                row['model_memory_gb'] = result['model_stats']['memory']
                row['model_params_readable'] = result['model_stats']['params_readable']
                row['model_flops_readable'] = result['model_stats']['flops_readable']
                row['model_memory_readable'] = result['model_stats']['memory_readable']
            
            # 添加超参数
            for param, value in result['hyperparams'].items():
                row[param] = value
            
            results_df = pd.concat([results_df, pd.DataFrame([row])], ignore_index=True)
        
        # 按SNR排序
        results_df = results_df.sort_values('avg_snr', ascending=False)
        
        # 保存CSV
        csv_path = os.path.join(stage_dir, f"stage_{stage}_results.csv")
        try:
            results_df.to_csv(csv_path, index=False)
            print(f"阶段 {stage} 结果已保存到 {csv_path}")
        except PermissionError:
            # 尝试使用替代文件名
            alt_csv_path = os.path.join(stage_dir, f"stage_{stage}_results_{int(time.time())}.csv")
            results_df.to_csv(alt_csv_path, index=False)
            print(f"阶段 {stage} 结果已保存到 {alt_csv_path} (由于权限问题使用替代文件名)")
        except Exception as e:
            print(f"保存CSV文件失败: {str(e)}")
        
        # 保存详细结果为JSON
        json_path = os.path.join(stage_dir, f"stage_{stage}_detailed_results.json")
        try:
            with open(json_path, 'w') as f:
                # 移除不能序列化的config对象
                serializable_results = []
                for result in self.stage_results[stage]:
                    serializable_result = {
                        'experiment_id': result['experiment_id'],
                        'hyperparams': result['hyperparams'],
                        'avg_snr': result['avg_snr'],
                        'training_time': result['training_time'],
                        'avg_prediction_time': result.get('avg_prediction_time', 0.0),
                        'is_inherited_result': bool(result.get('is_inherited_result', False)),
                        'is_stage_anchor': bool(result.get('is_stage_anchor', False)),
                        'inherited_from_stage': result.get('inherited_from_stage', None),
                        'train_losses': [float(l) for l in result['train_losses']],
                        'val_losses': [float(l) for l in result['val_losses']]
                    }
                    
                    # 添加模型统计信息（如果存在）
                    if 'model_stats' in result:
                        serializable_result['model_stats'] = {
                            'params': int(result['model_stats']['params']),
                            'trainable_params': int(result['model_stats'].get('trainable_params', 0)),
                            'flops': float(result['model_stats']['flops']),
                            'memory': float(result['model_stats']['memory']),
                            'params_readable': str(result['model_stats']['params_readable']),
                            'flops_readable': str(result['model_stats']['flops_readable']),
                            'memory_readable': str(result['model_stats']['memory_readable'])
                        }
                    
                    serializable_results.append(serializable_result)
                
                json.dump(serializable_results, f, indent=4)
            print(f"阶段 {stage} 详细结果已保存到 {json_path}")
        except PermissionError:
            # 尝试使用替代文件名
            alt_json_path = os.path.join(stage_dir, f"stage_{stage}_detailed_results_{int(time.time())}.json")
            with open(alt_json_path, 'w') as f:
                # 移除不能序列化的config对象
                serializable_results = []
                for result in self.stage_results[stage]:
                    serializable_result = {
                        'experiment_id': result['experiment_id'],
                        'hyperparams': result['hyperparams'],
                        'avg_snr': result['avg_snr'],
                        'training_time': result['training_time'],
                        'train_losses': [float(l) for l in result['train_losses']],
                        'val_losses': [float(l) for l in result['val_losses']]
                    }
                    
                    # 添加模型统计信息（如果存在）
                    if 'model_stats' in result:
                        serializable_result['model_stats'] = {
                            'params': int(result['model_stats']['params']),
                            'trainable_params': int(result['model_stats'].get('trainable_params', 0)),
                            'flops': float(result['model_stats']['flops']),
                            'memory': float(result['model_stats']['memory']),
                            'params_readable': str(result['model_stats']['params_readable']),
                            'flops_readable': str(result['model_stats']['flops_readable']),
                            'memory_readable': str(result['model_stats']['memory_readable'])
                        }
                    
                    serializable_results.append(serializable_result)
                
                json.dump(serializable_results, f, indent=4)
            print(f"阶段 {stage} 详细结果已保存到 {alt_json_path} (由于权限问题使用替代文件名)")
        except Exception as e:
            print(f"保存JSON文件失败: {str(e)}")
        
        # 绘制损失曲线和SNR对比
        self.plot_stage_results(stage, stage_dir)
        
        # 对于阶段3，生成Dropout统计报告
        if stage == self.STAGE_DROPOUT:
            self._generate_dropout_summary_report(stage_dir)
        
        print(f"阶段 {stage} 结果已保存到 {stage_dir}")
    
    def _generate_dropout_summary_report(self, stage_dir):
        """生成Dropout优化阶段的汇总报告"""
        # 读取Dropout性能数据
        csv_path = os.path.join(stage_dir, "dropout_performance.csv")
        if not os.path.exists(csv_path):
            return
            
        try:
            import pandas as pd
            df = pd.read_csv(csv_path)
            
            # 分别分析编码器和解码器的Dropout性能
            encode_results = df[df['dropout_type'] == 'encode']
            decode_results = df[df['dropout_type'] == 'decode']
            
            # 生成汇总报告
            summary_path = os.path.join(stage_dir, "dropout_summary.txt")
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("Dropout优化汇总报告\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                # 编码器Dropout分析
                if not encode_results.empty:
                    f.write("编码器Dropout分析:\n")
                    f.write("-" * 30 + "\n")
                    best_encode = encode_results.loc[encode_results['snr'].idxmax()]
                    worst_encode = encode_results.loc[encode_results['snr'].idxmin()]
                    
                    f.write(f"最佳编码器Dropout率: {best_encode['dropout_value']:.3f} (SNR: {best_encode['snr']:.4f})\n")
                    f.write(f"最差编码器Dropout率: {worst_encode['dropout_value']:.3f} (SNR: {worst_encode['snr']:.4f})\n")
                    f.write(f"编码器Dropout SNR范围: {worst_encode['snr']:.4f} - {best_encode['snr']:.4f}\n")
                    f.write(f"编码器Dropout SNR标准差: {encode_results['snr'].std():.4f}\n\n")
                
                # 解码器Dropout分析
                if not decode_results.empty:
                    f.write("解码器Dropout分析:\n")
                    f.write("-" * 30 + "\n")
                    best_decode = decode_results.loc[decode_results['snr'].idxmax()]
                    worst_decode = decode_results.loc[decode_results['snr'].idxmin()]
                    
                    f.write(f"最佳解码器Dropout率: {best_decode['dropout_value']:.3f} (SNR: {best_decode['snr']:.4f})\n")
                    f.write(f"最差解码器Dropout率: {worst_decode['dropout_value']:.3f} (SNR: {worst_decode['snr']:.4f})\n")
                    f.write(f"解码器Dropout SNR范围: {worst_decode['snr']:.4f} - {best_decode['snr']:.4f}\n")
                    f.write(f"解码器Dropout SNR标准差: {decode_results['snr'].std():.4f}\n\n")
                
                # 模型复杂度分析
                f.write("模型复杂度分析:\n")
                f.write("-" * 30 + "\n")
                if 'model_params' in df.columns:
                    all_params = df['model_params'].unique()
                    if len(all_params) > 0:
                        f.write(f"模型参数量: {all_params[0]:,}\n")
                if 'model_flops' in df.columns:
                    all_flops = df['model_flops'].unique()
                    if len(all_flops) > 0:
                        if all_flops[0] >= 1e12:
                            flops_readable = f"{all_flops[0]/1e12:.2f}T"
                        elif all_flops[0] >= 1e9:
                            flops_readable = f"{all_flops[0]/1e9:.2f}G"
                        elif all_flops[0] >= 1e6:
                            flops_readable = f"{all_flops[0]/1e6:.2f}M"
                        else:
                            flops_readable = f"{all_flops[0]}"
                        f.write(f"模型计算量: {flops_readable} FLOPs\n")
                if 'model_memory_gb' in df.columns:
                    all_memory = df['model_memory_gb'].unique()
                    if len(all_memory) > 0:
                        f.write(f"模型显存占用: {all_memory[0]:.2f} GB\n\n")
                
                # 训练时间分析
                f.write("训练时间分析:\n")
                f.write("-" * 30 + "\n")
                avg_training_time = df['training_time'].mean()
                min_training_time = df['training_time'].min()
                max_training_time = df['training_time'].max()
                
                f.write(f"平均训练时间: {avg_training_time:.2f}秒\n")
                f.write(f"最短训练时间: {min_training_time:.2f}秒\n")
                f.write(f"最长训练时间: {max_training_time:.2f}秒\n\n")
                
                # 建议
                f.write("优化建议:\n")
                f.write("-" * 30 + "\n")
                
                # 分析最佳Dropout率的位置
                if not encode_results.empty:
                    encode_values = encode_results['dropout_value'].tolist()
                    best_encode_rate = best_encode['dropout_value']
                    if best_encode_rate == min(encode_values):
                        f.write("- 最佳编码器Dropout率在搜索范围下限，建议尝试更低的Dropout率\n")
                    elif best_encode_rate == max(encode_values):
                        f.write("- 最佳编码器Dropout率在搜索范围上限，建议尝试更高的Dropout率\n")
                    else:
                        f.write("- 最佳编码器Dropout率在搜索范围内，当前设置较为合理\n")
                
                if not decode_results.empty:
                    decode_values = decode_results['dropout_value'].tolist()
                    best_decode_rate = best_decode['dropout_value']
                    if best_decode_rate == min(decode_values):
                        f.write("- 最佳解码器Dropout率在搜索范围下限，建议尝试更低的Dropout率\n")
                    elif best_decode_rate == max(decode_values):
                        f.write("- 最佳解码器Dropout率在搜索范围上限，建议尝试更高的Dropout率\n")
                    else:
                        f.write("- 最佳解码器Dropout率在搜索范围内，当前设置较为合理\n")
                
                # 分析Dropout对性能的影响
                if not encode_results.empty and encode_results['snr'].std() > 0.5:
                    f.write("- 编码器Dropout对模型性能影响显著，需要仔细选择\n")
                elif not encode_results.empty:
                    f.write("- 编码器Dropout对模型性能影响相对温和\n")
                
                if not decode_results.empty and decode_results['snr'].std() > 0.5:
                    f.write("- 解码器Dropout对模型性能影响显著，需要仔细选择\n")
                elif not decode_results.empty:
                    f.write("- 解码器Dropout对模型性能影响相对温和\n")
            
            print(f"Dropout优化汇总报告已保存到: {summary_path}")
            
        except Exception as e:
            print(f"生成Dropout汇总报告时出错: {e}")
    
    def save_best_config(self, stage=None):
        """保存当前最佳配置
        
        Args:
            stage (int, optional): 当前阶段号。如果提供，会在阶段专属目录中额外保存配置
        """
        config_path = os.path.join(self.OUTPUT_DIR, "best_config.json")
        
        # 创建可序列化的配置副本，避免修改原始配置
        serializable_config = {}
        for key, value in self.best_config.items():
            if isinstance(value, str) and '\\\\' in value:
                # 转换Windows路径
                serializable_config[key] = value.replace('\\\\', '\\')
            else:
                serializable_config[key] = value
        
        # 对于阶段2，尝试从学习率分析文件中读取最佳学习率
        best_lr_from_analysis = self._get_best_lr_from_analysis()
        
        # 确保最佳学习率被正确保存
        if best_lr_from_analysis is not None:
            print(f"从学习率分析文件中读取最佳学习率: {best_lr_from_analysis}")
            serializable_config['best_lr'] = best_lr_from_analysis
        elif 'best_lr' in self.best_config:
            print(f"使用当前配置中的最佳学习率: {self.best_config['best_lr']}")
            serializable_config['best_lr'] = self.best_config['best_lr']
        elif 'initial_lr' in self.best_config:
            # 如果没有best_lr但有initial_lr，则使用initial_lr作为best_lr
            serializable_config['best_lr'] = self.best_config['initial_lr']
            print(f"使用initial_lr作为best_lr: {self.best_config['initial_lr']}")
        
        # 确保initial_lr保持不变
        if 'initial_lr' in self.best_config:
            print(f"保持初始学习率不变: {self.best_config['initial_lr']}")
            serializable_config['initial_lr'] = self.best_config['initial_lr']
        
        # 读取现有的总配置文件（如果存在），用于合并历史阶段配置
        existing_config = {}
        existing_current_config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    existing_data = json.load(f)
                    # 保持现有的历史阶段配置
                    if 'stages_config' in existing_data:
                        existing_config = existing_data['stages_config']
                    # 保持现有的当前配置
                    if 'current_config' in existing_data:
                        existing_current_config = existing_data['current_config']
            except Exception as e:
                print(f"读取现有配置文件失败: {e}")
        
        # 如果提供了阶段参数，保存阶段专属配置
        if stage is not None:
            stage_dir = os.path.join(self.OUTPUT_DIR, f"stage_{stage}")
            os.makedirs(stage_dir, exist_ok=True)
            
            # 保存阶段专属配置文件
            stage_config_path = os.path.join(stage_dir, f"stage_{stage}_best_config.json")
            
            # 对于阶段4，确保模块消融标记被正确保存
            if stage == self.STAGE_MODULE_ABLATION and 'module_ablation_flags' not in serializable_config:
                if hasattr(self, 'stage_results') and stage in self.stage_results:
                    stage_results = self.stage_results[stage]
                    if stage_results:
                        best_experiment = max(stage_results, key=lambda x: x.get('avg_snr', 0))
                        if 'module_ablation_flags' in best_experiment:
                            serializable_config['module_ablation_flags'] = best_experiment['module_ablation_flags']
                            print(f"从阶段结果中恢复模块消融标记: {serializable_config['module_ablation_flags']}")
            
            # 创建阶段配置数据
            stage_config_data = {
                'stage': stage,
                'best_config': serializable_config,
                'best_snr': float(self.best_snr),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            try:
                with open(stage_config_path, 'w') as f:
                    json.dump(stage_config_data, f, indent=4)
                print(f"阶段 {stage} 最佳配置已保存到 {stage_config_path}")
            except Exception as e:
                print(f"保存阶段配置文件失败: {e}")
            
            # 将当前阶段配置添加到历史配置中
            existing_config[f"stage_{stage}"] = {
                'best_config': serializable_config,
                'best_snr': float(self.best_snr),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
        
        # 合并当前配置与现有配置，确保历史参数不丢失
        # 如果有历史配置且当前配置的某些关键字段缺失，从历史中补充
        if existing_current_config and stage != 1:
            # 对于阶段2及以上，确保保留阶段1的最佳损失函数参数
            if 'loss_tactic' not in serializable_config and 'loss_tactic' in existing_current_config:
                serializable_config['loss_tactic'] = existing_current_config['loss_tactic']
                print(f"从历史配置中恢复损失函数: {existing_current_config['loss_tactic']}")
            
            # 保留阶段1的其他损失函数参数
            loss_param_keys = ['huber_ssim_alpha', 'ssim_kernel_size', 'ssim_K1', 'ssim_K2', 'HybridLoss_alpha']
            for key in loss_param_keys:
                if key in existing_current_config and key not in serializable_config:
                    serializable_config[key] = existing_current_config[key]
                    print(f"从历史配置中恢复参数 {key}: {existing_current_config[key]}")
        
        # 保存总配置文件，包含所有历史阶段的最佳配置
        total_config_data = {
            'current_config': serializable_config,
            'current_best_snr': float(self.best_snr),
            'stages_config': existing_config,  # 包含所有历史阶段配置
            'last_updated': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        try:
            with open(config_path, 'w') as f:
                json.dump(total_config_data, f, indent=4)
            print(f"总配置文件已保存到 {config_path}")
        except Exception as e:
            print(f"保存总配置文件失败: {e}")
        
        # 保持原有的输出信息
        if 'best_lr' in serializable_config:
            print(f"最佳学习率 ({serializable_config['best_lr']}) 已保存至配置文件")
        if 'initial_lr' in serializable_config:
            print(f"初始学习率 ({serializable_config['initial_lr']}) 已保存至配置文件")
    
    def _get_best_lr_from_analysis(self):
        """从学习率分析文件中获取最佳学习率"""
        stage2_dir = os.path.join(self.OUTPUT_DIR, f"stage_{self.STAGE_LEARNING_RATE}")
        
        # 首先尝试从CSV文件中读取
        csv_path = os.path.join(stage2_dir, "learning_rate_performance.csv")
        if os.path.exists(csv_path):
            try:
                import pandas as pd
                df = pd.read_csv(csv_path)
                # 找到SNR最高的行
                best_row = df.loc[df['snr'].idxmax()]
                best_lr = best_row['learning_rate']
                print(f"从CSV文件中找到最佳学习率: {best_lr} (SNR: {best_row['snr']})")
                return float(best_lr)
            except Exception as e:
                print(f"从CSV读取最佳学习率失败: {e}")
        
        # 如果CSV文件不可用，尝试从分析报告文件中读取
        report_path = os.path.join(stage2_dir, "learning_rate_analysis.txt")
        if os.path.exists(report_path):
            try:
                with open(report_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                # 查找最佳学习率行
                import re
                match = re.search(r'最佳学习率: (\d+\.?\d*[eE][+-]?\d+)', content)
                if match:
                    best_lr = float(match.group(1))
                    print(f"从分析报告中找到最佳学习率: {best_lr}")
                    return best_lr
                    
            except Exception as e:
                print(f"从分析报告读取最佳学习率失败: {e}")
        
        print("无法从学习率分析文件中获取最佳学习率")
        return None
    
    def plot_stage_results(self, stage, stage_dir):
        """绘制阶段结果"""
        if stage not in self.stage_results or len(self.stage_results[stage]) == 0:
            return
        
        # 按SNR排序结果
        sorted_results = sorted(self.stage_results[stage], key=lambda x: x['avg_snr'], reverse=True)
        
        # 获取前10个结果
        top_results = sorted_results[:min(10, len(sorted_results))]
        
        # 确保字体配置正确
        configure_chinese_font()
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # SNR对比图
        exp_ids = [r['experiment_id'] for r in top_results]
        snrs = [r['avg_snr'] for r in top_results]
        
        ax1.bar(range(len(snrs)), snrs)
        ax1.set_xticks(range(len(snrs)))
        ax1.set_xticklabels([f"#{eid}" for eid in exp_ids], rotation=45)
        ax1.set_ylabel('平均SNR (dB)')
        ax1.set_title(f'阶段 {stage} - Top 10 实验 SNR 对比')
        ax1.grid(True, alpha=0.3)
        
        # 训练/验证损失曲线
        ax2.set_title(f'阶段 {stage} - 最佳实验损失曲线')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.grid(True, alpha=0.3)
        
        # 绘制最佳3个实验的损失曲线
        for i, result in enumerate(sorted_results[:3]):
            # 确保损失曲线不为空
            if len(result.get('train_losses', [])) > 0 and len(result.get('val_losses', [])) > 0:
                epochs = range(1, len(result['train_losses']) + 1)
                ax2.plot(epochs, result['train_losses'], 
                         label=f"实验 #{result['experiment_id']} - 训练损失", alpha=0.7)
                ax2.plot(epochs, result['val_losses'], 
                         label=f"实验 #{result['experiment_id']} - 验证损失", alpha=0.7, linestyle='--')
        
        ax2.legend()
        
        plt.tight_layout()
        
        # 保存图形
        plot_path = os.path.join(stage_dir, f"stage_{stage}_results_plot.png")
        plt.savefig(plot_path, dpi=400, bbox_inches='tight')
        plt.close()
    
    def _plot_learning_rate_performance(self, lr_values, snr_values, best_lr):
        """绘制学习率-性能关系图"""
        # 确保字体配置正确
        configure_chinese_font()
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 学习率-性能曲线
        ax1.semilogx(lr_values, snr_values, 'bo-', linewidth=2, markersize=8)
        ax1.axvline(x=best_lr, color='r', linestyle='--', linewidth=2, label=f'最佳学习率: {best_lr:.2e}')
        ax1.set_xlabel('学习率 (log scale)', fontsize=12)
        ax1.set_ylabel('平均SNR (dB)', fontsize=12)
        ax1.set_title('学习率-性能关系', fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 标记最佳点
        best_idx = np.argmax(snr_values)
        ax1.plot(lr_values[best_idx], snr_values[best_idx], 'r*', markersize=15, label='最佳学习率')
        
        # 学习率-性能条形图（使用线性坐标）
        ax2.bar(range(len(lr_values)), snr_values, alpha=0.7)
        ax2.set_xlabel('学习率索引', fontsize=12)
        ax2.set_ylabel('平均SNR (dB)', fontsize=12)
        ax2.set_title('学习率性能对比', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        # 设置x轴标签
        xtick_labels = [f'{lr:.1e}' for lr in lr_values]
        ax2.set_xticks(range(len(lr_values)))
        ax2.set_xticklabels(xtick_labels, rotation=45)
        
        # 标记最佳条形
        ax2.bar(best_idx, snr_values[best_idx], color='red', alpha=0.7)
        
        plt.tight_layout()
        
        # 保存图形
        stage_dir = os.path.join(self.OUTPUT_DIR, f"stage_{self.STAGE_LEARNING_RATE}")
        os.makedirs(stage_dir, exist_ok=True)
        plot_path = os.path.join(stage_dir, "learning_rate_performance.png")
        plt.savefig(plot_path, dpi=400, bbox_inches='tight')
        plt.close()
        
        print(f"学习率-性能关系图已保存到: {plot_path}")
        
        # 生成学习率性能报告
        report_path = os.path.join(stage_dir, "learning_rate_analysis.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("学习率优化分析报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("学习率-性能数据:\n")
            f.write("-" * 30 + "\n")
            for i, (lr, snr) in enumerate(zip(lr_values, snr_values)):
                marker = " (最佳)" if i == best_idx else ""
                f.write(f"索引 {i}: 学习率={lr:.6e}, SNR={snr:.4f}{marker}\n")
            
            f.write("\n统计信息:\n")
            f.write("-" * 30 + "\n")
            f.write(f"最佳学习率: {lr_values[best_idx]:.6e}\n")
            f.write(f"最佳SNR: {snr_values[best_idx]:.4f}\n")
            f.write(f"最低SNR: {min(snr_values):.4f} (学习率: {lr_values[np.argmin(snr_values)]:.6e})\n")
            f.write(f"平均SNR: {np.mean(snr_values):.4f}\n")
            f.write(f"SNR标准差: {np.std(snr_values):.4f}\n")
            f.write(f"SNR范围: {max(snr_values) - min(snr_values):.4f}\n")
            
            f.write("\n学习率敏感性分析:\n")
            f.write("-" * 30 + "\n")
            
            # 计算学习率变化的SNR敏感性
            sensitivities = []
            for i in range(1, len(snr_values)):
                lr_ratio = lr_values[i] / lr_values[i-1]
                snr_diff = snr_values[i] - snr_values[i-1]
                # 确保不会取log(0)或log(1)
                if lr_ratio > 1.0001:  # 避免除以一个接近1的数导致数值不稳定
                    sensitivity = abs(snr_diff / np.log(lr_ratio))
                else:
                    sensitivity = abs(snr_diff * 100)  # 近似计算
                sensitivities.append(sensitivity)
            
            f.write(f"平均SNR敏感性: {np.mean(sensitivities):.4f}\n")
            f.write(f"最大SNR敏感性: {max(sensitivities):.4f}\n")
            f.write(f"最小SNR敏感性: {min(sensitivities):.4f}\n")
            
            # 学习率区间分析
            f.write("\n学习率区间分析:\n")
            f.write("-" * 30 + "\n")
            
            # 将学习率分为三个区间
            n = len(lr_values)
            low_lr = lr_values[:n//3]
            mid_lr = lr_values[n//3:2*n//3]
            high_lr = lr_values[2*n//3:]
            
            low_snr = snr_values[:n//3]
            mid_snr = snr_values[n//3:2*n//3]
            high_snr = snr_values[2*n//3:]
            
            f.write(f"低学习率区间 (1e-{np.log10(lr_values[n//3-1]):.0f}): 平均SNR={np.mean(low_snr):.4f}\n")
            f.write(f"中学习率区间 (1e-{np.log10(lr_values[n//3]):.0f} 到 1e-{np.log10(lr_values[2*n//3-1]):.0f}): 平均SNR={np.mean(mid_snr):.4f}\n")
            f.write(f"高学习率区间 (1e-{np.log10(lr_values[2*n//3]):.0f}): 平均SNR={np.mean(high_snr):.4f}\n")
            
            # 建议后续搜索范围
            f.write("\n建议:\n")
            f.write("-" * 30 + "\n")
            if best_idx == 0:
                f.write("- 最佳学习率在搜索范围下限，建议在下一阶段扩展搜索到更低的学习率\n")
            elif best_idx == len(lr_values) - 1:
                f.write("- 最佳学习率在搜索范围上限，建议在下一阶段扩展搜索到更高的学习率\n")
            else:
                # 建议在最佳学习率附近进行更精细的搜索
                lower_bound = max(lr_values[0], best_lr / 3)
                upper_bound = min(lr_values[-1], best_lr * 3)
                f.write(f"- 建议在最佳学习率附近进行更精细搜索: {lower_bound:.2e} 到 {upper_bound:.2e}\n")
            
            if np.std(snr_values) > 1.0:
                f.write("- SNR变化较大，学习率对模型性能影响显著，需要仔细选择\n")
            else:
                f.write("- SNR变化较小，学习率对模型性能影响相对温和\n")
        
        print(f"学习率分析报告已保存到: {report_path}")
    
    def _save_lr_performance(self, lr_performance):
        """保存学习率性能数据到CSV文件"""
        import pandas as pd
        
        # 创建目录（如果不存在）
        stage2_dir = os.path.join(self.OUTPUT_DIR, f"stage_{self.STAGE_LEARNING_RATE}")
        os.makedirs(stage2_dir, exist_ok=True)
        
        # 保存到CSV
        csv_path = os.path.join(stage2_dir, "learning_rate_performance.csv")
        df = pd.DataFrame(lr_performance)
        df.to_csv(csv_path, index=False)
        
        # 找到最佳学习率
        best_result = max(lr_performance, key=lambda x: x['snr'])
        
        # 保存详细报告
        report_path = os.path.join(stage2_dir, "learning_rate_analysis.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("学习率性能分析报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("最佳学习率结果:\n")
            f.write("-" * 30 + "\n")
            f.write(f"最佳学习率: {best_result['learning_rate']:.6e}\n")
            f.write(f"对应SNR: {best_result['snr']:.4f}\n")
            f.write(f"对应实验ID: {best_result['experiment_id']}\n\n")
            
            f.write("所有学习率结果:\n")
            f.write("-" * 30 + "\n")
            for result in lr_performance:
                f.write(f"学习率: {result['learning_rate']:.6e}, SNR: {result['snr']:.4f}, 训练时间: {result['training_time']:.2f}秒\n")
        
        print(f"学习率性能数据已保存到: {csv_path}")
        print(f"学习率分析报告已保存到: {report_path}")
    
    def _save_dropout_performance(self, dropout_performance):
        """保存Dropout性能数据到CSV文件"""
        import pandas as pd
        
        # 创建目录（如果不存在）
        stage3_dir = os.path.join(self.OUTPUT_DIR, f"stage_{self.STAGE_DROPOUT}")
        os.makedirs(stage3_dir, exist_ok=True)
        
        # 保存到CSV
        csv_path = os.path.join(stage3_dir, "dropout_performance.csv")
        df = pd.DataFrame(dropout_performance)
        df.to_csv(csv_path, index=False)
        
        # 找到最佳编码器和解码器Dropout率
        encode_results = [p for p in dropout_performance if p['dropout_type'] == 'encode']
        decode_results = [p for p in dropout_performance if p['dropout_type'] == 'decode']
        
        best_encode = max(encode_results, key=lambda x: x['snr']) if encode_results else None
        best_decode = max(decode_results, key=lambda x: x['snr']) if decode_results else None
        
        # 保存详细报告
        report_path = os.path.join(stage3_dir, "dropout_analysis.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Dropout性能分析报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("最佳Dropout结果:\n")
            f.write("-" * 30 + "\n")
            if best_encode:
                f.write(f"最佳编码器Dropout率: {best_encode['dropout_value']:.3f}\n")
                f.write(f"对应SNR: {best_encode['snr']:.4f}\n")
                f.write(f"对应实验ID: {best_encode['experiment_id']}\n\n")
            
            if best_decode:
                f.write(f"最佳解码器Dropout率: {best_decode['dropout_value']:.3f}\n")
                f.write(f"对应SNR: {best_decode['snr']:.4f}\n")
                f.write(f"对应实验ID: {best_decode['experiment_id']}\n\n")
            
            f.write("所有Dropout结果:\n")
            f.write("-" * 30 + "\n")
            for result in dropout_performance:
                f.write(f"类型: {result['dropout_type']}, Dropout率: {result['dropout_value']:.3f}, SNR: {result['snr']:.4f}, 训练时间: {result['training_time']:.2f}秒\n")
        
        print(f"Dropout性能数据已保存到: {csv_path}")
        print(f"Dropout分析报告已保存到: {report_path}")
        
        # 返回最佳Dropout值，用于更新配置
        return best_encode, best_decode
    
    def _plot_dropout_performance(self, encode_results, decode_results, best_encode_dropout, best_decode_dropout):
        """绘制Dropout-性能关系图"""
        # 确保字体配置正确
        configure_chinese_font()
        
        # 创建图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 编码器Dropout-性能曲线
        if encode_results:
            encode_dropouts = [r['dropout_value'] for r in encode_results]
            encode_snr_values = [r['snr'] for r in encode_results]
            
            ax1.plot(encode_dropouts, encode_snr_values, 'bo-', linewidth=2, markersize=8)
            ax1.axvline(x=best_encode_dropout, color='r', linestyle='--', linewidth=2, 
                        label=f'最佳编码器Dropout: {best_encode_dropout:.3f}')
            ax1.set_xlabel('编码器Dropout率', fontsize=12)
            ax1.set_ylabel('平均SNR (dB)', fontsize=12)
            ax1.set_title('编码器Dropout-性能关系', fontsize=14)
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # 标记最佳点
            best_encode_idx = np.argmax(encode_snr_values)
            ax1.plot(encode_dropouts[best_encode_idx], encode_snr_values[best_encode_idx], 
                    'r*', markersize=15, label='最佳Dropout率')
        
        # 解码器Dropout-性能曲线
        if decode_results:
            decode_dropouts = [r['dropout_value'] for r in decode_results]
            decode_snr_values = [r['snr'] for r in decode_results]
            
            ax2.plot(decode_dropouts, decode_snr_values, 'go-', linewidth=2, markersize=8)
            ax2.axvline(x=best_decode_dropout, color='r', linestyle='--', linewidth=2, 
                        label=f'最佳解码器Dropout: {best_decode_dropout:.3f}')
            ax2.set_xlabel('解码器Dropout率', fontsize=12)
            ax2.set_ylabel('平均SNR (dB)', fontsize=12)
            ax2.set_title('解码器Dropout-性能关系', fontsize=14)
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            # 标记最佳点
            best_decode_idx = np.argmax(decode_snr_values)
            ax2.plot(decode_dropouts[best_decode_idx], decode_snr_values[best_decode_idx], 
                    'r*', markersize=15, label='最佳Dropout率')
        
        # 编码器Dropout性能条形图
        if encode_results:
            ax3.bar(range(len(encode_results)), encode_snr_values, alpha=0.7)
            ax3.set_xlabel('编码器Dropout索引', fontsize=12)
            ax3.set_ylabel('平均SNR (dB)', fontsize=12)
            ax3.set_title('编码器Dropout性能对比', fontsize=14)
            ax3.grid(True, alpha=0.3)
            
            # 设置x轴标签
            xtick_labels = [f'{dropout:.2f}' for dropout in encode_dropouts]
            ax3.set_xticks(range(len(encode_results)))
            ax3.set_xticklabels(xtick_labels, rotation=45)
            
            # 标记最佳条形
            ax3.bar(best_encode_idx, encode_snr_values[best_encode_idx], color='red', alpha=0.7)
        
        # 解码器Dropout性能条形图
        if decode_results:
            ax4.bar(range(len(decode_results)), decode_snr_values, alpha=0.7)
            ax4.set_xlabel('解码器Dropout索引', fontsize=12)
            ax4.set_ylabel('平均SNR (dB)', fontsize=12)
            ax4.set_title('解码器Dropout性能对比', fontsize=14)
            ax4.grid(True, alpha=0.3)
            
            # 设置x轴标签
            xtick_labels = [f'{dropout:.2f}' for dropout in decode_dropouts]
            ax4.set_xticks(range(len(decode_results)))
            ax4.set_xticklabels(xtick_labels, rotation=45)
            
            # 标记最佳条形
            ax4.bar(best_decode_idx, decode_snr_values[best_decode_idx], color='red', alpha=0.7)
        
        plt.tight_layout()
        
        # 保存图形
        stage3_dir = os.path.join(self.OUTPUT_DIR, f"stage_{self.STAGE_DROPOUT}")
        os.makedirs(stage3_dir, exist_ok=True)
        plot_path = os.path.join(stage3_dir, "dropout_performance.png")
        plt.savefig(plot_path, dpi=400, bbox_inches='tight')
        plt.close()
        
        print(f"Dropout-性能关系图已保存到: {plot_path}")
    
    def run_full_optimization(self):
        """运行完整的分阶段优化"""
        print("开始完整的AutoML超参数优化")
        print(f"结果将保存到: {self.OUTPUT_DIR}")
        
        # 运行所有阶段
        for stage in range(1, 5):
            self.run_stage(stage)
        
        # 生成最终报告
        self.generate_final_report()
        
        print("\nAutoML超参数优化完成!")
        print(f"最佳SNR: {self.best_snr:.4f}")
        print(f"最佳配置保存在: {os.path.join(self.OUTPUT_DIR, 'best_config.json')}")
    
    def generate_final_report(self):
        """生成最终优化报告"""
        report_path = os.path.join(self.OUTPUT_DIR, "optimization_report.md")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# AutoML超参数优化报告\\n\\n")
            f.write(f"优化日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n\\n")
            f.write(f"总实验次数: {self.experiment_id}\\n\\n")
            
            f.write("## 最终最佳配置\\n\\n")
            f.write(f"- 最佳SNR: {self.best_snr:.4f} dB\\n\\n")
            
            f.write("### 最佳超参数\\n\\n")
            
            # 按阶段总结最佳参数
            if self.best_config is not None and 'loss_tactic' in self.best_config:
                f.write(f"- 损失函数: {self.best_config['loss_tactic']}\\n")
                
                if self.best_config['loss_tactic'] == 'HybridLoss':
                    f.write(f"- HybridLoss alpha: {self.best_config.get('HybridLoss_alpha', 'N/A')}\\n")
                elif self.best_config['loss_tactic'] == 'HuberLoss':
                    f.write(f"- HuberLoss阈值: {self.best_config.get('huber_threshold', 'N/A')}\\n")
                elif self.best_config['loss_tactic'] == 'HuberLoss_TwoStage':
                    f.write(f"- HuberLoss_TwoStage阈值: {self.best_config.get('coarse_threshold', 'N/A')}\\n")
                elif self.best_config['loss_tactic'] == 'SSIM_Loss':
                    f.write(f"- SSIM窗口大小: {self.best_config.get('ssim_kernel_size', 'N/A')}\\n")
                    f.write(f"- SSIM K1参数: {self.best_config.get('ssim_K1', 'N/A')}\\n")
                    f.write(f"- SSIM K2参数: {self.best_config.get('ssim_K2', 'N/A')}\\n")
                elif self.best_config['loss_tactic'] == 'Huber_SSIM_Hybrid':
                    f.write(f"- Huber-SSIM混合alpha: {self.best_config.get('huber_ssim_alpha', 'N/A')}\\n")
                elif self.best_config['loss_tactic'] == 'AdaptiveHuberLoss':
                    f.write(f"- 自适应Huber损失（使用MAD自动估计噪声标准差）\\n")
            
            if self.best_config is not None and 'initial_lr' in self.best_config:
                f.write(f"- 初始学习率: {self.best_config['initial_lr']}\\n")
            
            if self.best_config is not None and 'encode_dropout_rate' in self.best_config:
                f.write(f"- 编码器Dropout率: {self.best_config['encode_dropout_rate']}\\n")
            
            if self.best_config is not None and 'decode_dropout_rate' in self.best_config:
                f.write(f"- 解码器Dropout率: {self.best_config['decode_dropout_rate']}\\n")
            
            if self.best_config is not None and 'module_ablation_flags' in self.best_config:
                f.write(f"- 模块消融标记: {self.best_config['module_ablation_flags']}\n")
            
            f.write("\\n## 各阶段优化结果\\n\\n")
            
            # 按阶段总结
            for stage in range(1, 5):
                if stage not in self.stage_results or len(self.stage_results[stage]) == 0:
                    continue
                
                f.write(f"### 阶段 {stage}\\n\\n")
                
                # 获取阶段最佳结果
                stage_best = max(self.stage_results[stage], key=lambda x: x['avg_snr'])
                
                # 获取阶段名称
                f.write(f"- 阶段名称: {self.get_stage_name(stage)}\\n")
                f.write(f"- 最佳SNR: {stage_best['avg_snr']:.4f} dB\\n")
                f.write(f"- 最佳超参数: {stage_best['hyperparams']}\\n\\n")
            
            # 添加结论
            f.write("## 优化结论\\n\\n")
            f.write("通过分阶段优化方法，我们系统性地探索了超参数空间，"
                   "并找到了在验证集上表现最佳的超参数组合。"
                   "这种方法比传统的网格搜索或随机搜索更加高效，"
                   "因为它逐步缩小搜索空间，并将前一阶段的最佳结果作为下一阶段的基础。\\n")
        
        print(f"最终报告已保存到: {report_path}")


if __name__ == "__main__":
    # 创建优化器
    optimizer = HyperparameterOptimizer()
    
    # 运行完整优化
    optimizer.run_full_optimization()
