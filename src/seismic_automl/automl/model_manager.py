"""
模型管理模块
实现分阶段模型自动保存机制，支持模型版本控制和备份
"""

import os
import torch
import shutil
import json
import time
from datetime import datetime
from pathlib import Path

from ..project_paths import DEFAULT_AUTOML_OUTPUT_DIR

class ModelManager:
    """模型管理器类，负责分阶段模型的保存、加载和版本控制"""
    
    def __init__(self, base_output_dir=None):
        """
        初始化模型管理器
        
        Args:
            base_output_dir: 基础输出目录路径
        """
        self.base_output_dir = str(base_output_dir or DEFAULT_AUTOML_OUTPUT_DIR)
        self.stage_models = {}  # 存储各阶段最佳模型路径
        self.model_metadata = {}  # 存储模型元数据
        
    def ensure_stage_directory(self, stage):
        """确保阶段输出目录存在"""
        stage_dir = os.path.join(self.base_output_dir, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        return stage_dir
    
    def save_stage_model(self, model, stage, config=None, metrics=None, experiment_id=None):
        """
        保存阶段模型
        
        Args:
            model: PyTorch模型
            stage: 阶段编号 (1-5)
            config: 超参数配置
            metrics: 模型性能指标
            experiment_id: 实验ID
        """
        stage_dir = self.ensure_stage_directory(stage)
        model_path = os.path.join(stage_dir, f"stage_{stage}_model.pth")
        
        try:
            # 保存模型状态字典
            torch.save(model.state_dict(), model_path)
            
            # 保存模型元数据
            metadata = {
                "stage": stage,
                "save_time": datetime.now().isoformat(),
                "experiment_id": experiment_id,
                "config": config or {},
                "metrics": metrics or {},
                "model_path": model_path
            }
            
            metadata_path = os.path.join(stage_dir, f"stage_{stage}_model_metadata.json")
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            # 更新内部记录
            self.stage_models[stage] = model_path
            self.model_metadata[stage] = metadata
            
            print(f"阶段 {stage} 模型已保存至: {model_path}")
            return model_path
            
        except Exception as e:
            print(f"保存阶段 {stage} 模型失败: {e}")
            return None
    

    
    def load_stage_model(self, model, stage, device=None):
        """
        加载阶段模型
        
        Args:
            model: 要加载的PyTorch模型
            stage: 阶段编号 (1-5)
            device: 目标设备
            
        Returns:
            是否加载成功
        """
        stage_dir = os.path.join(self.base_output_dir, f"stage_{stage}")
        model_path = os.path.join(stage_dir, f"stage_{stage}_model.pth")
        
        if not os.path.exists(model_path):
            print(f"阶段 {stage} 模型文件不存在: {model_path}")
            return False
        
        try:
            if device is None:
                device = next(model.parameters()).device
            
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
            
            print(f"阶段 {stage} 模型已成功加载")
            return True
            
        except Exception as e:
            print(f"加载阶段 {stage} 模型失败: {e}")
            return False
    
    def get_stage_model_path(self, stage):
        """获取指定阶段模型路径"""
        return self.stage_models.get(stage)
    
    def get_stage_metadata(self, stage):
        """获取指定阶段模型元数据"""
        if stage not in self.model_metadata:
            stage_dir = os.path.join(self.base_output_dir, f"stage_{stage}")
            metadata_path = os.path.join(stage_dir, f"stage_{stage}_model_metadata.json")
            
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        self.model_metadata[stage] = json.load(f)
                except Exception as e:
                    print(f"读取阶段 {stage} 元数据失败: {e}")
                    return None
        
        return self.model_metadata.get(stage)
    
    def backup_model(self, stage, backup_name=None):
        """
        备份阶段模型
        
        Args:
            stage: 阶段编号
            backup_name: 备份名称，默认使用时间戳
        """
        model_path = self.get_stage_model_path(stage)
        if not model_path or not os.path.exists(model_path):
            print(f"阶段 {stage} 模型不存在，无法备份")
            return False
        
        stage_dir = self.ensure_stage_directory(stage)
        backup_dir = os.path.join(stage_dir, "backups")
        os.makedirs(backup_dir, exist_ok=True)
        
        if backup_name is None:
            backup_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        backup_model_path = os.path.join(backup_dir, f"stage_{stage}_model_{backup_name}.pth")
        backup_metadata_path = os.path.join(backup_dir, f"stage_{stage}_model_metadata_{backup_name}.json")
        
        try:
            shutil.copy2(model_path, backup_model_path)
            
            # 同时备份元数据
            metadata_path = os.path.join(stage_dir, f"stage_{stage}_model_metadata.json")
            if os.path.exists(metadata_path):
                shutil.copy2(metadata_path, backup_metadata_path)
            
            print(f"阶段 {stage} 模型已备份至: {backup_model_path}")
            return True
            
        except Exception as e:
            print(f"备份阶段 {stage} 模型失败: {e}")
            return False
    
    def list_all_models(self):
        """列出所有已保存的阶段模型"""
        print("\n=== 已保存的阶段模型 ===")
        for stage in range(1, 6):
            metadata = self.get_stage_metadata(stage)
            if metadata:
                print(f"阶段 {stage}:")
                print(f"  - 保存时间: {metadata['save_time']}")
                print(f"  - 实验ID: {metadata['experiment_id']}")
                print(f"  - 模型路径: {metadata['model_path']}")
                if metadata['metrics']:
                    print(f"  - 性能指标: {metadata['metrics']}")
                print()
            else:
                print(f"阶段 {stage}: 未找到模型")
        print()
    
    def clean_old_backups(self, stage, keep_count=3):
        """
        清理旧备份，保留最新的几个
        
        Args:
            stage: 阶段编号
            keep_count: 保留的备份数量
        """
        stage_dir = os.path.join(self.base_output_dir, f"stage_{stage}")
        backup_dir = os.path.join(stage_dir, "backups")
        
        if not os.path.exists(backup_dir):
            return
        
        model_backups = [f for f in os.listdir(backup_dir) if f.startswith(f"stage_{stage}_model_") and f.endswith(".pth")]
        model_backups.sort(reverse=True)  # 按时间降序排列
        
        for backup_file in model_backups[keep_count:]:
            backup_path = os.path.join(backup_dir, backup_file)
            try:
                os.remove(backup_path)
                # 同时删除对应的元数据备份
                metadata_backup = backup_file.replace(".pth", "_metadata.json")
                metadata_path = os.path.join(backup_dir, metadata_backup)
                if os.path.exists(metadata_path):
                    os.remove(metadata_path)
                print(f"已删除旧备份: {backup_path}")
            except Exception as e:
                print(f"删除旧备份失败 {backup_path}: {e}")

class StageModelWrapper:
    """阶段模型包装器，用于在训练过程中自动保存模型"""
    
    def __init__(self, model, stage, model_manager, config=None):
        """
        初始化模型包装器
        
        Args:
            model: PyTorch模型
            stage: 当前阶段
            model_manager: 模型管理器实例
            config: 超参数配置
        """
        self.model = model
        self.stage = stage
        self.model_manager = model_manager
        self.config = config
        self.best_snr = -float('inf')
        
    def update_best(self, current_snr, metrics=None, experiment_id=None):
        """
        更新最佳模型
        
        Args:
            current_snr: 当前SNR值
            metrics: 完整的性能指标
            experiment_id: 实验ID
            
        Returns:
            是否更新了最佳模型
        """
        if current_snr > self.best_snr:
            self.best_snr = current_snr
            
            # 更新模型配置中的指标
            if self.config:
                self.config['current_snr'] = current_snr
                
            # 保存最佳模型
            success = self.model_manager.save_stage_model(
                self.model, 
                self.stage, 
                self.config, 
                metrics, 
                experiment_id
            )
            
            if success:
                print(f"阶段 {self.stage} 最佳模型已更新，SNR: {current_snr:.4f}")
            
            return success
        
        return False
    
    def get_model(self):
        """获取原始模型"""
        return self.model
