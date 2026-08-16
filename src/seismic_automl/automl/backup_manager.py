"""
模型备份和版本控制管理模块
提供完善的模型备份、版本控制和恢复机制，确保第四、五阶段可以基于原始未训练模型重新运行
"""

import os
import shutil
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import torch
import numpy as np

from ..project_paths import DEFAULT_AUTOML_OUTPUT_DIR

class BackupManager:
    """模型备份和版本控制管理器"""
    
    def __init__(self, base_backup_dir: str = None):
        """
        初始化备份管理器
        
        Args:
            base_backup_dir: 备份基础目录
        """
        self.base_backup_dir = str(base_backup_dir or (DEFAULT_AUTOML_OUTPUT_DIR / "backups"))
        
        # 确保备份目录结构存在
        self.original_models_dir = os.path.join(self.base_backup_dir, "original_models")
        self.versioned_models_dir = os.path.join(self.base_backup_dir, "versioned_models")
        self.checkpoints_dir = os.path.join(self.base_backup_dir, "checkpoints")
        
        for dir_path in [self.original_models_dir, self.versioned_models_dir, self.checkpoints_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # 版本控制索引
        self.version_index_file = os.path.join(self.base_backup_dir, "version_index.json")
        self.version_index = self._load_version_index()
    
    def _load_version_index(self) -> Dict[str, Any]:
        """加载版本索引"""
        if os.path.exists(self.version_index_file):
            try:
                with open(self.version_index_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"加载版本索引失败: {e}")
        
        # 返回默认索引
        return {
            'stages': {},
            'global_version': 0,
            'last_updated': datetime.now().isoformat()
        }
    
    def _save_version_index(self):
        """保存版本索引"""
        self.version_index['last_updated'] = datetime.now().isoformat()
        
        try:
            with open(self.version_index_file, 'w', encoding='utf-8') as f:
                json.dump(self.version_index, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"保存版本索引失败: {e}")
    
    def _calculate_model_hash(self, model_path: str) -> str:
        """计算模型文件的哈希值"""
        hash_md5 = hashlib.md5()
        
        try:
            with open(model_path, "rb") as f:
                # 分块读取大文件
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            print(f"计算模型哈希失败: {e}")
            return ""
    
    def backup_original_model(self, stage: int, model: torch.nn.Module, 
                           config: Dict[str, Any], model_name: str = None) -> str:
        """
        备份原始未训练模型（用于第四、五阶段恢复）
        
        Args:
            stage: 阶段编号
            model: 要备份的模型
            config: 模型配置
            model_name: 自定义模型名称
            
        Returns:
            备份文件路径
        """
        if model_name is None:
            model_name = f"stage_{stage}_original_model"
        
        # 创建备份路径
        backup_dir = os.path.join(self.original_models_dir, f"stage_{stage}")
        os.makedirs(backup_dir, exist_ok=True)
        
        model_path = os.path.join(backup_dir, f"{model_name}.pth")
        config_path = os.path.join(backup_dir, f"{model_name}_config.json")
        
        try:
            # 保存模型状态字典
            torch.save(model.state_dict(), model_path)
            
            # 保存模型配置和元数据
            backup_metadata = {
                'stage': stage,
                'model_name': model_name,
                'backup_time': datetime.now().isoformat(),
                'config': config,
                'model_hash': self._calculate_model_hash(model_path),
                'is_original': True,
                'description': f'阶段 {stage} 原始未训练模型备份'
            }
            
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(backup_metadata, f, indent=2, ensure_ascii=False)
            
            # 更新版本索引
            if str(stage) not in self.version_index['stages']:
                self.version_index['stages'][str(stage)] = {}
            
            self.version_index['stages'][str(stage)]['original_backup'] = {
                'path': model_path,
                'config_path': config_path,
                'backup_time': backup_metadata['backup_time'],
                'model_hash': backup_metadata['model_hash']
            }
            
            self._save_version_index()
            
            print(f"阶段 {stage} 原始模型已备份至: {model_path}")
            return model_path
            
        except Exception as e:
            print(f"备份阶段 {stage} 原始模型失败: {e}")
            return None
    
    def restore_original_model(self, stage: int, model: torch.nn.Module, 
                           model_name: str = None) -> bool:
        """
        恢复原始未训练模型
        
        Args:
            stage: 阶段编号
            model: 要恢复的模型实例
            model_name: 模型名称
            
        Returns:
            是否恢复成功
        """
        if model_name is None:
            model_name = f"stage_{stage}_original_model"
        
        # 获取备份路径
        stage_info = self.version_index['stages'].get(str(stage), {})
        original_backup = stage_info.get('original_backup', {})
        
        if not original_backup:
            print(f"未找到阶段 {stage} 的原始模型备份")
            return False
        
        backup_path = original_backup.get('path')
        if not os.path.exists(backup_path):
            print(f"阶段 {stage} 原始模型备份文件不存在: {backup_path}")
            return False
        
        try:
            # 加载模型状态
            device = next(model.parameters()).device
            state_dict = torch.load(backup_path, map_location=device)
            model.load_state_dict(state_dict)
            
            print(f"阶段 {stage} 原始模型已成功恢复")
            return True
            
        except Exception as e:
            print(f"恢复阶段 {stage} 原始模型失败: {e}")
            return False
    
    def create_versioned_backup(self, stage: int, model: torch.nn.Module, 
                              config: Dict[str, Any], version_name: str = None,
                              description: str = "") -> str:
        """
        创建版本化备份
        
        Args:
            stage: 阶段编号
            model: 要备份的模型
            config: 模型配置
            version_name: 版本名称
            description: 版本描述
            
        Returns:
            备份文件路径
        """
        # 增加全局版本号
        self.version_index['global_version'] += 1
        
        if version_name is None:
            version_name = f"stage_{stage}_v{self.version_index['global_version']}"
        
        # 创建备份路径
        backup_dir = os.path.join(self.versioned_models_dir, f"stage_{stage}")
        os.makedirs(backup_dir, exist_ok=True)
        
        model_path = os.path.join(backup_dir, f"{version_name}.pth")
        config_path = os.path.join(backup_dir, f"{version_name}_metadata.json")
        
        try:
            # 保存模型状态字典
            torch.save(model.state_dict(), model_path)
            
            # 保存模型配置和元数据
            backup_metadata = {
                'version_name': version_name,
                'version_number': self.version_index['global_version'],
                'stage': stage,
                'backup_time': datetime.now().isoformat(),
                'config': config,
                'model_hash': self._calculate_model_hash(model_path),
                'is_original': False,
                'description': description or f'阶段 {stage} 版本化备份'
            }
            
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(backup_metadata, f, indent=2, ensure_ascii=False)
            
            # 更新版本索引
            if str(stage) not in self.version_index['stages']:
                self.version_index['stages'][str(stage)] = {}
            
            if 'versioned_backups' not in self.version_index['stages'][str(stage)]:
                self.version_index['stages'][str(stage)]['versioned_backups'] = []
            
            backup_info = {
                'version_name': version_name,
                'version_number': backup_metadata['version_number'],
                'path': model_path,
                'config_path': config_path,
                'backup_time': backup_metadata['backup_time'],
                'model_hash': backup_metadata['model_hash'],
                'description': backup_metadata['description']
            }
            
            self.version_index['stages'][str(stage)]['versioned_backups'].append(backup_info)
            
            self._save_version_index()
            
            print(f"阶段 {stage} 版本化备份已创建: {version_name}")
            return model_path
            
        except Exception as e:
            print(f"创建阶段 {stage} 版本化备份失败: {e}")
            return None
    
    def create_checkpoint(self, stage: int, experiment_id: int, model: torch.nn.Module,
                        config: Dict[str, Any], metrics: Dict[str, Any],
                        checkpoint_name: str = None) -> str:
        """
        创建检查点（用于训练过程中的临时保存）
        
        Args:
            stage: 阶段编号
            experiment_id: 实验ID
            model: 要保存的模型
            config: 模型配置
            metrics: 性能指标
            checkpoint_name: 检查点名称
            
        Returns:
            检查点路径
        """
        if checkpoint_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_name = f"stage_{stage}_exp_{experiment_id}_{timestamp}"
        
        # 创建检查点路径
        stage_checkpoint_dir = os.path.join(self.checkpoints_dir, f"stage_{stage}")
        os.makedirs(stage_checkpoint_dir, exist_ok=True)
        
        checkpoint_path = os.path.join(stage_checkpoint_dir, f"{checkpoint_name}.pth")
        metadata_path = os.path.join(stage_checkpoint_dir, f"{checkpoint_name}_metadata.json")
        
        try:
            # 保存检查点
            checkpoint = {
                'stage': stage,
                'experiment_id': experiment_id,
                'model_state_dict': model.state_dict(),
                'config': config,
                'metrics': metrics,
                'checkpoint_time': datetime.now().isoformat(),
                'checkpoint_name': checkpoint_name
            }
            
            torch.save(checkpoint, checkpoint_path)
            
            # 保存元数据（不包含模型权重）
            checkpoint_metadata = {
                'stage': stage,
                'experiment_id': experiment_id,
                'config': config,
                'metrics': metrics,
                'checkpoint_time': checkpoint['checkpoint_time'],
                'checkpoint_name': checkpoint_name,
                'model_hash': self._calculate_model_hash(checkpoint_path)
            }
            
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_metadata, f, indent=2, ensure_ascii=False)
            
            print(f"阶段 {stage} 实验 {experiment_id} 检查点已创建: {checkpoint_path}")
            return checkpoint_path
            
        except Exception as e:
            print(f"创建阶段 {stage} 实验 {experiment_id} 检查点失败: {e}")
            return None
    
    def restore_from_checkpoint(self, checkpoint_path: str, model: torch.nn.Module) -> bool:
        """
        从检查点恢复模型
        
        Args:
            checkpoint_path: 检查点路径
            model: 要恢复的模型实例
            
        Returns:
            是否恢复成功
        """
        if not os.path.exists(checkpoint_path):
            print(f"检查点文件不存在: {checkpoint_path}")
            return False
        
        try:
            device = next(model.parameters()).device
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # 恢复模型状态
            model.load_state_dict(checkpoint['model_state_dict'])
            
            print(f"已从检查点恢复模型: {checkpoint['checkpoint_name']}")
            return True
            
        except Exception as e:
            print(f"从检查点恢复模型失败: {e}")
            return False
    
    def list_backups(self, stage: int = None, backup_type: str = "all") -> List[Dict[str, Any]]:
        """
        列出备份
        
        Args:
            stage: 阶段编号（None表示所有阶段）
            backup_type: 备份类型 ("original", "versioned", "checkpoint", "all")
            
        Returns:
            备份信息列表
        """
        backups = []
        
        if backup_type in ["original", "all"]:
            # 列出原始模型备份
            if stage:
                stage_info = self.version_index['stages'].get(str(stage), {})
                original_backup = stage_info.get('original_backup')
                if original_backup:
                    backups.append({
                        'type': 'original',
                        'stage': stage,
                        **original_backup
                    })
            else:
                for stage_str, stage_info in self.version_index['stages'].items():
                    original_backup = stage_info.get('original_backup')
                    if original_backup:
                        backups.append({
                            'type': 'original',
                            'stage': int(stage_str),
                            **original_backup
                        })
        
        if backup_type in ["versioned", "all"]:
            # 列出版本化备份
            if stage:
                stage_info = self.version_index['stages'].get(str(stage), {})
                versioned_backups = stage_info.get('versioned_backups', [])
                for backup in versioned_backups:
                    backups.append({
                        'type': 'versioned',
                        'stage': stage,
                        **backup
                    })
            else:
                for stage_str, stage_info in self.version_index['stages'].items():
                    versioned_backups = stage_info.get('versioned_backups', [])
                    for backup in versioned_backups:
                        backups.append({
                            'type': 'versioned',
                            'stage': int(stage_str),
                            **backup
                        })
        
        if backup_type in ["checkpoint", "all"]:
            # 列出检查点
            if stage:
                stage_checkpoint_dir = os.path.join(self.checkpoints_dir, f"stage_{stage}")
                if os.path.exists(stage_checkpoint_dir):
                    for file in os.listdir(stage_checkpoint_dir):
                        if file.endswith("_metadata.json"):
                            metadata_path = os.path.join(stage_checkpoint_dir, file)
                            try:
                                with open(metadata_path, 'r', encoding='utf-8') as f:
                                    metadata = json.load(f)
                                backups.append({
                                    'type': 'checkpoint',
                                    'stage': stage,
                                    **metadata
                                })
                            except Exception:
                                continue
            else:
                for stage_str in os.listdir(self.checkpoints_dir):
                    stage_checkpoint_dir = os.path.join(self.checkpoints_dir, stage_str)
                    if os.path.isdir(stage_checkpoint_dir):
                        try:
                            stage_num = int(stage_str.replace('stage_', ''))
                        except ValueError:
                            continue
                            
                        for file in os.listdir(stage_checkpoint_dir):
                            if file.endswith("_metadata.json"):
                                metadata_path = os.path.join(stage_checkpoint_dir, file)
                                try:
                                    with open(metadata_path, 'r', encoding='utf-8') as f:
                                        metadata = json.load(f)
                                    backups.append({
                                        'type': 'checkpoint',
                                        'stage': stage_num,
                                        **metadata
                                    })
                                except Exception:
                                    continue
        
        # 按时间排序
        backups.sort(key=lambda x: x.get('backup_time', ''), reverse=True)
        return backups
    
    def clean_old_backups(self, stage: int, keep_count: int = 5, backup_type: str = "versioned"):
        """
        清理旧备份，保留最新的几个
        
        Args:
            stage: 阶段编号
            keep_count: 保留的备份数量
            backup_type: 备份类型 ("versioned", "checkpoint")
        """
        if backup_type == "versioned":
            stage_info = self.version_index['stages'].get(str(stage), {})
            versioned_backups = stage_info.get('versioned_backups', [])
            
            if len(versioned_backups) <= keep_count:
                return  # 不需要清理
            
            # 按备份时间排序
            versioned_backups.sort(key=lambda x: x['backup_time'], reverse=True)
            
            # 删除多余的备份
            to_delete = versioned_backups[keep_count:]
            
            for backup in to_delete:
                try:
                    # 删除文件
                    if os.path.exists(backup['path']):
                        os.remove(backup['path'])
                    if os.path.exists(backup['config_path']):
                        os.remove(backup['config_path'])
                    
                    # 从索引中移除
                    versioned_backups.remove(backup)
                    
                    print(f"已删除旧版本化备份: {backup['version_name']}")
                except Exception as e:
                    print(f"删除版本化备份失败: {e}")
            
            # 更新索引
            stage_info['versioned_backups'] = versioned_backups
            self.version_index['stages'][str(stage)] = stage_info
            self._save_version_index()
            
        elif backup_type == "checkpoint":
            stage_checkpoint_dir = os.path.join(self.checkpoints_dir, f"stage_{stage}")
            if not os.path.exists(stage_checkpoint_dir):
                return
            
            # 获取所有检查点元数据文件
            checkpoint_files = []
            for file in os.listdir(stage_checkpoint_dir):
                if file.endswith("_metadata.json"):
                    try:
                        metadata_path = os.path.join(stage_checkpoint_dir, file)
                        with open(metadata_path, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                        checkpoint_files.append((metadata['checkpoint_time'], metadata))
                    except Exception:
                        continue
            
            if len(checkpoint_files) <= keep_count:
                return  # 不需要清理
            
            # 按时间排序
            checkpoint_files.sort(key=lambda x: x[0], reverse=True)
            
            # 删除多余的检查点
            to_delete = checkpoint_files[keep_count:]
            
            for checkpoint_time, metadata in to_delete:
                try:
                    checkpoint_name = metadata['checkpoint_name']
                    
                    # 删除检查点文件
                    checkpoint_path = os.path.join(stage_checkpoint_dir, f"{checkpoint_name}.pth")
                    metadata_path = os.path.join(stage_checkpoint_dir, f"{checkpoint_name}_metadata.json")
                    
                    if os.path.exists(checkpoint_path):
                        os.remove(checkpoint_path)
                    if os.path.exists(metadata_path):
                        os.remove(metadata_path)
                    
                    print(f"已删除旧检查点: {checkpoint_name}")
                except Exception as e:
                    print(f"删除检查点失败: {e}")

class StageBackupManager:
    """阶段备份管理器，专门用于第四、五阶段的模型备份和恢复"""
    
    def __init__(self, backup_manager: BackupManager):
        """
        初始化阶段备份管理器
        
        Args:
            backup_manager: 备份管理器实例
        """
        self.backup_manager = backup_manager
        self.backup_registry = {}  # 记录每个阶段的原始模型备份状态
    
    def ensure_original_model_backup(self, stage: int, model: torch.nn.Module, 
                                  config: Dict[str, Any]):
        """
        确保原始模型已备份（如果未备份则进行备份）
        
        Args:
            stage: 阶段编号
            model: 模型实例
            config: 模型配置
        """
        if stage not in self.backup_registry:
            # 检查是否已有原始备份
            stage_info = self.backup_manager.version_index['stages'].get(str(stage), {})
            original_backup = stage_info.get('original_backup')
            
            if not original_backup or not os.path.exists(original_backup.get('path', '')):
                # 创建原始模型备份
                backup_path = self.backup_manager.backup_original_model(
                    stage, model, config, f"stage_{stage}_original_model"
                )
                if backup_path:
                    self.backup_registry[stage] = {
                        'backed_up': True,
                        'backup_path': backup_path,
                        'backup_time': datetime.now().isoformat()
                    }
                    print(f"阶段 {stage} 原始模型已备份用于后续恢复")
            else:
                self.backup_registry[stage] = {
                    'backed_up': True,
                    'backup_path': original_backup['path'],
                    'backup_time': original_backup['backup_time']
                }
    
    def reset_to_original_model(self, stage: int, model: torch.nn.Module) -> bool:
        """
        重置模型为原始未训练状态
        
        Args:
            stage: 阶段编号
            model: 要重置的模型实例
            
        Returns:
            是否重置成功
        """
        if stage not in self.backup_registry:
            print(f"警告: 阶段 {stage} 未注册原始模型备份")
            return False
        
        success = self.backup_manager.restore_original_model(stage, model)
        
        if success:
            # 将模型设置为训练模式
            model.train()
            print(f"阶段 {stage} 模型已重置为原始未训练状态")
        
        return success
    
    def create_experiment_checkpoint(self, stage: int, experiment_id: int, 
                                  model: torch.nn.Module, config: Dict[str, Any],
                                  metrics: Dict[str, Any]):
        """
        为每个实验创建检查点
        
        Args:
            stage: 阶段编号
            experiment_id: 实验ID
            model: 模型实例
            config: 模型配置
            metrics: 性能指标
        """
        checkpoint_name = f"stage_{stage}_exp_{experiment_id}_checkpoint"
        self.backup_manager.create_checkpoint(
            stage, experiment_id, model, config, metrics, checkpoint_name
        )
    
    def cleanup_after_stage(self, stage: int):
        """
        阶段完成后的清理工作
        
        Args:
            stage: 阶段编号
        """
        # 清理多余的检查点，只保留最好的几个
        self.backup_manager.clean_old_backups(stage, keep_count=3, backup_type="checkpoint")
        
        # 清理多余的版本化备份
        self.backup_manager.clean_old_backups(stage, keep_count=5, backup_type="versioned")
        
        print(f"阶段 {stage} 备份清理完成")

# 全局备份管理器实例
backup_manager = BackupManager()
stage_backup_manager = StageBackupManager(backup_manager)
