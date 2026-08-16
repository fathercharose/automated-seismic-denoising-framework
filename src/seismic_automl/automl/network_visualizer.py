"""
网络可视化模块
用于生成神经网络结构图，支持训练前后模型结构对比
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from typing import Dict, List, Tuple, Any
import json
from datetime import datetime

# 导入字体配置模块
from .font_config import configure_chinese_font
from ..project_paths import DEFAULT_AUTOML_OUTPUT_DIR

class NetworkVisualizer:
    """网络结构可视化类"""
    
    def __init__(self, output_dir=None):
        """
        初始化网络可视化器
        
        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = str(output_dir or DEFAULT_AUTOML_OUTPUT_DIR)
        configure_chinese_font()
    
    def analyze_model_structure(self, model: nn.Module) -> Dict[str, Any]:
        """
        分析模型结构
        
        Args:
            model: PyTorch模型
            
        Returns:
            模型结构信息字典
        """
        structure_info = {
            'layers': [],
            'total_params': 0,
            'total_flops': 0,
            'input_size': None,
            'output_size': None
        }
        
        # 遍历模型层
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d,
                                 nn.Linear, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
                                 nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
                                 nn.Dropout, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                
                layer_info = {
                    'name': name,
                    'type': type(module).__name__,
                    'params': sum(p.numel() for p in module.parameters()),
                    'output_shape': None,
                    'in_channels': getattr(module, 'in_channels', None),
                    'out_channels': getattr(module, 'out_channels', None),
                    'kernel_size': getattr(module, 'kernel_size', None),
                    'stride': getattr(module, 'stride', None),
                    'padding': getattr(module, 'padding', None),
                    'dropout_rate': getattr(module, 'p', None) if isinstance(module, nn.Dropout) else None
                }
                
                # 计算参数量
                structure_info['total_params'] += layer_info['params']
                
                # 添加层信息
                if name:  # 跳过根模块
                    structure_info['layers'].append(layer_info)
        
        return structure_info
    
    def visualize_network_architecture(self, model: nn.Module, stage: int, 
                                    title_prefix: str = "", save_name: str = None) -> str:
        """
        可视化网络架构 - 简化版，只展示核心模块和数据流向
        
        Args:
            model: PyTorch模型
            stage: 阶段编号
            title_prefix: 标题前缀
            save_name: 自定义保存名称
            
        Returns:
            保存的图片路径
        """
        # 确保字体配置正确
        configure_chinese_font()
        
        # 创建更大的图形，采用模块化布局
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        
        # 设置标题
        title = f"{title_prefix} - 阶段 {stage} MSDAF网络架构图"
        ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
        
        # 绘制简化的网络结构，只展示核心模块
        self._draw_simplified_network(ax, model, stage)
        
        # 添加模型信息
        total_params = sum(p.numel() for p in model.parameters())
        info_text = (
            f"总参数量: {total_params:,}\n"
            f"网络深度: {getattr(model, 'depth', 'N/A')}\n"
            f"通道乘数: {getattr(model, 'channel_multiplier', 'N/A')}"
        )
        
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # 设置坐标轴
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 12)
        ax.axis('off')
        
        # 保存图片
        stage_dir = os.path.join(self.output_dir, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        
        if save_name:
            save_path = os.path.join(stage_dir, save_name)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(stage_dir, f"network_architecture_{timestamp}.png")
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"网络架构图已保存至: {save_path}")
        return save_path
    
    def _draw_network_structure(self, ax, structure: Dict[str, Any], stage: int):
        """绘制网络结构 - 原始方法，保留作为备用"""
        layers = structure['layers']
        if not layers:
            return
        
        # 计算布局参数
        num_layers = len(layers)
        max_width = 8
        layer_spacing = max_width / (num_layers + 1)
        
        # 为每层分配颜色
        layer_colors = {
            'Conv1d': '#87CEEB',    # 天蓝色
            'Conv2d': '#87CEEB',    # 天蓝色
            'Linear': '#98FB98',    # 浅绿色
            'Dropout': '#FFB6C1',   # 浅粉色
            'BatchNorm1d': '#F0E68C', # 卡其色
            'BatchNorm2d': '#F0E68C', # 卡其色
            'MaxPool1d': '#DDA0DD', # 梅红色
            'MaxPool2d': '#DDA0DD', # 梅红色
            'AvgPool1d': '#DDA0DD', # 梅红色
            'AvgPool2d': '#DDA0DD', # 梅红色
        }
        
        # 绘制每层
        for i, layer in enumerate(layers):
            x_pos = layer_spacing * (i + 1)
            
            # 确定颜色
            color = layer_colors.get(layer['type'], '#E0E0E0')
            
            # 确定盒子大小（基于参数量）
            if layer['params'] > 0:
                box_width = min(0.5 + np.log10(layer['params']) / 20, 1.5)
            else:
                box_width = 0.5
            
            box_height = 0.8
            
            # 绘制层盒子
            rect = FancyBboxPatch(
                (x_pos - box_width/2, 5 - box_height/2),
                box_width, box_height,
                boxstyle="round,pad=0.05",
                facecolor=color,
                edgecolor='black',
                linewidth=1.5
            )
            ax.add_patch(rect)
            
            # 添加层名称
            layer_name = layer['name'].split('.')[-1]  # 只取最后一部分
            ax.text(x_pos, 5, layer_name, 
                   ha='center', va='center', fontsize=8, fontweight='bold')
            
            # 添加层类型
            ax.text(x_pos, 5 - box_height/2 - 0.3, layer['type'], 
                   ha='center', va='top', fontsize=7, style='italic')
    
    def _draw_simplified_network(self, ax, model: nn.Module, stage: int):
        """绘制简化的网络结构，只展示核心模块和数据流向"""
        
        # 获取模型的深度信息
        depth = getattr(model, 'depth', 4)  # 默认深度为4
        
        # 根据MSDAF_Net结构绘制模块
        # 输入层
        ax.text(2, 11, "输入\n(1×256×256)", ha='center', va='center', 
                fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray'))
        
        # 根据深度确定编码器模块
        encoder_modules = [
            ("MultiScaleConv\n(8通道)", 2, 10),
            ("DownSample", 2, 9),
            ("MultiScaleConv\n(64通道)", 2, 8),
            ("DownSample", 2, 7),
            ("MultiScaleConv\n(128通道)\nRSM", 2, 6)
        ]
        
        # 根据深度添加额外的编码器层
        if depth >= 4:
            encoder_modules.append(("DownSample", 2, 5))
            encoder_modules.append(("MultiScaleConv\n(256通道)\nRSM", 2, 4))
            
        if depth == 6:
            encoder_modules.append(("DownSample", 2, 3))
            encoder_modules.append(("MultiScaleConv\n(384通道)\nRSM", 2, 2))
        
        # 绘制编码器模块
        for name, x, y in encoder_modules:
            self._draw_module_box(ax, x, y, name, encoder_color=True)
        
        # 根据深度确定解码器模块
        decoder_modules = []
        
        if depth == 3:
            # 3层结构
            decoder_modules = [
                ("UpSample", 7, 8),
                ("MultiScaleConv\n(64通道)\nRSM", 7, 8),
                ("UpSample", 7, 9),
                ("MultiScaleConv\n(8通道)", 7, 9)
            ]
            # 添加跳跃连接
            skip_connections = [
                (2, 8, 7, 8),  # MultiScaleConv (64通道)
                (2, 10, 7, 9) # MultiScaleConv (8通道)
            ]
            
        elif depth == 4:
            # 4层结构
            decoder_modules = [
                ("UpSample", 7, 6),
                ("MultiScaleConv\n(128通道)\nRSM", 7, 6),
                ("UpSample", 7, 8),
                ("MultiScaleConv\n(64通道)\nRSM", 7, 8),
                ("UpSample", 7, 9),
                ("MultiScaleConv\n(8通道)", 7, 9)
            ]
            # 添加跳跃连接
            skip_connections = [
                (2, 6, 7, 6),  # MultiScaleConv (128通道)
                (2, 8, 7, 8),  # MultiScaleConv (64通道)
                (2, 10, 7, 9)  # MultiScaleConv (8通道)
            ]
            
        elif depth == 5:
            # 5层结构
            decoder_modules = [
                ("UpSample", 7, 6),
                ("MultiScaleConv\n(256通道)\nRSM", 7, 6),
                ("UpSample", 7, 7),
                ("MultiScaleConv\n(128通道)\nRSM", 7, 7),
                ("UpSample", 7, 8),
                ("MultiScaleConv\n(64通道)\nRSM", 7, 8),
                ("UpSample", 7, 9),
                ("MultiScaleConv\n(8通道)", 7, 9)
            ]
            # 添加跳跃连接
            skip_connections = [
                (2, 6, 7, 6),  # MultiScaleConv (256通道)
                (2, 8, 7, 8),  # MultiScaleConv (64通道)
                (2, 10, 7, 9)  # MultiScaleConv (8通道)
            ]
            
        else:  # depth == 6
            # 6层结构
            decoder_modules = [
                ("UpSample", 7, 3),
                ("MultiScaleConv\n(384通道)\nRSM", 7, 3),
                ("UpSample", 7, 4),
                ("MultiScaleConv\n(256通道)\nRSM", 7, 4),
                ("UpSample", 7, 6),
                ("MultiScaleConv\n(128通道)\nRSM", 7, 6),
                ("UpSample", 7, 8),
                ("MultiScaleConv\n(64通道)\nRSM", 7, 8),
                ("UpSample", 7, 9),
                ("MultiScaleConv\n(8通道)", 7, 9)
            ]
            # 添加跳跃连接
            skip_connections = [
                (2, 6, 7, 6),  # MultiScaleConv (128通道)
                (2, 8, 7, 8),  # MultiScaleConv (64通道)
                (2, 10, 7, 9)  # MultiScaleConv (8通道)
            ]
        
        # 绘制解码器模块
        for name, x, y in decoder_modules:
            self._draw_module_box(ax, x, y, name, encoder_color=False)
        
        # 输出层
        ax.text(10, 9.5, "输出\n(1×256×256)", ha='center', va='center', 
                fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))
        
        # 添加数据流箭头
        # 输入到第一个编码器
        ax.arrow(2, 10.7, 0, -0.5, head_width=0.2, head_length=0.1, fc='blue', ec='blue')
        
        # 编码器内部连接
        for i in range(len(encoder_modules)-1):
            x1, y1 = encoder_modules[i][1], encoder_modules[i][2]
            x2, y2 = encoder_modules[i+1][1], encoder_modules[i+1][2]
            ax.arrow(x1, y1-0.4, 0, y2-y1+0.3, head_width=0.15, head_length=0.1, fc='blue', ec='blue')
        
        # 编码器到解码器的连接
        last_encoder = encoder_modules[-1]
        ax.arrow(last_encoder[1]+0.7, last_encoder[2], 
               7-last_encoder[1]-1.4, 0, 
               head_width=0.15, head_length=0.1, fc='red', ec='red')
        
        # 解码器到输出
        ax.arrow(7.7, 9, 2, 0.5, head_width=0.15, head_length=0.1, fc='green', ec='green')
        ax.arrow(9.5, 9.5, 0, 0, head_width=0.15, head_length=0.1, fc='green', ec='green')
        
        # 添加跳跃连接
        for x1, y1, x2, y2 in skip_connections:
            # 水平线
            ax.plot([x1+0.7, x2-0.7], [y1, y2], 'g--', linewidth=2, alpha=0.7)
            # 箭头指示数据流方向
            ax.annotate('', xy=(x2-0.7, y2), xytext=(x2-1.2, y2),
                       arrowprops=dict(arrowstyle='->', color='green', lw=2))
        
        # 添加模块说明
        ax.text(0.5, 7, "编码器\n特征提取", ha='center', va='center', 
                fontsize=11, fontweight='bold', color='blue', rotation=90)
        
        ax.text(8, 7, "解码器\n特征重建", ha='center', va='center', 
                fontsize=11, fontweight='bold', color='green', rotation=90)
        
        ax.text(5, 1, f"当前网络深度: {depth}\n\n核心模块说明:\n• MultiScaleConv: 多尺度卷积融合\n• RSM: 残差收缩模块\n• DownSample: 下采样层\n• UpSample: 上采样层\n• 虚线: 跳跃连接，传递细节信息", 
                ha='center', va='top', fontsize=9, 
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow'))
    
    def _draw_module_box(self, ax, x, y, text, encoder_color=True):
        """绘制模块盒子"""
        # 根据是编码器还是解码器选择颜色
        if encoder_color:
            color = '#6495ED'  # 蓝色系
        else:
            color = '#90EE90'  # 绿色系
        
        # 绘制矩形
        rect = FancyBboxPatch(
            (x-0.7, y-0.4),
            1.4, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor='black',
            linewidth=1.5,
            alpha=0.8
        )
        ax.add_patch(rect)
        
        # 添加文本
        ax.text(x, y, text, ha='center', va='center', fontsize=9, fontweight='bold')
    
    def _draw_u_shape_network(self, ax, structure: Dict[str, Any], stage: int):
        """绘制U型网络结构（保留旧方法以备兼容）"""
        layers = structure['layers']
        if not layers:
            return
        
        # 为每层分配颜色
        layer_colors = {
            'Conv2d': '#4A90E2',    # 蓝色
            'Linear': '#7ED321',    # 绿色
            'Dropout': '#F5A623',   # 橙色
            'BatchNorm2d': '#F8E71C', # 黄色
            'MaxPool2d': '#BD10E0',  # 紫色
            'AvgPool2d': '#BD10E0',  # 紫色
            'ConvTranspose2d': '#50E3C2', # 青色
        }
        
        # 提取主要组件（编码器、解码器、跳跃连接）
        encoder_layers = []
        decoder_layers = []
        bottleneck = None
        
        # 简单的分析，假设命名遵循规律
        for layer in layers:
            name = layer['name']
            if 'c' in name and any(digit in name for digit in '123456'):
                # 编码器卷积层
                if not bottleneck:
                    encoder_layers.append(layer)
                else:
                    decoder_layers.append(layer)
            elif 'd' in name and any(digit in name for digit in '123456'):
                # 下采样层
                encoder_layers.append(layer)
            elif 'u' in name and any(digit in name for digit in '123456'):
                # 上采样层
                decoder_layers.append(layer)
            elif 'r' in name and any(digit in name for digit in '123456'):
                # RSM块，可能是瓶颈层
                if not bottleneck:
                    bottleneck = layer
        
        # 如果没有找到瓶颈层，使用最后一个编码器层作为瓶颈
        if not bottleneck and encoder_layers:
            bottleneck = encoder_layers[-1]
            encoder_layers = encoder_layers[:-1]
        
        # 绘制编码器（左侧，从上到下）
        encoder_count = len(encoder_layers)
        for i, layer in enumerate(encoder_layers):
            y_pos = 14 - i * 2  # 从顶部开始，向下排列
            x_pos = 5  # 左侧位置
            
            # 确定颜色
            color = layer_colors.get(layer['type'], '#CCCCCC')
            
            # 绘制层盒子
            self._draw_layer_box(ax, x_pos, y_pos, layer, color)
            
            # 添加连接线
            if i > 0:
                prev_y = 14 - (i-1) * 2
                ax.arrow(x_pos + 0.7, prev_y - 0.3, 0, -1.4, 
                        head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # 绘制瓶颈层（中间）
        if bottleneck:
            y_pos = 14 - encoder_count * 2
            x_pos = 10  # 中间位置
            color = layer_colors.get(bottleneck['type'], '#FF6B6B')  # 红色表示瓶颈
            
            # 绘制层盒子
            self._draw_layer_box(ax, x_pos, y_pos, bottleneck, color, is_bottleneck=True)
            
            # 连接编码器和瓶颈
            if encoder_layers:
                ax.arrow(5.7, 14 - (encoder_count-1) * 2 - 0.3, 
                       3.8, 0, head_width=0.15, head_length=0.1, 
                       fc='black', ec='black')
        
        # 绘制解码器（右侧，从下到上）
        decoder_count = len(decoder_layers)
        for i, layer in enumerate(decoder_layers):
            y_pos = 2 + i * 2  # 从底部开始，向上排列
            x_pos = 15  # 右侧位置
            
            # 确定颜色
            color = layer_colors.get(layer['type'], '#CCCCCC')
            
            # 绘制层盒子
            self._draw_layer_box(ax, x_pos, y_pos, layer, color)
            
            # 添加连接线
            if i > 0:
                prev_y = 2 + (i-1) * 2
                ax.arrow(x_pos - 0.7, prev_y + 0.3, 0, 1.4, 
                        head_width=0.15, head_length=0.1, fc='black', ec='black')
        
        # 连接瓶颈和解码器
        if bottleneck and decoder_layers:
            ax.arrow(10.7, 14 - encoder_count * 2 - 0.3, 
                   3.8, 0, head_width=0.15, head_length=0.1, 
                   fc='black', ec='black')
            
            ax.arrow(15, 2 + 0.3, 0, 12 - encoder_count * 2, 
                   head_width=0.15, head_length=0.1, 
                   fc='black', ec='black')
        
        # 添加图例
        self._add_legend(ax)
        
        # 添加区域标签
        ax.text(2, 15, "编码器 (Encoder)", fontsize=14, fontweight='bold', color='blue')
        ax.text(8.5, 15, "瓶颈层 (Bottleneck)", fontsize=14, fontweight='bold', color='red')
        ax.text(12, 15, "解码器 (Decoder)", fontsize=14, fontweight='bold', color='green')
    
    def _draw_layer_box(self, ax, x_pos, y_pos, layer, color, is_bottleneck=False):
        """绘制单个层盒子"""
        # 确定盒子大小
        if is_bottleneck:
            box_width, box_height = 1.5, 1.2
            font_size = 10
        else:
            box_width, box_height = 1.2, 1.0
            font_size = 9
        
        # 绘制层盒子
        rect = FancyBboxPatch(
            (x_pos - box_width/2, y_pos - box_height/2),
            box_width, box_height,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=1.5
        )
        ax.add_patch(rect)
        
        # 提取层名称的关键部分
        name_parts = layer['name'].split('.')
        short_name = name_parts[-1] if name_parts else layer['name']
        
        # 添加层名称
        ax.text(x_pos, y_pos + 0.2, short_name, 
               ha='center', va='center', fontsize=font_size, fontweight='bold')
        
        # 添加层类型（简化）
        type_name = layer['type'].replace('2d', '').replace('1d', '')
        ax.text(x_pos, y_pos - 0.4, type_name, 
               ha='center', va='top', fontsize=font_size-2, style='italic')
    
    def _add_legend(self, ax):
        """添加图例"""
        legend_items = [
            ('Conv2d', '#4A90E2'),
            ('BatchNorm2d', '#F8E71C'),
            ('Dropout', '#F5A623'),
            ('MaxPool2d', '#BD10E0'),
            ('ConvTranspose2d', '#50E3C2'),
        ]
        
        for i, (label, color) in enumerate(legend_items):
            y_pos = 1 - i * 0.5
            rect = patches.Rectangle((0.5, y_pos), 0.3, 0.3, 
                                 facecolor=color, edgecolor='black')
            ax.add_patch(rect)
            ax.text(0.9, y_pos + 0.15, label, fontsize=10, va='center')
        
        # 添加标题
        ax.text(10, 15.5, '图例', ha='center', va='center', 
                fontsize=12, fontweight='bold')
    
    def compare_models(self, model_before: nn.Module, model_after: nn.Module, 
                      stage: int) -> str:
        """
        比较训练前后的模型结构
        
        Args:
            model_before: 训练前的模型
            model_after: 训练后的模型
            stage: 阶段编号
            
        Returns:
            保存的比较图路径
        """
        # 确保字体配置正确
        configure_chinese_font()
        
        # 分析两个模型
        structure_before = self.analyze_model_structure(model_before)
        structure_after = self.analyze_model_structure(model_after)
        
        # 创建比较图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 12))
        
        # 绘制训练前模型
        ax1.set_title(f"阶段 {stage} - 训练前网络架构", fontsize=14, fontweight='bold')
        self._draw_network_structure(ax1, structure_before, stage)
        
        # 绘制训练后模型
        ax2.set_title(f"阶段 {stage} - 训练后网络架构", fontsize=14, fontweight='bold')
        self._draw_network_structure(ax2, structure_after, stage)
        
        # 添加比较信息
        params_diff = structure_after['total_params'] - structure_before['total_params']
        layers_diff = len(structure_after['layers']) - len(structure_before['layers'])
        
        comparison_text = (
            f"参数量变化: {params_diff:+,}\n"
            f"层数变化: {layers_diff:+}\n"
        )
        
        fig.text(0.5, 0.02, comparison_text, ha='center', va='bottom', 
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 保存比较图
        stage_dir = os.path.join(self.output_dir, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(stage_dir, f"network_comparison_{timestamp}.png")
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"网络架构比较图已保存至: {save_path}")
        return save_path
    
    def save_model_metadata(self, model: nn.Module, stage: int, 
                           config: Dict[str, Any], is_before_training: bool = True):
        """
        保存模型元数据
        
        Args:
            model: PyTorch模型
            stage: 阶段编号
            config: 模型配置
            is_before_training: 是否为训练前的模型
        """
        structure = self.analyze_model_structure(model)
        
        metadata = {
            'stage': stage,
            'is_before_training': is_before_training,
            'save_time': datetime.now().isoformat(),
            'config': config,
            'structure': structure
        }
        
        stage_dir = os.path.join(self.output_dir, f"stage_{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "before" if is_before_training else "after"
        metadata_path = os.path.join(stage_dir, f"{prefix}_training_metadata_{timestamp}.json")
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"模型元数据已保存至: {metadata_path}")
        return metadata_path

class NetworkVisualizationManager:
    """网络可视化管理器，专门用于第四、五阶段"""
    
    def __init__(self, model_manager, output_dir=None):
        """
        初始化可视化管理器
        
        Args:
            model_manager: 模型管理器实例
            output_dir: 输出目录
        """
        self.model_manager = model_manager
        self.visualizer = NetworkVisualizer(output_dir)
        self.stage_models = {}  # 存储训练前的模型
        
    def capture_model_before_training(self, model: nn.Module, stage: int, 
                                    config: Dict[str, Any]):
        """
        在训练前捕获模型状态
        
        Args:
            model: 训练前的模型
            stage: 阶段编号
            config: 模型配置
        """
        # 保存模型引用用于后续比较
        self.stage_models[stage] = {
            'before': model,
            'config': config
        }
        
        # 生成训练前的可视化
        self.visualizer.visualize_network_architecture(
            model, stage, "训练前", "before_training.png"
        )
        
        # 保存元数据
        self.visualizer.save_model_metadata(model, stage, config, is_before_training=True)
        
        print(f"阶段 {stage} 训练前模型已捕获并可视化")
    
    def capture_model_after_training(self, model: nn.Module, stage: int, 
                                   config: Dict[str, Any]):
        """
        在训练后捕获模型状态
        
        Args:
            model: 训练后的模型
            stage: 阶段编号
            config: 模型配置
        """
        # 检查是否有训练前的模型
        if stage not in self.stage_models:
            print(f"警告: 未找到阶段 {stage} 的训练前模型，跳过比较")
            return
        
        before_model = self.stage_models[stage]['before']
        
        # 生成训练后的可视化
        self.visualizer.visualize_network_architecture(
            model, stage, "训练后", "after_training.png"
        )
        
        # 生成比较可视化
        self.visualizer.compare_models(before_model, model, stage)
        
        # 保存元数据
        self.visualizer.save_model_metadata(model, stage, config, is_before_training=False)
        

        
        print(f"阶段 {stage} 训练后模型已捕获并可视化")
    


    
    def reset_stage_model(self, stage: int, original_config: Dict[str, Any]):
        """
        重置阶段模型为原始未训练状态
        
        Args:
            stage: 阶段编号
            original_config: 原始配置
            
        Returns:
            重置后的模型
        """
        from model import MSDAF_dropout_model  # 假设这是模型定义
        
        # 创建新的未训练模型
        reset_model = MSDAF_dropout_model(
            depth=original_config.get('network_depth', 4),
            channel_multiplier=original_config.get('channel_multiplier', 1.0)
        )
        
        # 确保模型处于训练模式
        reset_model.train()
        
        # 更新存储的模型引用
        if stage in self.stage_models:
            self.stage_models[stage]['before'] = reset_model
        
        print(f"阶段 {stage} 模型已重置为未训练状态")
        return reset_model
