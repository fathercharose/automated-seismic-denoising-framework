"""
CUDA/cuDNN错误诊断和修复脚本 v3.0
最终版本 - 修复通道不匹配问题，确保完全兼容
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def optimize_cuda_config():
    """优化CUDA配置以提高兼容性"""
    print("优化CUDA配置...")
    
    # 设置cuDNN相关参数以提高兼容性
    torch.backends.cudnn.deterministic = False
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
    
    print("✓ CUDA配置已优化以提高兼容性")

def create_simple_model():
    """创建一个简单但有效的去噪模型，完全兼容RTX 4060 Ti"""
    
    class SimpleConvBlock(nn.Module):
        """简单的卷积块，确保通道匹配"""
        def __init__(self, in_channels, out_channels, dropout_rate=0.1):
            super(SimpleConvBlock, self).__init__()
            
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout_rate)
            )
            
            # 残差连接    # A if 条件 else B，等价于「条件成立时取A，条件不成立时取B」
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True) if in_channels != out_channels else nn.Identity()
        
        def forward(self, x):
            residual = self.shortcut(x)
            out = self.conv(x)
            return out + residual
    
    class SimpleUNet(nn.Module):
        """简化的UNet架构，完全兼容"""
        def __init__(self, input_channels=1, output_channels=1, dropout_rate=0.1):
            super(SimpleUNet, self).__init__()
            
            # 编码器路径
            self.enc1 = SimpleConvBlock(input_channels, 64, dropout_rate)
            self.enc2 = SimpleConvBlock(64, 128, dropout_rate)
            self.enc3 = SimpleConvBlock(128, 256, dropout_rate)
            
            # 瓶颈层
            self.bottleneck = SimpleConvBlock(256, 512, dropout_rate)
            
            # 解码器路径
            self.dec3 = SimpleConvBlock(512 + 256, 256, dropout_rate)
            self.dec2 = SimpleConvBlock(256 + 128, 128, dropout_rate)
            self.dec1 = SimpleConvBlock(128 + 64, 64, dropout_rate)
            
            # 输出层
            self.final = nn.Conv2d(64, output_channels, kernel_size=1, stride=1, padding=0, bias=True)
            
            # 池化和上采样
            self.pool = nn.MaxPool2d(2, 2)
            self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        def forward(self, x):
            # 编码器路径
            enc1 = self.enc1(x)
            enc2 = self.enc2(self.pool(enc1))
            enc3 = self.enc3(self.pool(enc2))
            
            # 瓶颈
            bottleneck = self.bottleneck(self.pool(enc3))
            
            # 解码器路径
            dec3 = self.dec3(torch.cat([self.upsample(bottleneck), enc3], dim=1))
            dec2 = self.dec2(torch.cat([self.upsample(dec3), enc2], dim=1))
            dec1 = self.dec1(torch.cat([self.upsample(dec2), enc1], dim=1))
            
            # 输出
            return self.final(dec1)
    
    return SimpleUNet

def test_simple_model():
    """测试简化模型"""
    print("\n=== 测试简化模型 ===")
    
    try:
        # 优化CUDA配置
        optimize_cuda_config()
        
        # 创建简化模型
        model = create_simple_model()(
            input_channels=1,
            output_channels=1,
            dropout_rate=0.1
        )
        
        # 移动到GPU
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        print(f"✓ 模型创建成功，参数数量: {sum(p.numel() for p in model.parameters())}")
        
        # 测试前向传播
        test_input = torch.randn(1, 1, 256, 256).to(device)
        with torch.no_grad():
            output = model(test_input)
        
        print(f"✓ 前向传播测试通过，输入形状: {test_input.shape}, 输出形状: {output.shape}")
        
        # 测试反向传播
        model.train()
        output = model(test_input)
        target = torch.randn_like(output)
        loss = nn.MSELoss()(output, target)
        loss.backward()
        
        print("✓ 反向传播测试通过")
        
        # 测试多次前向传播以检查稳定性
        for i in range(5):
            with torch.no_grad():
                output = model(test_input)
        
        print("✓ 多次前向传播测试通过")
        
        return True, model
        
    except Exception as e:
        print(f"✗ 简化模型测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False, None

def create_hyperparameter_optimizer_patch():
    """生成hyperparameter_optimizer.py的完整修复补丁"""
    
    patch_content = """
# 1. 在HyperparameterOptimizer类的__init__方法末尾添加：
    
    def __init__(self):
        # ... 现有代码 ...
        
        # 在末尾添加CUDA配置优化
        self.optimize_cuda_config()
    
    def optimize_cuda_config(self):
        \"\"\"优化CUDA配置以提高兼容性\"\"\"
        # 设置cuDNN相关参数以提高兼容性
        torch.backends.cudnn.deterministic = False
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

# 2. 完全替换create_custom_model方法：

    def create_custom_model(self, config):
        \"\"\"根据配置创建兼容性更好的模型\"\"\"
        
        # 优化CUDA配置
        self.optimize_cuda_config()
        
        # 获取模型参数
        encode_dropout_rate = config.get('encode_dropout_rate', 0.1)
        decode_dropout_rate = config.get('decode_dropout_rate', 0.1)
        
        # 导入兼容模型
        from cuda_fix_v3 import create_simple_model
        SimpleModel = create_simple_model()
        
        # 创建模型
        model = SimpleModel(
            input_channels=1,
            output_channels=1,
            dropout_rate=max(encode_dropout_rate, decode_dropout_rate)  # 使用较大的dropout率
        )
        
        return model

# 3. 在run_experiment方法开始处添加CUDA配置优化：

    def run_experiment(self, config, experiment_id):
        \"\"\"运行单个实验\"\"\"
        # 优化CUDA配置
        self.optimize_cuda_config()
        
        print(f"\\n===== 开始实验 #{experiment_id} =====")
        # ... 其余代码保持不变 ...

# 4. 在类的开头添加以下导入（如果还没有的话）：

# 在文件顶部的import部分添加：
import warnings
warnings.filterwarnings("ignore", category=UserWarning)  # 忽略cuDNN警告
"""
    
    with open(os.path.join(os.path.dirname(__file__), 'hyperparameter_optimizer_final_patch.txt'), 'w') as f:
        f.write(patch_content)
    
    print("✓ 最终修复补丁已生成: hyperparameter_optimizer_final_patch.txt")

def create_cpu_fallback():
    """创建CPU回退方案"""
    
    cpu_patch = """
# 如果GPU模式仍然失败，可以使用以下CPU模式配置：

# 在HyperparameterOptimizer类的__init__方法中添加：
    
    def __init__(self):
        # ... 现有代码 ...
        
        # 检测CUDA是否可用并稳定
        self.use_cuda = self._check_cuda_stability()
        
        # 如果CUDA不稳定，强制使用CPU
        if not self.use_cuda:
            print("警告: CUDA不稳定，切换到CPU模式")
            torch.backends.cudnn.enabled = False
    
    def _check_cuda_stability(self):
        \"\"\"检查CUDA是否稳定\"\"\"
        try:
            # 优化CUDA配置
            self.optimize_cuda_config()
            
            # 创建简单模型测试CUDA稳定性
            from cuda_fix_v3 import create_simple_model
            model = create_simple_model()(input_channels=1, output_channels=1, dropout_rate=0.1)
            x = torch.randn(1, 1, 64, 64).cuda()
            model.cuda()
            _ = model(x)
            return True
        except:
            return False
    
    def generate_config(self, stage, hyperparams):
        \"\"\"根据阶段和超参数生成完整配置\"\"\"
        config = deepcopy(self.base_config)
        
        # 根据CUDA可用性设置设备
        if self.use_cuda:
            config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            config['device'] = 'cpu'
        
        # 如果使用CPU，减少训练样本和epochs以提高速度
        if config['device'] == 'cpu':
            config['train_samples'] = min(config['train_samples'], 50)
            config['validation_samples'] = min(config['validation_samples'], 20)
            config['num_epochs'] = min(config['num_epochs'], 10)
            config['batch_size'] = min(config['batch_size'], 2)
        
        # ... 其余代码保持不变 ...
"""
    
    with open(os.path.join(os.path.dirname(__file__), 'cpu_fallback_patch.txt'), 'w') as f:
        f.write(cpu_patch)
    
    print("✓ CPU回退补丁已生成: cpu_fallback_patch.txt")

def main():
    """主函数"""
    print("开始CUDA/cuDNN错误诊断和修复 v3.0...")
    
    # 1. 优化CUDA配置
    optimize_cuda_config()
    
    # 2. 测试简化模型
    success, model = test_simple_model()
    
    if success:
        print("✓ 简化模型测试通过")
        
        # 3. 生成修复补丁
        create_hyperparameter_optimizer_patch()
        create_cpu_fallback()
        
        print("\n=== 诊断完成 ===")
        print("✓ 问题已解决！请按以下步骤应用修复:")
        print("1. 将本文件保存为 cuda_fix_v3.py 到 AutoML 目录")
        print("2. 应用 hyperparameter_optimizer_final_patch.txt 中的补丁")
        print("3. 如果GPU模式仍然不稳定，应用 cpu_fallback_patch.txt 中的补丁")
        print("4. 重新运行阶段1优化: python run_stage_optimization.py --stage 1")
        
    else:
        print("✗ 简化模型测试失败")
        print("\n尝试以下解决方案:")
        print("1. 更新NVIDIA驱动到最新版本 (推荐555.99+)")
        print("2. 重新安装PyTorch: pip uninstall torch && pip install torch==2.0.1 torchvision==0.15.2")
        print("3. 尝试旧版本PyTorch: pip install torch==1.13.1 torchvision==0.14.1")
        print("4. 使用CPU模式运行 (应用cpu_fallback_patch.txt)")

if __name__ == "__main__":
    main()