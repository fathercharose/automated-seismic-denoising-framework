"""
中英文字体配置模块
用于matplotlib中英文字体设置，支持中文（宋体）和英文（Times New Roman）混合显示
"""

import matplotlib.pyplot as plt
import matplotlib
import platform
import os

class FontConfig:
    """字体配置管理类"""
    
    def __init__(self):
        self.system = platform.system()
        self.font_configured = False
    
    def configure_font(self):
        """配置matplotlib中英文字体"""
        if self.font_configured:
            return
        
        try:
            # 根据用户要求配置字体：中文用宋体（SimSun），英文用Times New Roman
            plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
            # 关闭unicode负号转义，避免负号显示为方块
            plt.rcParams['axes.unicode_minus'] = False
            # 公式（$...$内的内容）使用STIX字体
            plt.rcParams['mathtext.fontset'] = 'stix'
            
            # 根据不同操作系统进行额外配置
            if self.system == "Windows":
                # Windows系统字体配置
                plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman', 'Microsoft YaHei', 'SimHei']
            elif self.system == "Darwin":  # macOS
                # macOS系统字体配置
                plt.rcParams['font.sans-serif'] = ['Songti SC', 'Times New Roman', 'PingFang SC', 'STHeiti']
            elif self.system == "Linux":
                # Linux系统字体配置
                plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman', 'WenQuanYi Micro Hei', 'DejaVu Sans']
            
            # 设置通用字体回退
            plt.rcParams['font.family'] = ['sans-serif']
            
            # 设置其他相关参数
            plt.rcParams['font.size'] = 10
            plt.rcParams['axes.titlesize'] = 12
            plt.rcParams['axes.labelsize'] = 10
            plt.rcParams['xtick.labelsize'] = 9
            plt.rcParams['ytick.labelsize'] = 9
            plt.rcParams['legend.fontsize'] = 9
            plt.rcParams['figure.titlesize'] = 14
            
            self.font_configured = True
            print("字体配置成功：中文（宋体）和英文（Times New Roman）混合显示")
            
        except Exception as e:
            print(f"字体配置失败，使用默认字体: {e}")
            # 使用默认字体
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
    
    def test_font(self):
        """测试字体配置是否正确"""
        self.configure_font()
        try:
            # 创建一个测试图表
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.set_title('中文字体测试：地震数据去噪模型 (Test Chinese Font: Seismic Data Denoising Model)', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('时间 (Time)', fontsize=12)
            ax.set_ylabel('振幅 (Amplitude)', fontsize=12)
            
            # 添加中英文混合文本
            ax.text(0.5, 0.5, '中文宋体测试\nEnglish Times New Roman Test\n数学公式: $E=mc^2$', 
                   ha='center', va='center', fontsize=12,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
            
            # 保存测试图表
            test_path = os.path.join(os.path.dirname(__file__), 'font_test.png')
            plt.savefig(test_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"字体测试图表已保存至: {test_path}")
            return True
            
        except Exception as e:
            print(f"字体测试失败: {e}")
            return False

# 全局字体配置实例
font_config = FontConfig()

# 便捷函数
def configure_chinese_font():
    """配置中文字体的便捷函数"""
    font_config.configure_font()

def test_chinese_font():
    """测试中文字体的便捷函数"""
    return font_config.test_font()

# 自动配置（导入时即配置）
configure_chinese_font()