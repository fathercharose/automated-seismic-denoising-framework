import torch
from torch import nn
from torch.nn import functional as F


class SoftThreshold(nn.Module):
    def __init__(self, channels):
        super(SoftThreshold, self).__init__()
        # 使用自适应平均池化层对输入进行池化操作
        # Using adaptive average pooling layer to pool the input
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 全连接层实现对输入通道的线性变换
        # Fully connected layer to perform linear transformation on input channels
        self.fc = nn.Sequential(
            nn.Linear(channels, channels, bias=True),  # 输入输出大小相同的全连接层
            nn.BatchNorm1d(channels),  # 批标准化层
            nn.ReLU(inplace=True),  # 非线性激活函数ReLU
            nn.Linear(channels, channels, bias=True),  # 输入输出大小相同的全连接层
            nn.Sigmoid()  # Sigmoid激活函数
        )

    def forward(self, x):
        abs_x = torch.abs(x)  # 计算输入张量的绝对值
        avg_x = self.avg_pool(abs_x).view(x.size(0), -1)  # 平均池化操作后将张量形状调整为(batch_size, num_channels)
        alpha = self.fc(avg_x)  # 经过全连接层计算软阈值的系数alpha
        threshold = alpha * avg_x  # 计算软阈值
        threshold = threshold.view(x.size(0), x.size(1), 1, 1)  # 将软阈值扩展为与输入张量相同的形状
        return torch.sign(x) * torch.relu(torch.abs(x) - threshold)  # 返回软阈值处理后的张量


# 残差收缩模块
# Shrinkage Mapping module
class RSM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(RSM, self).__init__()
        # 第一个卷积层
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
        # 批标准化层
        # Batch normalization layer
        self.BN1 = nn.BatchNorm2d(out_channels)
        # 非线性激活函数ReLU
        # Non-linear activation function ReLU
        self.Relu1 = nn.ReLU(inplace=True)
        # 第二个卷积层
        # Second convolutional layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True)
        # 批标准化层
        # Batch normalization layer
        self.BN2 = nn.BatchNorm2d(out_channels)
        # 非线性激活函数ReLU
        # Non-linear activation function ReLU
        self.Relu2 = nn.ReLU(inplace=True)
        # SoftThreshold模块
        # SoftThreshold module
        self.soft_threshold = SoftThreshold(out_channels)
        # 非线性激活函数ReLU
        # Non-linear activation function ReLU
        self.Relu3 = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x  # 捷径连接
        out = self.BN1(self.conv1(x))  # 第一个卷积层操作
        out = self.Relu1(out)  # ReLU激活函数
        out = self.conv2(out)  # 第二个卷积层操作
        out = self.BN2(out)  # 批标准化层
        out = self.Relu2(out)  # ReLU激活函数
        out = self.soft_threshold(out)  # 软阈值处理
        out = identity + out  # 捷径连接加和
        out = self.Relu3(out)  # ReLU激活函数
        return out

# 定义一个卷积块类，包括两次卷积操作和激活函数
class Conv_Block(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Conv_Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(),
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )

    def forward(self, x):
        return self.layer(x)

# 定义下采样类
class DownSample(nn.Module):
    def __init__(self, channel):
        super(DownSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(channel),
            nn.ReLU()
        )

    def forward(self, x):
        return self.layer(x)

# 定义上采样类
class UpSample(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(UpSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1, 1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU()
        )

    def forward(self, x, skip_connection):
        x = F.interpolate(x, scale_factor=2, mode='nearest')  # 上采样
        x = self.layer(x)  # 通道调整
        return torch.cat((x, skip_connection), dim=1)  # 拼接

# 定义UNet网络
class U_RSM(nn.Module):
    def __init__(self, num_classes):
        super(U_RSM, self).__init__()
        # 编码器部分
        self.c1 = Conv_Block(1, 8)
        self.d1 = DownSample(8)
        self.c2 = Conv_Block(8, 64)
        self.d2 = DownSample(64)
        self.c3 = Conv_Block(64, 128)
        self.r3 = RSM(128, 128)
        self.d3 = DownSample(128)
        self.c4 = Conv_Block(128, 256)
        self.r4 = RSM(256, 256)

        # 解码器部分
        self.u1 = UpSample(256, 128)  # 输入256，输出128
        self.c5 = Conv_Block(256, 128)  # 拼接后通道数 128 + 128 = 256
        self.r5 = RSM(128, 128)
        self.u2 = UpSample(128, 64)  # 输入128，输出64
        self.c6 = Conv_Block(128, 64)  # 拼接后通道数 64 + 64 = 128
        self.r6 = RSM(64, 64)
        self.u3 = UpSample(64, 8)  # 输入64，输出8
        self.c7 = Conv_Block(16, 8)  # 拼接后通道数 8 + 8 = 16

        # 输出层
        self.out = nn.Conv2d(8, num_classes, 3, 1, 1)

    def forward(self, x):
        # 编码过程
        R1 = self.c1(x)
        R2 = self.c2(self.d1(R1))
        R3 = self.c3(self.d2(R2))
        R4 = self.c4(self.d3(R3))

        # 解码过程
        O1 = self.c5(self.u1(R4, R3))  # 上采样并拼接 R3
        O2 = self.c6(self.u2(O1, R2))  # 上采样并拼接 R2
        O3 = self.c7(self.u3(O2, R1))  # 上采样并拼接 R1

        return self.out(O3)

# 测试网络
if __name__ == '__main__':
    x = torch.randn(1, 1, 256, 256)  # 输入张量
    net = U_RSM(num_classes=1)  # 创建网络
    print(net(x).shape)  # 输出结果形状
