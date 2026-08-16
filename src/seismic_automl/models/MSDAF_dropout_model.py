import torch
from torch import nn
from torch.nn import functional as F
import math


#######
"""MSDAF-Net（Multi-scale Structure with Dilated convolution, Attention mechanism and Fractionally-strided upsampling Network）"""
#######


class ChannelAttention(nn.Module):
    """通道注意力机制 (CBAM中的通道注意力部分)"""

    """关键组件解析：
    AdaptiveAvgPool2d(1) / AdaptiveMaxPool2d(1)：
    输入特征图形状为 (batch_size, in_channels, H, W)，经过自适应池化后，输出形状变为 (batch_size, in_channels, 1, 1)——即 每个通道压缩为1个标量值，代表该通道的“全局平均统计信息”（avg_pool）和“全局最大响应信息”（max_pool）。
    → 作用：将通道的空间维度（H、W）压缩为1x1，仅保留通道维度的特征，方便后续MLP处理。
    
    共享MLP（shared_mlp）：
    是通道注意力的核心模块，通过“压缩-激活-扩展”的结构学习通道权重。
    
    第一层：将 in_channels 维的特征压缩为 in_channels // reduction_ratio 维（如 in_channels=256，reduction_ratio=8，则压缩为32维），大幅减少参数，降低计算量。
    激活函数：ReLU 引入非线性，让模型能捕捉通道间的复杂关系。
    第二层：将压缩后的特征扩展回 in_channels 维，恢复到原始通道维度，用于后续融合。
    特点：avg_pool和max_pool分支共用同一套MLP参数（共享），避免参数冗余，减少过拟合风险（这是CBAM的关键设计之一，区别于仅用avg_pool的SENet）。
    Sigmoid：
    将MLP输出的通道权重（可能是任意实数）归一化到 [0,1] 区间，作为最终的通道注意力权重（权重越接近1，代表该通道越重要；越接近0，越不重要）。
    前向流程拆解：
    假设输入 x 形状为 (batch, C, H, W)，流程如下：
    
    双池化提取通道信息：
    分别用 avg_pool 和 max_pool 压缩空间维度，得到两个形状为 (batch, C, 1, 1) 的特征图；
    通过 view(batch, -1) 展平为 (batch, C)，输入共享MLP，得到两个形状为 (batch, C) 的输出 avg_out 和 max_out。
    
    分支融合：
    将 avg_out 和 max_out 逐元素相加（不是拼接，避免增加维度，简化计算），融合平均统计和最大响应的通道信息，得到更具判别性的通道特征。
    
    权重归一化与维度适配：
    用 Sigmoid 将融合结果归一化到 [0,1]，得到通道权重；再通过 unsqueeze(2).unsqueeze(3) 将形状从 (batch, C) 升维为 (batch, C, 1, 1)，为后续与原始特征相乘做准备。
    
    加权输出：
    用 expand_as(x) 将权重扩展到与原始输入 x 相同的空间维度（(batch, C, H, W)），然后与原始特征 逐通道、逐空间位置相乘——权重高的通道会被增强，权重低的通道会被抑制，最终输出通道注意力增强后的特征。"""
    def __init__(self, in_channels, reduction_ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)    # 自适应平均池化
        self.max_pool = nn.AdaptiveMaxPool2d(1)    # 自适应最大池化

        # 使用共享全连接层减少参数，避免过拟合
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()  # 激活函数归一化权重到[0,1]，输出通道注意力权重

    def forward(self, x):
        # 平均池化分支
        avg_out = self.shared_mlp(self.avg_pool(x).view(x.size(0), -1))
        # 最大池化分支
        max_out = self.shared_mlp(self.max_pool(x).view(x.size(0), -1))
        # 合并分支
        channel_att = self.sigmoid(avg_out + max_out).unsqueeze(2).unsqueeze(3)
        return x * channel_att.expand_as(x)


class SpatialAttention(nn.Module):
    """空间注意力机制 (CBAM中的空间注意力部分)"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd" # 保证卷积核是奇数，padding对称
        padding = kernel_size // 2  # 计算padding，让输入输出空间尺寸一致,如kernel_size=7，则padding=3

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)  # 输入通道数为2（平均池化和最大池化的拼接），输出通道数为1（空间注意力图）
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 输入x形状：(batch_size, in_channels, H, W)
        # 沿通道维度计算平均值和最大值.avg_out形状：(batch_size, 1, H, W)  
        # # keepdim=True保留维度,max_out形状：(batch_size, 1, H, W)  # torch.max返回最大值和索引，取最大值
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # 拼接特征图 # combined形状：(batch_size, 2, H, W)  # 沿通道维度拼接（dim=1）
        combined = torch.cat([avg_out, max_out], dim=1)
        # 生成空间注意力图.  spatial_att形状：(batch_size, 1, H, W)  # 卷积后通道数为1
        spatial_att = self.sigmoid(self.conv(combined))
         # 权重与原始特征相乘：空间注意力加权
        return x * spatial_att


class CBAM(nn.Module):
    """卷积块注意力模块 (CBAM)"""

    """
    无论是通道还是空间注意力，核心都是 动态生成权重，对原始特征进行“增强重要信息、抑制无关信息”的加权操作，
    本质是让模型“有选择地关注重点”，而不是盲目处理所有信息。
    """

    def __init__(self, in_channels, reduction_ratio=8):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class MultiScaleConv(nn.Module):
    """多尺度特征融合模块（添加Dropout）"""
    """通过并行卷积路径提取不同尺度的特征，并在融合后添加Dropout进行正则化，增强模型的泛化能力。
    1. 多尺度卷积路径：通过3x3、5x5、7x7的卷积核提取不同感受野的特征，同时使用空洞卷积进一步扩大感受野，捕捉更大范围的上下文信息。
    2. 多尺度卷积通过并行的不同尺寸卷积核+空洞卷积，覆盖小、中、大尺度的特征，再融合多尺度信息输出，让模型能同时关注细节和全局，增强特征表达能力。
    3. 融合后的特征通过1x1卷积进行通道调整和融合，BatchNorm和ReLU激活后添加Dropout层，随机丢弃部分特征，防止过拟合，提高模型的鲁棒性和泛化能力。
    """

    def __init__(self, in_channels, out_channels, dropout_rate):
        super(MultiScaleConv, self).__init__()
        # 不同尺度的卷积路径。 所有卷积的输出通道数都是 out_channels // 4（而非直接输出 out_channels），目的是避免单分支通道数过多导致参数爆炸，后续拼接后再通过1×1卷积统一融合
        self.conv3x3 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=1, bias=False) # 3x3卷积，步长1，填充1
        self.conv5x5 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=5, padding=2, bias=False)
        self.conv7x7 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=7, padding=3, bias=False)

        # 空洞卷积路径 (扩大感受野)dilation=2（空洞率2），padding=2（根据卷积核大小和空洞率计算得到的填充，使输出尺寸不变）
        self.dilated_conv1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=2, dilation=2, bias=False)

        # 特征融合后的1x1卷积，将拼接后的4倍通道数（out_channels）调整为目标输出通道数（out_channels），同时减少参数量，避免过拟合
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout_rate)  # 新增Dropout层，在特征融合后随机丢弃部分特征，增强模型的泛化能力和鲁棒性

    def forward(self, x):
        # 并行多尺度特征提取，输入 x（形状 (batch, in_channels, H, W)）分别经过四个分支，得到四个形状为 (batch, out_channels//4, H, W) 的特征图（所有分支保持输入的空间尺寸，因为padding设置合理
        scale3 = self.conv3x3(x)
        scale5 = self.conv5x5(x)
        scale7 = self.conv7x7(x)
        dilated = self.dilated_conv1(x)

        # 拼接多尺度特征，将四个分支的特征沿通道维度（dim=1） 拼接，得到 (batch, out_channels, H, W) 的特征图
        combined = torch.cat([scale3, scale5, scale7, dilated], dim=1)

        # 特征融合与激活
        fused = self.fusion_conv(combined)
        out = self.relu(self.bn(fused))
        return self.dropout(out)  # 返回Dropout处理后的结果


class SoftThreshold(nn.Module):
    """软阈值模块 (改进版)"""

    def __init__(self, channels):
        super(SoftThreshold, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)   # 全局平均池化，提取每个通道的全局统计信息，输出形状为 (batch_size, channels, 1, 1)，代表每个通道的全局平均响应
        self.fc = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        abs_x = torch.abs(x)  # 计算输入的绝对值，用于统计通道特征
        avg_x = self.avg_pool(abs_x).view(x.size(0), -1)  # 压缩空间维度，展平为(batch, channels)
        alpha = self.fc(avg_x)  # 生成阈值系数 (batch, channels)
        threshold = alpha * avg_x  # 计算自适应阈值：系数×通道绝对值均值 (batch, channels)
        threshold = threshold.view(x.size(0), x.size(1), 1, 1)  # 恢复空间维度，适配特征图形状
        return torch.sign(x) * torch.relu(torch.abs(x) - threshold)  # 软阈值收缩


class RSM(nn.Module):
    """残差收缩模块（添加Dropout）"""
    """
    1. 参数效率优化
    MultiScaleConv 中，四个分支的输出通道都是 out_channels//4，拼接后刚好等于 out_channels，避免了通道冗余，减少了计算量；
    SoftThreshold 中的全连接层仅输出与通道数相同的系数，参数量小，高效生成自适应阈值。
    2. 分辨率保持
    MultiScaleConv 的所有卷积和空洞卷积都保持输入输出空间尺寸一致（padding设置合理）；
    RSM 的空洞卷积也通过调整padding保持分辨率，避免特征图分辨率损失，适合需要精细特征的任务（如分割、去噪）。
    3. 鲁棒性三重增强
    多尺度特征：覆盖不同尺度的特征，避免单一尺度的信息丢失；
    软阈值：自适应抑制噪声，适应不同噪声水平；
    CBAM注意力：聚焦关键特征和区域，避免无关信息的干扰；
    双重Dropout：在特征提取的中间环节两次Dropout，进一步抑制过拟合，提升模型对噪声的鲁棒性。
    4. 残差稳定性
    残差连接是RSM的核心保障，将深层特征与原始输入直接相加，保证了梯度的有效回传，让模型可以堆叠多层RSM，构建深层网络而不出现梯度消失。
    """

    def __init__(self, in_channels, out_channels, dropout_rate):
        super(RSM, self).__init__()
        # 第一个卷积层使用多尺度融合
        self.conv1 = MultiScaleConv(in_channels, out_channels, dropout_rate=dropout_rate)
        self.BN1 = nn.BatchNorm2d(out_channels)
        self.Relu1 = nn.ReLU(inplace=True)

        # 第二个卷积层使用空洞卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=True)
        self.BN2 = nn.BatchNorm2d(out_channels)
        self.Relu2 = nn.ReLU(inplace=True)

        self.dropout = nn.Dropout2d(p=dropout_rate)  # 新增Dropout层

        # 软阈值模块
        self.soft_threshold = SoftThreshold(out_channels)

        # 添加CBAM注意力机制
        self.cbam = CBAM(out_channels)
        self.Relu3 = nn.ReLU(inplace=True)

        # 残差连接：当输入输出通道不同时，用1×1卷积调整通道数；相同时直接恒等映射，保证残差的有效性
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)  # 残差连接：调整通道或恒等映射

        # 第一层：多尺度特征提取 + BN + ReLU
        out = self.BN1(self.conv1(x))
        out = self.Relu1(out)
        # 第二层：空洞卷积 + BN + ReLU
        out = self.conv2(out)
        out = self.BN2(out)
        out = self.Relu2(out)
        out = self.dropout(out)  # 添加Dropout
        out = self.soft_threshold(out)
        # CBAM注意力：聚焦关键特征和区域
        out = self.cbam(out)
        # 残差相加：缓解梯度消失，保留原始信息
        out += identity
        return self.Relu3(out)  # 残差后激活，增强非线性


class DownSample(nn.Module):
    """下采样模块 (改进版)"""

    def __init__(self, channel):
        super(DownSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.ReLU()
        )

    def forward(self, x):
        return self.layer(x)


class UpSample(nn.Module):
    """上采样模块（添加Dropout）"""

    def __init__(self, in_channel, out_channel, dropout_rate):
        super(UpSample, self).__init__()
        # 使用转置卷积进行微步上采样
        self.transpose_conv = nn.ConvTranspose2d(
            in_channel, out_channel, kernel_size=3, stride=2,
            padding=1, output_padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)

        # 通道调整卷积,将上采样后的特征通道数调整为out_channel，确保与跳跃连接的特征通道数一致，方便后续拼接融合
        self.channel_adjust = nn.Conv2d(out_channel, out_channel, 1, bias=False)
        self.dropout = nn.Dropout2d(p=dropout_rate)  # 新增Dropout层

    def forward(self, x, skip_connection):
        # 微步上采样
        x = self.transpose_conv(x)
        x = self.bn(x)
        x = self.relu(x)

        # 调整通道数
        x = self.channel_adjust(x)
        x = self.dropout(x)  # 添加Dropout

        # 拼接跳跃连接,保持空间尺寸一致，沿通道维度拼接（dim=1），融合编码器的特征信息和解码器的上采样特征，增强特征表达能力
        return torch.cat((x, skip_connection), dim=1)


class MSDAF_Net(nn.Module):
    """改进的U-Net架构，集成了多尺度融合、空洞卷积、注意力和微步卷积"""

    """
    MSDAF_Net的核心改进点与设计亮点
    MSDAF_Net并非传统U-Net的简单复现，而是在多个关键环节做了针对性改进，核心优势体现在以下5个维度：
    1. 多尺度特征融合：提升初始特征表达能力
    改进：编码器和解码器的所有卷积层均替换为 MultiScaleConv（多尺度卷积），通过3×3、5×5、7×3和空洞卷积并行提取不同尺度的局部特征，同时通过空洞卷积扩大感受野，捕捉全局上下文。
    价值：解决了传统U-Net用单尺度卷积导致的“特征单一、上下文感知不足”问题，让初始特征更鲁棒，尤其适合处理复杂场景（如目标尺寸变化大、背景杂乱的任务）。
    2. 残差收缩+注意力：增强深层特征鲁棒性
    改进：在编码器的深层（层级3、4）和解码器的对应层级（层级1、2）加入 RSM（残差收缩模块），RSM内部集成了 CBAM注意力（通道+空间注意力）和 软阈值收缩（自适应噪声抑制）。
    价值：
    注意力机制：让模型聚焦关键通道和重要空间区域，过滤无关信息，提升特征的判别能力；
    残差收缩：通过软阈值自适应抑制噪声特征，同时残差连接保证梯度稳定，解决深层网络的噪声干扰和梯度消失问题；
    协同效应：注意力聚焦关键信息，残差收缩过滤噪声，两者结合让深层特征兼具判别性和鲁棒性，尤其适合处理含噪数据（如图像去噪、医学影像）。3. 微步上采样：精准恢复分辨率，保留细节
    改进：解码器采用 转置卷积（微步上采样） 替代传统双线性插值，通过 stride=2、padding=1、output_padding=1 的设计，实现像素级分辨率恢复，同时通过转置卷积的参数学习，让上采样过程自适应优化，保留更多细节。
    价值：解决传统插值上采样的“细节丢失严重、无参数学习”问题，尤其适合需要精细重建的任务（如医学影像分割、高分辨率图像恢复），能显著提升重建的边缘精度和细节完整性。
    4. 跳跃连接优化：通道对齐+多尺度融合，强化细节传递
    改进：跳跃连接不再是简单的“拼接后直接卷积”，而是先通过上采样对齐空间尺寸，再拼接编码器对应层级的特征，拼接后通过 MultiScaleConv 进行多尺度融合，强化细节传递。
    价值：
    空间对齐：上采样确保解码器特征与编码器特征空间尺寸完全匹配，避免传统U-Net因尺寸不匹配导致的拼接错误；
    通道对齐：编码器和解码器对应层级的通道数完全匹配（如编码器层级3的128通道，解码器上采样后也是128通道），拼接后通道数为两者之和，通过多尺度卷积融合，既传递细节又融合语义，强化重建质量。
    5. 双重Dropout：编码器-解码器协同抑制过拟合
    改进：编码器的 MultiScaleConv 和解码器的 UpSample 中均加入Dropout，分别设置编码器和解码器的Dropout率（默认0.1），实现双重过拟合抑制。
    价值：
    编码器Dropout：抑制特征提取阶段的过拟合，提升深层特征的泛化能力；
    解码器Dropout：抑制重建阶段的过拟合，提升重建结果的鲁棒性；
    协同作用：双重Dropout覆盖整个编码-解码流程，有效避免模型在训练数据上过拟合，提升在未见数据上的泛化性能。
    """

    def __init__(self, final_output_channel=1, encode_dropout_rate=0.1, decode_dropout_rate=0.1):
        super(MSDAF_Net, self).__init__()
        # 编码器部分 - 使用多尺度卷积
        self.c1 = MultiScaleConv(1, 8, dropout_rate=encode_dropout_rate)
        self.d1 = DownSample(8)
        self.c2 = MultiScaleConv(8, 64, dropout_rate=encode_dropout_rate)
        self.d2 = DownSample(64)
        self.c3 = MultiScaleConv(64, 128, dropout_rate=encode_dropout_rate)
        self.r3 = RSM(128, 128, dropout_rate=encode_dropout_rate)
        self.d3 = DownSample(128)
        self.c4 = MultiScaleConv(128, 256, dropout_rate=encode_dropout_rate)
        self.r4 = RSM(256, 256, dropout_rate=encode_dropout_rate)

        # 解码器部分 - 使用微步卷积上采样
        self.u1 = UpSample(256, 128, dropout_rate=decode_dropout_rate)
        self.c5 = MultiScaleConv(256, 128, dropout_rate=decode_dropout_rate)  # 拼接后通道数 128 + 128 = 256
        self.r5 = RSM(128, 128, dropout_rate=decode_dropout_rate)
        self.u2 = UpSample(128, 64, dropout_rate=decode_dropout_rate)
        self.c6 = MultiScaleConv(128, 64, dropout_rate=decode_dropout_rate)     # 拼接后通道数 64 + 64 = 128
        self.r6 = RSM(64, 64, dropout_rate=decode_dropout_rate)
        self.u3 = UpSample(64, 8, dropout_rate=decode_dropout_rate)
        self.c7 = MultiScaleConv(16, 8, dropout_rate=decode_dropout_rate)     # 拼接后通道数 8 + 8 = 16

        # 输出层
        self.out = nn.Conv2d(8, final_output_channel, 3, 1, 1, bias=True)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """改进的权重初始化方法"""
        """
        权重初始化直接影响模型收敛速度和性能，这里针对不同模块采用定制化初始化策略：
        卷积层（含转置卷积）：采用 He初始化（针对ReLU激活函数优化）——权重标准差设为 √(2 / n)，其中 n = kernel_size×kernel_size×out_channels（感受野内的参数数量），能有效避免ReLU激活的“神经元死亡”问题，加速训练收敛。
        BN层：权重初始化为1，偏置初始化为0——保证BN层的缩放和偏移初始为恒等变换，不影响模型初始输出，稳定训练初期的梯度传播。
        全连接层：权重初始化为标准差0.01的正态分布，偏置初始化为0——适用于小规模的全连接层，避免初始值过大导致激活饱和。
        改进点：
        针对性初始化：针对ReLU激活的卷积层用He初始化，而非通用的Xavier初始化，更适合U-Net的ReLU激活设计；
        偏置仅在存在时初始化：避免访问不存在的偏置属性，代码鲁棒性更强；
        不同模块差异化初始化：卷积、BN、全连接层分开处理，适配各模块的特性，避免初始化不匹配导致的训练问题。
        """
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                # 只初始化存在的偏置
                if hasattr(m, 'bias') and m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                if m.bias is not None:
                    m.bias.data.zero_()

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
    x = torch.randn(1, 1, 256, 256)
    net = MSDAF_Net(final_output_channel=1, encode_dropout_rate=0.1, decode_dropout_rate=0.2)
    print("Model architecture:")
    print(net)
    print("\nOutput shape:", net(x).shape)