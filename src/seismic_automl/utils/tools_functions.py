import numpy as np
import copy
import inspect
import torch.nn as nn
import torch
from torch.nn import functional as F
from matplotlib import pyplot as plt
import os
import pandas as pd
from scipy.fft import fft, fft2, fftshift

# ==================== 自制EarlyStopping 类（监控训练/验证损失停滞） ====================
class EarlyStopping:
    """
    早停类，独立监控训练损失和验证损失是否连续停滞。
    任意一个条件满足则触发停止。
    """

    def __init__(self, patience=10, verbose=False, delta=0):
        """
        Args:
            patience (int): 允许损失连续不下降的轮次数。默认: 10
            verbose (bool): 是否打印调试信息。默认: False
            delta (float): 被视为有提升的最小损失变化量。默认: 0
        """
        self.patience = patience
        self.verbose = verbose
        self.delta = delta

        # 训练损失监控
        self.train_counter = 0
        self.best_train_loss = None

        # 验证损失监控
        self.val_counter = 0
        self.best_val_loss = None

        self.best_model_state = None  # 用于保存最佳模型状态
        self.early_stop = False

    def __call__(self, train_loss, val_loss, model, epoch):
        """
        每轮结束时调用，更新状态并检查是否应早停。

        Args:
            train_loss: 当前轮次的训练集平均损失。
            val_loss: 当前轮次的验证集平均损失。
            model: 正在训练的模型。
            epoch: 当前轮次。
        """
        stop_reason = None
        current_val_loss = val_loss  # 为清晰起见，可以赋值给一个变量

        # 1. 监控训练损失是否停滞   #若单训练集损失停滞原因：模型未能有效学习，或者验证集可能较小或分布不均。
        if self.best_train_loss is None:
            # 首次调用，初始化最佳训练损失
            self.best_train_loss = train_loss
        else:
            if train_loss < self.best_train_loss - self.delta:
                # 训练损失有显著下降，重置计数器并更新最佳值
                if self.verbose:
                    print(
                        f'Epoch {epoch}: Training loss improved from {self.best_train_loss:.6f} to {train_loss:.6f}. Counter reset.')
                self.best_train_loss = train_loss
                self.train_counter = 0
            else:
                # 训练损失未下降，计数器加1
                self.train_counter += 1
                if self.verbose:
                    print(
                        f'Epoch {epoch}: Training loss did not improve. Counter: {self.train_counter}/{self.patience}')
                if self.train_counter >= self.patience:
                    self.early_stop = True
                    stop_reason = f"Training loss did not improve for {self.patience} consecutive epochs."

        # 2. 监控验证损失是否停滞 (与训练损失监控逻辑独立)  # 若单验证集损失停滞原因：过拟合
        if self.best_val_loss is None:
            # 首次调用，初始化最佳验证损失
            self.best_val_loss = current_val_loss
            # 首次见到验证损失时，保存模型状态是一个好习惯
            self.best_model_state = copy.deepcopy(model.state_dict())
        else:
            if current_val_loss < self.best_val_loss - self.delta:
                # 验证损失有显著下降，重置计数器并更新最佳值
                if self.verbose:
                    print(
                        f'Epoch {epoch}: Validation loss improved from {self.best_val_loss:.6f} to {current_val_loss:.6f}. Counter reset.')
                self.best_val_loss = current_val_loss
                self.val_counter = 0
                # 当验证损失创新低时，保存当前模型为最佳模型
                self.best_model_state = copy.deepcopy(model.state_dict())
            else:
                # 验证损失未下降，计数器加1
                self.val_counter += 1
                if self.verbose:
                    print(
                        f'Epoch {epoch}: Validation loss did not improve. Counter: {self.val_counter}/{self.patience}')
                if self.val_counter >= self.patience:
                    self.early_stop = True
                    # 如果训练损失条件也同时触发，此原因会覆盖前者，但无伤大雅
                    stop_reason = f"Validation loss did not improve for {self.patience} consecutive epochs."

        # 3. 检查是否满足任一停止条件
        if self.early_stop and stop_reason:
            print(f"Early stopping triggered at epoch {epoch}: {stop_reason}")

    def load_best_model(self, model):
        """加载早停时保存的最佳模型状态（通常是验证损失最低的模型）。"""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            print("Best model weights (based on validation loss) restored.")
        else:
            print("No best model state found. Using the model's final weights.")


# 结合MSE和SSIM损失
class HybridLoss(nn.Module):
    def __init__(self, alpha=0.8):
        super().__init__()
        self.mse = nn.MSELoss()
        self.alpha = alpha

    def ssim_loss(self, x, y):
         # SSIM计算,SSIM中本来是C1=(K1*L)**2,C2=(K2*L)**2,L为数值动态范围
         # 数据归一化到[-1, 1]，所以L=2（从-1到1的动态范围）
         K1 = 0.01
         K2 = 0.03
         L = 2.0  # 数据动态范围，从-1到1
         C1 = (K1 * L) ** 2
         C2 = (K2 * L) ** 2

         mu_x = F.avg_pool2d(x, 3, 1)
         mu_y = F.avg_pool2d(y, 3, 1)

         sigma_x = F.avg_pool2d(x ** 2, 3, 1) - mu_x ** 2
         sigma_y = F.avg_pool2d(y ** 2, 3, 1) - mu_y ** 2
         sigma_xy = F.avg_pool2d(x * y, 3, 1) - mu_x * mu_y

         ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))

         return 1 - ssim.mean()

    def forward(self, pred, target):
        return self.alpha * self.mse(pred, target) + \
            (1 - self.alpha) * self.ssim_loss(pred, target)


# Huber损失函数实现
class HuberLoss(nn.Module):
    def __init__(self, threshold=1.0):
        super().__init__()
        self.threshold = threshold

    def forward(self, pred, target):
        error = pred - target
        abs_error = torch.abs(error)
        quadratic = torch.min(abs_error, self.threshold)
        linear = abs_error - quadratic
        loss = 0.5 * quadratic ** 2 + self.threshold * linear
        return loss.mean()


# Welsch损失函数实现
class WelschLoss(nn.Module):
    def __init__(self, c=1.0):
        super().__init__()
        self.c = c

    def forward(self, pred, target):
        error = pred - target
        loss = 1 - torch.exp(-0.5 * (error / self.c) ** 2)
        return loss.mean()


# 波动方程损失
class WaveEquationLoss(nn.Module):
    def __init__(self, wavenumber):
        super(WaveEquationLoss, self).__init__()
        self.wavenumber = wavenumber

    def forward(self, pred):
        # 使用有限差分法计算波动方程残差
        # 这里假设 pred 是一个张量，形状为 [batch_size, channels, height, width]
        diff_x = torch.roll(pred, shifts=(1, 0), dims=3) - pred
        diff_y = torch.roll(pred, shifts=(0, 1), dims=2) - pred
        laplacian = diff_x + diff_y
        res = laplacian + (self.wavenumber ** 2) * pred
        return res.mean()



def yc_patch(A, l1, l2, o1, o2):
    """
    将二维数组分割成重叠的图像块

    参数:
    A: 输入二维数组
    l1: 图像块的高度
    l2: 图像块的宽度
    o1: 高度方向的滑动步长
    o2: 宽度方向的滑动步长

    返回:
    X: 图像块集合，形状为(块数, l1*l2)
    """
    """
    核心目标：将任意尺寸的二维数组（如地震剖面数据、图像）拆分为固定尺寸、有重叠的局部块，并转换为模型可接受的一维向量格式，同时通过补零确保分块无遗漏、无截断。

参数逻辑：

输入A：待处理的二维数据（如(H, W)形状的地震数据，H=高度/剖面长度，W=宽度/道数，地震数据中常对应“纵向采样点×横向道数”的二维矩阵）；
l1/l2：分块的尺寸（高度、宽度），即模型能接受的输入尺寸（如地震数据中常取224×224，对应模型训练时的输入规格）；
o1/o2：分块的步长（滑动窗口的滑动距离），决定了块之间的重叠程度——步长越小，重叠率越高，全局信息连续性越好，但计算量越大。
关键步骤拆解：

补零策略（避免分块溢出边界）：
为了让滑动窗口能完整覆盖整个二维数据的边界，且最后一次分块恰好落在数据末尾（不出现“最后一块不够大就丢弃”的情况），函数会对输入数据进行零填充，且填充策略严格匹配步长：
- 高度方向补零：先计算原高度H - 分块高度l1对步长o1的余数tmp，如果余数≠0，说明滑动到末尾时无法对齐，需要补o1 - tmp行零（确保补零后的高度能让滑动窗口正好滑到最后）；
- 宽度方向同理，补零列数为o2 - tmp；
- 补零的物理意义：对于地震数据，零相当于“无有效信号”，填充后不会干扰有效区域的特征提取，且保证模型推理时覆盖所有有效区域。
滑动窗口分块：
补零后，用双重循环按步长滑动窗口，提取每个位置的(l1, l2)子块，再将每个子块展平为一维向量（因为后续深度学习模型通常接受一维或多维张量，展平后适配模型输入格式），最终所有块拼接为集合X，形状为(块数, l1×l2)——即“块数×展平后的向量长度”，这是模型推理的标准输入格式。
    """
    n1, n2 = np.shape(A)

    # 在高度方向补零，确保能被步长整除
    tmp = np.mod(n1 - l1, o1)
    if tmp != 0:
        A = np.concatenate([A, np.zeros((o1 - tmp, n2))], axis=0)

    # 在宽度方向补零，确保能被步长整除
    tmp = np.mod(n2 - l2, o2)
    if tmp != 0:
        A = np.concatenate([A, np.zeros((A.shape[0], o2 - tmp))], axis=-1)

    N1, N2 = np.shape(A)
    X = []

    # 滑动窗口提取图像块
    for i1 in range(0, N1 - l1 + 1, o1):
        for i2 in range(0, N2 - l2 + 1, o2):
            # 将图像块展平为一维向量
            tmp = np.reshape(A[i1:i1 + l1, i2:i2 + l2], (l1 * l2, 1))
            X.append(tmp)
    X = np.array(X)
    return X[:, :, 0]


def yc_patch_inv(X1, n1, n2, l1, l2, o1, o2):
    """
    将图像块重构回原始二维数组（yc_patch的逆操作）

    参数:
    X1: 图像块集合
    n1: 原始图像高度
    n2: 原始图像宽度
    l1, l2, o1, o2: 与yc_patch相同的参数

    返回:
    A: 重构后的二维数组
    """
    # 计算需要补零的大小
    tmp1 = np.mod(n1 - l1, o1)
    tmp2 = np.mod(n2 - l2, o2)

    # 根据补零情况初始化重构数组和掩码
    if (tmp1 != 0) and (tmp2 != 0):
        A = np.zeros((n1 + o1 - tmp1, n2 + o2 - tmp2))
        mask = np.zeros((n1 + o1 - tmp1, n2 + o2 - tmp2))
    elif (tmp1 != 0) and (tmp2 == 0):
        A = np.zeros((n1 + o1 - tmp1, n2))
        mask = np.zeros((n1 + o1 - tmp1, n2))
    elif (tmp1 == 0) and (tmp2 != 0):
        A = np.zeros((n1, n2 + o2 - tmp2))
        mask = np.zeros((n1, n2 + o2 - tmp2))
    else:
        A = np.zeros((n1, n2))
        mask = np.zeros((n1, n2))

    N1, N2 = np.shape(A)
    ids = 0

    # 将图像块放回对应位置
    for i1 in range(0, N1 - l1 + 1, o1):
        for i2 in range(0, N2 - l2 + 1, o2):
            # 累加图像块到对应位置
            A[i1:i1 + l1, i2:i2 + l2] = A[i1:i1 + l1, i2:i2 + l2] + np.reshape(X1[:, ids], (l1, l2))
            # 更新重叠区域的计数掩码
            mask[i1:i1 + l1, i2:i2 + l2] = mask[i1:i1 + l1, i2:i2 + l2] + np.ones((l1, l2))
            ids = ids + 1

    # 通过平均重叠区域得到最终结果
    A = A / mask
    # 裁剪回原始尺寸
    A = A[0:n1, 0:n2]
    return A



def calculate_snr(g, f):
    """
    计算信噪比(SNR)
    参数:
    g: 真实信号（地面真值），形状应为 (rows, cols) 或 (rows, cols, depth)
    f: 预测信号（或噪声信号），形状应与 g 完全相同
    返回:
    snr: 信噪比值 (dB)
    """
    # 1. 检查维度匹配
    if g.shape != f.shape:
        raise ValueError(f"输入数据维度不匹配! g 的形状为 {g.shape}, f 的形状为 {f.shape}")

    # 2. 转换为单精度浮点数 (提高计算效率和一致性) in case of data format is unit8,12,16
    g = np.single(g)
    f = np.single(f)
    
    # 3. 根据维度自动选择计算方式
    if g.ndim == 1 or g.ndim == 2 or g.ndim == 3:
        signal_power = np.linalg.norm(g, 'fro')  # 信号的弗罗贝尼乌斯范Frobenius Norm，即矩阵所有元素的平方和的平方根，
        noise_power = np.linalg.norm(g - f, 'fro') # 噪声（残差）的弗罗贝尼乌斯范数
        snr = 20. * np.log10(signal_power / noise_power)
    else:
        raise ValueError(f"不支持的数据维度: {g.ndim}。输入数据必须是2D或3D的numpy数组。")

    return snr

def scale(D, N=2, dscale=1.0):
    """
    scale: Scale the data up to the Nth dimension = sfscale axis=N
	IN   D:   	intput data
	     N:      number of dimension for scaling
	             default: N=2
		dscale:  Scale by this factor
	    (does not include the rscale and pclip functions (not convenient actually))

	OUT   D1:  	output data

	Copyright (C) 2015 The University of Texas at Austin
	Copyright (C) 2015 Yangkang Chen
	Modified by Yangkang Chen on Jan, 2020

	This program is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published
	by the Free Software Foundation, either version 3 of the License, or
	any later version.

	This program is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details: http://www.gnu.org/licenses/
    数据标准化函数

    参数:
    D: 输入数据
    N: 标准化维度（0: 整体缩放, 1: 沿第一维, 2: 沿第二维, 3: 沿第三维）
    dscale: 缩放因子（当N=0时使用）

    返回:
    D1: 标准化后的数据
    """
    # 确保输入为三维数组
    if D.ndim == 2:  # for 2D problems
        D = np.expand_dims(D, axis=2)
    if D.ndim == 1:  # for 1D problems
        D = np.expand_dims(D, axis=1)
        D = np.expand_dims(D, axis=2)

    n1, n2, n3 = D.shape
	# D1 = D
    D1 = D.copy()  # 创建副本避免修改原数据

    # 根据不同维度进行标准化
    if N == 1:  # 沿第一维
        for i3 in range(0, n3):
            for i2 in range(0, n2):
                D1[:, i2, i3] = D1[:, i2, i3] / np.max(np.abs(D1[:, i2, i3]))
    elif N == 2:  # 沿第二维
        for i3 in range(0, n3):
            D1[:, :, i3] = D1[:, :, i3] / np.max(np.abs(D1[:, :, i3]))
    elif N == 3:  # 沿第三维
        D1 = D1 / np.max(np.abs(D1))
    elif N == 0:  # 整体缩放
        D1 = D1 * dscale
    else:
        print("Invalid argument value N.")

    D1 = np.squeeze(D1)
    return D1


def data_normalization(data):
    """
    基于均值和标准差的数据标准化
    """
    mean_val = np.mean(data)
    std_val = np.std(data)
    normalized_data = (data - mean_val) / std_val
    return normalized_data


def adaptive_normalization(data):
    """
    基于最大最小值的自适应标准化（归一化到[0,1]）
    """
    max_val = np.max(data)
    min_val = np.min(data)
    normalized_data = (data - min_val) / (max_val - min_val)
    return normalized_data


def divne(num, den, Niter, rect, ndat, eps_dv, eps_cg, tol_cg, verb):
    """
    正则化除法算法（用于局部相似性计算）

    参数:
    num: 分子
    den: 分母
    Niter: 迭代次数
    rect: 平滑窗口大小
    ndat: 数据维度
    eps_dv: 除法正则化参数
    eps_cg: 共轭梯度正则化参数
    tol_cg: 共轭梯度收敛容差
    verb: 是否显示迭代信息

    返回:
    rat: 正则化除法结果
    """
    n = num.size
    ifhasp0 = 0
    p = np.zeros(n)

    # 数据重塑
    num = num.reshape(n, order='F')
    den = den.reshape(n, order='F')

    # 正则化处理
    if eps_dv > 0.0:
        for i in range(0, n):
            norm = 1.0 / np.hypot(den[i], eps_dv)
            num[i] = num[i] * norm
            den[i] = den[i] * norm

    # 数据归一化
    norm = np.sum(den * den)
    if norm == 0.0:
        rat = np.zeros(n)
        return rat
    norm = np.sqrt(n / norm)
    num = num * norm
    den = den * norm

    # 设置共轭梯度参数
    par_L = {'nm': n, 'nd': n, 'w': den}
    par_S = {'nm': n, 'nd': n, 'nbox': rect, 'ndat': ndat, 'ndim': 3}

    # 调用共轭梯度算法
    rat = conjgrad(None, weight_lop, trianglen_lop, p, None, num, eps_cg, tol_cg,
                   Niter, ifhasp0, [], par_L, par_S, verb)
    rat = rat.reshape(ndat[0], ndat[1], ndat[2], order='F')
    return rat


def weight_lop(din, par, adj, add):
    """权重线性算子"""
    nm = par['nm']
    nd = par['nd']
    w = par['w']

    if adj == 1:
        d = din
        if 'm' in par and add == 1:
            m = par['m']
        else:
            m = np.zeros(par['nm'])
    else:
        m = din
        if 'd' in par and add == 1:
            d = par['d']
        else:
            d = np.zeros(par['nd'])

    m, d = adjnull(adj, add, nm, nd, m, d)

    if adj == 1:
        m = m + d * w  # dot product
    else:  # forward
        d = d + m * w  # d becomes model, m becomes data

    if adj == 1:
        dout = m
    else:
        dout = d

    return dout


def trianglen_lop(din, par, adj, add):
    """三角形平滑线性算子"""
    if adj == 1:
        d = din
        if 'm' in par and add == 1:
            m = par['m']
        else:
            m = np.zeros(par['nm'])
    else:
        m = din
        if 'd' in par and add == 1:
            d = par['d']
        else:
            d = np.zeros(par['nd'])

    nm = par['nm']  # int
    nd = par['nd']  # int
    ndim = par['ndim']  # int
    nbox = par['nbox']  # vector[ndim]
    ndat = par['ndat']  # vector[ndim]

    m, d = adjnull(adj, add, nm, nd, m, d)

    tr = []
    s = [1, ndat[0], ndat[0] * ndat[1]]

    for i in range(0, ndim):
        if nbox[i] > 1:
            nnp = ndat[i] + 2 * nbox[i]
            wt = 1.0 / (nbox[i] * nbox[i])
            tr.append({'nx': ndat[i], 'nb': nbox[i], 'box': 0, 'np': nnp, 'wt': wt, 'tmp': np.zeros(nnp)})
        else:
            tr.append('NULL')

    if adj == 1:
        tmp = d
    else:
        tmp = m

    for i in range(0, ndim):
        if tr[i] != 'NULL':
            for j in range(0, int(nd / ndat[i])):
                i0 = first_index(i, j, ndim, ndat, s)
                tmp, tr[i] = smooth2(tr[i], i0, s[i], 0, tmp)

    if adj == 1:
        m = m + tmp
    else:
        d = d + tmp

    if adj == 1:
        dout = m
    else:
        dout = d

    return dout


def first_index(i, j, dim, n, s):
    """计算第一个索引位置"""
    n123 = 1
    i0 = 0
    for k in range(0, dim):
        if k == i:
            continue
        ii = np.floor(np.mod((j / n123), n[k]))
        n123 = n123 * n[k]
        i0 = i0 + ii * s[k]

    return int(i0)


def smooth2(tr, o, d, der, x):
    """二维平滑处理"""
    tr['tmp'] = triple2(o, d, tr['nx'], tr['nb'], x, tr['tmp'], tr['box'], tr['wt'])
    tr['tmp'] = doubint2(tr['np'], tr['tmp'], (tr['box'] or der))
    x = fold2(o, d, tr['nx'], tr['nb'], tr['np'], x, tr['tmp'])
    return x, tr


def triple2(o, d, nx, nb, x, tmp, box, wt):
    """三重平滑核函数#BY Yangkang Chen, Nov, 04, 2019"""
    for i in range(0, nx + 2 * nb):
        tmp[i] = 0

    if box:
        tmp[1:] = cblas_saxpy(nx, +wt, x[o:], d, tmp[1:], 1)  # y += a*x
        tmp[2 * nb:] = cblas_saxpy(nx, -wt, x[o:], d, tmp[2 * nb:], 1)
    else:
        tmp = cblas_saxpy(nx, -wt, x[o:], d, tmp, 1)  # y += a*x
        tmp[nb:] = cblas_saxpy(nx, 2. * wt, x[o:], d, tmp[nb:], 1)
        tmp[2 * nb:] = cblas_saxpy(nx, -wt, x[o:], d, tmp[2 * nb:], 1)

    return tmp


def doubint2(nx, xx, der):
    """双重积分运算
    Modified by Yangkang Chen, Nov, 04, 2019
	"""
	# integrate forward
    t = 0.0
    for i in range(0, nx):
        t = t + xx[i]
        xx[i] = t

    if der:
        return xx

    # integrate backward
    t = 0.0
    for i in range(nx - 1, -1, -1):
        t = t + xx[i]
        xx[i] = t

    return xx


def cblas_saxpy(n, a, x, sx, y, sy):
    """BLAS风格的SAXPY运算（y = a*x + y）
    Modified by Yangkang Chen, Nov, 04, 2019
    """
    for i in range(0, n):
        ix = i * sx
        iy = i * sy
        y[iy] = y[iy] + a * x[ix]
    return y


def fold2(o, d, nx, nb, np, x, tmp):
    """边界折叠处理
    Modified by Yangkang Chen, Nov, 04, 2019
    """
    # copy middle
    for i in range(0, nx):
        x[o + i * d] = tmp[i + nb]

    # reflections from the right side
    for j in range(nb + nx, np + 1, nx):
        if nx <= np - j:
            for i in range(0, nx):
                x[o + (nx - 1 - i) * d] = x[o + (nx - 1 - i) * d] + tmp[j + i]
        else:
            for i in range(0, np - j):
                x[o + (nx - 1 - i) * d] = x[o + (nx - 1 - i) * d] + tmp[j + i]
        j = j + nx
        if nx <= np - j:
            for i in range(0, nx):
                x[o + i * d] = x[o + i * d] + tmp[j + i]
        else:
            for i in range(0, np - j):
                x[o + i * d] = x[o + i * d] + tmp[j + i]

    # reflections from the left side
    for j in range(nb, -1, -nx):
        if nx <= j:
            for i in range(0, nx):
                x[o + i * d] = x[o + i * d] + tmp[j - 1 - i]
        else:
            for i in range(0, j):
                x[o + i * d] = x[o + i * d] + tmp[j - 1 - i]
        j = j - nx
        if nx <= j:
            for i in range(0, nx):
                x[o + (nx - 1 - i) * d] = x[o + (nx - 1 - i) * d] + tmp[j - 1 - i]
        else:
            for i in range(0, j):
                x[o + (nx - 1 - i) * d] = x[o + (nx - 1 - i) * d] + tmp[j - 1 - i]
    return x


def adjnull(adj, add, nm, nd, m, d):
    """伴随零空间处理"""
    if add:
        return m, d

    if adj:
        m = np.zeros(nm)
        for i in range(0, nm):
            m[i] = 0.0
    else:
        d = np.zeros(nd)
        for i in range(0, nd):
            d[i] = 0.0

    return m, d


def conjgrad(opP, opL, opS, p, x, dat, eps_cg, tol_cg, N, ifhasp0, par_P, par_L, par_S, verb):
    """共轭梯度算法实现"""
    nnp = p.size
    nx = par_L['nm']  # model size
    nd = par_L['nd']  # data size

    if opP is not None:
        d = -dat  # nd*1
        r = opP(d, par_P, 0, 0)
    else:
        r = -dat

    if ifhasp0:
        x = opS(p, par_S, 0, 0)  # 修正：op_S改为opS
        if opP is not None:
            d = opL(x, par_L, 0, 0)
            par_P['d'] = r  # initialize data
            r = opP(d, par_P, 0, 1)
        else:
            par_P['d'] = r  # initialize data
            r = opL(x, par_L, 0, 1)
    else:
        p = np.zeros(nnp)  # define np!
        x = np.zeros(nx)  # define nx!

    dg = 0
    g0 = 0
    gnp = 0
    r0 = np.sum(r * r)  # nr*1

    for n in range(1, N + 1):
        gp = eps_cg * p  # np*1
        gx = -eps_cg * x  # nx*1

        if opP is not None:
            d = opP(r, par_P, 1, 0)  # adjoint
            par_L['m'] = gx  # initialize model
            gx = opL(d, par_L, 1, 1)  # adjoint, adding
        else:
            par_L['m'] = gx  # initialize model
            gx = opL(r, par_L, 1, 1)  # adjoint, adding

        par_S['m'] = gp  # initialize model
        gp = opS(gx, par_S, 1, 1)  # adjoint, adding
        gx = opS(gp.copy(), par_S, 0, 0)  # forward, adding

        if opP is not None:
            d = opL(gx, par_L, 0, 0)  # forward
            gr = opP(d, par_P, 0, 0)  # forward
        else:
            gr = opL(gx, par_L, 0, 0)  # forward

        gn = np.sum(gp * gp)  # np*1

        if n == 1:
            g0 = gn
            sp = gp  # np*1
            sx = gx  # nx*1
            sr = gr  # nr*1
        else:
            alpha = gn / gnp
            dg = gn / g0

            if alpha < tol_cg or dg < tol_cg:
                return x

            gp = alpha * sp + gp
            sp, gp = gp, sp  # 交换变量

            gx = alpha * sx + gx
            sx, gx = gx, sx  # 交换变量

            gr = alpha * sr + gr
            sr, gr = gr, sr  # 交换变量

        beta = np.sum(sr * sr) + eps_cg * (np.sum(sp * sp) - np.sum(sx * sx))

        if verb:
            print('iteration: %d, res: %g !' % (n, np.sum(r * r) / r0))

        alpha = -gn / beta

        p = alpha * sp + p
        x = alpha * sx + x
        r = alpha * sr + r

        gnp = gn

    return x


def localsimi(d1, d2, rect, niter=50, eps=0.0, verb=1):
    """
    计算局部相似性

    参数:
    d1, d2: 输入的两个数据体
    rect: 局部窗口大小
    niter: 迭代次数
    eps: 正则化参数
    verb: 输出控制

    返回:
    simi: 局部相似性图
    """
    # 确保三维格式
    if d1.ndim == 2:
        d1 = np.expand_dims(d1, axis=2)
    if d2.ndim == 2:
        d2 = np.expand_dims(d2, axis=2)

    n1, n2, n3 = d1.shape
    nd = n1 * n2 * n3
    ndat = [n1, n2, n3]
    eps_dv = eps
    eps_cg = 0.1
    tol_cg = 0.000001

    # 计算双向的局部相似性
    ratio = divne(d2, d1, niter, rect, ndat, eps_dv, eps_cg, tol_cg, verb)
    ratio1 = divne(d1, d2, niter, rect, ndat, eps_dv, eps_cg, tol_cg, verb)
    simi = np.sqrt(np.abs(ratio * ratio1))
    return simi


def cseis():
    """
    生成地震数据显示的色谱图

    返回:
    seis: 地震数据专用色谱
    """
    from matplotlib.colors import ListedColormap
    import numpy as np

    # 创建地震数据显示的RGB色谱
    seis = np.concatenate((
        np.concatenate((0.5 * np.ones([1, 40]),
                        np.expand_dims(np.linspace(0.5, 1, 88), axis=1).transpose(),
                        np.expand_dims(np.linspace(1, 0, 88), axis=1).transpose(),
                        np.zeros([1, 40])), axis=1).transpose(),
        np.concatenate((0.25 * np.ones([1, 40]),
                        np.expand_dims(np.linspace(0.25, 1, 88), axis=1).transpose(),
                        np.expand_dims(np.linspace(1, 0, 88), axis=1).transpose(),
                        np.zeros([1, 40])), axis=1).transpose(),
        np.concatenate((np.zeros([1, 40]),
                        np.expand_dims(np.linspace(0, 1, 88), axis=1).transpose(),
                        np.expand_dims(np.linspace(1, 0, 88), axis=1).transpose(),
                        np.zeros([1, 40])), axis=1).transpose()), axis=1)
    return ListedColormap(seis)


def compute_fk_spectrum(data, dx=25, dt=0.004):
    """
    计算地震数据的 F-K 能量谱（振幅平方），并归一化
    参数:
        data: 2D numpy array (nt, nx) - 输入的地震数据(时间×空间),必须是先时间再空间
        dx:   空间采样间隔 (m)
        dt:   时间采样间隔 (s)
    使用案例: 
    fk_raw, f_raw, k_raw = compute_fk_spectrum(raw_data, dx=10, dt=0.002)  # 调用函数计算 F-K 能量谱
    im4 = ax.pcolormesh(k_raw, f_raw, fk_raw, shading='auto', cmap='jet', vmin=0, vmax=vmax_fk) # 可视化
    """
    nt, nx = data.shape  # 获取数据维度：nt是时间点数，nx是道数（空间点数）
    
    # 1. 二维傅里叶变换 (核心计算)
    # 将 data(t, x) 转换为 F(f, k)
    fk = fft2(data) 
    
    # 2. 频谱搬移 (关键步骤)
    # fft2 输出的频谱是 0频率在左上角。
    # fftshift 将其移动到中心，这样画出来的图中间是低频，两边是高频，符合人类阅读习惯。
    fk_shifted = fftshift(fk)
    
    # 3. 提取振幅 (能量)
    # np.abs() 计算复数的模，得到频谱的"振幅"。而能量是振幅的平方。
    fk_amp = np.abs(fk_shifted)**2
    
    # 4. 生成频率轴 (f) 和 波数轴 (k)
    # np.fft.fftfreq(n, d) 生成对应的频率/波数坐标。
    # n: 总点数, d: 采样间隔
    f = np.fft.fftfreq(nt, dt)  # 生成时间域对应的频率轴
    k = np.fft.fftfreq(nx, dx)  # 生成空间域对应的波数轴
    
    # 5. 搬移坐标轴 (与数据对应)
    # 因为上面用了 fftshift 搬移了数据，所以坐标轴也要做同样的搬移，否则刻度会标错。
    f_shifted = fftshift(f)
    k_shifted = fftshift(k)
    
    # 6. 截取正频率部分 (物理意义)
    # 地震信号是实数信号，其频谱关于 0 频率对称（负频率没有物理意义，是复数共轭）。
    # 为了节省空间并符合阅读习惯，通常只画正频率部分。
    pos_idx = f_shifted >= 0  # 找出所有正频率（含0）的索引
    
    # 7. 返回结果
    # fk_amp[pos_idx, :]: 只返回正频率部分的振幅数据
    # f_shifted[pos_idx]: 只返回正频率的坐标
    # k_shifted: 返回完整的波数坐标（波数可以为负，代表传播方向）
    return fk_amp[pos_idx, :], f_shifted[pos_idx], k_shifted


def compute_average_amplitude_spectrum(data, sampling_interval=0.004, save_csv=True, output_dir=None, file_name_prefix=None):  
    """
    根据输入数据的维度（1D, 2D, 3D）自动计算平均振幅谱，并可选择性地保存结果为 CSV 文件。

    参数:
    data (ndarray): 地震数据。
                    - 1D: 单道地震波形 (shape: [num_samples])
                    - 2D: 二维地震剖面 (shape: [num_samples, num_traces])
                    - 3D: 三维地震数据体 (shape: [num_samples, num_inline, num_crossline] 或 [num_samples, num_slices, num_traces])
    sampling_interval (float): 时间采样间隔 (秒)。默认为 0.004。
    save_csv (bool): 是否将结果保存为 CSV 文件。默认为 True。
    output_dir (str, optional): 保存 CSV 文件的目录路径。如果为 None，则保存在当前工作目录。默认为 None。
    file_name_prefix (str, optional): CSV 文件名的前缀。若为 None，则尝试从调用处变量名自动推导前缀。

    返回:
    frequencies (ndarray): 对应的频率轴 (Hz)。
    amplitude_spectrum (ndarray): 平均后的振幅谱。
    csv_file_path (str or None): 如果 save_csv=True，则返回保存的 CSV 文件的完整路径；否则返回 None。

    使用demo:
    不保存
    freqs, amps, _ = compute_average_amplitude_spectrum(seismic_data, sampling_interval, save_csv=False)  
    plt.plot(freqs, amps, label='Original', color='green')

    保存到当前目录
    freqs, amps, path = compute_average_amplitude_spectrum(seismic_data, sampling_interval, save_csv=True, file_name_prefix="my_data")
    结果将保存为 "my_data_amplitude_spectrum.csv"

    保存到指定目录
    freqs, amps, path = compute_average_amplitude_spectrum(seismic_data, sampling_interval, save_csv=True, 
                                                          output_dir=r"C:\\MyResults", file_name_prefix="test_run")
    结果将保存为 "C:\\MyResults\\test_run_amplitude_spectrum.csv"
    """
    def _infer_prefix_from_caller(array_obj):
        frame = inspect.currentframe()
        try:
            helper_frame = frame.f_back
            if helper_frame is None:
                return None

            caller = helper_frame.f_back
            if caller is None:
                return None

            for name, value in caller.f_locals.items():
                if value is array_obj:
                    return name

            for name, value in caller.f_globals.items():
                if value is array_obj:
                    return name

            return None
        finally:
            del frame

    # 检查输入数据的维度
    ndim = data.ndim

    if ndim == 1:
        # --- 处理 1D 数据 (单道) ---
        trace = data  # 直接使用该数组作为单道数据
        num_samples = len(trace)
        
        # 对单道数据进行快速傅里叶变换 (FFT)
        fft_trace = fft(trace)
        
        # 计算单道的振幅谱
        # 与原代码逻辑一致，只取正频率部分并进行幅值校正
        amplitude_spectrum = np.abs(fft_trace[:num_samples // 2]) * 2 / num_samples
        
        # 生成频率轴
        frequencies = np.fft.fftfreq(num_samples, d=sampling_interval)[:num_samples // 2]

    elif ndim == 2:
        # --- 处理 2D 数据 (二维剖面) ---
        num_samples, num_traces = data.shape
        
        # 初始化存储平均振幅谱的数组
        amplitude_spectrum = np.zeros(num_samples // 2)

        # 遍历每一道数据
        for i in range(num_traces):
            trace = data[:, i]  # 提取第 i 道
            
            # 对单道数据进行快速傅里叶变换 (FFT)
            fft_trace = fft(trace)
            
            # 计算该道的振幅谱
            amplitude = np.abs(fft_trace[:num_samples // 2]) * 2 / num_samples
            
            # 累加到总和中
            amplitude_spectrum += amplitude

        # 计算所有道的平均振幅谱
        amplitude_spectrum /= num_traces

        # 生成频率轴
        frequencies = np.fft.fftfreq(num_samples, d=sampling_interval)[:num_samples // 2]

    elif ndim == 3:
        # --- 处理 3D 数据 (三维数据体) ---
        # 通常3D数据体的结构是 [Time/Depth, Inline, Crossline] 或 [Samples, Slices, Traces]
        # 我们的目标是遍历所有道，即最内层的维度是时间/深度采样点
        # 因此，不管具体形状如何，我们都可以 reshape 成 [num_samples, num_total_traces]
        reshaped_data = data.reshape(data.shape[0], -1) # 0 索引表示第一个维度（采样点数）,-1 表示自动推断 # shape: [num_samples, num_inline*num_crossline] -> [num_inline*num_crossline, num_samples]
        num_samples, num_total_traces = reshaped_data.shape
        
        # 初始化存储平均振幅谱的数组
        amplitude_spectrum = np.zeros(num_samples // 2)

        # 遍历所有道 (现在是从reshape后的数据中)
        for i in range(num_total_traces):
            trace = reshaped_data[:, i]  # 提取第 i 道
            
            # 对单道数据进行快速傅里叶变换 (FFT)
            fft_trace = fft(trace)
            
            # 计算该道的振幅谱
            amplitude = np.abs(fft_trace[:num_samples // 2]) * 2 / num_samples
            
            # 累加到总和中
            amplitude_spectrum += amplitude

        # 计算所有道的平均振幅谱
        amplitude_spectrum /= num_total_traces

        # 生成频率轴
        frequencies = np.fft.fftfreq(num_samples, d=sampling_interval)[:num_samples // 2]

    else:
        raise ValueError(f"不支持的数据维度: {ndim}。输入数据必须是1D、2D或3D的numpy数组。")

    # --- 保存为 CSV 文件 ---
    csv_file_path = None
    if save_csv:
        # 创建 DataFrame
        df = pd.DataFrame({
            'Frequency_Hz': frequencies,
            'Amplitude': amplitude_spectrum
        })

        prefix = file_name_prefix
        if prefix is None:
            prefix = _infer_prefix_from_caller(data)
        if not prefix:
            prefix = "data"

        # 构建文件名
        filename = f"{prefix}_dim{ndim}_amplitude_spectrum.csv".strip('_') # 防止出现多余的下划线

        # 确定保存路径
        if output_dir is not None:
            # 如果指定了输出目录
            full_output_path = os.path.abspath(output_dir) # 获取绝对路径
            os.makedirs(full_output_path, exist_ok=True) # 确保目录存在
            csv_file_path = os.path.join(full_output_path, filename)
        else:
            # 如果未指定输出目录，则保存在当前工作目录
            csv_file_path = filename
        
        # 保存 CSV
        try:
            df.to_csv(csv_file_path, index=False, mode='w', encoding='utf-8') # mode='w' 确保覆盖，encoding='utf-8' 保证编码兼容
            print(f"振幅谱数据已保存至: {csv_file_path}")
        except Exception as e:
            print(f"保存CSV文件时出错: {e}")
            csv_file_path = None # 如果保存失败，返回 None

    return frequencies, amplitude_spectrum, csv_file_path


def extract_and_save_single_traces(data, trace_indices, sample_interval=0.004, output_dir="./vibration_curves", file_name_prefix=None):
    """
    抽取单道地震信号并保存为 CSV 文件(for Origin plotting)。
    import numpy as np
    import pandas as pd
    import os

    参数:
    data (ndarray): 二维地震数据，形状为 (num_samples, num_traces)。
    trace_indices (int or list of int): 要提取的道号索引 (0-based)。如[0]或者[50, 100, 150]
    sample_interval (float): 时间采样间隔 (秒)。默认为 0.004 s。
    output_dir (str, optional): 保存 CSV 文件的目录路径。如果为 None,则保存在当前工作目录。默认为 None。
    file_name_prefix (str, optional): CSV 文件名的前缀。若为 None，则尝试从调用处变量名自动推导前缀。

    返回:
    dict: 包含提取的每道数据和时间轴的字典。
    csv_file_path (str or None): 保存的 CSV 文件的完整路径。

    使用demo:
    trace_indices_to_extract = [50, 100, 150]  
    extracted_data_dict, saved_path = extract_and_save_single_traces(
        data_2d, trace_indices_to_extract, sample_interval=sample_interval)
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"extract_and_save_single_traces expects a 2D array (num_samples, num_traces), got shape {data.shape}")

    # 确保 trace_indices 是列表
    if isinstance(trace_indices, int):
        trace_indices = [trace_indices]
    
    num_samples, num_traces = data.shape 
    
    # 验证道号索引是否有效
    for idx in trace_indices:
        if idx < 0 or idx >= num_traces:
            raise IndexError(f"trace_idx {idx} out of range: [0, {num_traces-1}]")

    # 计算时间轴 (秒)
    time_axis_s = np.arange(num_samples, dtype=np.float32) * sample_interval # 时间轴 (秒)

    # 创建 DataFrame
    df_dict = {'Time_s': time_axis_s}
    for idx in trace_indices:
        trace_data = data[:, idx] # 提取第 idx 道 (沿着采样点维度)
        df_dict[f'Trace_{idx}'] = trace_data

    df = pd.DataFrame(df_dict)

    # --- 保存为 CSV 文件 ---
    def _infer_prefix_from_caller(array_obj):
        frame = inspect.currentframe()
        try:
            helper_frame = frame.f_back
            if helper_frame is None:
                return None

            caller = helper_frame.f_back
            if caller is None:
                return None

            for name, value in caller.f_locals.items():
                if value is array_obj:
                    return name

            for name, value in caller.f_globals.items():
                if value is array_obj:
                    return name

            return None
        finally:
            del frame

    csv_file_path = None
    if True: # 总是保存，因为这是函数的主要目的
        # 构建文件名：如果 file_name_prefix 为空，则尝试使用自动获取的变量名
        prefix = file_name_prefix
        if prefix is None:
            prefix = _infer_prefix_from_caller(data)
        if not prefix:
            prefix = "trace"

        filename = f"{prefix}_vibration_curve.csv".strip('_')

        # 确定保存路径
        if output_dir is not None:
            full_output_path = os.path.abspath(output_dir)
            os.makedirs(full_output_path, exist_ok=True)
            csv_file_path = os.path.join(full_output_path, filename)
        else:
            csv_file_path = filename

        # 保存 CSV (覆盖模式)
        try:
            df.to_csv(csv_file_path, index=False, mode='w', encoding='utf-8')
            print(f"单道振动曲线数据已保存至: {csv_file_path}")
        except Exception as e:
            print(f"保存CSV文件时出错: {e}")
            csv_file_path = None

    return df_dict, csv_file_path


def remove_columns_kurtosis(matrix, alpha):
    """
    基于峰度的特征选择

    参数:
    matrix: 输入矩阵（行表示特征，列表示样本）
    alpha: 保留比例（0-1之间）

    返回:
    选择后的矩阵
    """
    from scipy.stats import kurtosis

    # 计算每行的峰度
    kurtosis_vals = kurtosis(matrix, axis=1)  # 修正：避免变量名冲突

    # 根据alpha设置阈值
    threshold = np.percentile(kurtosis_vals, alpha * 100)

    # 选择峰度大于阈值的行
    selected_columns = kurtosis_vals > threshold

    return matrix[selected_columns, :]


def plot3d(d3d, frames=None, z=None, x=None, y=None, sample_interval=0.004, nlevel=100, figname=None, showf=True, close=True, **kwargs):
    """
    缺点：无法用`cmap='Petrel'`,且保存的.svg格式文件太大
    d3d: 3D seismic data array of shape (nz, nx, ny) where nz is the depth (time axis)
    frames: Optional, defines which slices to plot in each direction (depth, inline, crossline)
    nlevel: Number of contour levels in the plot
    figname: Optional, specify the name to save the plot as an image ()
    showf: Whether to show the plot immediately (True) or not
    close: Whether to close the plot after showing it
    kwargs: Additional keyword arguments for custom configurations

    使用demo:
    plot3d(data, nlevel=50, alpha=0.8, barlabel="Amplitude", figname='./3Dimage/test.svg')
    """

    # Get the dimensions of the 3D seismic data
    [nz, nx, ny] = d3d.shape
    print(f"Input data shape: {d3d.shape}")
    
    # If no frame is specified, default to showing the middle slice in each direction
    if frames is None:
        frames = [int(nz / 2), int(nx / 2), int(ny / 2)]
    
    # Create a 3D meshgrid to represent the (x, y, z) space for plotting
    # A suitable scaling  implies that axes represent seismic dimensions in kilometers or seconds
    X, Y, Z = np.meshgrid(np.arange(nx) * 1, np.arange(ny) * 1, np.arange(nz) * sample_interval)       # 采样点是4ms
    # Reorder the axes of d3d for better compatibility with matplotlib plotting
    d3d = d3d.transpose([1, 2, 0])
    # d3d = d3d.transpose((0, 2, 1))

    # Set up default plotting parameters for the contours
    kw = {
        'vmin': d3d.min(),
        'vmax': d3d.max(),
        'levels': np.linspace(d3d.min(), d3d.max(), nlevel),    #生成nlevel个d3d.min与d3d.max之间均匀分布的值。级别越多，轮廓线图的细节就越精细。
        'cmap': 'gray'   # Use the custom seismic colormap
    }
    kw.update(kwargs)
    # Set amplitude limits for the contour plot (adjustable)   设置了绘图颜色的范围，可根据数据振幅值调整
    # kw['vmin'] = -0.01
    # kw['vmax'] = 0.01
    # kw['vmin'] = -1000
    # kw['vmax'] = 1000
    # RGB图像中的α，即透明度，1.0表示完全不透明。
    if 'alpha' not in kw.keys():
        kw['alpha'] = 1.0

    # Create a 3D plot figure
    fig = plt.figure(figsize=(9, 10))
    ax = fig.add_subplot(111, aspect='auto', projection='3d')
    plt.jet()  # Set the colormap

    # Remove 'barlabel' before calling contourf
    if 'barlabel' in kw.keys():
        barlabel = kw['barlabel']
        kw.pop('barlabel')
    else:
        barlabel = None

    # Plot contour surfaces for different slices (time, inline, crossline)
    _ = ax.contourf(
        X[:, :, -1], Y[:, :, -1], d3d[:, :, frames[0]].transpose(),  # Slice along the Z-axis (time slice)
        zdir='z', offset=0, **kw
    )

    _ = ax.contourf(
        X[0, :, :], d3d[:, frames[2], :], Z[0, :, :],     # Slice along the Y-axis (time slice)
        zdir='y', offset=0, **kw
    )
    C = ax.contourf(
        d3d[frames[1], :, :], Y[:, -1, :], Z[:, -1, :],    # Slice along the X-axis (time slice)
        zdir='x', offset=X.max(), **kw
    )

    # Label the axes with Inline, Crossline, and Time (seismic conventions)
    plt.gca().set_xlabel("Inline", fontsize=20, fontweight='normal')
    plt.gca().set_ylabel("Crossline", fontsize=20, fontweight='normal')
    plt.gca().set_zlabel("Time(s)", fontsize=20, fontweight='normal')
    # Set axis limits based on the generated meshgrid
    xmin, xmax = X.min(), X.max()
    ymin, ymax = Y.min(), Y.max()
    zmin, zmax = Z.min(), Z.max()
    ax.set(xlim=[xmin, xmax], ylim=[ymin, ymax], zlim=[zmin, zmax])
    plt.gca().invert_zaxis()          # Inverts the z-axis so that time increases downwards, a convention in seismic data visualization.

    # Set font and appearance options for the plot
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    plt.tick_params(axis='both', which='major', labelsize=18)  # 设置x轴和y轴刻度标签的字体大小
    # 设置3D图形的比例
    ax.set_box_aspect([1, 1, 1.2])  # x, y, z 轴的比例
    plt.tight_layout()

    # # Add colorbar if requested
    # if 'barlabel' in kw.keys():
    #     cbar = fig.colorbar(C, ax=ax, orientation='vertical', fraction=0.02, pad=0, format="%.1f",
    #                         label=kw['barlabel'])
    #     cbar.ax.locator_params(nbins=6)     # Control number of ticks on colorbar
    #     kwargs.__delitem__('barlabel')     # Clean up the keyword arguments
    #     plt.tight_layout()

    # # Create the color bar
    if barlabel is not None:
        cbar = fig.colorbar(C, ax=ax, orientation='vertical', fraction=0.02, pad=0, format="%.1f")
        cbar.ax.locator_params(nbins=6)
        cbar.set_label(barlabel)

        # Save the figure if a filename is provided
    if figname is not None:
        # 1. 提取目录和文件名
        save_dir = os.path.dirname(figname)
        save_filename = os.path.basename(figname)
        
        # 2. 如果指定了目录，确保该目录存在
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # 3. 构建完整的保存路径
        full_save_path = figname
        
        # 4. 从 kwargs 中移除 savefig 不支持的参数
        save_kwargs = {}
        # 只保留 savefig 可能接受的参数
        for key, value in kwargs.items():
            # 列出 savefig 常见的合法参数
            # https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html
            # dpi, facecolor, edgecolor, orientation, papertype, format, bbox_inches, pad_inches, transparent, frameon, metadata
            # 我们通常只关心 dpi, bbox_inches, format, facecolor, edgecolor
            # 如果不确定某个参数是否属于 savefig， safest 的方式是排除绘图参数
            # 从原始 kw.update(kwargs) 开始，我们知道 kw 包含绘图参数
            # cmap, alpha, vmin, vmax, levels, barlabel 都是绘图参数，不是 savefig 参数
            # 所以我们显式地过滤掉这些
            if key not in ['cmap', 'alpha', 'barlabel', 'vmin', 'vmax', 'levels']:
                save_kwargs[key] = value
        
        # plt.tick_params(axis='both', which='major', labelsize=14)  # 设置x轴和y轴刻度标签的字体大小
        plt.rcParams['font.sans-serif'] = ['Times New Roman']
        plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
        plt.tick_params(axis='both', which='major', labelsize=15)  # 设置x轴和y轴刻度标签的字体大小
        
        try:
            plt.savefig(full_save_path, **save_kwargs)
            print(f"Figure saved successfully to: {full_save_path}")
        except OSError as e:
            print(f"Error saving figure '{full_save_path}': {e}")

    if showf:
        plt.show()
    else:
        if close:
            plt.close() 
    """    
    1. d3d（必需参数）
    类型: numpy.ndarray
    形状: (nz, nx, ny)，即 (深度/时间, Inline, Crossline)
    描述: 三维地震数据数组，必须按照深度（时间）为第一维度，Inline 为第二维度，Crossline 为第三维度排列。
    2. frames（可选参数）
    类型: list 或 None
    默认值: None
    描述: 指定在三个方向上（深度/时间、Inline、Crossline）展示的切片位置。
    当 frames=None 时，函数默认展示中间切片，即 [nz//2, nx//2, ny//2]。
    若提供列表，格式为 [z_slice, x_slice, y_slice]，对应展示 时间/深度、Inline、Crossline 方向的指定切片。
    3. sample_interval（可选参数）
    类型: float
    默认值: 0.004（单位：秒，代表 4ms 的采样间隔）
    描述: 地震数据的采样间隔，用于在 z 轴（时间轴）上进行正确的坐标缩放。如果你的数据时间单位不是秒，或者采样间隔不同，需根据实际调整。
    4. nlevel（可选参数）
    类型: int
    默认值: 100
    描述: 等高线图中的轮廓级别数量。级别越多，图像细节越丰富，但也可能带来计算负担和图像复杂度。
    5. figname（可选参数）
    类型: str 或 None
    默认值: None
    描述: 图像保存路径。如果提供，函数会将图像保存到指定路径。
    支持不同的图像格式，如 .svg, .png, .pdf 等，文件格式由扩展名决定。
    注意: 如果指定的目录不存在，函数会自动创建该目录。
    6. showf（可选参数）
    类型: bool
    默认值: True
    描述: 是否立即显示绘图窗口。
    True: 绘制完成后弹出绘图窗口。
    False: 不弹出绘图窗口，通常用于批量处理或脚本运行中。
    7. close（可选参数）
    类型: bool
    默认值: True
    描述: 在绘图完成后是否关闭绘图窗口。
    通常与 showf=False 配合使用，避免内存占用。
    8. **kwargs（可选参数）
    类型: 任意键值对
    描述: 其他绘图参数，用于自定义绘图外观。常用的包括：
    alpha: 透明度（范围 0.0 到 1.0），1.0 为完全不透明。
    cmap: 颜色映射，如 'gray', 'jet', 'viridis' 等。
    vmin, vmax: 设置振幅的上下限，影响图像的颜色显示范围。
    barlabel: 色条标签，用于描述颜色代表的物理量。
    
    """