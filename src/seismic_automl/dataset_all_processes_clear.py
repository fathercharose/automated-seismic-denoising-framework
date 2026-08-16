# import os
# import glob
# import numpy as np
# import torch
# from torch.utils.data import Dataset
#
#
# class EnhancedDataset(Dataset):
#     def __init__(self, feature_path, label_path):
#         super().__init__()
#
#         # 验证路径有效性
#         if not os.path.isdir(feature_path):
#             raise ValueError(f"特征路径不存在: {feature_path}")
#         if not os.path.isdir(label_path):
#             raise ValueError(f"标签路径不存在: {label_path}")
#
#         # 获取有序文件列表并确保对应关系
#         self.feature_paths = sorted(glob.glob(os.path.join(feature_path, '*.npy')))
#         self.label_paths = sorted(glob.glob(os.path.join(label_path, '*.npy')))
#
#         # 检查空数据集
#         if len(self.feature_paths) == 0:
#             raise RuntimeError(f"特征路径中没有找到.npy文件: {feature_path}")
#         if len(self.label_paths) == 0:
#             raise RuntimeError(f"标签路径中没有找到.npy文件: {label_path}")
#
#         # 检查文件数量一致性
#         if len(self.feature_paths) != len(self.label_paths):
#             raise RuntimeError(f"特征文件数({len(self.feature_paths)}) 与标签文件数({len(self.label_paths)}) 不匹配")
#
#         # 验证文件对应关系（示例校验第一个文件）
#         feat_name = os.path.basename(self.feature_paths[0])
#         label_name = os.path.basename(self.label_paths[0])
#         if feat_name != label_name:
#             raise RuntimeError("特征和标签文件未对齐，请确保文件名一致")
#
#     def __len__(self):
#         return len(self.feature_paths)
#
#     def __getitem__(self, index):
#         # 加载数据
#         feature = np.load(self.feature_paths[index])
#         label = np.load(self.label_paths[index])
#
#         # 改进的归一化逻辑
#         def safe_normalize(data):
#             data_abs = np.abs(data)
#             max_val = np.max(data_abs)
#             if max_val == 0:
#                 return np.zeros_like(data)
#             return data / max_val
#
#         feature = safe_normalize(feature)
#         label = safe_normalize(label)
#
#         # 转换为张量并添加通道维度
#         feature_tensor = torch.from_numpy(feature).unsqueeze(0).float()
#         label_tensor = torch.from_numpy(label).unsqueeze(0).float()
#
#         return feature_tensor, label_tensor

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import glob


class EnhancedDataset(Dataset):
    def __init__(self, input_dir, label_dir, return_max_value=True):
        self.input_dir = input_dir
        self.label_dir = label_dir
        self.return_max_value = return_max_value

        # 获取输入和标签文件列表
        self.input_files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))
        self.label_files = sorted(glob.glob(os.path.join(label_dir, "*.npy")))

        # 确保文件数量匹配
        assert len(self.input_files) == len(self.label_files), "输入和标签文件数量不匹配"

        # 存储每个样本的最大值用于逆归一化
        self.max_values = []

        print(f"找到 {len(self.input_files)} 个数据样本")

        # 预计算最大值
        for i in range(len(self.input_files)):
            input_data = np.load(self.input_files[i])
            label_data = np.load(self.label_files[i])

            # 计算最大值（用于归一化和逆归一化）
            max_val = max(np.max(np.abs(input_data)), np.max(np.abs(label_data)))
            if max_val == 0:
                max_val = 1.0  # 避免除零

            self.max_values.append(max_val)

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError("索引超出范围")

        input_data = np.load(self.input_files[idx])
        label_data = np.load(self.label_files[idx])
        max_val = self.max_values[idx]

        # 归一化数据
        input_normalized = input_data / max_val
        label_normalized = label_data / max_val

        # 转换为torch张量并增加通道维度
        input_tensor = torch.FloatTensor(input_normalized).unsqueeze(0)  # [1, H, W]
        label_tensor = torch.FloatTensor(label_normalized).unsqueeze(0)  # [1, H, W]

        if self.return_max_value:
            return input_tensor, label_tensor, max_val
        else:
            return input_tensor, label_tensor

    def get_original_data(self, idx):
        """获取原始数据（逆归一化后的数据）"""
        if idx < 0 or idx >= len(self):
            raise IndexError("索引超出范围")

        input_data = np.load(self.input_files[idx])
        label_data = np.load(self.label_files[idx])
        max_val = self.max_values[idx]

        return input_data, label_data, max_val

