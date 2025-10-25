"""
数据预处理模块 - 三维感应测井电阻率数据处理
包含数据加载、预处理、标准化等功能
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


class MultiResistivityDataset(Dataset):
    """
    多电阻率测井数据集加载器 (已更新以处理分层和多文件结构)
    """

    def __init__(self,
                 data_folder,
                 seq_length=128,
                 interpolation='linear',
                 augmentation=True,
                 validation_mode=False,
                 multi_target=False):
        self.seq_length = seq_length
        self.interpolation = interpolation
        self.augmentation = augmentation and not validation_mode
        self.validation_mode = validation_mode
        self.multi_target = multi_target

        # 初始化存储
        self.features = []  # 包含电场数据和地层参数
        self.labels = []    # 岩心电阻率值
        self.original_lengths = []  # 记录原始序列长度

        # 加载和处理数据
        self._load_data(data_folder)
        self._process_data()

        print(f"数据集初始化完成，共{len(self.labels)}个样本")

    def _load_data(self, data_folder):
        """
        加载所有数据 (已更新)
        - 遍历 'resistivity_XXX' 子文件夹。
        - 从每个CSV文件中提取电场信号和新的地层参数。
        """
        # 1. 查找所有 'resistivity_XXX' 格式的子文件夹
        subfolders = glob.glob(os.path.join(data_folder, "resistivity_*"))
        if not subfolders:
            raise ValueError(f"在 '{data_folder}' 中没有找到 'resistivity_*' 格式的子文件夹")

        print(f"找到 {len(subfolders)} 组岩心电阻率文件夹。")

        # 2. 遍历每个子文件夹
        for folder_path in tqdm(subfolders, desc="加载数据文件夹"):
            csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
            if not csv_files:
                continue

            # 3. 遍历文件夹内的每个CSV文件
            for file_path in csv_files:
                try:
                    df = pd.read_csv(file_path)

                    required_dynamic_cols = ['depth', 'Ex_real', 'Ex_imag', 'Ey_real', 'Ey_imag', 'Ez_real', 'Ez_imag']
                    # 检查 Height 是否存在
                    required_static_cols = ['Resistivity', 'Radius', 'Height', 'Layer1_Resistivity',
                                            'Layer3_Resistivity']
                    required_cols = required_dynamic_cols + required_static_cols
                    if not all(col in df.columns for col in required_cols):
                        missing = [col for col in required_cols if col not in df.columns]
                        print(f"警告: {os.path.basename(file_path)} 缺少列: {missing}，跳过此文件")
                        continue

                    # 按深度排序
                    df = df.sort_values('depth')

                    # 提取随深度变化的动态特征 (6个电场分量 + 深度)
                    dynamic_features = df[required_dynamic_cols].values

                    # 提取不随深度变化的静态地层特征 (从第一行获取)
                    static_features = df[['Layer1_Resistivity', 'Layer3_Resistivity']].iloc[0].values

                    # 检查数据是否包含NaN或无限值
                    if np.isnan(dynamic_features).any() or np.isnan(static_features).any() or \
                       np.isinf(dynamic_features).any() or np.isinf(static_features).any():
                        print(f"警告: {os.path.basename(file_path)} 包含NaN或无限值，跳过此文件")
                        continue

                    # 将静态特征广播到与动态特征相同的序列长度
                    num_rows = dynamic_features.shape[0]
                    static_features_broadcasted = np.tile(static_features, (num_rows, 1))

                    # 组合动态和静态特征
                    # 顺序: 6个电场分量, 深度, 4个地层参数
                    combined_features = np.hstack((dynamic_features, static_features_broadcasted))


                    # 获取岩心电阻率标签
                    # --- 修改核心 ---
                    # --- 修改核心: 加载三个标签 ---
                    if self.multi_target:
                        resistivity = df['Resistivity'].iloc[0]
                        radius = df['Radius'].iloc[0]
                        height = df['Height'].iloc[0]  # <-- 新增 Height
                        self.labels.append([resistivity, radius, height])  # <-- 保存三个标签
                    else:
                        self.labels.append(df['Resistivity'].iloc[0])  # 保留单目标逻辑
                    # ------------------------------

                    # 调整组合特征 (现在静态特征只有2个)
                    num_rows = dynamic_features.shape[0]
                    static_features_broadcasted = np.tile(static_features, (num_rows, 1))
                    # 新顺序: 6电场 + 1深度 + 2静态地层 = 9个特征
                    combined_features = np.hstack((dynamic_features, static_features_broadcasted))

                    self.features.append(combined_features)
                    self.original_lengths.append(len(df))
                except Exception as e:
                    print(f"处理文件 {file_path} 时出错: {str(e)}")


    def _process_data(self):
        """数据处理流程 (保持不变)"""
        if not self.features:
            raise ValueError("没有成功加载任何数据")

        # 1. 统一序列长度
        self.features = [self._resample(f) for f in self.features]

        # 2. 转换为numpy数组
        self.features = np.stack(self.features)
        # --- 修改核心 ---
        if self.multi_target:
            self.labels = np.array(self.labels)  # Shape: (n_samples, 3)
        else:
            self.labels = np.array(self.labels).reshape(-1, 1)
        # 检查并移除异常值
        self._clean_data()

        # 打印数据形状
        print(f"特征形状: {self.features.shape}, 标签形状: {self.labels.shape}")

        # 3. 数据标准化
        self._setup_scalers()

        # 4. 分析特征重要性 (可选)
        self._analyze_feature_importance()

    def _clean_data(self):
        """清理异常值 (保持不变)"""
        feature_means = np.mean(self.features, axis=(0, 1))
        feature_stds = np.std(self.features, axis=(0, 1))
        for i in range(self.features.shape[2]):
            mask = np.abs(self.features[:, :, i] - feature_means[i]) > 5 * feature_stds[i]
            self.features[:, :, i][mask] = feature_means[i]
        label_mean = np.mean(self.labels)
        label_std = np.std(self.labels)
        print(f"标签分布 - 均值: {label_mean:.2f}, 标准差: {label_std:.2f}, 最小值: {np.min(self.labels):.2f}, 最大值: {np.max(self.labels):.2f}")

    def _resample(self, data):
        """使用线性插值将数据重采样到统一长度 (保持不变)"""
        original_length = data.shape[0]
        x_orig = np.linspace(0, 1, original_length)
        x_new = np.linspace(0, 1, self.seq_length)
        resampled = np.zeros((self.seq_length, data.shape[1]))
        for col in range(data.shape[1]):
            resampled[:, col] = np.interp(x_new, x_orig, data[:, col])
        return resampled

    def _setup_scalers(self):
        """初始化标准化器 (保持不变)"""
        num_features = self.features.shape[2]
        self.feat_scalers = []
        for i in range(num_features):
            scaler = StandardScaler()
            scaler.fit(self.features[:, :, i].reshape(-1, 1))
            self.features[:, :, i] = scaler.transform(
                self.features[:, :, i].reshape(-1, 1)
            ).reshape(self.features.shape[0], self.seq_length)
            self.feat_scalers.append(scaler)
        # --- 修改核心 ---
        if self.multi_target:
            # 1. 电阻率 (标签第1列) - 对数变换 + 标准化
            self.log_transform_res = True
            resistivity_labels = self.labels[:, 0].copy()
            min_resistivity = np.min(resistivity_labels)
            self.offset_res = abs(min_resistivity) + 0.1 if min_resistivity <= 0 else 0
            if self.offset_res > 0: resistivity_labels += self.offset_res
            resistivity_labels = np.log(resistivity_labels)
            self.resistivity_scaler = StandardScaler()
            self.labels[:, 0] = self.resistivity_scaler.fit_transform(resistivity_labels.reshape(-1, 1)).flatten()

            # 2. 半径 (标签第2列) - 仅标准化
            self.radius_scaler = StandardScaler()
            self.labels[:, 1] = self.radius_scaler.fit_transform(self.labels[:, 1].reshape(-1, 1)).flatten()

            # 3. 高度 (标签第3列) - 仅标准化
            self.height_scaler = StandardScaler()
            self.labels[:, 2] = self.height_scaler.fit_transform(self.labels[:, 2].reshape(-1, 1)).flatten()
        else:
            # 原始单目标逻辑 (保持不变)
            self.log_transform_res = True
            if self.log_transform_res:
                min_resistivity = np.min(self.labels)
                self.offset_res = abs(min_resistivity) + 0.1 if min_resistivity <= 0 else 0
                if self.offset_res > 0: self.labels += self.offset_res
                self.labels = np.log(self.labels)
            self.resistivity_scaler = StandardScaler()
            self.labels = self.resistivity_scaler.fit_transform(self.labels)
        # -----------------

    def _analyze_feature_importance(self):
        # --- 修改核心: 更新特征名称列表 ---
        if len(self.features) < 10: return
        if self.multi_target:
            target_labels = self.labels[:, 0].flatten()  # 仍然只和电阻率比较
        else:
            target_labels = self.labels.flatten()

        feature_corrs = []
        for i in range(self.features.shape[2]):
            feature_means = np.nanmean(self.features[:, :, i], axis=1)
            corr = np.ma.corrcoef(np.ma.masked_invalid(feature_means),
                                  np.ma.masked_invalid(target_labels))[0, 1]
            feature_corrs.append((i, abs(corr) if not np.isnan(corr) else float('nan')))

        print("特征重要性排序 (与电阻率的相关性):")
        # 更新特征名称列表 (现在是9个特征)
        feature_names = ['Ex_real', 'Ex_imag', 'Ey_real', 'Ey_imag', 'Ez_real', 'Ez_imag', 'depth',
                         'Layer1_Resistivity', 'Layer3_Resistivity']
        # -----------------------------------
        for i, (idx, corr) in enumerate(feature_corrs):
            name = feature_names[i] if i < len(feature_names) else f"未知特征 {idx}"
            corr_str = f"{corr:.4f}" if not np.isnan(corr) else "nan"
            print(f"  特征 {idx} ({name}): {corr_str}")


    def __len__(self):
        """(保持不变)"""
        return len(self.labels)

    def __getitem__(self, idx):
        """返回标准化后的数据 (保持不变)"""
        return torch.FloatTensor(self.features[idx]), torch.FloatTensor(self.labels[idx])

    def get_inverse_transforms(self):
        # --- 修改核心: 返回三个逆变换函数 ---
        def inverse_transform_resistivity(y):
            y_std = self.resistivity_scaler.inverse_transform(y.reshape(-1, 1))
            if getattr(self, 'log_transform_res', False):  # 检查属性是否存在
                y_exp = np.exp(y_std)
                offset = getattr(self, 'offset_res', 0)
                if offset > 0: y_exp -= offset
                return y_exp
            return y_std

        if self.multi_target:
            def inverse_transform_radius(y):
                return self.radius_scaler.inverse_transform(y.reshape(-1, 1))

            def inverse_transform_height(y):
                return self.height_scaler.inverse_transform(y.reshape(-1, 1))

            return inverse_transform_resistivity, inverse_transform_radius, inverse_transform_height
        else:
            return inverse_transform_resistivity
        # -----------------