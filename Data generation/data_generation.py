#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电磁场计算批量数据生成脚本
自动生成不同参数组合的数据集

文件命名规则:
- 每个参数组合生成一个独立的CSV文件
- 文件命名格式: Resistivity_{中间层电阻率:.6f}_{序号}.csv
- 例如: Resistivity_500.000000_1.csv, Resistivity_500.000000_2.csv, ...
- 序号按参数组合的计算顺序递增编号

参数组合说明:
- 固定中间层电阻率，变化其他参数（第一层电阻率、第三层电阻率、半径、高度）
- 每个唯一的参数组合对应一个CSV文件
- 同一中间层电阻率下的不同参数组合用序号区分

输出文件结构:
test_output/
├── Resistivity_500.000000_1.csv   # 参数组合1
├── Resistivity_500.000000_2.csv   # 参数组合2
├── Resistivity_500.000000_3.csv   # 参数组合3
└── ...

full_dataset/
├── resistivity_1/
│   ├── Resistivity_1.000000_1.csv
│   ├── Resistivity_1.000000_2.csv
│   └── ...
├── resistivity_11/
│   ├── Resistivity_11.000000_1.csv
│   ├── Resistivity_11.000000_2.csv
│   └── ...
└── ...
"""

import os
import subprocess
import numpy as np
import pandas as pd
from itertools import product
import time


class DatasetGenerator:
    def __init__(self, exe_path="./main.exe"):
        """
        初始化数据生成器

        Args:
            exe_path: C++可执行文件路径
        """
        self.exe_path = exe_path
        self.base_config = {
            # 基础参数
            'dIt': 200.0,
            'dRCoil': 0.10795,
            'dRCore': 0.09525,
            'dH': 1.0,
            'dBR': 2.0,
            'dBE': 1.0,
            'dBRa': 1.0E+7,
            # 频率参数
            'dFre': [0.1, 0.1, 0.1],
            'dLR': [0.04, 0.06, 0.1],
            'dLB': [0.0315, 0.0479, 0.076526],
            'dDR': [6.0, 10.0, 18.0],
            'dDB': [3.0, 5.0, 8.0],
            # 测量参数
            'dZfr': -1.0,
            'dZto': 1.0,
            'dZstep': 0.05
        }

    def generate_layer_boundaries(self, height, middle_layer_thickness=0.4):
        """
        根据岩层高度生成分层边界参数

        Args:
            height: 岩层总高度
            middle_layer_thickness: 中间层厚度比例

        Returns:
            list: 分层边界参数
        """
        # 基础比例：-0.5, -0.2, 0.2, 0.5 (总高度1.0)
        # 第一层: 0.3, 中间层: 0.4, 第三层: 0.3

        half_height = height / 2.0
        first_layer_thickness = height * 0.3
        third_layer_thickness = height * 0.3
        middle_thickness = height * middle_layer_thickness

        # 计算边界
        boundaries = [
            -10.0,  # 空气层开始
            -half_height,  # 第一层开始
            -half_height + first_layer_thickness,  # 中间层开始
            -half_height + first_layer_thickness + middle_thickness,  # 第三层开始
            half_height,  # 空气层开始
            10.0  # 空气层结束
        ]

        return boundaries

    def create_parameter_file(self, params, filename="para.dat"):
        """
        创建参数配置文件

        Args:
            params: 参数字典
            filename: 输出文件名
        """
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("#TOOL\n")
            f.write(f" dIt={params['dIt']} 发射电流幅值 单位安培\n")
            f.write(f" dRCoil={params['dRCoil']} 收发线圈半径取相同值 单位米\n")
            f.write(f" dRCore={params['dRCore']} 岩心样本半径单位米\n")
            f.write(f" dH={params['dH']} 岩心样本高度单位是米\n")
            f.write(f" dBR={params['dBR']} 岩心电阻率\n")
            f.write(f" dBE={params['dBE']} 岩心介电常数\n")
            f.write(f" dBRa={params['dBRa']} 空气电阻率\n")

            # 频率参数
            f.write(f" dFre {len(params['dFre'])} 仪器频率\n")
            f.write(" " + " ".join(map(str, params['dFre'])) + "\n")

            f.write(f" dLR {len(params['dLR'])} 主线圈源距\n")
            f.write(" " + " ".join(map(str, params['dLR'])) + "\n")

            f.write(f" dLB {len(params['dLB'])} 屏蔽线圈源距\n")
            f.write(" " + " ".join(map(str, params['dLB'])) + "\n")

            f.write(f" dDR {len(params['dDR'])} 主线圈匝数\n")
            f.write(" " + " ".join(map(str, params['dDR'])) + "\n")

            f.write(f" dDB {len(params['dDB'])} 屏蔽线圈匝数\n")
            f.write(" " + " ".join(map(str, params['dDB'])) + "\n")

            f.write("#BED\n")

            # 分层参数
            resistivities = params['dBRnb']
            f.write(f" dBRnb {len(resistivities)} 分层电阻率参数\n")
            f.write(" " + " ".join(f"{r:.1f}" if r < 1000 else f"{r:.1E}" for r in resistivities) + "\n")

            radii = params['dRhonb']
            f.write(f" dRhonb {len(radii)} 分层岩心半径参数\n")
            f.write(" " + " ".join(map(str, radii)) + "\n")

            boundaries = params['dBZnb1']
            f.write(f" dBZnb1 {len(boundaries)} 分层边界参数\n")
            f.write(" " + " ".join(map(str, boundaries)) + "\n")

            f.write(f" dZfr={params['dZfr']} 测量开始位置\n")
            f.write(f" dZto={params['dZto']} 测量结束位置\n")
            f.write(f" dZstep={params['dZstep']} 测量采样步长\n")

    def parse_output(self, filename="para.dat"):
        """
        解析程序输出结果

        Args:
            filename: 包含结果的参数文件

        Returns:
            pandas.DataFrame: 解析后的数据
        """
        results = []

        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # 寻找数据开始位置（数字开头的行）
        data_started = False
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 跳过注释和参数行
            if line.startswith('#') or '=' in line or any(line.startswith(prefix) for prefix in
                                                          ['dFre', 'dLR', 'dLB', 'dDR', 'dDB', 'dBRnb', 'dRhonb',
                                                           'dBZnb1']):
                continue

            # 检查是否是数据行（以负数或数字开头）
            try:
                parts = line.split()
                if len(parts) >= 7:  # 至少7列数据
                    depth = float(parts[0])
                    ex_real = float(parts[1])
                    ex_imag = float(parts[2])
                    ey_real = float(parts[3])
                    ey_imag = float(parts[4])
                    ez_real = float(parts[5])
                    ez_imag = float(parts[6])

                    results.append([depth, ex_real, ex_imag, ey_real, ey_imag, ez_real, ez_imag])
            except ValueError:
                continue

        if results:
            df = pd.DataFrame(results,
                              columns=['depth', 'Ex_real', 'Ex_imag', 'Ey_real', 'Ey_imag', 'Ez_real', 'Ez_imag'])
            return df
        else:
            return pd.DataFrame()

    def run_simulation(self, params, temp_file="temp_para.dat"):
        """
        运行单次仿真

        Args:
            params: 仿真参数
            temp_file: 临时参数文件名

        Returns:
            pandas.DataFrame: 仿真结果
        """
        # 创建参数文件
        self.create_parameter_file(params, temp_file)

        try:
            # 运行程序
            result = subprocess.run([self.exe_path, temp_file],
                                    capture_output=True, text=True, timeout=300)

            if result.returncode != 0:
                print(f"程序执行失败: {result.stderr}")
                return pd.DataFrame()

            # 解析结果
            df = self.parse_output(temp_file)
            return df

        except subprocess.TimeoutExpired:
            print("程序执行超时")
            return pd.DataFrame()
        except Exception as e:
            print(f"执行错误: {e}")
            return pd.DataFrame()

    def generate_dataset(self,
                         fixed_middle_resistivity=500.0,
                         layer1_resistivity_range=(1, 100, 10),  # (start, stop, step)
                         layer3_resistivity_range=(1, 100, 10),
                         radius_range=(0.05, 0.10, 0.01),
                         height_range=(1, 3, 0.5),
                         output_dir="output_data"):
        """
        生成批量数据集 - 每个参数组合生成一个独立的CSV文件

        Args:
            fixed_middle_resistivity: 固定的中间层电阻率
            layer1_resistivity_range: 第一层电阻率范围 (开始, 结束, 步长)
            layer3_resistivity_range: 第三层电阻率范围
            radius_range: 岩心半径范围
            height_range: 岩层高度范围
            output_dir: 输出目录
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 生成参数组合
        layer1_resistivities = np.arange(*layer1_resistivity_range)
        layer3_resistivities = np.arange(*layer3_resistivity_range)
        radii = np.arange(*radius_range)
        heights = np.arange(*height_range)

        total_combinations = len(layer1_resistivities) * len(layer3_resistivities) * len(radii) * len(heights)
        print(f"总共需要计算 {total_combinations} 个参数组合")

        file_counter = 1  # 文件计数器

        for layer1_res, layer3_res, radius, height in product(layer1_resistivities, layer3_resistivities, radii,
                                                              heights):
            print(
                f"进度: {file_counter}/{total_combinations} - 第一层电阻率: {layer1_res}, 第三层电阻率: {layer3_res}, 半径: {radius:.2f}, 高度: {height:.1f}")

            # 准备参数
            params = self.base_config.copy()
            params['dH'] = height
            params['dRCore'] = radius

            # 设置分层电阻率（空气层, 第一层, 中间层, 第三层, 空气层）
            params['dBRnb'] = [1.0E+7, layer1_res, fixed_middle_resistivity, layer3_res, 1.0E+7]

            # 设置分层半径（都使用相同半径）
            params['dRhonb'] = [radius] * 5

            # 设置分层边界
            params['dBZnb1'] = self.generate_layer_boundaries(height)

            # 运行仿真
            df = self.run_simulation(params)

            if not df.empty:
                # 添加参数信息
                df['Resistivity'] = fixed_middle_resistivity
                df['Layer1_Resistivity'] = layer1_res
                df['Layer3_Resistivity'] = layer3_res
                df['Radius'] = radius
                df['Height'] = height

                # 立即保存当前参数组合的数据为单独文件
                self.save_single_combination_data(df, fixed_middle_resistivity, file_counter, output_dir,
                                                  layer1_res, layer3_res, radius, height)
            else:
                print(f"仿真失败: 参数组合 {file_counter}")

            file_counter += 1

        print(f"\n完成电阻率 {fixed_middle_resistivity} 的数据生成:")
        print(f"  生成文件数量: {file_counter - 1}")
        print(
            f"  文件命名: Resistivity_{fixed_middle_resistivity:.6f}_1.csv 到 Resistivity_{fixed_middle_resistivity:.6f}_{file_counter - 1}.csv")
        print(f"  保存目录: {output_dir}")

        return file_counter - 1  # 返回实际生成的文件数量

    def save_single_combination_data(self, df, resistivity, file_number, output_dir,
                                     layer1_res, layer3_res, radius, height):
        """
        保存单个参数组合的数据

        Args:
            df: 数据框
            resistivity: 中间层电阻率
            file_number: 文件编号
            output_dir: 输出目录
            layer1_res, layer3_res, radius, height: 参数信息用于日志
        """
        if df.empty:
            return

        filename = f"Resistivity_{resistivity:.6f}_{file_number}.csv"
        filepath = os.path.join(output_dir, filename)

        # 重新排列列顺序以匹配标准格式
        columns_order = ['depth', 'Ex_real', 'Ex_imag', 'Ey_real', 'Ey_imag', 'Ez_real', 'Ez_imag',
                         'Resistivity', 'Layer1_Resistivity', 'Layer3_Resistivity', 'Radius', 'Height']

        df_output = df[columns_order].copy()
        df_output.to_csv(filepath, index=False, float_format='%.6e')

        print(f"已保存文件: {filename}")
        print(f"  参数: L1_Res={layer1_res}, L3_Res={layer3_res}, Radius={radius:.2f}, Height={height:.1f}")
        print(f"  数据点数: {len(df_output)}")
        print(f"  文件路径: {filepath}\n")

    def generate_full_resistivity_sweep(self,
                                        resistivity_range=(1, 500, 10),  # 减少范围以便测试
                                        layer_resistivity_range=(1, 50, 10),
                                        radius_range=(0.05, 0.08, 0.01),
                                        height_range=(1, 2, 0.5),
                                        output_dir="full_dataset"):
        """
        生成完整的电阻率扫描数据集
        每个中间层电阻率值对应一个子目录，每个参数组合对应一个CSV文件
        """
        os.makedirs(output_dir, exist_ok=True)

        resistivities = np.arange(*resistivity_range)
        total_files = 0

        for fixed_res in resistivities:
            print(f"\n" + "=" * 60)
            print(f"开始处理固定中间层电阻率: {fixed_res}")
            print(f"=" * 60)

            # 为每个固定电阻率创建子目录
            sub_dir = os.path.join(output_dir, f"resistivity_{fixed_res:.0f}")

            files_generated = self.generate_dataset(
                fixed_middle_resistivity=fixed_res,
                layer1_resistivity_range=layer_resistivity_range,
                layer3_resistivity_range=layer_resistivity_range,
                radius_range=radius_range,
                height_range=height_range,
                output_dir=sub_dir
            )

            total_files += files_generated
            print(f"完成电阻率 {fixed_res} 的所有参数组合计算")

        print(f"\n" + "=" * 60)
        print(f"全部数据生成完成!")
        print(f"总电阻率值数量: {len(resistivities)}")
        print(f"总文件数量: {total_files}")
        print(f"平均每个电阻率生成文件: {total_files // len(resistivities) if len(resistivities) > 0 else 0}")
        print(f"输出目录: {output_dir}")
        print(f"=" * 60)


def main():
    """
    主函数
    """
    # 创建数据生成器实例
    generator = DatasetGenerator(exe_path="D:\\papers\\GuSH\\GuSH\\lithRes\\bin\\Release\\res.exe")  # 修改为你的可执行文件路径

    print("开始批量数据生成...")
    print("每个参数组合将生成一个独立的CSV文件")
    print("文件命名格式: Resistivity_{电阻率值}_{序号}.csv")
    print("=" * 60)

    # 测试单个电阻率的数据生成
    # print("生成单个电阻率数据集...")
    # generator.generate_dataset(
    #    fixed_middle_resistivity=500.0,
    #    layer1_resistivity_range=(10, 30, 5),  # 测试范围: 10, 15, 20, 25 (4个值)
    #    layer3_resistivity_range=(15, 35, 5),  # 测试范围: 15, 20, 25, 30 (4个值)
    #    radius_range=(0.06, 0.08, 0.01),  # 测试范围: 0.06, 0.07 (2个值)
    #    height_range=(1, 2, 0.5),  # 测试范围: 1.0, 1.5 (2个值)
    #    output_dir="test_output"
    #)
    # 总共将生成: 4 × 4 × 2 × 2 = 32 个CSV文件
    # 文件名: Resistivity_500.000000_1.csv 到 Resistivity_500.000000_32.csv

    # 如果需要生成完整数据集，取消下面的注释
    print("生成完整电阻率扫描数据集...")
    generator.generate_full_resistivity_sweep(
         resistivity_range=(1, 1000, 1),       # 中间层电阻率: 1, 11, 21, ..., 91 (10个值)
         layer_resistivity_range=(200,1000,200), # 其他层电阻率: 1, 11, 21, ..., 91 (10个值)
         radius_range=(0.07, 0.1, 0.02),       # 半径: 0.05, 0.06, ..., 0.09 (5个值)
         height_range=(1, 2.5, 1),             # 高度: 1.0, 1.5, 2.0, ..., 4.5 (8个值)
         output_dir="full_electromagnetic_dataset"
     )
    # 每个电阻率值将生成: 10 × 10 × 5 × 8 = 4000 个CSV文件
    # 总共: 10 × 4000 = 40000 个CSV文件

    print("\n" + "=" * 60)
    print("数据生成完成!")
    print("每个CSV文件包含一个完整的参数组合的所有深度点数据")
    print("文件格式符合标准化要求，可直接用于机器学习训练")
    print("=" * 60)


if __name__ == "__main__":
    main()