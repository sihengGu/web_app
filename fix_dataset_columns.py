import os
import pandas as pd
import sys

# --- 配置 ---
DATASET_ROOT_DIR = "dataset"  # 指向您的数据集文件夹
COLUMN_MAP = {
    "Ex_real": "RV04",
    "Ex_imag": "IV04",
    "Ey_real": "RV06",
    "Ey_imag": "IV06",
    "Ez_real": "RV10",
    "Ez_imag": "IV10"
}


# --- 结束配置 ---

def batch_rename_columns(root_dir):
    """
    遍历指定目录下的所有 .csv 文件，并重命名列。
    """
    if not os.path.isdir(root_dir):
        print(f"错误: 目录 '{root_dir}' 不存在。")
        print("请确保此脚本与您的 'dataset' 文件夹位于同一目录中。")
        return

    print(f"开始扫描目录: {os.path.abspath(root_dir)}")
    file_count = 0
    renamed_count = 0

    for subdir, _, files in os.walk(root_dir):
        for filename in files:
            if filename.endswith(".csv"):
                file_path = os.path.join(subdir, filename)
                file_count += 1
                try:
                    # 读取文件
                    df = pd.read_csv(file_path)

                    # 检查是否包含需要重命名的列
                    if all(col in df.columns for col in COLUMN_MAP.keys()):
                        # 执行重命名
                        df.rename(columns=COLUMN_MAP, inplace=True)

                        # 保存文件（覆盖原文件）
                        df.to_csv(file_path, index=False)
                        renamed_count += 1
                        if file_count % 50 == 0:
                            print(f"已处理: {file_count} 文件... (重命名: {renamed_count})")

                except Exception as e:
                    print(f"\n处理文件 {file_path} 时出错: {e}")

    print("\n--- 批量处理完成 ---")
    print(f"总共扫描文件: {file_count}")
    print(f"成功重命名文件: {renamed_count}")


if __name__ == "__main__":
    # 确保我们位于正确的目录
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    batch_rename_columns(DATASET_ROOT_DIR)
    print("所有 CSV 文件的列名已更新。")