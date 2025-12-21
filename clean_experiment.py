import shutil
import os
import time


def force_clean():
    # 需要清理的目录
    target_dir = "Final_Thesis_Experiments"

    print(f"正在尝试清理: {target_dir} ...")

    if os.path.exists(target_dir):
        try:
            # 尝试常规删除
            shutil.rmtree(target_dir)
            print("✅ 删除成功！")
        except Exception as e:
            print(f"⚠️ 常规删除失败: {e}")
            print("正在尝试强制解除占用并重试...")

            # 简单的强制策略：等待几秒再试，或者忽略错误
            time.sleep(2)
            try:
                # ignore_errors=True 会忽略无法删除的文件（通常是锁定的）
                shutil.rmtree(target_dir, ignore_errors=True)
                print("⚠️ 已执行强制清理（部分文件可能因占用被跳过，但这通常不影响新训练创建新文件）。")
            except Exception as e2:
                print(f"❌ 清理彻底失败: {e2}")
                print("请手动重启 PyCharm 或电脑以释放文件占用。")
    else:
        print("✅ 目录不存在，无需清理。")


if __name__ == "__main__":
    force_clean()