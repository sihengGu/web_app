import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
from torch.utils.data import DataLoader
from scipy.stats import norm

# 导入项目模块
from dataset import MultiResistivityDataset
from noisy_ablation_models import NoisyUltraOriginalModel
from plot_sci_utils import set_sci_style, save_plot
from utils import set_seeds

# --- 修正：重命名为 LOCAL_COLORS 以防冲突 ---
LOCAL_COLORS = {
    'blue': '#0072B2',
    'orange': '#D55E00',
    'green': '#009E73',
    'yellow': '#F0E442',
    'purple': '#CC79A7',
    'gray': '#999999',
    'Ours': '#D55E00',  # 深红 (突出本文方法)
    'Trad': '#0072B2',  # 深蓝 (传统方法)
    'BiLSTM': '#56B4E9',  # 浅蓝
    'ResNet': '#E69F00'  # 橙色
}
# -------------------------------------------

# --- 配置 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 请确保指向正确的模型路径
MODEL_PATH = "results/multi_param_experiment_20251121_154502/models/ultra_original_real_world_noise/best_model.pth"
DATA_PATH = "dataset"
SAVE_DIR = "Supplementary_Plots"
os.makedirs(SAVE_DIR, exist_ok=True)


def load_model():
    model = NoisyUltraOriginalModel(
        input_dim=9, output_dim=3, hidden_dim=128, n_heads=8, n_transformer_layers=4,
        noise_type='real_world', estimate_uncertainty=True, use_wavelet=True, use_fpn=True
    ).to(DEVICE)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"模型文件未找到: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 尝试加载训练历史 (如果存在)
    history = checkpoint.get('history', None)
    return model, history


def plot_training_loss(history):
    """绘制详细的训练损失曲线"""
    if history is None:
        print("未找到训练历史数据，跳过 Loss 绘图。")
        return

    set_sci_style()
    fig, ax = plt.subplots(figsize=(5, 3.5))

    epochs = range(1, len(history['train_loss']) + 1)

    # 绘制总 Loss
    ax.plot(epochs, history['train_loss'], '-', color=LOCAL_COLORS['Ours'], label='Total Train Loss', linewidth=1.5)
    ax.plot(epochs, history['val_loss'], '--', color=LOCAL_COLORS['Trad'], label='Total Val Loss', linewidth=1.5)

    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss (Log Scale)')
    ax.set_yscale('log')
    ax.set_title('Training Convergence with PIML')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.5)

    save_plot(fig, 'Supp_Fig_Training_Loss', SAVE_DIR)
    print("已生成: 训练损失曲线")


def plot_parity_scatter(y_true, y_pred, param_name, unit):
    """绘制预测值 vs 真实值散点图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(4, 4))

    # 随机采样 2000 个点避免重叠
    if len(y_true) > 2000:
        idx = np.random.choice(len(y_true), 2000, replace=False)
        x_sample = y_true[idx]
        y_sample = y_pred[idx]
    else:
        x_sample = y_true
        y_sample = y_pred

    # 绘制散点
    ax.scatter(x_sample, y_sample, c=LOCAL_COLORS['BiLSTM'], s=10, alpha=0.5, edgecolors='none')

    # 绘制对角线
    min_val = min(x_sample.min(), y_sample.min())
    max_val = max(x_sample.max(), y_sample.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, label='Ideal')

    # 计算 R2
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)

    ax.text(0.05, 0.9, f'$R^2 = {r2:.4f}$', transform=ax.transAxes, fontsize=12)

    ax.set_xlabel(f'True {param_name} {unit}')
    ax.set_ylabel(f'Predicted {param_name} {unit}')

    # 修改：更严格的数据范围判断
    # 只有当数据全部大于 0 且跨度较大时才使用对数坐标
    if param_name == 'Resistivity':
        if np.all(x_sample > 0) and np.all(y_sample > 0):
            try:
                ax.set_xscale('log')
                ax.set_yscale('log')
            except:
                pass  # 如果设置失败（如极小值），回退到线性坐标

    ax.set_title(f'{param_name} Parity Plot')
    ax.grid(True, linestyle=':', alpha=0.5)

    save_plot(fig, f'Supp_Fig_Parity_{param_name}', SAVE_DIR)
    print(f"已生成: {param_name} 散点图")


def plot_error_histogram(y_true, y_pred):
    """绘制相对误差分布直方图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(5, 3.5))

    # 计算相对误差百分比
    # 避免除以0
    mask = y_true > 1e-6
    if np.sum(mask) == 0:
        print("警告：真实值全为0或负数，跳过误差直方图")
        plt.close(fig)
        return

    rel_error = (y_pred[mask] - y_true[mask]) / y_true[mask] * 100

    # 截断极端值以便绘图好看 (-20% 到 20%)
    rel_error = rel_error[np.abs(rel_error) < 20]

    if len(rel_error) > 10:
        sns.histplot(rel_error, kde=True, stat='density', color=LOCAL_COLORS['ResNet'],
                     bins=50, ax=ax, edgecolor='none', alpha=0.6)

        # 正态拟合
        mu, std = norm.fit(rel_error)
        xmin, xmax = ax.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        ax.plot(x, p, 'k--', linewidth=1.5, label=f'Fit ($\mu$={mu:.2f}%, $\sigma$={std:.2f}%)')
        ax.legend()

    ax.set_xlabel('Relative Error (%)')
    ax.set_ylabel('Density')
    ax.set_title('Error Distribution (Resistivity)')

    save_plot(fig, 'Supp_Fig_Error_Hist', SAVE_DIR)
    print("已生成: 误差分布直方图")


def plot_case_study(model, dataset):
    """绘制单样本案例分析图"""
    set_sci_style()
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    # 找一个中等电阻率的样本 (约 50 ohm)
    found = False
    for inputs, targets in loader:
        # 还原电阻率
        # 假设 log 变换: val = log10(res) - 1.0
        res_val = 10 ** (targets[0, 0].item() + 1.0)
        if 10 < res_val < 100:
            inputs = inputs.to(DEVICE)
            targets_np = targets.numpy()[0]

            # 预测
            with torch.no_grad():
                pred, _ = model(inputs)
            pred = pred.cpu().numpy()[0]

            # 获取信号
            # 信号索引是 1:7
            signal = inputs[0, :, 1:7].cpu().numpy()
            depth = inputs[0, :, 0].cpu().numpy()

            found = True
            break

    if not found: return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))

    # 左图：输入信号
    # 使用 LOCAL_COLORS 确保颜色存在
    ax1.plot(depth, signal[:, 0], label='RV04', color=LOCAL_COLORS['blue'])
    ax1.plot(depth, signal[:, 2], label='RV06', color=LOCAL_COLORS['orange'])
    ax1.plot(depth, signal[:, 4], label='RV10', color=LOCAL_COLORS['green'])
    ax1.set_xlabel('Depth (m)')
    ax1.set_ylabel('Signal Amplitude (V)')
    ax1.set_title('Input Signals (Real Part)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 右图：参数预测对比
    params = ['Resistivity', 'Radius', 'Height']
    x = np.arange(3)
    width = 0.35

    ax2.bar(x - width / 2, targets_np, width, label='True', color='gray', alpha=0.6)
    ax2.bar(x + width / 2, pred, width, label='Pred', color=LOCAL_COLORS['Ours'], alpha=0.9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(params)
    ax2.set_ylabel('Normalized Value')
    ax2.set_title('Inversion Result')
    ax2.legend()

    plt.tight_layout()
    save_plot(fig, 'Supp_Fig_Case_Study', SAVE_DIR)
    print("已生成: 单样本案例分析图")


def run_supplementary_analysis():
    print("开始生成补充图表...")
    set_seeds(42)

    # 1. 加载
    try:
        model, history = load_model()
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    dataset = MultiResistivityDataset(data_folder=DATA_PATH, seq_length=128, multi_target=True)

    # 2. 批量预测 (用于散点图和直方图)
    print("正在进行批量预测...")
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            pred, _ = model(inputs)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(targets.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # 还原电阻率 (对数空间转线性空间)
    # 注意：确保 base 为 10 (np.power)
    res_true = np.power(10, all_targets[:, 0] + 1.0)
    res_pred = np.power(10, all_preds[:, 0] + 1.0)

    rad_true = all_targets[:, 1]
    rad_pred = all_preds[:, 1]
    hei_true = all_targets[:, 2]
    hei_pred = all_preds[:, 2]

    # 3. 绘图
    if history: plot_training_loss(history)

    plot_parity_scatter(res_true, res_pred, 'Resistivity', '($\Omega\cdot m$)')
    plot_parity_scatter(rad_true, rad_pred, 'Radius', '(m)')
    plot_parity_scatter(hei_true, hei_pred, 'Height', '(m)')

    plot_error_histogram(res_true, res_pred)

    plot_case_study(model, dataset)

    print(f"\n所有补充图表已保存至 {SAVE_DIR}")


if __name__ == "__main__":
    run_supplementary_analysis()