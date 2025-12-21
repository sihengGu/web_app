import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings

# 忽略警告
warnings.filterwarnings("ignore")


# --- SCI 绘图风格配置 ---
def set_sci_style():
    """配置符合 SCI 投稿标准的绘图风格"""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],  # 论文标准字体
        'mathtext.fontset': 'stix',  # 数学公式字体
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'axes.linewidth': 1.5,  # 坐标轴线宽
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
        'xtick.direction': 'in',  # 刻度朝内
        'ytick.direction': 'in',
        'xtick.top': True,  # 上方和右侧显示刻度
        'ytick.right': True,
        'lines.linewidth': 2,
        'figure.dpi': 300,
        'savefig.dpi': 600,  # 保存高分辨率
        'savefig.bbox': 'tight',
        'figure.figsize': (8, 6)  # 默认尺寸
    })


class Evaluator:
    """模型评估器 (SCI 优化版)"""

    def __init__(self, model, device=None, save_dir='./plots'):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        set_sci_style()  # 应用 SCI 风格

    def compute_metrics(self, y_true, y_pred, target_names=['Resistivity', 'Radius', 'Height']):
        """计算多目标评估指标"""
        metrics = {}
        num_targets = min(y_true.shape[1], len(target_names))
        for i in range(num_targets):
            name = target_names[i]
            true_vals = y_true[:, i]
            pred_vals = y_pred[:, i]
            single_metrics = self.compute_single_metric(true_vals, pred_vals)
            for key, value in single_metrics.items():
                metrics[f"{name}_{key}"] = value
        return metrics

    def compute_single_metric(self, y_true, y_pred):
        """计算单目标指标"""
        if torch.is_tensor(y_true): y_true = y_true.cpu().numpy()
        if torch.is_tensor(y_pred): y_pred = y_pred.cpu().numpy()
        mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_true) | np.isinf(y_pred))
        y_true_clean, y_pred_clean = y_true[mask], y_pred[mask]

        if len(y_true_clean) == 0: return {}

        return {
            'r2': r2_score(y_true_clean, y_pred_clean),
            'mae': mean_absolute_error(y_true_clean, y_pred_clean),
            'rmse': np.sqrt(mean_squared_error(y_true_clean, y_pred_clean)),
            'mape': np.mean(np.abs((y_true_clean - y_pred_clean) / (y_true_clean + 1e-8))) * 100,
            'pearson_r': stats.pearsonr(y_true_clean.flatten(), y_pred_clean.flatten())[0]
        }

    def evaluate_model(self, test_loader, dataset, print_results=True):
        """评估模型主函数"""
        self.model.eval()
        all_predictions, all_targets, all_uncertainties = [], [], []

        # 检查数据集是否为多目标
        is_multi_target = getattr(dataset, 'multi_target', False)

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                if hasattr(self.model, 'estimate_uncertainty') and self.model.estimate_uncertainty:
                    mean, var = self.model(inputs)
                    all_predictions.append(mean.cpu())
                    all_uncertainties.append(torch.sqrt(var).cpu())
                else:
                    outputs = self.model(inputs)
                    all_predictions.append(outputs.cpu())
                all_targets.append(targets.cpu())

        predictions = torch.cat(all_predictions, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        if is_multi_target:
            inv_trans_res, inv_trans_rad, inv_trans_hei = dataset.get_inverse_transforms()
            pred_res = inv_trans_res(predictions[:, 0:1])
            pred_rad = inv_trans_rad(predictions[:, 1:2])
            pred_hei = inv_trans_hei(predictions[:, 2:3])

            targ_res = inv_trans_res(targets[:, 0:1])
            targ_rad = inv_trans_rad(targets[:, 1:2])
            targ_hei = inv_trans_hei(targets[:, 2:3])

            predictions_original = np.hstack([pred_res, pred_rad, pred_hei])
            targets_original = np.hstack([targ_res, targ_rad, targ_hei])
            target_names = ['Resistivity', 'Radius', 'Height']
            units = ['(Ω·m)', '(m)', '(m)']  # 单位
        else:
            inverse_transform = dataset.get_inverse_transforms()
            if predictions.shape[1] > targets.shape[1]:
                predictions = predictions[:, 0:1]
            predictions_original = inverse_transform(predictions)
            targets_original = inverse_transform(targets)
            target_names = ['Resistivity']
            units = ['(Ω·m)']

        metrics = self.compute_metrics(targets_original, predictions_original, target_names)

        if print_results:
            self._print_metrics(metrics, target_names)

        # 绘图循环
        for i, name in enumerate(target_names):
            y_true_slice = targets_original[:, i]
            y_pred_slice = predictions_original[:, i]
            unit = units[i]

            # 为每个变量生成 SCI 级图表
            self.create_sci_plots(y_true_slice, y_pred_slice, metrics, name, unit, prefix=name)

        return metrics

    def _print_metrics(self, metrics, target_names):
        print("\n" + "=" * 60 + "\nModel Evaluation Results\n" + "=" * 60)
        for name in target_names:
            r2_key, mae_key, rmse_key = f'{name}_r2', f'{name}_mae', f'{name}_rmse'
            print(f"\n--- Metrics for {name} ---")
            if r2_key in metrics: print(f"  R² Score:              {metrics[r2_key]:.4f}")
            if mae_key in metrics: print(f"  Mean Absolute Error:   {metrics[mae_key]:.4f}")
            if rmse_key in metrics: print(f"  Root Mean Square Error:{metrics[rmse_key]:.4f}")
        print("=" * 60)

    # --- SCI 级绘图核心函数 ---

    def create_sci_plots(self, y_true, y_pred, metrics, name, unit, prefix=''):
        """生成一整套 SCI 标准的图表"""

        # 1. 密度散点图 (Density Scatter Plot) - 最重要的图
        self.plot_sci_density_scatter(y_true, y_pred, metrics, name, unit, prefix)

        # 2. 误差分布直方图 (Error Histogram with KDE)
        self.plot_sci_error_hist(y_true, y_pred, name, unit, prefix)

    def plot_sci_density_scatter(self, y_true, y_pred, metrics, name, unit, prefix=''):
        """
        绘制带有密度颜色的散点图 (SCI Standard)
        包含：1:1 参考线，统计指标框，密度热力图
        """
        print(f"Generating SCI density scatter plot for {name}...")

        # 计算点密度 (这步可能稍慢，对于大数据集可降采样)
        # 为了速度，如果数据点 > 5000，随机采样 5000 个点计算密度，但绘制所有点
        xy = np.vstack([y_true, y_pred])
        try:
            if len(y_true) > 5000:
                indices = np.random.choice(len(y_true), 5000, replace=False)
                z = gaussian_kde(xy[:, indices])(xy)
            else:
                z = gaussian_kde(xy)(xy)

            # 按密度排序，让高密度点浮在上面
            idx = z.argsort()
            x, y, z = y_true[idx], y_pred[idx], z[idx]
        except:
            # 如果KDE失败（如数值问题），退化为单一颜色
            x, y, z = y_true, y_pred, np.ones_like(y_true)

        fig, ax = plt.subplots(figsize=(7, 6))

        # 绘制散点
        sc = ax.scatter(x, y, c=z, s=20, cmap='Spectral_r', edgecolor=None, alpha=0.8)

        # 绘制 1:1 参考线
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='1:1 Line')

        # 添加统计指标文本框
        r2 = metrics.get(f"{prefix}_r2", 0)
        rmse = metrics.get(f"{prefix}_rmse", 0)
        mae = metrics.get(f"{prefix}_mae", 0)

        text_str = '\n'.join((
            r'$\mathrm{R}^2=%.4f$' % (r2,),
            r'$\mathrm{RMSE}=%.4f$' % (rmse,),
            r'$\mathrm{MAE}=%.4f$' % (mae,)))

        props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
        ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', bbox=props)

        # 标签和标题
        ax.set_xlabel(f'True {name} {unit}')
        ax.set_ylabel(f'Predicted {name} {unit}')
        # ax.set_title(f'{name} Prediction Performance') # SCI 论文通常不需要图内标题，标题在图注中

        # 添加颜色条
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label('Point Density')

        # 保存 (PDF 为矢量，PNG 为位图)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{prefix}_scatter_sci.pdf'), format='pdf')
        plt.savefig(os.path.join(self.save_dir, f'{prefix}_scatter_sci.png'), format='png', dpi=300)
        plt.close()

    def plot_sci_error_hist(self, y_true, y_pred, name, unit, prefix=''):
        """
        绘制误差分布直方图 (SCI Standard)
        包含：直方图，核密度曲线，正态拟合曲线
        """
        print(f"Generating SCI error histogram for {name}...")
        errors = y_pred - y_true

        fig, ax = plt.subplots(figsize=(7, 5))

        # 绘制直方图
        sns.histplot(errors, kde=True, stat="density", linewidth=0,
                     color="#4c72b0", alpha=0.6, label='Error Dist.', ax=ax)

        # 绘制拟合的正态分布曲线
        mu, std = stats.norm.fit(errors)
        xmin, xmax = ax.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = stats.norm.pdf(x, mu, std)
        ax.plot(x, p, 'k--', linewidth=2, label=f'Normal Fit\n($\mu$={mu:.2e}, $\sigma$={std:.2e})')

        ax.set_xlabel(f'Prediction Error {unit}')
        ax.set_ylabel('Density')
        ax.legend(loc='upper right', frameon=True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{prefix}_error_hist_sci.pdf'), format='pdf')
        plt.savefig(os.path.join(self.save_dir, f'{prefix}_error_hist_sci.png'), format='png', dpi=300)
        plt.close()


# --- 兼容旧代码的辅助函数 ---
def plot_training_history(history, save_dir='./plots'):
    """绘制训练历史 (SCI 风格优化)"""
    set_sci_style()
    os.makedirs(save_dir, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # 绘制 Loss
    l1, = ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    l2, = ax1.plot(epochs, history['val_loss'], 'r--', linewidth=2, label='Val Loss')

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE/Log-Likelihood)')
    ax1.set_yscale('log')  # Loss 通常跨度大，用对数坐标
    ax1.grid(True, linestyle=':', alpha=0.6)

    # 如果有学习率，双轴绘制
    if 'learning_rates' in history:
        ax2 = ax1.twinx()
        l3, = ax2.plot(epochs, history['learning_rates'], 'g:', linewidth=1.5, label='Learning Rate')
        ax2.set_ylabel('Learning Rate')
        ax2.set_yscale('log')

        # 合并图例
        lines = [l1, l2, l3]
        ax1.legend(lines, [l.get_label() for l in lines], loc='upper right')
    else:
        ax1.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history_sci.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'training_history_sci.png'), format='png')
    plt.close()


def evaluate(model, test_loader, dataset, device=None, print_results=True, save_dir='./plots'):
    if device is None: device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator = Evaluator(model, device, save_dir)
    metrics = evaluator.evaluate_model(test_loader, dataset, print_results)
    return metrics