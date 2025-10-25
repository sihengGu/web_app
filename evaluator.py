# evaluator.py (修改后 - 分解Dashboard)

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings

# --- 绘图风格设置 (保持不变) ---
plt.style.use(['seaborn-v0_8-paper'])
sns.set_palette("deep")

FONT_SIZES = {
    'title': 14, 'label': 12, 'tick': 10, 'legend': 10, 'text': 10
}

COLORS = {
    'primary': '#2E86AB', 'secondary': '#A23B72', 'accent': '#F18F01',
    'success': '#C73E1D', 'neutral': '#CCE1F0', 'dark': '#333333', 'light': '#F5F5F5'
}

def setup_plot_params():
    """设置matplotlib参数"""
    params = {
        'figure.figsize': (10, 6), 'figure.dpi': 300, 'savefig.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.facecolor': 'white', 'axes.linewidth': 1.2,
        'axes.spines.left': True, 'axes.spines.bottom': True,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
        'grid.linewidth': 0.5, 'grid.alpha': 0.3, 'grid.color': '#cccccc',
        'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 6,
        'ytick.major.size': 6, 'font.size': FONT_SIZES['text'],
        'axes.titlesize': FONT_SIZES['title'], 'axes.labelsize': FONT_SIZES['label'],
        'xtick.labelsize': FONT_SIZES['tick'], 'ytick.labelsize': FONT_SIZES['tick'],
        'legend.fontsize': FONT_SIZES['legend'], 'figure.titlesize': FONT_SIZES['title'] + 2,
    }
    plt.rcParams.update(params)

class Evaluator:
    """模型评估器"""
    def __init__(self, model, device=None, save_dir='./plots'):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        # setup_plot_params() # 可以在外部调用

    def compute_metrics(self, y_true, y_pred, target_names=['Resistivity', 'Radius', 'Height']):
        """为多目标计算评估指标"""
        metrics = {}
        # y_true 和 y_pred 的形状: (n_samples, num_targets)
        num_targets = min(y_true.shape[1], len(target_names))  # 确保索引不越界
        for i, name in enumerate(target_names):
            name = target_names[i]
            true_vals = y_true[:, i]
            pred_vals = y_pred[:, i]

            # 使用原来的单目标评估逻辑
            single_metrics = self.compute_single_metric(true_vals, pred_vals)
            for key, value in single_metrics.items():
                metrics[f"{name}_{key}"] = value
        return metrics

    def compute_single_metric(self, y_true, y_pred):
        """计算评估指标"""
        # (此函数无需修改，保持原样)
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

    def evaluate_model(self, test_loader, dataset, print_results=True):  # <--- 添加 print_results=True
        """全面评估模型（已更新为多目标）"""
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
            # --- 修改核心: 处理三个逆变换 ---
            inv_trans_res, inv_trans_rad, inv_trans_hei = dataset.get_inverse_transforms()  # <-- 获取三个函数
            pred_res = inv_trans_res(predictions[:, 0:1])
            pred_rad = inv_trans_rad(predictions[:, 1:2])
            pred_hei = inv_trans_hei(predictions[:, 2:3])  # <-- 处理 Height 预测

            targ_res = inv_trans_res(targets[:, 0:1])
            targ_rad = inv_trans_rad(targets[:, 1:2])
            targ_hei = inv_trans_hei(targets[:, 2:3])  # <-- 处理 Height 真实值

            predictions_original = np.hstack([pred_res, pred_rad, pred_hei])  # <-- 组合三个结果
            targets_original = np.hstack([targ_res, targ_rad, targ_hei])

            target_names = ['Resistivity', 'Radius', 'Height']  # <-- 更新目标名称
            # -----------------------------------
        else:
            # 单目标逻辑不变
            inverse_transform = dataset.get_inverse_transforms()
            if predictions.shape[1] > targets.shape[1]:
                predictions = predictions[:, 0:1]
            predictions_original = inverse_transform(predictions)
            targets_original = inverse_transform(targets)
            target_names = ['Resistivity']

        metrics = self.compute_metrics(targets_original, predictions_original, target_names)

        if print_results:
            self._print_metrics(metrics, target_names)

        # 为每个目标创建图表
        for i, name in enumerate(target_names):
            y_true_slice = targets_original[:, i] if is_multi_target else targets_original.flatten()
            y_pred_slice = predictions_original[:, i] if is_multi_target else predictions_original.flatten()
            self.create_evaluation_plots(y_true_slice, y_pred_slice, None, metrics, prefix=name)
        return metrics

    def _print_metrics(self, metrics, target_names):
        print("\n" + "=" * 60 + "\nModel Evaluation Results\n" + "=" * 60)
        for name in target_names:  # 会自动处理 'Resistivity', 'Radius', 'Height'
            print(f"\n--- Metrics for {name} ---")
            # 检查指标是否存在，以防万一
            r2_key, mae_key, rmse_key = f'{name}_r2', f'{name}_mae', f'{name}_rmse'
            if r2_key in metrics: print(f"  R² Score:              {metrics[r2_key]:.4f}")
            if mae_key in metrics: print(f"  Mean Absolute Error:   {metrics[mae_key]:.4f}")
            if rmse_key in metrics: print(f"  Root Mean Square Error:{metrics[rmse_key]:.4f}")
        print("=" * 60)

    # --- 【修改】主绘图流程 ---
    def create_evaluation_plots(self, y_true, y_pred, uncertainties=None, metrics=None, prefix=''):
        """创建一系列独立的评估图表"""
        # 1. 预测 vs 实际值散点图 (复用现有函数)
        self.plot_prediction_scatter(y_true, y_pred, metrics, prefix=prefix)

        # 2. 残差分析图 (复用现有函数)
        self.plot_residual_analysis(y_true, y_pred, prefix=prefix)

        # 3. 【新增】调用独立的“预测误差 vs 预测值”图
        self.plot_prediction_errors(y_true, y_pred, prefix=prefix)

        # 4. 【新增】调用独立的“误差分布直方图”
        self.plot_error_distribution_hist(y_true, y_pred, prefix=prefix)

        # 5. 不确定性图 (如果支持)
        if uncertainties is not None:
            uncertainties_np = torch.cat(uncertainties, dim=0).numpy()
            self.plot_uncertainty_analysis(y_true, y_pred, uncertainties_np, prefix=prefix)

    def plot_prediction_scatter(self, y_true, y_pred, metrics=None, prefix=''):
        """绘制预测 vs 实际值散点图 (保持不变)"""
        # (此函数无需修改，保持原样)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(y_true, y_pred, alpha=0.6, s=50, color=COLORS['primary'], edgecolors='white', linewidth=0.5)
        min_val, max_val = min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, alpha=0.8, label='Perfect prediction')
        textstr = f'R² = {metrics[f"{prefix}_r2"]:.4f}\nMAE = {metrics[f"{prefix}_mae"]:.4f}\nRMSE = {metrics[f"{prefix}_rmse"]:.4f}'
        props = dict(boxstyle='round', facecolor=COLORS['light'], alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=FONT_SIZES['text'], verticalalignment='top', bbox=props)
        ax.set_xlabel('True Resistivity (Ω·m)'); ax.set_ylabel('Predicted Resistivity (Ω·m)'); ax.set_title('Model Prediction Performance'); ax.legend(loc='lower right')
        ax.set_aspect('equal', adjustable='box'); plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{prefix}_prediction_scatter.png')); plt.close()
        print(f"Prediction scatter plot saved to: {self.save_dir}/prediction_scatter.png")

    def plot_residual_analysis(self, y_true, y_pred, prefix=''):
        """绘制残差分析图 (保持不变)"""
        # (此函数无需修改，保持原样)
        residuals = y_true - y_pred
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Residual Analysis'); ax1.scatter(y_pred, residuals, alpha=0.6, s=30, color=COLORS['primary']); ax1.axhline(y=0, color='r', linestyle='--'); ax1.set_xlabel('Predicted Values (Ω·m)'); ax1.set_ylabel('Residuals (Ω·m)'); ax1.set_title('Residuals vs Predicted')
        ax2.scatter(y_true, residuals, alpha=0.6, s=30, color=COLORS['secondary']); ax2.axhline(y=0, color='r', linestyle='--'); ax2.set_xlabel('True Values (Ω·m)'); ax2.set_ylabel('Residuals (Ω·m)'); ax2.set_title('Residuals vs True Values')
        stats.probplot(residuals.flatten(), dist="norm", plot=ax3); ax3.set_title('Q-Q Plot of Residuals')
        ax4.hist(residuals.flatten(), bins=30, density=True, alpha=0.7, color=COLORS['accent'], edgecolor='black'); ax4.set_xlabel('Residuals (Ω·m)'); ax4.set_ylabel('Density'); ax4.set_title('Distribution of Residuals')
        plt.tight_layout(); plt.savefig(os.path.join(self.save_dir, f'{prefix}_prediction_scatter.png')); plt.close()
        print(f"Residual analysis plot saved to: {self.save_dir}/residual_analysis.png")

    def plot_uncertainty_analysis(self, y_true, y_pred, uncertainties, prefix=''):
        """绘制不确定性分析图 (保持不变)"""
        # (此函数无需修改，保持原ayan样)
        errors = np.abs(y_true - y_pred)
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Uncertainty Analysis')
        ax1.scatter(uncertainties.flatten(), errors.flatten(), alpha=0.6, s=30, color=COLORS['primary']); ax1.set_xlabel('Predicted Uncertainty (Ω·m)'); ax1.set_ylabel('Absolute Error (Ω·m)'); ax1.set_title('Uncertainty vs Absolute Error')
        ax2.scatter(y_pred.flatten(), uncertainties.flatten(), alpha=0.6, s=30, color=COLORS['secondary']); ax2.set_xlabel('Predicted Values (Ω·m)'); ax2.set_ylabel('Predicted Uncertainty (Ω·m)'); ax2.set_title('Predictions vs Uncertainty')
        ax3.hist(uncertainties.flatten(), bins=30, density=True, alpha=0.7, color=COLORS['accent'], edgecolor='black'); ax3.set_xlabel('Predicted Uncertainty (Ω·m)'); ax3.set_ylabel('Density'); ax3.set_title('Uncertainty Distribution')
        confidence_levels, coverage_rates = np.arange(0.1, 3.1, 0.1), []
        for conf in confidence_levels: coverage_rates.append(np.mean(errors.flatten() <= (conf * uncertainties.flatten())))
        ax4.plot(confidence_levels, coverage_rates, 'b-', linewidth=2, label='Empirical coverage'); ax4.plot(confidence_levels, stats.norm.cdf(confidence_levels) - stats.norm.cdf(-confidence_levels), 'r--', linewidth=2, label='Theoretical (Gaussian)'); ax4.set_xlabel('Confidence Level (σ)'); ax4.set_ylabel('Coverage Rate'); ax4.set_title('Coverage Rate vs Confidence Level'); ax4.legend(); ax4.set_ylim(0, 1)
        plt.tight_layout(); plt.savefig(os.path.join(self.save_dir, f'{prefix}_prediction_scatter.png')); plt.close()
        print(f"Uncertainty analysis plot saved to: {self.save_dir}/uncertainty_analysis.png")

    # --- 【新增】独立的“预测误差”图 ---
    def plot_prediction_errors(self, y_true, y_pred, prefix='', save_name='prediction_errors.png'):
        """绘制独立的“预测误差 vs. 预测值”图"""
        print(f"Generating prediction errors plot for {prefix}...")
        fig, ax = plt.subplots(figsize=(10, 6))
        errors = y_pred - y_true

        ax.scatter(y_pred, errors, alpha=0.7, s=30, color=COLORS['accent'], edgecolors='white', linewidth=0.5)
        ax.axhline(y=0, color=COLORS['success'], linestyle='--', lw=2)

        ax.set_xlabel(f'Predicted {prefix}', fontsize=FONT_SIZES['label'])
        ax.set_ylabel(f'Prediction Errors', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Prediction Errors vs. Predicted Values for {prefix}', fontsize=FONT_SIZES['title'])

        plt.tight_layout()
        # 使用 prefix 命名文件
        plt.savefig(os.path.join(self.save_dir, f"{prefix}_{save_name}"))
        plt.close(fig)
        print(f"Prediction errors plot saved to: {os.path.join(self.save_dir, f'{prefix}_{save_name}')}")

    # --- 【新增】独立的“误差分布”直方图 ---
    def plot_error_distribution_hist(self, y_true, y_pred, prefix='', save_name='error_distribution_hist.png'):
        """绘制独立的“误差分布”直方图"""
        print(f"Generating error distribution histogram for {prefix}...")
        fig, ax = plt.subplots(figsize=(10, 6))
        errors = y_pred - y_true

        sns.histplot(errors, kde=True, ax=ax, color=COLORS['secondary'], bins=50)

        ax.set_xlabel(f'Prediction Errors for {prefix}', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Density', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Distribution of Prediction Errors for {prefix}', fontsize=FONT_SIZES['title'])

        plt.tight_layout()
        # 使用 prefix 命名文件
        plt.savefig(os.path.join(self.save_dir, f"{prefix}_{save_name}"))
        plt.close(fig)
        print(f"Error distribution histogram saved to: {os.path.join(self.save_dir, f'{prefix}_{save_name}')}")


# --- plot_training_history 和 evaluate 函数 (保持不变) ---
def plot_training_history(history, save_dir='./plots'):
    # (此函数无需修改，保持原样)
    setup_plot_params(); os.makedirs(save_dir, exist_ok=True)
    has_uncertainty = history.get('train_uncertainty') is not None
    if has_uncertainty:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Training History')
    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss', color=COLORS['primary'])
    ax1.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Validation Loss', color=COLORS['secondary'])
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Training and Validation Loss'); ax1.legend()
    if 'learning_rates' in history:
        ax2.plot(epochs, history['learning_rates'], 'g-', linewidth=2, color=COLORS['accent'])
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('Learning Rate'); ax2.set_title('Learning Rate Schedule'); ax2.set_yscale('log')
    if has_uncertainty:
        ax3.plot(epochs, history['train_uncertainty'], 'b-', linewidth=2, label='Training Uncertainty', color=COLORS['primary'])
        ax3.plot(epochs, history['val_uncertainty'], 'r-', linewidth=2, label='Validation Uncertainty', color=COLORS['secondary'])
        ax3.set_xlabel('Epoch'); ax3.set_ylabel('Uncertainty'); ax3.set_title('Training and Validation Uncertainty'); ax3.legend()
    plt.tight_layout(); plt.savefig(os.path.join(save_dir, 'training_history.png')); plt.close()
    print(f"Training history plot saved to: {save_dir}/training_history.png")


def evaluate(model, test_loader, dataset, device=None, print_results=True, save_dir='./plots'):
    """主评估函数"""
    if device is None: device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator = Evaluator(model, device, save_dir)
    metrics, _, _ = evaluator.evaluate_model(test_loader, dataset, print_results)
    return metrics