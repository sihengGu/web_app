import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 设置绘图风格 (确保中文字符显示)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'SimHei'],
    'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'figure.dpi': 300, 'savefig.dpi': 300
})


def plot_parity_scatter(y_true, y_pred, parameter_name, unit, filename, save_dir):
    """
    绘制预测值 vs 真实值的散点图（SCI 风格）
    """
    os.makedirs(save_dir, exist_ok=True)

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    fig, ax = plt.subplots(figsize=(7, 7))

    # 使用 KDE 颜色映射，增强密度显示
    sns.kdeplot(x=y_true.flatten(), y=y_pred.flatten(),
                ax=ax, cmap="Reds", fill=True, alpha=0.6, linewidths=0)

    # 绘制散点
    ax.scatter(y_true, y_pred, s=10, alpha=0.3, color='#0072B2')

    # 绘制完美拟合线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ideal Fit')

    # 添加指标文本
    text_content = (f'$R^2$ = {r2:.4f}\n'
                    f'MAE = {mae:.4f} {unit}\n'
                    f'RMSE = {rmse:.4f} {unit}')
    ax.text(0.05, 0.95, text_content, transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.7))

    ax.set_xlabel(f'True {parameter_name} {unit}')
    ax.set_ylabel(f'Predicted {parameter_name} {unit}')
    ax.set_title(f'{parameter_name} Parity Plot')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename}_scatter.pdf'))
    plt.close(fig)


def plot_error_histogram(y_true, y_pred, filename, save_dir):
    """
    绘制误差直方图
    """
    os.makedirs(save_dir, exist_ok=True)
    error = y_pred - y_true

    fig, ax = plt.subplots(figsize=(7, 5))

    # 使用 Seaborn 绘制直方图和 KDE 曲线
    sns.histplot(error.flatten(), bins=50, kde=True, ax=ax,
                 color="#009E73", edgecolor="w", linewidth=0.5, stat="density")

    # 添加误差均值线
    mean_error = np.mean(error)
    ax.axvline(mean_error, color='r', linestyle='--', label=f'Mean Error: {mean_error:.4f}')

    ax.set_xlabel('Prediction Error')
    ax.set_ylabel('Density')
    ax.set_title('Prediction Error Distribution')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename}_hist.pdf'))
    plt.close(fig)


def plot_residual_scatter(y_true, y_pred, parameter_name, unit, filename, save_dir):
    """
    绘制残差放大图 (Residual Plot) - 适合高R2、低方差参数
    纵轴是误差 (Residuals = Pred - True)，横轴是真实值 (True Value)
    """
    os.makedirs(save_dir, exist_ok=True)

    residual = y_pred.flatten() - y_true.flatten()
    mae = mean_absolute_error(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 5))

    # 绘制残差散点图
    ax.scatter(y_true.flatten(), residual, s=15, alpha=0.5, color='#D55E00', label='Residuals')

    # 绘制零误差线
    ax.axhline(0, color='k', linestyle='-', lw=1)

    # 绘制 MAE 边界线 (反映误差带宽度)
    ax.axhline(mae, color='#0072B2', linestyle='--', lw=1, label=f'MAE ($\pm$ {mae:.5f})')
    ax.axhline(-mae, color='#0072B2', linestyle='--', lw=1)

    # 放大 Y 轴，突出误差带
    # 自动设置Y轴限制为平均绝对误差的 +/- 5倍，以突出细节
    y_limit = max(0.001, 5 * mae)
    ax.set_ylim(-y_limit, y_limit)

    # 添加指标文本
    text_content = f'MAE = {mae:.5f} {unit}'
    ax.text(0.05, 0.95, text_content, transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.7))

    ax.set_xlabel(f'True {parameter_name} {unit}')
    ax.set_ylabel('Residual (Predicted - True)')
    ax.set_title(f'{parameter_name} Residual Magnification Plot')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename}_residual.pdf'))
    plt.close(fig)


def plot_bar_comparison(results_dict, categories, title, ylabel, filename, save_dir):
    """
    绘制柱状对比图 (适用于鲁棒性或消融实验)
    Args:
        results_dict (dict): {model_name: [value1, value2, ...]}
        categories (list): x轴分类名称
        title (str): 图表标题
        ylabel (str): Y轴标签
        filename (str): 保存文件名
        save_dir (str): 保存路径
    """
    os.makedirs(save_dir, exist_ok=True)

    labels = categories
    x = np.arange(len(labels))  # 标签位置
    width = 0.2  # 柱状图宽度

    fig, ax = plt.subplots(figsize=(10, 6))

    model_names = list(results_dict.keys())
    colors = ['#0072B2', '#D55E00', '#009E73']  # 颜色方案

    for i, model_name in enumerate(model_names):
        values = results_dict[model_name]
        # 计算偏移量以分组
        offset = (i - len(model_names) / 2 + 0.5) * width
        rects = ax.bar(x + offset, values, width, label=model_name, color=colors[i % len(colors)], edgecolor='black',
                       linewidth=0.5)

        # 添加数值标签
        # for rect in rects:
        #     height = rect.get_height()
        #     ax.annotate(f'{height:.4f}',
        #                 xy=(rect.get_x() + rect.get_width() / 2, height),
        #                 xytext=(0, 3),  # 3 points vertical offset
        #                 textcoords="offset points",
        #                 ha='center', va='bottom', fontsize=9)

    ax.set_ylabel(ylabel)
    ax.set_xlabel('Experiment Scenario / Condition')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename}_bar.pdf'))
    plt.close(fig)


def plot_speed_comparison(dl_time, gn_time, filename, save_dir):
    """
    绘制速度对比柱状图 (DL vs Traditional)
    Args:
        dl_time (float): DL模型的平均推理时间 (ms)
        gn_time (float): 传统反演的平均时间 (ms)
    """
    os.makedirs(save_dir, exist_ok=True)

    labels = ['HNN-PIML (Ours)', 'Traditional Iteration']
    times = [dl_time, gn_time]

    fig, ax = plt.subplots(figsize=(6, 5))

    # 绘制柱状图，使用对数Y轴突出速度差距
    bars = ax.bar(labels, times, color=['#0072B2', '#D55E00'], edgecolor='black', linewidth=0.5)

    # 添加数值标签
    for bar in bars:
        yval = bar.get_height()
        ax.annotate(f'{yval:.2f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, yval),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    ax.set_ylabel('Inversion Time per Sample (ms)')
    ax.set_title('Real-time Performance Comparison')

    # 设置对数 Y 轴
    ax.set_yscale('log')
    # 确保Y轴上下限合理
    min_time = min(times) * 0.5
    max_time = max(times) * 2
    ax.set_ylim(min_time, max_time)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename}_speed.pdf'))
    plt.close(fig)


def plot_attention_map(attn_map, title, filename, save_dir):
    """
    绘制 Transformer 注意力热力图 (Attention Heatmap)
    Args:
        attn_map (np.ndarray): 平均注意力权重矩阵 (Seq_Len x Seq_Len)
        title (str): 图表标题
        filename (str): 保存文件名
        save_dir (str): 保存路径
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 8))

    # 使用 Seaborn 绘制热力图
    # cmap='viridis' 或 'magma' 适用于热力图
    sns.heatmap(attn_map, cmap='viridis', ax=ax, cbar_kws={'label': 'Attention Weight Magnitude'})

    ax.set_title(title)
    ax.set_xlabel('Query Position Index')
    ax.set_ylabel('Key Position Index')

    # 由于序列长度是 128，我们只显示几个刻度点
    seq_len = attn_map.shape[0]
    ticks = np.linspace(0, seq_len, 5).astype(int)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename}_attn.pdf'))
    plt.close(fig)