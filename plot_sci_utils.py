import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
import warnings

warnings.filterwarnings("ignore")


# --- SCI 风格配置 ---
def set_sci_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'mathtext.fontset': 'stix',
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.0,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'legend.fontsize': 9,
        'legend.frameon': True,
        'legend.edgecolor': 'black',
        'figure.dpi': 300,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'figure.figsize': (3.5, 2.5)
    })


# --- 学术配色方案 ---
COLORS = {
    'blue': '#0072B2',
    'orange': '#D55E00',
    'green': '#009E73',
    'yellow': '#F0E442',
    'purple': '#CC79A7',
    'gray': '#999999',
    'FCN': '#999999',  # 灰色 (Baseline)
    'ResNet': '#E69F00',  # 橙色
    'BiLSTM': '#56B4E9',  # 浅蓝
    'Ours': '#D55E00',  # 深红 (本文方法)
    'Trad': '#0072B2'  # 深蓝 (传统方法)
}


def save_plot(fig, filename, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, filename + '.pdf'), format='pdf')
    fig.savefig(os.path.join(save_dir, filename + '.png'), format='png')
    plt.close(fig)


def plot_bar_comparison(data, labels, title, ylabel, filename, save_dir):
    """绘制分组柱状图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    x = np.arange(len(labels))
    width = 0.8 / len(data)

    for i, (method_name, values) in enumerate(data.items()):
        color = COLORS.get(method_name.split(' ')[0], COLORS['gray'])  # 简单匹配颜色
        if 'Ours' in method_name:
            color = COLORS['Ours']
        elif 'BiLSTM' in method_name:
            color = COLORS['BiLSTM']
        elif 'Traditional' in method_name:
            color = COLORS['Trad']

        offset = width * i - width * (len(data) - 1) / 2
        ax.bar(x + offset, values, width, label=method_name, color=color, alpha=0.9, edgecolor='black', linewidth=0.5)

    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='best')
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    save_plot(fig, filename, save_dir)


def plot_attention_map(attn_matrix, title, filename, save_dir):
    """绘制注意力热力图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(attn_matrix, cmap='viridis', aspect='auto', origin='lower')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight')
    ax.set_xlabel('Key Position (Depth)')
    ax.set_ylabel('Query Position')
    save_plot(fig, filename, save_dir)


def plot_speed_comparison(dl_time, gn_time, filename, save_dir):
    """绘制速度对比图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(3, 4))
    times = [gn_time, dl_time]
    labels = ['Traditional\n(GN)', 'Ours\n(HNN-PIML)']
    colors = [COLORS['Trad'], COLORS['Ours']]
    bars = ax.bar(labels, times, color=colors, alpha=0.9, edgecolor='black', width=0.6)
    ax.set_ylabel('Inference Time (ms)')
    ax.set_yscale('log')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height * 1.1, f'{height:.1f}', ha='center', va='bottom')
    save_plot(fig, filename, save_dir)


def plot_profile_comparison(depth, true_profile, pred_profile_dl, pred_profile_gn, filename, save_dir):
    """绘制地层剖面对比图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(depth, true_profile, 'k-', linewidth=2, label='True Model')
    if pred_profile_gn is not None:
        ax.plot(depth, pred_profile_gn, color=COLORS['Trad'], linestyle=':', linewidth=1.5, label='Traditional (GN)')
    ax.plot(depth, pred_profile_dl, color=COLORS['Ours'], linestyle='--', linewidth=2, label='Ours (HNN-PIML)')
    ax.set_xlabel('Depth (m)')
    ax.set_ylabel(r'Resistivity ($\Omega\cdot m$)')
    ax.set_yscale('log')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, which="both", ls="-", alpha=0.2)
    save_plot(fig, filename, save_dir)


def plot_parity_scatter(y_true, y_pred, param_name, unit, filename, save_dir):
    """绘制散点图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(4, 4))

    # 降采样
    if len(y_true) > 2000:
        idx = np.random.choice(len(y_true), 2000, replace=False)
        x_s, y_s = y_true[idx], y_pred[idx]
    else:
        x_s, y_s = y_true, y_pred

    ax.scatter(x_s, y_s, c=COLORS['BiLSTM'], s=10, alpha=0.5, edgecolors='none')

    min_val = min(x_s.min(), y_s.min())
    max_val = max(x_s.max(), y_s.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5)

    # R2
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    ax.text(0.05, 0.9, f'$R^2 = {r2:.4f}$', transform=ax.transAxes)

    ax.set_xlabel(f'True {param_name} {unit}')
    ax.set_ylabel(f'Predicted {param_name} {unit}')

    if param_name == 'Resistivity' and np.all(x_s > 0):
        ax.set_xscale('log')
        ax.set_yscale('log')

    save_plot(fig, filename, save_dir)


def plot_error_histogram(y_true, y_pred, filename, save_dir):
    """绘制误差直方图"""
    set_sci_style()
    fig, ax = plt.subplots(figsize=(5, 3.5))

    mask = y_true > 1e-6
    if np.sum(mask) == 0: return
    rel_error = (y_pred[mask] - y_true[mask]) / y_true[mask] * 100
    rel_error = rel_error[np.abs(rel_error) < 20]  # 截断

    if len(rel_error) > 10:
        sns.histplot(rel_error, kde=True, stat='density', color=COLORS['ResNet'], bins=50, ax=ax, edgecolor='none',
                     alpha=0.6)
        from scipy.stats import norm
        mu, std = norm.fit(rel_error)
        xmin, xmax = ax.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        ax.plot(x, p, 'k--', linewidth=1.5, label=f'$\mu$={mu:.2f}%, $\sigma$={std:.2f}%')
        ax.legend()

    ax.set_xlabel('Relative Error (%)')
    ax.set_ylabel('Density')
    save_plot(fig, filename, save_dir)