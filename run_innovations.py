import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
from torch.utils.data import DataLoader
import warnings
import matplotlib.cm as cm
from matplotlib.colors import Normalize

# 导入正确的模型模块
from dataset import MultiResistivityDataset
from noisy_ablation_models import NoisyUltraOriginalModel, NoiseConfig  # <--- 关键修改
from proxy_utils import ProxyForwardNet
from utils import set_seeds

# 设置绘图风格
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'figure.dpi': 300, 'savefig.dpi': 300
})
warnings.filterwarnings("ignore")

# --- 全局配置 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 请确保这里的路径是您真实存在的权重路径
MODEL_DIR = "results/multi_param_experiment_20251121_154502/models/ultra_original_real_world_noise"
PROXY_PATH = "results/multi_param_experiment_20251121_154502/proxy_net.pth"
DATA_PATH = "dataset"
SAVE_DIR = "innovation_results"
os.makedirs(SAVE_DIR, exist_ok=True)


def load_trained_model():
    """辅助函数：加载训练好的 NoisyUltraOriginalModel"""
    # 必须使用与训练时完全一致的参数结构
    model = NoisyUltraOriginalModel(
        input_dim=9,
        output_dim=3,
        hidden_dim=128,
        n_heads=8,
        n_transformer_layers=4,
        dropout=0.1,
        estimate_uncertainty=True,
        use_wavelet=True,
        use_fpn=True,
        # 噪声参数必须占位，但在 eval() 模式下不会激活
        noise_type='real_world',
        input_noise_std=0.0,
        feature_noise_std=0.0,
        mask_prob=0.0
    ).to(DEVICE)

    model_path = os.path.join(MODEL_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


# =============================================================================
# 创新实验 1: 反演范式对比
# =============================================================================
def experiment_1_paradigm_comparison(dataset):
    print("\n=== 运行创新实验 1: 反演范式对比 ===")

    # 1. 加载代理网络
    proxy = ProxyForwardNet(input_dim=6, output_dim=6).to(DEVICE)
    if not os.path.exists(PROXY_PATH):
        print(f"警告：找不到代理网络 {PROXY_PATH}，跳过实验1")
        return
    proxy.load_state_dict(torch.load(PROXY_PATH, map_location=DEVICE))
    proxy.eval()
    for p in proxy.parameters(): p.requires_grad = False

    # 2. 加载主反演网络 (使用正确的类)
    inv_model = load_trained_model()

    # 3. 选取样本
    test_loader = DataLoader(dataset, batch_size=1, shuffle=True)
    sample_input, sample_target = next(iter(test_loader))
    sample_input = sample_input.to(DEVICE)

    input_flat = sample_input.view(-1, 9)
    true_signals = input_flat[:, 1:7]
    aux_info = torch.cat([input_flat[:, 0:1], input_flat[:, 7:9]], dim=1)

    # A. 直接反演
    t0 = time.time()
    with torch.no_grad():
        pred_direct, _ = inv_model(sample_input)
    t_direct = time.time() - t0

    # B. 迭代反演
    z = torch.randn(1, 3, device=DEVICE, requires_grad=True)
    optimizer = optim.Adam([z], lr=0.1)
    loss_history = []

    t0 = time.time()
    for i in range(500):
        optimizer.zero_grad()
        z_expanded = z.expand(128, 3)
        pred_signals_proxy = proxy(z_expanded, aux_info)
        loss = torch.nn.functional.mse_loss(pred_signals_proxy, true_signals)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if loss.item() < 1e-4: break
    t_iterative = time.time() - t0

    print(f"直接反演耗时: {t_direct * 1000:.2f} ms")
    print(f"迭代反演耗时: {t_iterative * 1000:.2f} ms")

    # 绘图
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(loss_history, 'r-', label='Iterative Optimization', linewidth=2)
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Signal Mismatch (MSE)')
    ax1.set_yscale('log')
    ax1.axvline(x=1, color='b', linestyle='--', label='Your Method (Direct)')
    ax1.legend()
    plt.title("Efficiency Comparison: Direct vs Iterative Inversion")
    plt.savefig(os.path.join(SAVE_DIR, "innovation_1_speed_comparison.pdf"))
    plt.close()


# =============================================================================
# 创新实验 2: 不确定性量化
# =============================================================================
def experiment_2_uncertainty(dataset):
    print("\n=== 运行创新实验 2: 不确定性量化分析 ===")

    inv_model = load_trained_model()
    loader = DataLoader(dataset, batch_size=32, shuffle=True)  # 使用部分数据即可

    all_errors = []
    all_sigmas = []

    # 只取前50个batch以节省时间
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(loader):
            if i > 50: break
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            mean, var = inv_model(inputs)
            sigma = torch.sqrt(var)

            error = torch.abs(mean[:, 0] - targets[:, 0])  # 只看电阻率
            uncert = sigma[:, 0]

            all_errors.append(error.cpu().numpy())
            all_sigmas.append(uncert.cpu().numpy())

    errors = np.concatenate(all_errors)
    sigmas = np.concatenate(all_sigmas)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(sigmas, errors, alpha=0.3, s=10, color='#2E86AB', label='Samples')

    # 拟合
    try:
        m, b = np.polyfit(sigmas, errors, 1)
        ax.plot(sigmas, m * sigmas + b, 'r--', lw=2, label='Trend Line')
    except:
        pass

    ax.set_xlabel('Predicted Uncertainty ($\sigma$)')
    ax.set_ylabel('Actual Absolute Error')
    ax.legend()
    ax.set_title("Uncertainty Calibration Analysis")
    plt.savefig(os.path.join(SAVE_DIR, "innovation_2_uncertainty_correlation.pdf"))
    plt.close()


# =============================================================================
# 创新实验 3: 可解释性 (Attention)
# =============================================================================
def experiment_3_attention(dataset):
    print("\n=== 运行创新实验 3: 注意力机制可视化 ===")

    inv_model = load_trained_model()
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    inputs, _ = next(iter(loader))
    inputs = inputs.to(DEVICE)

    with torch.no_grad():
        # 调用修改后的 forward，获取注意力
        _, attn_list = inv_model(inputs, return_attention=True)

    last_layer_attn = attn_list[-1].cpu().numpy()[0]  # [8, 128, 128]
    avg_attn = np.mean(last_layer_attn, axis=0)  # [128, 128]

    signal_curve = inputs[0, :, 0].cpu().numpy()
    depth_axis = np.linspace(-1, 1, 128)

    # 绘图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

    ax1.plot(depth_axis, signal_curve, 'k-', lw=2)
    ax1.set_ylabel('Signal Amplitude')
    ax1.set_title('Input Signal')

    sns.heatmap(avg_attn, cmap='viridis', ax=ax2, cbar_kws={'label': 'Attention'})
    ax2.set_title('Transformer Self-Attention Map')
    ax2.set_xlabel('Depth Position')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "innovation_3_attention_heatmap.pdf"))
    plt.close()

    # 叠加图
    fig2, ax3 = plt.subplots(figsize=(10, 4))
    ax3.plot(depth_axis, signal_curve, 'k-', lw=1.5, alpha=0.5)
    importance = np.sum(avg_attn, axis=0)
    importance = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)

    sc = ax3.scatter(depth_axis, signal_curve, c=importance, cmap='Reds', s=importance * 50)
    plt.colorbar(sc, ax=ax3, label='Attention Weight')
    ax3.set_title('Physics Interpretability: Attention Overlay')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "innovation_3_attention_overlay.pdf"))
    plt.close()


if __name__ == "__main__":
    set_seeds(42)
    full_dataset = MultiResistivityDataset(data_folder=DATA_PATH, seq_length=128, multi_target=True)

    experiment_1_paradigm_comparison(full_dataset)
    experiment_2_uncertainty(full_dataset)
    experiment_3_attention(full_dataset)

    print(f"\n所有图表已生成至: {SAVE_DIR}")