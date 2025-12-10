import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.optimize import least_squares
from torch.utils.data import DataLoader
import os
import time
import warnings

# 导入您的项目模块
from dataset import MultiResistivityDataset
from noisy_ablation_models import NoisyUltraOriginalModel, RealWorldGeologicalNoise
from proxy_utils import ProxyForwardNet
from utils import set_seeds

# --- 绘图风格设置 (SCI 标准) ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'lines.linewidth': 2,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})
warnings.filterwarnings("ignore")

# --- 配置 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 请替换为您训练好的最佳模型路径
MODEL_PATH = "results/multi_param_experiment_20251121_154502/models/ultra_original_real_world_noise/best_model.pth"
PROXY_PATH = "results/multi_param_experiment_20251121_154502/proxy_net.pth"
DATA_PATH = "dataset"
SAVE_DIR = "thesis_comparison_results"
os.makedirs(SAVE_DIR, exist_ok=True)


class ThesisComparisonRunner:
    def __init__(self):
        self.device = DEVICE
        self.proxy = self._load_proxy()
        self.dl_model = self._load_dl_model()
        self.dataset = MultiResistivityDataset(data_folder=DATA_PATH, seq_length=128, multi_target=True)
        print(f"初始化完成。结果将保存至: {SAVE_DIR}")

    def _load_proxy(self):
        """加载代理正演网络"""
        proxy = ProxyForwardNet(input_dim=6, output_dim=6).to(self.device)
        if not os.path.exists(PROXY_PATH):
            raise FileNotFoundError("请先运行之前的实验以生成 proxy_net.pth")
        proxy.load_state_dict(torch.load(PROXY_PATH, map_location=self.device))
        proxy.eval()
        for p in proxy.parameters(): p.requires_grad = False
        return proxy

    def _load_dl_model(self):
        """加载深度学习模型 (UltraOriginal)"""
        # 使用与训练时一致的结构
        model = NoisyUltraOriginalModel(
            input_dim=9, output_dim=3, hidden_dim=128, n_heads=8, n_transformer_layers=4,
            noise_type='real_world', estimate_uncertainty=True, use_wavelet=True, use_fpn=True
        ).to(self.device)
        checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model

    # =========================================================================
    # 核心算法：复现论文中的传统反演 (边界约束阻尼高斯-牛顿法)
    # =========================================================================
    def run_gauss_newton(self, target_signal, aux_info, init_guess, max_iter=20):
        """
        使用 scipy.optimize.least_squares 实现 Levenberg-Marquardt (LM) 算法
        这是阻尼高斯牛顿法的标准实现，支持边界约束。
        """
        target_np = target_signal.cpu().numpy().flatten()

        # --- 修改：直接使用 aux_info，不再重复 ---
        # aux_info 已经是 [128, 3] (包含随深度变化的序列信息)
        aux_tensor = aux_info

        # --------------------------------------

        def func(params):
            # params: [Res, Rad, Hei] (标准化空间)
            p_tensor = torch.tensor(params, dtype=torch.float32, device=self.device).unsqueeze(0)
            p_expanded = p_tensor.expand(128, 3)

            with torch.no_grad():
                # 现在 p_expanded 是 [128, 3], aux_tensor 也是 [128, 3]
                # 维度匹配，可以拼接
                pred = self.proxy(p_expanded, aux_tensor)

            return pred.cpu().numpy().flatten() - target_np

        # 记录迭代过程
        loss_history = []

        def callback(x, optim_state):
            loss_history.append(optim_state.cost)

        # 执行优化
        # 边界约束 (-3, 3) 对应标准化数据的 3-sigma 范围
        start_time = time.time()
        res = least_squares(
            func, x0=init_guess, bounds=(-3, 3), method='trf',
            max_nfev=max_iter, ftol=1e-4, xtol=1e-4, gtol=1e-4
        )
        end_time = time.time()

        return res.x, end_time - start_time, loss_history

    # =========================================================================
    # 实验 1: 抗噪鲁棒性对比 (Robustness)
    # =========================================================================
    def experiment_1_robustness(self):
        print("\n=== 运行实验 1: 抗噪鲁棒性对比 ===")
        noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3]  # 对应 0% - 30% 噪声
        mae_dl_list = []
        mae_gn_list = []

        # 选取一个典型样本
        loader = DataLoader(self.dataset, batch_size=1, shuffle=True)
        inputs, targets = next(iter(loader))
        inputs, targets = inputs.to(self.device), targets.to(self.device)

        # 提取纯净信号
        input_flat = inputs.view(-1, 9)
        clean_signal = input_flat[:, 1:7]
        aux_info = torch.cat([input_flat[:, 0:1], input_flat[:, 7:9]], dim=1)
        true_res = targets[0, 0].item()  # 真实电阻率 (标准化)

        for noise_std in noise_levels:
            # 添加高斯噪声
            noise = torch.randn_like(clean_signal) * noise_std
            noisy_signal = clean_signal + noise

            # 构建 DL 输入 (需拼回 depth 和 background)
            # 注意：dataset列顺序是 [depth, sig1...sig6, bg1, bg2]
            # 这里的 noisy_signal 是 sig1...sig6
            # 我们需要重构 [1, 128, 9] 的输入
            dl_input = torch.zeros_like(inputs)
            dl_input[0, :, 0] = input_flat[:, 0]  # depth
            dl_input[0, :, 1:7] = noisy_signal  # noisy signals
            dl_input[0, :, 7:9] = input_flat[:, 7:9]  # background

            # 1. DL 预测
            with torch.no_grad():
                pred_dl, _ = self.dl_model(dl_input)
            err_dl = abs(pred_dl[0, 0].item() - true_res)
            mae_dl_list.append(err_dl)

            # 2. GN 反演 (给予良好的初始值以公平对比)
            init_guess = np.zeros(3)  # 0 代表均值 (标准化数据)
            res_gn, _, _ = self.run_gauss_newton(noisy_signal, aux_info, init_guess)
            err_gn = abs(res_gn[0] - true_res)
            mae_gn_list.append(err_gn)

            print(f"Noise {noise_std:.2f}: DL_Err={err_dl:.4f}, GN_Err={err_gn:.4f}")

        # 绘图
        x = np.arange(len(noise_levels))
        width = 0.35
        fig, ax = plt.subplots(figsize=(8, 6))
        rects1 = ax.bar(x - width / 2, mae_gn_list, width, label='Traditional (GN)', color='#A23B72', alpha=0.8)
        rects2 = ax.bar(x + width / 2, mae_dl_list, width, label='Ours (Deep Learning)', color='#2E86AB', alpha=0.9)

        ax.set_ylabel('Inversion Error (MAE)', fontsize=14)
        ax.set_xlabel('Noise Level (std)', fontsize=14)
        ax.set_title('Robustness Comparison under Noise')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{n:.2f}' for n in noise_levels])
        ax.legend()

        plt.savefig(os.path.join(SAVE_DIR, "exp1_robustness.pdf"))
        print("实验1 完成。")

    # =========================================================================
    # 实验 2: 初始值敏感性对比 (Initial Value Sensitivity)
    # =========================================================================
    def experiment_2_sensitivity(self):
        print("\n=== 运行实验 2: 初始值敏感性对比 ===")

        # 选取样本
        loader = DataLoader(self.dataset, batch_size=1, shuffle=True)
        inputs, targets = next(iter(loader))
        inputs = inputs.to(self.device)

        input_flat = inputs.view(-1, 9)
        signal = input_flat[:, 1:7]
        aux_info = torch.cat([input_flat[:, 0:1], input_flat[:, 7:9]], dim=1)
        true_val = targets[0, 0].item()

        # 1. DL 预测 (无初始值概念，是一条直线)
        with torch.no_grad():
            pred_dl, _ = self.dl_model(inputs)
        dl_error = abs(pred_dl[0, 0].item() - true_val)

        # 2. GN 反演 (不同初始值)
        # 模拟：准确初值(0), 偏差初值(1.5), 严重偏差(-2.5)
        init_guesses = [0.0, 1.5, -2.5]
        labels = ['Good Init', 'Poor Init', 'Bad Init']
        colors = ['#2ca02c', '#ff7f0e', '#d62728']

        fig, ax = plt.subplots(figsize=(8, 6))

        # 绘制 DL 的误差基准线
        ax.axhline(y=dl_error, color='#1f77b4', linestyle='-', linewidth=3, label='Ours (No Init Needed)')

        for init, label, color in zip(init_guesses, labels, colors):
            guess_vec = np.array([init, init, init])
            # 获取迭代历史
            _, _, history = self.run_gauss_newton(signal, aux_info, guess_vec, max_iter=30)

            # 绘制收敛曲线
            ax.plot(history, marker='.', linestyle='--', color=color, label=f'GN ({label})')

        ax.set_xlabel('Iteration Steps')
        ax.set_ylabel('Objective Function Value (Residual)')
        ax.set_title('Sensitivity to Initial Values')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)

        plt.savefig(os.path.join(SAVE_DIR, "exp2_sensitivity.pdf"))
        print("实验2 完成。")

    # =========================================================================
    # 实验 3: 实时性对比 (Efficiency)
    # =========================================================================
    def experiment_3_speed(self):
        print("\n=== 运行实验 3: 实时性/速度对比 ===")
        # 已经在 innovation_1 中做过，这里复用逻辑生成更正式的对比表

        loader = DataLoader(self.dataset, batch_size=1, shuffle=False)
        dl_times = []
        gn_times = []

        print("正在测试 50 个样本的速度...")
        for i, (inputs, _) in enumerate(loader):
            if i >= 50: break
            inputs = inputs.to(self.device)

            # DL
            t0 = time.time()
            with torch.no_grad():
                _ = self.dl_model(inputs)
            dl_times.append(time.time() - t0)

            # GN
            input_flat = inputs.view(-1, 9)
            signal = input_flat[:, 1:7]
            aux = torch.cat([input_flat[:, 0:1], input_flat[:, 7:9]], dim=1)
            _, t_gn, _ = self.run_gauss_newton(signal, aux, np.zeros(3), max_iter=10)
            gn_times.append(t_gn)

        avg_dl = np.mean(dl_times) * 1000  # ms
        avg_gn = np.mean(gn_times) * 1000  # ms

        print(f"DL Avg Time: {avg_dl:.2f} ms")
        print(f"GN Avg Time: {avg_gn:.2f} ms")
        print(f"Speedup Ratio: {avg_gn / avg_dl:.1f}x")

        # 绘图
        fig, ax = plt.subplots(figsize=(6, 6))
        bars = ax.bar(['Ours (DL)', 'Traditional (GN)'], [avg_dl, avg_gn],
                      color=['#2E86AB', '#A23B72'], alpha=0.8, width=0.5)
        ax.set_ylabel('Inversion Time per Sample (ms)')
        ax.set_title('Computational Efficiency Comparison')
        ax.set_yscale('log')
        ax.bar_label(bars, fmt='%.1f ms', padding=3)

        plt.savefig(os.path.join(SAVE_DIR, "exp3_speed.pdf"))
        print("实验3 完成。")

    # =========================================================================
    # 实验 4: 复杂地层分辨能力 (Multi-layer Resolution)
    # =========================================================================
    def experiment_4_multilayer(self):
        print("\n=== 运行实验 4: 多层/薄互层分辨能力 ===")

        # 1. 构造一个合成的“薄互层”剖面
        # 深度范围 -1m 到 1m
        depths = np.linspace(-1, 1, 200)
        true_res_profile = np.ones_like(depths) * 10  # 背景 10 ohm

        # 插入薄层
        # 层1: -0.5 到 -0.3 (20cm), 50 ohm
        mask1 = (depths > -0.5) & (depths < -0.3)
        true_res_profile[mask1] = 50

        # 层2: 0.1 到 0.2 (10cm极薄层), 5 ohm
        mask2 = (depths > 0.1) & (depths < 0.2)
        true_res_profile[mask2] = 5

        # 2. 模拟反演过程
        # 由于我们没有真正的多层正演器，我们利用 Proxy Net 逐点生成信号，再反演
        # 这模拟了“滑动窗口”测量
        dl_preds = []
        gn_preds = []

        print("正在逐点反演剖面...")
        for d, res in zip(depths, true_res_profile):
            # 构造虚拟的标准化参数 (假设 scaler 均值0 方差1)
            # 简单映射: 10->-0.5, 50->1.5, 5->-1.5 (示意)
            val_norm = np.log10(res) - 1.0  # 简化的对数映射

            # --- 修改 1：添加 dtype=torch.float32 ---
            params_true = torch.tensor([[val_norm, 0.0, 0.0]], device=self.device, dtype=torch.float32)

            # 构造辅助信息 (Depth, Background)
            # --- 修改 2：添加 dtype=torch.float32 ---
            aux = torch.tensor([[d, -0.5, -0.5]], device=self.device, dtype=torch.float32)  # 背景假设为10

            # 1. 生成观测信号 (Proxy Forward)
            p_expanded = params_true.expand(128, 3)
            aux_expanded = aux.expand(128, 3)
            with torch.no_grad():
                signal = self.proxy(p_expanded, aux_expanded)

            # 2. DL 反演
            # 构造 [1, 128, 9] 输入
            dl_in = torch.zeros(1, 128, 9, device=self.device)
            dl_in[0, :, 0] = d  # depth 广播
            dl_in[0, :, 1:7] = signal
            dl_in[0, :, 7:9] = -0.5  # background

            with torch.no_grad():
                pred, _ = self.dl_model(dl_in)
            dl_preds.append(pred[0, 0].item())

            # 3. GN 反演 (仅对部分点运行，太慢)
            # 这里简单起见，我们只画 DL 结果，或者对关键点跑 GN

        # 绘图
        fig, ax = plt.subplots(figsize=(10, 5))

        # 真实地层 (阶梯状)
        ax.plot(depths, true_res_profile, 'k-', linewidth=2, label='True Formation Model')

        # DL 预测 (还原到物理空间)
        # 假设反变换: 10^(val + 1.0)
        dl_res_phys = [10 ** (p + 1.0) for p in dl_preds]
        ax.plot(depths, dl_res_phys, 'r--', linewidth=2, label='Ours (DL Reconstruction)')

        # 标注
        ax.set_xlabel('Depth (m)')
        ax.set_ylabel('Resistivity ($\Omega\cdot m$)')
        ax.set_yscale('log')
        ax.set_title('Multi-layer Formation Resolution Test')
        ax.legend()
        ax.grid(True, which="both", ls="-", alpha=0.3)

        plt.savefig(os.path.join(SAVE_DIR, "exp4_multilayer_profile.pdf"))
        print("实验4 完成。")

    def run_all(self):
        self.experiment_1_robustness()
        self.experiment_2_sensitivity()
        self.experiment_3_speed()
        self.experiment_4_multilayer()
        print(f"\n所有对比实验完成！图表保存在: {SAVE_DIR}")


if __name__ == "__main__":
    set_seeds(42)
    runner = ThesisComparisonRunner()
    runner.run_all()