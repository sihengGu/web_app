# multi_parameter_experiment.py

import os
import json
import time
import pandas as pd
import torch
from torch.utils.data import DataLoader
import warnings
from datetime import datetime
from proxy_utils import pretrain_proxy_model, ProxyForwardNet
from piml_trainer import PhysicsInformedTrainer

# 忽略警告并修复matplotlib
warnings.filterwarnings("ignore")
try:
    from force_matplotlib_fix import *

    print("Force matplotlib fix loaded successfully")
except ImportError:
    pass

# 导入必要的模块
from dataset import MultiResistivityDataset
from utils import set_seeds, safe_dataset_split, save_scalers
from ultra_trainer import UltraTrainer
from evaluator import Evaluator  # 我们将修改Evaluator以支持多目标
from ablation_models import create_ablation_model, get_ablation_configs
from noisy_ablation_models import create_noisy_ablation_model, NoiseConfig
from ultra_config import Config, DataConfig, TrainingConfig, ModelConfig


class MultiParameterExperiment:
    """用于双参数（电阻率和半径）反演的实验管理器"""

    def __init__(self, data_path, experiment_name="multi_param_experiment", seed=42):
        self.data_path = data_path
        self.experiment_name = experiment_name
        self.seed = seed
        self.results_dir = f"results/{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 创建结果目录
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'plots'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'models'), exist_ok=True)

        print(f"双参数实验已初始化。结果将保存至: {self.results_dir}")
        print(f"使用设备: {self.device}")

        # 实验配置
        self.data_config = DataConfig(
            seq_length=128, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
            batch_size=16, interpolation='linear'
        )
        # 增加epochs以适应更复杂的任务
        self.training_config = TrainingConfig(
            epochs=150,
            learning_rate=8e-4,
            weight_decay=1e-4,
            patience=25,

            # 【核心修改】从 'multi_target_uncertainty' 改为 'multi_target_mse'
            # 强制模型优化均值精度，不给它“逃避”的机会
            loss_type='multi_target_mse'
        )
        # 定义噪声等级
        self.noise_levels_map = {
            'no_noise': None,
            'low_noise': NoiseConfig(input_noise_std=0.05, feature_noise_std=0.01),
            'medium_noise': NoiseConfig(input_noise_std=0.1, feature_noise_std=0.02),
            'high_noise': NoiseConfig(input_noise_std=0.2, feature_noise_std=0.05),
            # --- 修改这里：增强 real_world_noise 的强度，以此作为复杂工矿环境的代表 ---
            # 保留之前的配置作为对比
            'real_world_noise': NoiseConfig(
                noise_type='real_world',
                input_noise_std=0.05,
                correlation_scale=5,
                drift_magnitude=0.1,
                mask_prob=0.0,
                mask_block_size_ratio=0.0
            ),
            # 【核心修改】定义“LSTM杀手”配置：严重遮挡
            'severe_occlusion': NoiseConfig(
                noise_type='gaussian',  # 基础噪声类型不重要
                input_noise_std=0.01,  # 保持极低的背景噪声，确保模型能学到东西

                # --- 关键攻击点 ---
                mask_prob=1.0,  # 100% 的样本都会发生遮挡（必须发生！）
                mask_block_size_ratio=0.4,  # 遮挡 40% 的序列长度（约50个点）！
                # LSTM 很难跨越这么大的空洞，但 Transformer 可以。

                feature_noise_std=0.0  # 关闭其他干扰，专注测遮挡
            ),
        }

    def prepare_data(self):
        """准备数据集"""
        print("正在准备双参数数据集...")
        set_seeds(self.seed)
        # 传入 'multi_target=True' 来加载两个标签
        self.dataset = MultiResistivityDataset(
            data_folder=self.data_path,
            seq_length=self.data_config.seq_length,
            multi_target=True
        )
        train_set, val_set, test_set = safe_dataset_split(
            self.dataset, self.data_config.train_ratio,
            self.data_config.val_ratio, self.data_config.test_ratio
        )
        self.train_loader = DataLoader(train_set, batch_size=self.data_config.batch_size, shuffle=True, num_workers=0)
        self.val_loader = DataLoader(val_set, batch_size=self.data_config.batch_size, shuffle=False, num_workers=0)
        self.test_loader = DataLoader(test_set, batch_size=self.data_config.batch_size, shuffle=False, num_workers=0)
        print(f"数据集准备完成 - 训练集: {len(train_set)}, 验证集: {len(val_set)}, 测试集: {len(test_set)}")

    def run_single_experiment(self, model_name, base_model_config, noise_level='no_noise'):
        """运行单个实验（可以是消融或加噪）"""
        noise_config = self.noise_levels_map[noise_level]
        experiment_id = f"{model_name}_{noise_level}"

        print(f"\n{'=' * 70}\n开始实验: {experiment_id}\n{'=' * 70}")

        # 为每个实验创建独立的输出目录
        model_output_dir = os.path.join(self.results_dir, 'models', experiment_id)
        os.makedirs(model_output_dir, exist_ok=True)

        set_seeds(self.seed)

        # 创建并保存Config对象
        # 注意：output_dim 在模型内部修改，这里不需要传递
        model_config = ModelConfig(model_type=model_name, **base_model_config)
        full_config = Config(data=self.data_config, training=self.training_config, model=model_config)

        # 创建模型
        if noise_config:
            full_config.model.noise_config = noise_config.__dict__
            # --- 用下面的代码块替换原来的单行代码 ---
            if model_name == 'ultra_original':
                model_factory_name = 'noisy_ultra_original'
            elif 'ultra_' in model_name:
                model_factory_name = model_name.replace('ultra_', 'noisy_')
            else:
                model_factory_name = f'noisy_{model_name}'
            # ------------------------------------
            model = create_noisy_ablation_model(model_name=model_factory_name, noise_config=noise_config,
                                                **base_model_config)
        else:
            model = create_ablation_model(model_name, **base_model_config)

        config_save_path = os.path.join(model_output_dir, 'config.json')
        full_config.save_to_file(config_save_path)

        proxy_path = os.path.join(self.results_dir, 'proxy_net.pth')
        if not os.path.exists(proxy_path):
            # 使用当前数据集训练代理网络
            # 注意：只需训练一次，所有实验可复用
            print("正在构建物理代理网络...")
            proxy_model = pretrain_proxy_model(self.dataset, save_path=proxy_path, device=self.device)
        else:
            print("加载已存在的物理代理网络...")
            proxy_model = ProxyForwardNet(input_dim=6, output_dim=6).to(self.device)
            proxy_model.load_state_dict(torch.load(proxy_path))

        # 训练
        print(f"初始化物理信息训练器 (Physics-Informed Trainer), 物理权重 lambda={0.1}")

        trainer = PhysicsInformedTrainer(
            model=model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            proxy_model=proxy_model,  # 传入代理网络
            lambda_phy=0.1,  # 物理损失权重，可作为超参数调整
            device=self.device
        )
        trainer.setup_training(
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            loss_type=self.training_config.loss_type
        )
        # =========================================================
        # 【新增修改】手动注入自定义权重，强制模型关注电阻率
        # =========================================================
        if self.training_config.loss_type == 'multi_target_mse':
            from loss import MultiTargetMSELoss

            # 权重分配: [电阻率, 半径, 高度]
            # 策略: 给电阻率 10.0 的权重，其他保持 1.0
            custom_weights = [10.0, 1.0, 1.0]

            print(f">>> [策略调整] 应用自定义 Loss 权重: {custom_weights} (重电阻率)")

            # 覆盖 trainer 中的 loss 函数
            trainer.criterion = MultiTargetMSELoss(weights=custom_weights).to(self.device)
        # =========================================================

        start_time = time.time()
        model_save_path = os.path.join(model_output_dir, 'best_model.pth')
        history = trainer.train(
            epochs=self.training_config.epochs,
            patience=self.training_config.patience,
            save_path=model_save_path
        )
        training_time = time.time() - start_time

        # 保存scalers
        scaler_save_path = model_save_path.replace('.pth', '_scalers.pkl')
        save_scalers(self.dataset, scaler_save_path)

        # 评估
        print(f"正在评估模型 {experiment_id}...")
        plot_save_dir = os.path.join(self.results_dir, 'plots', experiment_id)
        evaluator = Evaluator(trainer.model, self.device, save_dir=plot_save_dir)
        # evaluator.evaluate_model 将被修改以处理多目标
        metrics = evaluator.evaluate_model(self.test_loader, self.dataset)

        result = {
            'Experiment_ID': experiment_id,
            'Model_Type': model_name,
            'Noise_Level': noise_level,
            'Training_Time_min': training_time / 60,
            **metrics  # 合并评估指标
        }
        return result

    def run_all_experiments(self):
        """按顺序运行所有消融和加噪对比实验"""
        self.prepare_data()
        all_configs = get_ablation_configs()

        # 定义要运行的消融模型顺序
        ablation_order = [
            'ultra_simple_lstm', 'ultra_original'
        ]

        all_results = []

        # --- 添加这行：定义哪些模型有加噪版本 ---
        models_with_noisy_versions = ['baseline', 'ultra_simple_lstm', 'ultra_basic_resnet', 'ultra_original']
        # ------------------------------------

        # 遍历所有消融模型
        for model_name in ablation_order:
            if model_name not in all_configs:
                print(f"警告：在配置中找不到模型 '{model_name}'，已跳过。")
                continue

            # --- 【修改 2】只运行极端遮挡实验 ---
            if model_name in models_with_noisy_versions:
                # 只运行这一种噪声情况
                noise_levels_to_run = ['severe_occlusion']
            else:
                noise_levels_to_run = ['no_noise']
            # ------------------------------------

            # 遍历选定的噪声等级
            for noise_level in noise_levels_to_run:
                # ---------------------
                try:
                    result = self.run_single_experiment(model_name, all_configs[model_name], noise_level)
                    all_results.append(result)
                except Exception as e:
                    print(f"实验 {model_name} (噪声: {noise_level}) 失败: {e}")
                    import traceback
                    traceback.print_exc()

        # 保存汇总结果
        if all_results:
            summary_df = pd.DataFrame(all_results)
            summary_path = os.path.join(self.results_dir, "multi_parameter_experiment_summary.csv")
            summary_df.to_csv(summary_path, index=False)
            print(f"\n{'=' * 70}\n所有实验完成！汇总结果已保存至: {summary_path}\n{'=' * 70}")
            print(summary_df.to_string())


def main():
    import argparse
    parser = argparse.ArgumentParser(description="双参数反演的消融与加噪对比实验脚本")
    parser.add_argument('--data_path', type=str, required=True, help='数据集根目录的路径')
    args = parser.parse_args()

    experiment = MultiParameterExperiment(data_path=args.data_path)
    experiment.run_all_experiments()


if __name__ == "__main__":
    main()