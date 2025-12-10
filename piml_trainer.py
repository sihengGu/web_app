# piml_trainer.py

import torch
import torch.nn as nn
from ultra_trainer import UltraTrainer
import logging


class PhysicsInformedTrainer(UltraTrainer):
    """
    物理信息增强的训练器 (PIML Trainer)
    在标准监督损失的基础上，增加物理一致性损失。
    """

    def __init__(self, model, train_loader, val_loader, proxy_model, lambda_phy=0.1, device=None):
        super().__init__(model, train_loader, val_loader, device)

        # 加载并冻结代理网络
        self.proxy_model = proxy_model.to(self.device)
        for param in self.proxy_model.parameters():
            param.requires_grad = False  # 冻结参数，不更新代理网络
        self.proxy_model.eval()

        self.lambda_phy = lambda_phy  # 物理损失的权重
        self.phy_criterion = nn.MSELoss()  # 物理域通常使用 MSE

        # piml_trainer.py (def train_epoch(self, epoch): 部分)

        def train_epoch(self, epoch):
            """重写训练步骤，加入物理损失"""
            self.model.train()
            total_loss = 0.0
            total_supervised_loss = 0.0
            total_phy_loss = 0.0
            # total_uncertainty 保持不变，由 UltraTrainer 处理

            valid_batches = 0

            for batch_idx, (inputs, targets) in enumerate(self.train_loader):

                # 1. 确保 local 变量被初始化 (即使在跳过批次时也能避免 UnboundLocalError)
                loss_phy = torch.tensor(0.0, device=self.device)

                try:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    self.optimizer.zero_grad()

                    # --- 1. 反演模型前向传播 & 监督损失 (Data Loss) ---
                    if self.uncertainty_mode:
                        mean, var = self.model(inputs)
                        pred_params = mean  # 物理约束只约束均值
                        loss_supervised = self.criterion(mean, var, targets)
                        # ... (原 ultra_trainer 的不确定性累加逻辑) ...
                    else:
                        pred_params = self.model(inputs)
                        loss_supervised = self.criterion(pred_params, targets)

                    # --- 2. 物理一致性约束 (Physics Loss) ---

                    # A. 准备辅助信息和原始信号 (与 proxy_utils.py 逻辑一致)
                    batch_size, seq_len, _ = inputs.shape
                    inputs_flat = inputs.view(-1, 9)

                    # 提取辅助信息 (Depth, Layer1, Layer3)
                    depth = inputs_flat[:, 0:1]
                    background = inputs_flat[:, 7:9]
                    aux_info = torch.cat([depth, background], dim=1)  # [B*128, 3]
                    pred_params_expanded = pred_params.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, 3)

                    # 提取原始信号 (RV04...IV10)
                    original_signals_flat = inputs_flat[:, 1:7]  # [B*128, 6]

                    # C. 通过代理网络重构信号并计算物理损失
                    reconstructed_signals = self.proxy_model(pred_params_expanded, aux_info)
                    loss_phy = self.phy_criterion(reconstructed_signals, original_signals_flat)

                    # --- 3. 总损失 ---
                    loss_total = loss_supervised + self.lambda_phy * loss_phy

                    # 检查损失是否有效
                    if torch.isnan(loss_total).any() or torch.isinf(loss_total).any():
                        self.logger.warning(f"跳过无效损失批次 {batch_idx}")
                        continue

                    # --- 4. 反向传播与更新 (使用混合精度或标准精度) ---
                    # ... (此处省略原 ultra_trainer 的反向传播代码，确保其逻辑与 PIML 兼容) ...
                    # 假设您已将反向传播和更新逻辑正确添加到 try 块内

                    loss_total.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                    # 记录损失
                    total_loss += loss_total.item()
                    total_supervised_loss += loss_supervised.item()
                    total_phy_loss += loss_phy.item()
                    valid_batches += 1
                    # ... (原 ultra_trainer 的 tqdm post/TensorBoard 逻辑) ...

                except RuntimeError as e:
                    # ... (原 ultra_trainer 的内存不足或运行时错误处理) ...
                    if "out of memory" in str(e):
                        self.logger.error(f"GPU内存不足，跳过批次 {batch_idx}")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        self.logger.error(f"训练批次错误: {str(e)}")
                        continue
                except Exception as e:
                    self.logger.error(f"非预期错误: {str(e)}")
                    continue

            # 计算平均损失
            avg_loss = total_loss / max(valid_batches, 1)
            # avg_uncertainty 保持 None (除非在不确定性模式下)

            return avg_loss, None