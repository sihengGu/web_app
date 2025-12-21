import torch
import torch.nn as nn
from ultra_trainer import UltraTrainer
import logging


class PhysicsInformedTrainer(UltraTrainer):
    """
    物理信息增强的训练器 (PIML Trainer)
    修正版：移除 Try-Except 以暴露真实错误，修复变量作用域问题。
    """

    def __init__(self, model, train_loader, val_loader, proxy_model, lambda_phy=0.1, device=None):
        super().__init__(model, train_loader, val_loader, device)

        self.proxy_model = proxy_model.to(self.device)
        for param in self.proxy_model.parameters():
            param.requires_grad = False
        self.proxy_model.eval()

        self.lambda_phy = lambda_phy
        self.phy_criterion = nn.MSELoss()

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        total_supervised_loss = 0.0
        total_phy_loss = 0.0
        valid_batches = 0

        # 获取数据加载器
        data_iter = iter(self.train_loader)

        # 使用 len(self.train_loader) 作为循环次数
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            # --- 初始化变量 (防止 UnboundLocalError) ---
            loss_phy = torch.tensor(0.0, device=self.device)
            loss_supervised = torch.tensor(0.0, device=self.device)
            loss_total = torch.tensor(0.0, device=self.device)
            # ----------------------------------------

            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()

            # 1. 前向传播 & 监督损失
            if self.uncertainty_mode:
                mean, var = self.model(inputs)
                pred_params = mean
                loss_supervised = self.criterion(mean, var, targets)
            else:
                pred_params = self.model(inputs)
                loss_supervised = self.criterion(pred_params, targets)

            # 2. 物理一致性约束
            batch_size, seq_len, _ = inputs.shape
            inputs_flat = inputs.view(-1, 9)

            # 提取辅助信息 [Depth, Layer1, Layer3] (索引 0, 7, 8)
            depth = inputs_flat[:, 0:1]
            background = inputs_flat[:, 7:9]
            aux_info = torch.cat([depth, background], dim=1)

            # 提取真实信号 (索引 1-6)
            original_signals_flat = inputs_flat[:, 1:7]

            # 扩展预测参数
            pred_params_expanded = pred_params.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, 3)

            # Proxy Net 重构
            reconstructed_signals = self.proxy_model(pred_params_expanded, aux_info)
            loss_phy = self.phy_criterion(reconstructed_signals, original_signals_flat)

            # 3. 总损失
            loss_total = loss_supervised + self.lambda_phy * loss_phy

            # NaN 检查
            if torch.isnan(loss_total).any() or torch.isinf(loss_total).any():
                print(f"Warning: NaN loss detected at batch {batch_idx}")
                continue

            # 4. 反向传播
            loss_total.backward()

            # 梯度裁剪 (防止梯度爆炸)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 记录
            total_loss += loss_total.item()
            total_supervised_loss += loss_supervised.item()
            total_phy_loss += loss_phy.item()
            valid_batches += 1

        avg_loss = total_loss / max(valid_batches, 1)
        return avg_loss, None

