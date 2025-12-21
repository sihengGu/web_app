# proxy_utils.py

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
import os


# --- 1. 代理正演网络架构 ---
class ProxyForwardNet(nn.Module):
    """
    代理正演网络 (Proxy Forward Network)
    功能：模拟物理正演过程 (C++程序)，从 [岩心参数 + 深度 + 背景] 预测 [电磁信号]。
    输入：(Resistivity, Radius, Height, Depth, Layer1_Res, Layer3_Res) -> 6维
    输出：(RV04, IV04, RV06, IV06, RV10, IV10) -> 6维
    """

    def __init__(self, input_dim=6, output_dim=6, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, params, aux_info):
        """
        params: [N, 3] (Res, Rad, Hei)
        aux_info: [N, 3] (Depth, Layer1, Layer3)
        """
        # 确保维度一致再拼接
        x = torch.cat([params, aux_info], dim=1)
        return self.net(x)


# --- 2. 代理网络预训练函数 ---
def pretrain_proxy_model(dataset, save_path='proxy_model.pth', epochs=50, batch_size=64, device='cuda'):
    """
    使用现有的数据集预训练代理网络。
    自动处理 3D 时序数据，将其转换为 2D 点数据进行物理规律学习。
    """
    from torch.utils.data import DataLoader, random_split

    print(f"\n{'=' * 60}\n开始预训练代理正演网络 (Proxy Forward Net)...\n{'=' * 60}")

    # 1. 准备数据
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    # 2. 初始化模型
    model = ProxyForwardNet(input_dim=6, output_dim=6).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_loss = float('inf')

    # 3. 训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for inputs, targets in tqdm(train_loader, desc=f"Proxy Epoch {epoch + 1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)

            # --- 关键修正：处理 3D 数据 ---
            # inputs: [Batch, 128, 9]
            # targets: [Batch, 3] (静态标签)

            batch_size, seq_len, feat_dim = inputs.shape

            # 1. 展平 inputs: [Batch * 128, 9]
            inputs_flat = inputs.view(-1, feat_dim)

            # 2. 扩展并展平 targets: [Batch, 3] -> [Batch, 128, 3] -> [Batch * 128, 3]
            # 这样每个时间点都有对应的 (Res, Rad, Hei) 标签
            targets_expanded = targets.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, 3)

            # 3. 正确提取特征 (根据 dataset.py 的新顺序)
            # Order: [Depth(0), RV04(1), IV04(2), ..., IV10(6), Layer1(7), Layer3(8)]

            # 提取辅助信息 (Depth, Layer1, Layer3) -> indices [0, 7, 8]
            depth = inputs_flat[:, 0:1]
            background = inputs_flat[:, 7:9]
            aux_info = torch.cat([depth, background], dim=1)  # [N, 3]

            # 提取真实信号 (RV04...IV10) -> indices [1..6]
            true_signals = inputs_flat[:, 1:7]  # [N, 6]

            # 4. 前向传播
            # 输入：(Res, Rad, Hei) + (Depth, L1, L3)
            pred_signals = model(targets_expanded, aux_info)

            loss = criterion(pred_signals, true_signals)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # 验证 (逻辑同上)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)

                b, s, f = inputs.shape
                inputs_flat = inputs.view(-1, f)
                targets_flat = targets.unsqueeze(1).expand(-1, s, -1).reshape(-1, 3)

                depth = inputs_flat[:, 0:1]
                background = inputs_flat[:, 7:9]
                aux_info = torch.cat([depth, background], dim=1)
                true_signals = inputs_flat[:, 1:7]

                pred_signals = model(targets_flat, aux_info)
                val_loss += criterion(pred_signals, true_signals).item()

        avg_val_loss = val_loss / len(val_loader)
        # print(f"Epoch {epoch+1}: Val Loss={avg_val_loss:.6f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)

    print(f"代理模型预训练完成！最佳模型已保存至: {save_path}")
    return model