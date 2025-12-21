import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from ablation_models import PositionalEncoding, WaveletTransform, FeaturePyramidNetwork, TransformerEncoder, \
    TransformerEncoderLayer


# =============================================================================
# 1. 噪声层定义
# =============================================================================

class GaussianNoise(nn.Module):
    """高斯白噪声层"""

    def __init__(self, std=0.1):
        super().__init__()
        self.std = std

    def forward(self, x):
        if self.training or hasattr(self, 'force_noise'):
            if self.std > 0:
                return x + torch.randn_like(x) * self.std
        return x


class BlockMaskNoise(nn.Module):
    """
    结构化噪声：在序列中随机遮挡（设为0）一个连续的数据块。
    """

    def __init__(self, mask_prob=0.5, mask_block_size_ratio=0.3):
        super().__init__()
        self.mask_prob = mask_prob
        self.mask_block_size_ratio = mask_block_size_ratio

    def forward(self, x):
        if not self.training and not hasattr(self, 'force_noise'):
            return x

        if torch.rand(1) > self.mask_prob:
            return x

        batch_size, seq_len, features = x.shape
        block_len = int(seq_len * self.mask_block_size_ratio)

        if block_len == 0:
            return x

        start_idx = torch.randint(0, seq_len - block_len, (1,)).item()
        end_idx = start_idx + block_len

        x_masked = x.clone()
        x_masked[:, start_idx:end_idx, :] = 0.0

        return x_masked


class RealWorldGeologicalNoise(nn.Module):
    """
    真实地质环境噪声模拟器
    """

    def __init__(self, base_noise_std=0.05, correlation_scale=5, drift_magnitude=0.02):
        super().__init__()
        self.base_noise_std = base_noise_std
        self.correlation_scale = correlation_scale
        self.drift_magnitude = drift_magnitude

        if correlation_scale > 0:
            self.register_buffer('smoothing_kernel',
                                 torch.ones(1, 1, correlation_scale) / correlation_scale)

    def forward(self, x):
        if not self.training and not hasattr(self, 'force_noise'):
            return x

        batch_size, seq_len, features = x.shape

        # 1. 基础高斯白噪声
        white_noise = torch.randn_like(x) * self.base_noise_std

        # 2. 空间相关噪声
        if self.correlation_scale > 0:
            raw_noise = torch.randn(batch_size, features, seq_len, device=x.device)
            # --- 关键修复：使用 reshape 替代 view，或者先 contiguous ---
            raw_noise = raw_noise.reshape(-1, 1, seq_len)  # [Batch*Feat, 1, Seq_Len]

            pad = self.correlation_scale // 2
            correlated_noise = F.conv1d(raw_noise, self.smoothing_kernel, padding=pad)

            # --- 关键修复：使用 reshape ---
            # 截取到原始长度，然后 reshape 回去
            correlated_noise = correlated_noise[:, :, :seq_len].reshape(batch_size, seq_len, features)
            # 注意：conv1d 输出通道在中间，我们输入的是 (Batch, Feat, Seq)，现在 reshape 回 (Batch, Seq, Feat) 可能会乱序
            # 正确的做法是先 permute 回来再 reshape
            # 上面的 reshape 实际上是把 channel 维混到了 seq 维，这是不对的

            # 让我们重写这部分逻辑以确保正确性：
            # 原始意图：对每个特征通道沿时间轴做平滑
            # Input to conv1d: (N, C_in, L) -> 这里 N=Batch*Feat, C_in=1, L=Seq
            # Output: (N, C_out, L_out)

            # 正确流程：
            # 1. 生成噪声: (Batch, Features, Seq)
            noise_gen = torch.randn(batch_size * features, 1, seq_len, device=x.device)

            # 2. 卷积平滑
            noise_smooth = F.conv1d(noise_gen, self.smoothing_kernel, padding=pad)
            noise_smooth = noise_smooth[:, :, :seq_len]  # 裁剪 padding

            # 3. 恢复形状: (Batch*Feat, 1, Seq) -> (Batch, Feat, Seq)
            noise_smooth = noise_smooth.view(batch_size, features, seq_len)

            # 4. 转置回 (Batch, Seq, Feat) 以匹配 x
            correlated_noise = noise_smooth.transpose(1, 2)

            correlated_noise = correlated_noise * (self.base_noise_std * 2.0)
        else:
            correlated_noise = 0.0

        # 3. 乘性漂移
        drift = torch.randn(batch_size, 1, features, device=x.device) * self.drift_magnitude

        # --- 合成 ---
        x_noisy = x * (1 + drift) + correlated_noise + white_noise

        return x_noisy


class NoisyResidualBlock(nn.Module):
    """带噪声注入的残差块"""

    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.1,
                 input_noise_std=0.0, feature_noise_std=0.0, use_attention=True):
        super().__init__()
        self.input_noise = GaussianNoise(input_noise_std)
        self.feature_noise = GaussianNoise(feature_noise_std)

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.use_attention = use_attention
        if use_attention:
            from ultra_model import ChannelAttention, SpatialAttention, SEBlock
            self.channel_attention = ChannelAttention(out_channels)
            self.spatial_attention = SpatialAttention(out_channels)
            self.se_block = SEBlock(out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1),
                nn.BatchNorm1d(out_channels)
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.input_noise(x)
        residual = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.feature_noise(out)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))

        if self.use_attention:
            out = self.channel_attention(out)
            out = self.spatial_attention(out)
            out = self.se_block(out)

        out += residual
        out = F.relu(out)
        return out


class NoisyLSTM(nn.Module):
    """带输入和隐层噪声的LSTM"""

    def __init__(self, input_size, hidden_size, num_layers=1, bidirectional=False,
                 dropout=0.0, input_noise_std=0.0, hidden_noise_std=0.0):
        super().__init__()
        self.input_noise = GaussianNoise(input_noise_std)
        self.hidden_noise_std = hidden_noise_std
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout)

    def forward(self, x):
        x = self.input_noise(x)
        output, (hn, cn) = self.lstm(x)

        if self.training and self.hidden_noise_std > 0:
            hn = hn + torch.randn_like(hn) * self.hidden_noise_std
            cn = cn + torch.randn_like(cn) * self.hidden_noise_std

        return output, (hn, cn)


# =============================================================================
# 2. 模型定义
# =============================================================================

class NoisyBaselineModel(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=128, dropout=0.1, estimate_uncertainty=True,
                 input_noise_std=0.1, weight_noise_std=0.005, output_dim=2,
                 mask_prob=0.0, mask_block_size_ratio=0.0, **kwargs):
        super().__init__()
        self.estimate_uncertainty = estimate_uncertainty
        self.input_noise = GaussianNoise(input_noise_std)
        self.block_mask_noise = BlockMaskNoise(mask_prob, mask_block_size_ratio)

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        if estimate_uncertainty:
            self.mean_head = nn.Linear(hidden_dim, output_dim)
            self.var_head = nn.Sequential(nn.Linear(hidden_dim, output_dim), nn.Softplus())
        else:
            self.output_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_noise(x)
        x = self.block_mask_noise(x)
        x = torch.mean(x, dim=1)

        features = self.net(x)

        if self.estimate_uncertainty:
            mean = self.mean_head(features)
            var = self.var_head(features) + 1e-6
            return mean, var
        return self.output_head(features)


class NoisySimpleLSTMModel(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=128, dropout=0.1, estimate_uncertainty=True,
                 input_noise_std=0.1, lstm_noise_std=0.05, feature_noise_std=0.02, output_dim=2,
                 mask_prob=0.0, mask_block_size_ratio=0.0,
                 noise_type='gaussian', correlation_scale=5, drift_magnitude=0.02,
                 **kwargs):
        super().__init__()
        self.estimate_uncertainty = estimate_uncertainty
        self.output_dim = output_dim
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        if noise_type == 'real_world':
            self.input_noise = RealWorldGeologicalNoise(
                base_noise_std=input_noise_std,
                correlation_scale=correlation_scale,
                drift_magnitude=drift_magnitude
            )
        else:
            self.input_noise = GaussianNoise(input_noise_std)

        self.block_mask_noise = BlockMaskNoise(mask_prob, mask_block_size_ratio)

        self.lstm = NoisyLSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
            input_noise_std=0.02,
            hidden_noise_std=lstm_noise_std
        )

        self.feature_noise = GaussianNoise(feature_noise_std)

        fusion_dim = hidden_dim * 2
        self.fusion_layers = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if estimate_uncertainty:
            self.mean_head = nn.Linear(hidden_dim, self.output_dim)
            self.var_head = nn.Sequential(nn.Linear(hidden_dim, self.output_dim), nn.Softplus())
        else:
            self.output_head = nn.Linear(hidden_dim, self.output_dim)

    def forward(self, x):
        x = self.input_projection(x)
        x = self.input_noise(x)
        x = self.block_mask_noise(x)

        lstm_out, _ = self.lstm(x)
        lstm_global = torch.mean(lstm_out, dim=1)

        lstm_global = self.feature_noise(lstm_global)
        fused_features = self.fusion_layers(lstm_global)

        if self.estimate_uncertainty:
            mean = self.mean_head(fused_features)
            var = self.var_head(fused_features) + 1e-6
            return mean, var
        else:
            output = self.output_head(fused_features)
            return output


class NoisyUltraOriginalModel(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=128, n_heads=8, n_transformer_layers=4,
                 dropout=0.1, estimate_uncertainty=True, output_dim=2, use_wavelet=True, use_fpn=True,
                 input_noise_std=0.1, feature_noise_std=0.02, attention_noise_std=0.01,
                 conv_noise_std=0.03, lstm_noise_std=0.02,
                 mask_prob=0.0, mask_block_size_ratio=0.0,
                 noise_type='gaussian', correlation_scale=5, drift_magnitude=0.02,
                 **kwargs):
        super().__init__()
        self.output_dim = output_dim
        self.estimate_uncertainty = estimate_uncertainty
        self.use_wavelet = use_wavelet
        self.use_fpn = use_fpn

        if noise_type == 'real_world':
            self.input_noise = RealWorldGeologicalNoise(
                base_noise_std=input_noise_std,
                correlation_scale=correlation_scale,
                drift_magnitude=drift_magnitude
            )
        else:
            self.input_noise = GaussianNoise(input_noise_std)

        self.block_mask_noise = BlockMaskNoise(mask_prob, mask_block_size_ratio)

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim)

        if use_wavelet:
            self.wavelet_transform = WaveletTransform(hidden_dim)
            self.wavelet_fusion = nn.Conv1d(hidden_dim * 7, hidden_dim, 1)
            self.wavelet_noise = GaussianNoise(feature_noise_std)

        self.res_blocks = nn.ModuleList([
            NoisyResidualBlock(hidden_dim, hidden_dim, kernel_size=3, dropout=dropout,
                               input_noise_std=conv_noise_std, feature_noise_std=feature_noise_std, use_attention=True),
            NoisyResidualBlock(hidden_dim, hidden_dim, kernel_size=5, dropout=dropout,
                               input_noise_std=conv_noise_std, feature_noise_std=feature_noise_std, use_attention=True),
            NoisyResidualBlock(hidden_dim, hidden_dim, kernel_size=7, dropout=dropout,
                               input_noise_std=conv_noise_std, feature_noise_std=feature_noise_std, use_attention=True),
        ])

        if use_fpn:
            self.fpn = FeaturePyramidNetwork([hidden_dim] * 3, hidden_dim)
            self.fpn_fusion = nn.Conv1d(hidden_dim * 3, hidden_dim, 1)
            self.fpn_noise = GaussianNoise(feature_noise_std)

        self.transformer_noise = GaussianNoise(attention_noise_std)
        self.transformer = TransformerEncoder(hidden_dim, n_heads, hidden_dim * 4, n_transformer_layers, dropout)

        self.lstm = NoisyLSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
            input_noise_std=0.01,
            hidden_noise_std=lstm_noise_std
        )

        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.adaptive_max_pool = nn.AdaptiveMaxPool1d(1)

        fusion_dim = hidden_dim * 4
        self.fusion_layers = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            GaussianNoise(feature_noise_std),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            GaussianNoise(feature_noise_std),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if estimate_uncertainty:
            self.mean_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, self.output_dim)
            )
            self.var_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, self.output_dim),
                nn.Softplus()
            )
        else:
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, self.output_dim)
            )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, x, return_attention=False):
        batch_size, seq_len, _ = x.shape

        x = self.input_noise(x)
        x = self.block_mask_noise(x)

        x = self.input_projection(x)
        x = self.pos_encoding(x)
        x_conv = x.transpose(1, 2)

        if self.use_wavelet:
            wavelet_features = self.wavelet_transform(x_conv)
            wavelet_concat = torch.cat(wavelet_features, dim=1)
            x_conv = self.wavelet_fusion(wavelet_concat)
            x_conv = self.wavelet_noise(x_conv)

        res_features = [block(x_conv) for block in self.res_blocks]

        if self.use_fpn:
            fpn_features = self.fpn(res_features)
            fpn_concat = torch.cat(fpn_features, dim=1)
            x_conv = self.fpn_fusion(fpn_concat)
            x_conv = self.fpn_noise(x_conv)
        else:
            x_conv = sum(res_features) / len(res_features)

        x_seq = x_conv.transpose(1, 2)
        x_seq = self.transformer_noise(x_seq)
        transformer_out, attn_weights_list = self.transformer(x_seq)

        lstm_out, _ = self.lstm(transformer_out)

        avg_pool_conv = self.adaptive_pool(x_conv).squeeze(-1)
        max_pool_conv = self.adaptive_max_pool(x_conv).squeeze(-1)
        transformer_global = torch.mean(transformer_out, dim=1)
        lstm_global = torch.mean(lstm_out, dim=1)[:, :transformer_global.size(1)]

        global_features = torch.cat([avg_pool_conv, max_pool_conv, transformer_global, lstm_global], dim=1)
        fused_features = self.fusion_layers(global_features)

        output_result = None
        if self.estimate_uncertainty:
            mean = self.mean_head(fused_features)
            var = self.var_head(fused_features) + 1e-6
            output_result = (mean, var)
        else:
            output_result = self.output_head(fused_features)

        if return_attention:
            return output_result, attn_weights_list
        else:
            return output_result


class NoiseConfig:
    def __init__(self,
                 input_noise_std=0.1,
                 feature_noise_std=0.02,
                 attention_noise_std=0.01,
                 conv_noise_std=0.03,
                 lstm_noise_std=0.02,
                 weight_noise_std=0.005,
                 mask_prob=0.0,
                 mask_block_size_ratio=0.0,
                 noise_type='gaussian',
                 correlation_scale=5,
                 drift_magnitude=0.02
                 ):
        self.input_noise_std = input_noise_std
        self.feature_noise_std = feature_noise_std
        self.attention_noise_std = attention_noise_std
        self.conv_noise_std = conv_noise_std
        self.lstm_noise_std = lstm_noise_std
        self.weight_noise_std = weight_noise_std
        self.mask_prob = mask_prob
        self.mask_block_size_ratio = mask_block_size_ratio
        self.noise_type = noise_type
        self.correlation_scale = correlation_scale
        self.drift_magnitude = drift_magnitude


def create_noisy_ablation_model(model_name, noise_config=None, **kwargs):
    if noise_config is None:
        noise_config = NoiseConfig()

    # --- 增加别名支持，防止 KeyError ---
    model_map = {
        'baseline': NoisyBaselineModel,
        'noisy_baseline': NoisyBaselineModel,

        'ultra_simple_lstm': NoisySimpleLSTMModel,
        'noisy_simple_lstm': NoisySimpleLSTMModel,

        'ultra_original': NoisyUltraOriginalModel,
        'noisy_ultra_original': NoisyUltraOriginalModel,
    }

    if model_name not in model_map:
        raise ValueError(f"Unknown noisy model name: {model_name}")

    noise_params = {
        'input_noise_std': noise_config.input_noise_std,
        'feature_noise_std': noise_config.feature_noise_std,
        'attention_noise_std': noise_config.attention_noise_std,
        'conv_noise_std': noise_config.conv_noise_std,
        'lstm_noise_std': noise_config.lstm_noise_std,
        'weight_noise_std': noise_config.weight_noise_std,

        'mask_prob': noise_config.mask_prob,
        'mask_block_size_ratio': noise_config.mask_block_size_ratio,
        'noise_type': noise_config.noise_type,
        'correlation_scale': noise_config.correlation_scale,
        'drift_magnitude': noise_config.drift_magnitude
    }

    full_params = kwargs.copy()
    full_params.update(noise_params)

    import inspect
    model_class = model_map[model_name]
    sig = inspect.signature(model_class.__init__)
    valid_params = {k: v for k, v in full_params.items() if k in sig.parameters or 'kwargs' in sig.parameters}

    return model_class(**valid_params)