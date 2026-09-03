import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import pathlib
import logging
from typing import Dict, List, Tuple
from openpi.models_pytorch.pi0_pytorch import get_safe_dtype
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
import safetensors
import safetensors.torch
from openpi.models_pytorch.t3_tactile_encoder import (
    T3SharedChunkConfig,
    TransformerTrunk,
    ViTEncoder,
    T3TactileEncoderConfig,
)
from openpi.models_pytorch.ftp1_model_config import FTP1TactileTokenizerConfig
from openpi.tactile_identity import build_tactile_sensor_type_shape_key_from_config
from openpi.tactile_identity import canonicalize_tactile_encoder_type
from openpi.tactile_identity import canonicalize_tactile_sensor_name
from openpi.tactile_identity import get_tactile_encoder_shape_from_config_shape
from openpi.tactile_identity import get_tactile_encoder_shape_from_data_shape


class FourierStateEncoder(nn.Module):
    """把连续状态向量编码成 transformer token 维度的 MLP 编码器。

    FTP1 里的 state 可能是机器人关节、末端位姿、触觉标量等连续值。直接用线性层处理连续值时，
    高频/周期性变化不容易表达，所以这里先对每个维度做 sin/cos Fourier encoding，
    再把原始 state 和 Fourier 特征拼起来送入 MLP。
    """

    def __init__(self, state_dim, output_dim, fourier_dim=8, min_period=1e-3, max_period=1.0):
        """Fourier State Encoder.
        
        Args:
            state_dim: Dimension of input state
            output_dim: Dimension of output embedding
            fourier_dim: Dimension of Fourier encoding for each state dimension
            min_period: Minimum period for Fourier encoding
            max_period: Maximum period for Fourier encoding
        """
        super().__init__()
        self.state_dim = state_dim
        self.output_dim = output_dim
        self.fourier_dim = fourier_dim
        self.min_period = min_period
        self.max_period = max_period
        
        # MLP 的输入包含两部分：
        # 1. 原始 state，保留绝对数值；
        # 2. 每个 state 维度的 Fourier 特征，增强模型对不同尺度变化的表达能力。
        # MLP to map concatenated [state, fourier_encoding] to output_dim
        # Input: state_dim + state_dim * fourier_dim
        # Output: output_dim
        self.mlp = nn.Sequential(
            nn.Linear(state_dim + state_dim * fourier_dim, output_dim * 2),
            nn.GELU(),
            nn.Linear(output_dim * 2, output_dim * 2),
            nn.GELU(),
            nn.Linear(output_dim * 2, output_dim),
        )
    
    def _fourier_encode(self, x, dimension, min_period, max_period):
        """Apply Fourier encoding to a tensor.
        
        Args:
            x: (B, T, state_dim) or (B, state_dim) tensor
            dimension: Dimension of Fourier encoding
            min_period: Minimum period
            max_period: Maximum period
            
        Returns:
            (B, T, state_dim, dimension) or (B, state_dim, dimension) tensor (same shape as input with added dimension)
        """
        if dimension % 2 != 0:
            raise ValueError(f"dimension ({dimension}) must be divisible by 2")
        
        device = x.device
        dtype = get_safe_dtype(torch.float32, device.type)
        
        # 用对数间隔生成一组 period，覆盖 [min_period, max_period]。
        # 小 period 对细微变化更敏感，大 period 保留低频趋势。
        # Create frequency bands
        fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
        period = min_period * (max_period / min_period) ** fraction
        
        # Compute scaling factor: 1 / period * 2 * pi
        scaling_factor = 1.0 / period * 2 * math.pi  # (dimension // 2,)
        
        # Apply to each dimension of state
        # x shape: (B, T, state_dim) or (B, state_dim)
        # scaling_factor shape: (dimension // 2,)
        # We need to broadcast: x.unsqueeze(-1) * scaling_factor
        # For (B, T, state_dim): unsqueeze(-1) -> (B, T, state_dim, 1), then * scaling_factor -> (B, T, state_dim, dimension // 2)
        # For (B, state_dim): unsqueeze(-1) -> (B, state_dim, 1), then * scaling_factor -> (B, state_dim, dimension // 2)
        sin_input = x.unsqueeze(-1) * scaling_factor  # (B, T, state_dim, dimension // 2) or (B, state_dim, dimension // 2)
        
        # Concatenate sin and cos
        fourier_enc = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)  # (B, T, state_dim, dimension) or (B, state_dim, dimension)
        
        return fourier_enc
    
    def forward(self, state):
        """Forward pass.
        
        Args:
            state: (B, T, state_dim) tensor
            
        Returns:
            (B, T, output_dim) tensor
        """
        # Apply Fourier encoding to each dimension of state
        # Shape: (B, T, state_dim) -> (B, T, state_dim, fourier_dim)
        fourier_enc = self._fourier_encode(state, self.fourier_dim, self.min_period, self.max_period)
        
        # Flatten Fourier encoding: (B, T, state_dim, fourier_dim) -> (B, T, state_dim * fourier_dim)
        fourier_enc_flat = fourier_enc.reshape(state.shape[0], state.shape[1], -1)
        
        # Concatenate original state and Fourier encoding
        # Shape: (B, T, state_dim + state_dim * fourier_dim)
        # Note: fourier_enc_flat is float64 (for precision in Fourier encoding), state might be float32
        combined = torch.cat([state, fourier_enc_flat], dim=2)
        
        # Convert to float32 after normalization (Fourier encoding is a form of normalization)
        # This ensures all normalized data is float32, as required
        combined = combined.to(dtype=torch.float32)
        
        # Pass through MLP
        # Shape: (B, T, state_dim + state_dim * fourier_dim) -> (B, T, output_dim)
        output = self.mlp(combined.reshape(-1, combined.shape[-1])).reshape(state.shape[0], state.shape[1], -1)
        
        return output


class MatrixCNNEncoder(nn.Module):
    """Simple CNN encoder for small matrix data (H, W) or (H, W, D).
    First applies Fourier encoding to expand D dimension to D2, then applies CNN."""
    
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        output_dim: int,
        num_layers: int = 2,
        fourier_dim: int = 8,
        min_period: float = 1e-3,
        max_period: float = 1.0,
    ):
        """
        Args:
            input_shape: (H, W) or (H, W, D) shape
            output_dim: Output token dimension
            hidden_dim: Hidden dimension for CNN layers
            num_layers: Number of CNN layers
            fourier_dim: Dimension of Fourier encoding for each D dimension
            min_period: Minimum period for Fourier encoding
            max_period: Maximum period for Fourier encoding
        """
        super().__init__()
        hidden_dim = output_dim * 2
        self.input_shape = input_shape
        self.fourier_dim = fourier_dim
        self.min_period = min_period
        self.max_period = max_period
        
        # matrix 类型触觉可能是压力矩阵、力矩阵或小型二维阵列。
        # 如果输入是 (H, W)，当作单通道；如果是 (H, W, D)，D 作为通道维。
        # Determine input channels (D dimension)
        if len(input_shape) == 2:
            # (H, W) -> treat as (1, H, W), will expand to (fourier_dim, H, W)
            d_dim = 1
            h, w = input_shape
        else:  # len(input_shape) == 3
            # (H, W, D) -> will expand to (D * fourier_dim, H, W)
            d_dim = input_shape[2]
            h, w = input_shape[0], input_shape[1]
        
        self.d_dim = d_dim
        
        # CNN 不只看原始通道，也看每个通道的 Fourier 展开。
        # 这样即使矩阵值是连续物理量，卷积层也能看到不同频率尺度的非线性表示。
        # After Fourier encoding, we concatenate original and Fourier encoding
        # So expanded_channels = d_dim (original) + d_dim * fourier_dim (Fourier encoding)
        expanded_channels = d_dim + d_dim * fourier_dim
        
        # Build CNN layers (input is now expanded_channels after Fourier encoding)
        layers = []
        current_channels = expanded_channels
        current_h, current_w = h, w
        
        for i in range(num_layers):
            # Conv layer
            layers.append(nn.Conv2d(
                current_channels,
                hidden_dim,
                kernel_size=3,
                padding=1,
                stride=1
            ))
            layers.append(nn.GELU())
            
            # Optional pooling for larger matrices
            if current_h > 4 or current_w > 4:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                current_h = current_h // 2
                current_w = current_w // 2
            
            current_channels = hidden_dim
        
        self.cnn = nn.Sequential(*layers)
        
        # Calculate flattened size after CNN
        # Run a dummy forward to get output size
        with torch.no_grad():
            dummy_input = torch.zeros(1, expanded_channels, h, w)
            dummy_output = self.cnn(dummy_input)
            flattened_size = dummy_output.numel() // dummy_output.shape[0]
        
        # Final projection to output_dim
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def _fourier_encode(self, x, dimension, min_period, max_period):
        """Apply Fourier encoding to the D dimension of a matrix.
        
        Args:
            x: (B, D, H, W) tensor
            dimension: Dimension of Fourier encoding for each D dimension
            min_period: Minimum period
            max_period: Maximum period
            
        Returns:
            (B, D * dimension, H, W) tensor
        """
        if dimension % 2 != 0:
            raise ValueError(f"dimension ({dimension}) must be divisible by 2")
        
        device = x.device
        dtype = get_safe_dtype(torch.float32, device.type)
        
        B, D, H, W = x.shape
        
        # Create frequency bands
        fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
        period = min_period * (max_period / min_period) ** fraction
        
        # Compute scaling factor: 1 / period * 2 * pi
        scaling_factor = 1.0 / period * 2 * math.pi  # (dimension // 2,)
        
        # Apply to each D dimension
        # x shape: (B, D, H, W)
        # Reshape to (B, D, H*W) for easier processing
        x_flat = x.reshape(B, D, H * W)  # (B, D, H*W)
        
        # Apply Fourier encoding: (B, D, H*W) -> (B, D, H*W, dimension // 2)
        sin_input = x_flat.unsqueeze(-1) * scaling_factor  # (B, D, H*W, dimension // 2)
        
        # Concatenate sin and cos: (B, D, H*W, dimension // 2) -> (B, D, H*W, dimension)
        fourier_enc = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)  # (B, D, H*W, dimension)
        
        # Reshape: (B, D, H*W, dimension) -> (B, D, dimension, H*W) -> (B, D * dimension, H, W)
        fourier_enc = fourier_enc.permute(0, 1, 3, 2).reshape(B, D * dimension, H, W)
        
        return fourier_enc
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, H, W) or (B, H, W, D) or (B, D, H, W) tensor
        Returns:
            (B, output_dim) tensor
        """
        # Ensure input is (B, D, H, W)
        if x.dim() == 3:
            # (B, H, W) -> (B, 1, H, W)
            x = x.unsqueeze(1)
        elif x.dim() == 4:
            # Check if it's (B, H, W, D) or (B, D, H, W)
            # If last dimension matches expected D dimension, it's (B, H, W, D)
            if x.shape[-1] == self.d_dim and len(self.input_shape) == 3:
                # (B, H, W, D) -> (B, D, H, W)
                x = x.permute(0, 3, 1, 2)
            # Otherwise assume it's already (B, D, H, W)
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")
        
        # Now x is (B, D, H, W)
        B, D, H, W = x.shape
        assert D == self.d_dim, f"Expected D={self.d_dim}, got {D}"
        
        # Apply Fourier encoding: (B, D, H, W) -> (B, D * fourier_dim, H, W)
        x_fourier = self._fourier_encode(x, self.fourier_dim, self.min_period, self.max_period)
        x_fourier = x_fourier.to(torch.float32)
        
        # Concatenate original data and Fourier encoding: (B, D, H, W) + (B, D * fourier_dim, H, W) -> (B, D + D * fourier_dim, H, W)
        x_combined = torch.cat([x, x_fourier], dim=1)  # Concatenate along channel dimension
        x_combined = x_combined.to(torch.float32)
        
        # CNN: (B, D + D * fourier_dim, H, W) -> (B, hidden_dim, H', W')
        x = self.cnn(x_combined)
        
        # Project to output_dim: (B, hidden_dim, H', W') -> (B, output_dim)
        x = self.proj(x)
        
        return x


class SharedImageChunkEncoder(nn.Module):
    """Encapsulates shared_image_chunk_encoder and image_proj together.
    They are always created or not created together.
    """
    def __init__(self, embed_dim: int, token_dim: int, shared_chunk_config=None,
                 load_t3_pretrained_checkpoint=False, cache_t3_pretrained_checkpoint_dir=None,
                 temporal_fusion=False):
        """
        Args:
            embed_dim: Embedding dimension (default 768)
            token_dim: Output token dimension
            shared_chunk_config: T3SharedChunkConfig (uses default if None)
        """
        super().__init__()
        if shared_chunk_config is None:
            shared_chunk_config = T3SharedChunkConfig()
        if embed_dim != shared_chunk_config.embed_dim:
            raise ValueError(
                "SharedImageChunkEncoder embed_dim must match shared_chunk_config.embed_dim, "
                f"got {embed_dim} and {shared_chunk_config.embed_dim}"
            )
        
        # 图像触觉先由每个 sensor 自己的 ViTEncoder 提取 patch token；
        # 然后统一进入 shared_chunk_encoder 做跨 sensor 共享的二阶段汇聚。
        # 最后 image_proj 把 T3 的 embed_dim 映射到 FTP1 action/tactile expert 使用的 token_dim。
        # For shared_chunk_encoder, we use a generic name since it's shared across all sensors
        # The pretrained checkpoint loading for shared_chunk is not implemented yet
        # (T3 pretrained checkpoints are for individual sensor encoders, not shared chunk)
        self.shared_chunk_encoder = TransformerTrunk(
            embed_dim=shared_chunk_config.embed_dim,
            depth=shared_chunk_config.depth,
            num_heads=shared_chunk_config.num_heads,
            mlp_ratio=shared_chunk_config.mlp_ratio,
            pooling_type=shared_chunk_config.pooling_type,
            load_t3_pretrained_checkpoint=load_t3_pretrained_checkpoint,  # Shared chunk doesn't use T3 pretrained checkpoints
            cache_t3_pretrained_checkpoint_dir=cache_t3_pretrained_checkpoint_dir,
            tokenizer_name=None,
            sensor_name=None
        )
        # Create projector from embed_dim to token_dim
        self.image_proj = nn.Linear(shared_chunk_config.embed_dim, token_dim)
        self.temporal_fusion = bool(temporal_fusion)
        self.temporal_attention = nn.ModuleDict()
        self.temporal_norm = nn.ModuleDict()
        if self.temporal_fusion:
            # The shared T3 chunk has nine layers. Following the pi-MEM cadence,
            # corresponding spatial patches exchange causal temporal information
            # after layers 4 and 8. Only the latest-frame tokens leave this encoder.
            for layer_index in range(3, len(self.shared_chunk_encoder.blocks), 4):
                key = str(layer_index)
                self.temporal_attention[key] = nn.MultiheadAttention(
                    embed_dim,
                    shared_chunk_config.num_heads,
                    batch_first=True,
                )
                self.temporal_norm[key] = nn.LayerNorm(embed_dim)
                # Preserve the pretrained spatial encoder at initialization. The
                # temporal residual becomes active as out_proj learns during training.
                nn.init.zeros_(self.temporal_attention[key].out_proj.weight)
                if self.temporal_attention[key].out_proj.bias is not None:
                    nn.init.zeros_(self.temporal_attention[key].out_proj.bias)
    
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, num_patches+1, embed_dim) tensor from ViT encoder
        Returns:
            (B, token_dim) tensor after shared chunk encoding and projection
        """
        # Apply shared chunk encoder: (B, num_patches+1, embed_dim) -> (B, num_patches+1, embed_dim)
        tokens = self.shared_chunk_encoder(tokens)
        
        # Extract CLS token (index 0): (B, num_patches+1, embed_dim) -> (B, embed_dim)
        tokens_cls = tokens[:, 0, :]  # (B, embed_dim)
        
        # Project from embed_dim to token_dim: (B, embed_dim) -> (B, token_dim)
        tokens_cls = self.image_proj(tokens_cls)  # (B, token_dim)
        
        return tokens_cls

    @staticmethod
    def _temporal_position_embedding(length: int, width: int, *, device, dtype) -> torch.Tensor:
        positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
        frequencies = torch.exp(
            torch.arange(0, width, 2, device=device, dtype=torch.float32)
            * (-math.log(10_000.0) / width)
        )
        embedding = torch.zeros(length, width, device=device, dtype=torch.float32)
        embedding[:, 0::2] = torch.sin(positions * frequencies)
        embedding[:, 1::2] = torch.cos(positions * frequencies[: embedding[:, 1::2].shape[1]])
        return embedding.to(dtype=dtype)

    def forward_temporal(self, tokens: torch.Tensor) -> torch.Tensor:
        """Fuse corresponding patches over time and return one current-frame token per area.

        Args:
            tokens: ``(B, T, N, P, D)`` patch tokens from the sensor ViT.
        Returns:
            ``(B, N, token_dim)`` current-frame tactile tokens.
        """
        if not self.temporal_fusion:
            raise RuntimeError("forward_temporal requires temporal_fusion=True")
        if tokens.ndim != 5:
            raise ValueError(f"Expected tactile patch tokens with shape (B,T,N,P,D), got {tokens.shape}")
        batch_size, history, areas, patches, width = tokens.shape
        temporal_pos = self._temporal_position_embedding(
            history,
            width,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        causal_mask = torch.triu(
            torch.ones(history, history, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )

        for layer_index, block in enumerate(self.shared_chunk_encoder.blocks):
            tokens = block(tokens.reshape(batch_size * history * areas, patches, width)).reshape(
                batch_size, history, areas, patches, width
            )
            key = str(layer_index)
            if key in self.temporal_attention:
                temporal_tokens = tokens.permute(0, 2, 3, 1, 4).reshape(
                    batch_size * areas * patches,
                    history,
                    width,
                )
                normalized = self.temporal_norm[key](temporal_tokens)
                normalized = normalized + temporal_pos.view(1, history, width)
                temporal_update, _ = self.temporal_attention[key](
                    normalized,
                    normalized,
                    normalized,
                    attn_mask=causal_mask,
                    need_weights=False,
                )
                temporal_tokens = temporal_tokens + temporal_update
                tokens = temporal_tokens.reshape(batch_size, areas, patches, history, width).permute(
                    0, 3, 1, 2, 4
                )

        current_tokens = self.shared_chunk_encoder.norm(tokens[:, -1])
        current_cls = current_tokens[:, :, 0, :]
        return self.image_proj(current_cls)


def _validate_temporal_shared_checkpoint(
    encoder: SharedImageChunkEncoder,
    missing: list[str] | set[str],
    unexpected: list[str] | set[str],
) -> list[str]:
    """Allow only a fully old (no temporal tensors) or fully new shared checkpoint."""
    allowed_prefixes = ("temporal_attention.", "temporal_norm.")
    expected_temporal = {
        key for key in encoder.state_dict() if key.startswith(allowed_prefixes)
    }
    missing_set = set(missing)
    unexpected_set = set(unexpected)
    missing_temporal = {key for key in missing_set if key.startswith(allowed_prefixes)}
    invalid_missing = missing_set - missing_temporal
    partial_temporal = bool(missing_temporal) and missing_temporal != expected_temporal
    if invalid_missing or unexpected_set or partial_temporal:
        raise RuntimeError(
            "Incompatible shared image chunk checkpoint: "
            f"missing={sorted(missing_set)}, unexpected={sorted(unexpected_set)}"
        )
    return sorted(missing_temporal)


class TactileDataEncoder(nn.Module):
    """Encoder for a single tactile data type based on its shape D."""
    def __init__(
        self, 
        tokenizer_name,
        sensor_name,
        encoder_type,
        data_shape: Tuple[int, ...], 
        token_dim: int,
        tokenizer_config=None,
        image_encoder_config=None,
        load_t3_pretrained_checkpoint=False,
        cache_t3_pretrained_checkpoint_dir=None,
    ):
        """
        Args:
            tokenizer_name: Tokenizer name (e.g., "gripper_image_224_224_3") for identification
            sensor_name: Sensor name (e.g., "gripper", "digit", "mini") for T3 pretrained checkpoint loading
            encoder_type: Type of encoder ('binary', 'state', 'image', 'matrix')
            data_shape: Shape of D (e.g., (72,), (1,), (224, 224, 3))
            token_dim: Output token dimension
            tokenizer_config: FTP1TactileTokenizerConfig for encoder parameters
            image_encoder_config: T3TactileEncoderConfig for image encoder (uses default if None)
        """
        super().__init__()
        self.tokenizer_name = tokenizer_name
        self.sensor_name = sensor_name
        self.encoder_type = encoder_type
        self.data_shape = data_shape
        self.token_dim = token_dim
        self.tokenizer_config = tokenizer_config if tokenizer_config is not None else FTP1TactileTokenizerConfig()
        self.load_t3_pretrained_checkpoint = self.tokenizer_config.load_t3_pretrained_checkpoint
        self.cache_t3_pretrained_checkpoint_dir = self.tokenizer_config.cache_t3_pretrained_checkpoint_dir
        
        # 一个 TactileDataEncoder 只负责一种“触觉数据形态”：
        # binary: 0/1 接触开关；
        # state: 连续向量，例如力/扭矩/低维传感器读数；
        # matrix: 小矩阵，例如触觉阵列；
        # image: GelSight/DIGIT 这类图像触觉。
        # FTP1HptTactileEncoder 会按 sensor + type + shape 复用这些 encoder。
        # Use default config if not provided
        if image_encoder_config is None:
            image_encoder_config = T3TactileEncoderConfig()
        self.image_encoder_config = image_encoder_config
        
        if self.encoder_type == 'binary':
            # 二值触觉不需要复杂网络，0/1 分别查 embedding 表即可。
            # D=(1,): Binary embedding (0/1)
            self.embedding = nn.Embedding(2, token_dim)  # 0 and 1
        elif self.encoder_type == 'state':
            # 连续向量使用 FourierStateEncoder，和机器人 state 的编码方式一致。
            # D=(d,): Use FourierStateEncoder for better representation
            input_dim = data_shape[0]
            # Use config if provided, otherwise use defaults
            fourier_dim = tokenizer_config.fourier_dim
            min_period = tokenizer_config.fourier_min_period
            max_period = tokenizer_config.fourier_max_period
            self.fourier_encoder = FourierStateEncoder(
                state_dim=input_dim,
                output_dim=token_dim,
                fourier_dim=fourier_dim,
                min_period=min_period,
                max_period=max_period,
            )
        elif self.encoder_type == 'matrix':
            # 矩阵触觉先把每个通道做 Fourier 展开，再用小 CNN 压成一个 token。
            # D is matrix shape: (H, W) or (H, W, D)
            # First applies Fourier encoding to expand D dimension, then uses CNN
            # Get config parameters if available, otherwise use defaults
            # Note: hidden_dim is automatically set to output_dim * 2 in MatrixCNNEncoder
            cnn_num_layers = tokenizer_config.cnn_num_layers if tokenizer_config else 2
            fourier_dim = tokenizer_config.fourier_dim if tokenizer_config else 8
            min_period = tokenizer_config.fourier_min_period if tokenizer_config else 1e-3
            max_period = tokenizer_config.fourier_max_period if tokenizer_config else 1.0
            
            self.cnn_encoder = MatrixCNNEncoder(
                input_shape=data_shape,
                output_dim=token_dim,
                num_layers=cnn_num_layers,
                fourier_dim=fourier_dim,
                min_period=min_period,
                max_period=max_period,
            )
        elif self.encoder_type == 'image':
            # 图像触觉使用轻量 ViT 提取 patch tokens。
            # 注意：这里先不直接压成 FTP1 token，后续会交给 SharedImageChunkEncoder 取 CLS 并投影。
            # D is image shape: (H, W) or (H, W, 3) or (3, H, W) or (1, H, W) or (H, W, 1)
            # Lightweight Vision Transformer (similar to SigLIP but much smaller)
            if len(data_shape) == 2:
                in_channels = 1
                h, w = data_shape
            else:
                if data_shape[0] == 3:
                    in_channels = 3
                    h, w = data_shape[1], data_shape[2]
                else:
                    in_channels = data_shape[2]
                    h, w = data_shape[0], data_shape[1]
        
            
            patch_size = image_encoder_config.patch_size     # Only patch_size needs to be set
            # Ensure patch_size divides image size
            if h % patch_size != 0 or w % patch_size != 0:
                raise ValueError(f"Image size {h}x{w} is not divisible by patch size {patch_size}")
            
            # Create image encoder instance with default embed_dim (768)
            self.vit_encoder = ViTEncoder(
                tokenizer_name=self.tokenizer_name,
                sensor_name=self.sensor_name,
                img_size=(h, w),
                patch_size=image_encoder_config.patch_size,
                in_chans=in_channels,
                embed_dim=image_encoder_config.encoder_embed_dim,  # Use default 768
                depth=image_encoder_config.encoder_depth,  # Use default 3
                num_heads=image_encoder_config.encoder_heads,  # Use default 12
                mlp_ratio=image_encoder_config.mlp_ratio,  # Use default 4
                load_t3_pretrained_checkpoint=load_t3_pretrained_checkpoint,
                cache_t3_pretrained_checkpoint_dir=cache_t3_pretrained_checkpoint_dir
            )
            
        else:
            raise ValueError(f"Unsupported data type: {encoder_type} with data shape: {data_shape}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, *D) tensor
        Returns:
            (B, T, N, token_dim) tensor for all encoder types
        """
        B, T, N = x.shape[:3]
        # 输入统一约定为 (B, T, N, *D)：
        # B=batch，T=触觉历史长度，N=当前 tactile_key 下的 function area 数量，
        # *D 是该 sensor 的原始数据形状。不同 encoder 会先把前三维展平，再恢复回来。
        
        if self.encoder_type == 'binary':
            # Check if values are 0/1
            assert x.shape[-1] == 1, "Binary encoder expects a single channel"
            # Check values are in [0, 1] before converting to long
            x_float = x.squeeze(-1)  # (B, T, N)
            assert (x_float >= (0.0 - 1e-8)).all() and (x_float <= (1.0 + 1e-8)).all(), "Binary encoder expects values in [0, 1]"
            x = x_float.long()  # (B, T, N)
            # Embed: (B, T, N) -> (B, T, N, token_dim)
            tokens = self.embedding(x)
        elif self.encoder_type == 'state':
            # Reshape: (B, T, N, D) -> (B*N, T, D)
            # FourierStateEncoder expects (B, T, state_dim), so we need to reshape
            x_reshaped = x.reshape(B * N, T, x.shape[-1])  # (B*N, T, D)
            if x_reshaped.dtype != torch.float32:
                x_reshaped = x_reshaped.to(torch.float32)
            # FourierStateEncoder: (B*N, T, D) -> (B*N, T, token_dim)
            tokens_reshaped = self.fourier_encoder(x_reshaped)  # (B*N, T, token_dim)
            # Reshape back: (B*N, T, token_dim) -> (B, T, N, token_dim)
            tokens = tokens_reshaped.reshape(B, N, T, self.token_dim).transpose(1, 2)  # (B, T, N, token_dim)
        elif self.encoder_type == 'image':
            # Reshape for ViT: (B, T, N, *D) -> (B*T*N, C, H, W)
            if len(self.data_shape) == 2:
                # (B, T, N, H, W) -> (B*T*N, H, W) -> (B*T*N, 1, H, W)
                x_img = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1]).unsqueeze(1)
                # (B*T*N, 1, H, W) -> (B*T*N, 3, H, W)
                x_img = x_img.repeat(1, 3, 1, 1)
            elif len(self.data_shape) == 3:
                if self.data_shape[0] == 3:
                    # (B, T, N, 3, H, W) -> (B*T*N, 3, H, W)
                    x_img = x.reshape(B * T * N, 3, self.data_shape[1], self.data_shape[2])
                else:
                    # (B, T, N, H, W, 3) -> (B*T*N, H, W, 3) -> (B*T*N, 3, H, W)
                    x_img = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1], self.data_shape[2])
                    x_img = x_img.permute(0, 3, 1, 2)  # (B*T*N, 3, H, W)
            else:
                raise ValueError(f"Unexpected image shape: {self.data_shape}")
            if x_img.dtype != torch.float32:
                x_img = x_img.to(torch.float32)
            
            # ViT: (B*T*N, C, H, W) -> (B*T*N, num_patches + 1, embed_dim)
            tokens_flat = self.vit_encoder(x_img)  # (B*T*N, num_patches + 1, embed_dim=768)
            
            # 图像触觉暂时保留完整 patch 序列，返回给上层共享 chunk encoder。
            # 这样不同图像传感器可以先用各自 ViT，再共享同一个 chunk 汇聚模块。
            # Image tactile always uses the shared chunk encoder in FTP1HptTactileEncoder.
            # Reshape: (B*T*N, num_patches + 1, embed_dim) -> (B, T, N, num_patches + 1, embed_dim)
            tokens = tokens_flat.reshape(B, T, N, -1, self.image_encoder_config.encoder_embed_dim)
        elif self.encoder_type == 'matrix':
            # Reshape for CNN: (B, T, N, *D) -> (B*T*N, *D)
            if len(self.data_shape) == 2:
                # (B, T, N, H, W) -> (B*T*N, H, W)
                x_matrix = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1])
            elif len(self.data_shape) == 3:
                # (B, T, N, H, W, D) -> (B*T*N, H, W, D)
                x_matrix = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1], self.data_shape[2])
            else:
                raise ValueError(f"Unexpected matrix shape: {self.data_shape}")
            
            if x_matrix.dtype != torch.float32:
                x_matrix = x_matrix.to(torch.float32)
            
            # CNN: (B*T*N, *D) -> (B*T*N, token_dim)
            tokens_flat = self.cnn_encoder(x_matrix)  # (B*T*N, token_dim)
            
            # Reshape: (B*T*N, token_dim) -> (B, T, N, token_dim)
            tokens = tokens_flat.reshape(B, T, N, self.token_dim)  # (B, T, N, token_dim)
        else:
            raise ValueError(f"Unknown encoder type: {self.encoder_type}")
        
        return tokens


class FTP1HptTactileEncoder(nn.Module):
    """FTP1 触觉总入口：把异构触觉数据整理成固定长度 tactile token 序列。

    这个模块解决两个问题：
    1. 不同 domain/sensor 的触觉数据形状不同，需要选择对应 tokenizer 编码；
    2. 不同样本可能只覆盖手上的部分 function area，需要放回统一的 function-area token 网格。

    输出 token 数固定为 T * total_num_tactile_tokens，其中 total_num_tactile_tokens 通常是
    左右手所有 tactile function areas 的总数。缺失区域用零 token + False pad mask 表示。
    """

    def __init__(self, config, token_dim):
        """
        Args:
            config: Model config containing tactile_input_config_file and tactile_tokenizer_config
            token_dim: Output token dimension
        """
        super().__init__()
        self.input_config_path = config.tactile_input_config_file
        self.token_dim = token_dim
        self.tokenizer_config = config.tactile_tokenizer_config
        self.tactile_history_frames = config.tactile_history_frames
        self.temporal_fusion = bool(config.tactile_temporal_fusion)
        self.total_num_tactile_tokens = 2 * self.tokenizer_config.single_hand_num_tactile_areas
        self.func_area_idx_embedding = nn.Embedding(self.total_num_tactile_tokens, token_dim)
        
        # tactile_input_config_file 来自 zarr dataset，描述每个 domain 下有哪些 tactile_key、
        # 使用什么 sensor、覆盖哪些 function_areas、原始 shape 是什么。
        # 训练时这个文件由数据集提供；部署时可以在 config 中手动指定。
        # Load configuration first to check if there are image type data
        with open(self.input_config_path, 'r') as f:
            self.config = json.load(f)
        
        # Check if config contains image type data
        self.has_image_type = False
        for domain_name, domain_config in self.config.items():
            for tactile_key, tactile_config in domain_config.items():
                encoder_type = tactile_config.get('type', '')
                if encoder_type == 'image':
                    self.has_image_type = True
                    break
            if self.has_image_type:
                break
        
        # Image tactile always routes through the shared chunk encoder.
        self.shared_image_chunk_encoder = None
        if self.has_image_type:
            # 只要任意 domain 含 image tactile，就创建共享 image chunk encoder。
            # 它会被所有 image 类型 tokenizer 共用，因此不按 tactile_key/sensor 重复创建。
            # Use default config without modification
            shared_chunk_config = T3SharedChunkConfig()  # embed_dim=768, depth=9, num_heads=12, mlp_ratio=4
            self.shared_image_chunk_encoder = SharedImageChunkEncoder(
                embed_dim=shared_chunk_config.embed_dim,
                token_dim=token_dim,
                shared_chunk_config=shared_chunk_config,
                load_t3_pretrained_checkpoint=self.tokenizer_config.load_t3_pretrained_checkpoint,
                cache_t3_pretrained_checkpoint_dir=self.tokenizer_config.cache_t3_pretrained_checkpoint_dir,
                temporal_fusion=config.tactile_temporal_fusion,
            )
            
            # Freeze shared chunk encoder (t3_chunk) if frozen_shared_chunk is True
            # Note: Only freeze shared_chunk_encoder, not image_proj
            if self.tokenizer_config.frozen_shared_chunk:
                # 冻结的是 T3 shared chunk 主体，image_proj 仍保持可训练，用来适配 FTP1 token_dim。
                for param in self.shared_image_chunk_encoder.shared_chunk_encoder.parameters():
                    param.requires_grad = False

        # tokenizer_key 使用 sensor + encoder_type + tactile_shape 构造。
        # 这样相同传感器、相同数据类型、相同 per-area shape 的触觉组会共享 tokenizer，
        # 即使它们来自不同 domain 或不同 tactile_key，也不用重复创建参数。
        # Create tokenizers with key format: f"{sensor}_{type}_{*tactile_shape}".
        # All tactile groups from the same sensor, type, and per-area shape share one tokenizer.
        self.tokenizers = nn.ModuleDict()

        # tactile_key_info 用于 forward 时从实际 batch 反查 tokenizer。
        # batch 里能看到 tactile_key、sensor、function_areas 和真实 shape；
        # 这里保存 config 中对应的候选项，后面做精确匹配或兼容性 fallback。
        # Store mapping from tactile_key to config entries for runtime sensor/function-area resolution.
        self.tactile_key_info = {}

        for domain_name, domain_config in self.config.items():
            for tactile_key, tactile_config in domain_config.items():
                sensor = canonicalize_tactile_sensor_name(tactile_config['sensor'])
                function_areas = tactile_config['function_areas']
                shape = tactile_config['shape']  # [T, N, *D]
                encoder_type = canonicalize_tactile_encoder_type(tactile_config['type'])
                tactile_shape = get_tactile_encoder_shape_from_config_shape(shape)
                tokenizer_key = build_tactile_sensor_type_shape_key_from_config(sensor, encoder_type, shape)

                # 同一个 tactile_key + sensor + function_areas + shape 不应该对应多个 encoder_type。
                # 如果 config 里出现这种情况，forward 时无法判断该用哪个 tokenizer，必须提前报错。
                if tactile_key not in self.tactile_key_info:
                    self.tactile_key_info[tactile_key] = {}
                sensor_entries = self.tactile_key_info[tactile_key].setdefault(sensor, [])
                duplicate_entries = [
                    entry
                    for entry in sensor_entries
                    if tuple(entry["function_areas"]) == tuple(function_areas)
                    and tuple(entry["tactile_shape"]) == tactile_shape
                ]
                if duplicate_entries:
                    if any(entry["encoder_type"] != encoder_type for entry in duplicate_entries):
                        raise ValueError(
                            f"Ambiguous tactile config for tactile_key={tactile_key}, sensor={sensor}, "
                            f"function_areas={function_areas}, tactile_shape={tactile_shape}: "
                            f"multiple encoder types found {[entry['encoder_type'] for entry in duplicate_entries] + [encoder_type]}"
                        )
                else:
                    sensor_entries.append(
                        {
                            "function_areas": function_areas,
                            "tactile_shape": tactile_shape,
                            "encoder_type": encoder_type,
                            "tokenizer_key": tokenizer_key,
                        }
                    )

                if tokenizer_key not in self.tokenizers:
                    # 真正创建 tokenizer。相同 tokenizer_key 只创建一次，后续 domain 复用同一个模块。
                    self.tokenizers[tokenizer_key] = TactileDataEncoder(
                        tokenizer_name=tokenizer_key,
                        sensor_name=sensor,
                        encoder_type=encoder_type,
                        data_shape=tactile_shape,
                        token_dim=token_dim,
                        tokenizer_config=self.tokenizer_config,
                        load_t3_pretrained_checkpoint=self.tokenizer_config.load_t3_pretrained_checkpoint,
                        cache_t3_pretrained_checkpoint_dir=self.tokenizer_config.cache_t3_pretrained_checkpoint_dir
                    )
        
        # Unified projection and normalization for all tactile tokens
        # This helps learn a unified representation across different tokenizers
        # Sensor type information is implicitly encoded in the tokenizer weights
        # 不同 tokenizer 的输出分布可能不同，统一过一层 LayerNorm + MLP，
        # 让下游 tactile expert 看到更一致的 token 表示。
        self.unified_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )

    def forward(self, tactiles, tactile_function_areas, tactile_sensors):
        """
        Args:
            tactiles: dict[str, torch.Tensor] with keys like 'left_tactile_palm', 'left_tactile_fingers', etc.
                     Each tensor has shape (B, T, N, *D)
            tactile_function_areas: dict[str, torch.Tensor] with same keys as tactiles
                                   Each tensor has shape (B, N) with function area indices (same across batch)
            tactile_sensors: dict[str, list[str]] with same keys as tactiles
                            Each value is a list of sensor names (strings) of length B
        Returns:
            tokens: (B, T * total_num_tactile_tokens, token_dim) tensor
                    If T > 1, arranged as [t=0 tokens], [t=1 tokens], ...
            pad_masks: (B, T * total_num_tactile_tokens) bool tensor
                    True means valid tactile token, False means padded blank token.
        """
        tactile_keys = list(tactiles.keys())
        if not tactile_keys:
            raise ValueError("At least one tactile input is required")
        if not isinstance(tactile_function_areas, dict) or not isinstance(tactile_sensors, dict):
            raise ValueError("tactile_function_areas and tactile_sensors must be dictionaries")
        first_tactile = tactiles[tactile_keys[0]]
        if first_tactile.ndim < 3:
            raise ValueError(f"Tactile inputs must have shape (B,T,N,...), got {first_tactile.shape}")
        batch_size = first_tactile.shape[0]
        device = first_tactile.device
        input_history = first_tactile.shape[1]
        if self.temporal_fusion and input_history != self.tactile_history_frames:
            raise ValueError(
                f"Temporal tactile encoder expects {self.tactile_history_frames} frames, got {input_history}"
            )
        T = 1 if self.temporal_fusion else input_history
        
        # function_areas 表示每个 N 位置对应全局 tactile token 网格中的哪个区域。
        # 这里要求形状为 (B, N)，虽然通常同一 batch 内所有样本属于同一 domain，
        # function area 顺序也相同，但仍保留 batch 维方便数据管线统一。
        # Validate the shared batch/history contract explicitly. Assertions are
        # avoided here because optimized Python execution can disable them.
        for tactile_key in tactile_keys:
            tactile_data = tactiles[tactile_key]
            if tactile_data.ndim < 3:
                raise ValueError(f"tactile[{tactile_key!r}] must have shape (B,T,N,...), got {tactile_data.shape}")
            if tactile_data.shape[0] != batch_size or tactile_data.shape[1] != input_history:
                raise ValueError(
                    f"tactile[{tactile_key!r}] batch/history mismatch: got {tactile_data.shape[:2]}, "
                    f"expected {(batch_size, input_history)}"
                )
            if tactile_data.device != device:
                raise ValueError(
                    f"tactile[{tactile_key!r}] device mismatch: got {tactile_data.device}, expected {device}"
                )
            func_areas = tactile_function_areas[tactile_key]
            expected_area_shape = (batch_size, tactile_data.shape[2])
            if tuple(func_areas.shape) != expected_area_shape:
                raise ValueError(
                    f"tactile_function_areas[{tactile_key!r}] must have shape {expected_area_shape}, "
                    f"got {tuple(func_areas.shape)}"
                )
            if func_areas.device != device:
                raise ValueError(
                    f"tactile_function_areas[{tactile_key!r}] device mismatch: "
                    f"got {func_areas.device}, expected {device}"
                )
            if len(tactile_sensors[tactile_key]) != batch_size:
                raise ValueError(
                    f"tactile_sensors[{tactile_key!r}] must contain {batch_size} entries, "
                    f"got {len(tactile_sensors[tactile_key])}"
                )
        
        # Initialize output tokens/masks:
        # - token values for missing areas are strict zeros (non-learnable blank)
        # - pad mask for missing areas is False so downstream attention ignores them
        output_tokens = torch.zeros(batch_size, T, self.total_num_tactile_tokens, self.token_dim, device=device) #[1,9,48,512]
        output_pad_masks = torch.zeros(batch_size, T, self.total_num_tactile_tokens, dtype=torch.bool, device=device) #[1,9,48]

        # Process each tactile_key and fill in the corresponding function areas
        for tactile_key in tactile_keys:

            tactile_data = tactiles[tactile_key]  # (B, T, N, *D) [1,9,1,224,224,3]
            func_areas = tactile_function_areas[tactile_key]  # (B, N) [1,1]
            sensors = tactile_sensors[tactile_key]  # List of length B, each element is a list of strings ["daimon"]
            
            B, T_data, N = tactile_data.shape[:3]
            
            # domain_batch_split=True 时，一个 batch 内样本来自同一个 domain。
            # 因此 sensor/function_areas 可以用第一个样本代表整个 batch。
            # Since all samples in batch are from the same domain, use the first sample's sensor.
            sensor_name = sensors[0][0] if isinstance(sensors[0], list) else sensors[0]
            sensor_name = canonicalize_tactile_sensor_name(sensor_name)
            actual_areas = sorted(func_areas[0].tolist())
            actual_tactile_shape = get_tactile_encoder_shape_from_data_shape(
                tactile_data.shape,
                tactile_function_areas=func_areas,
            )

            # Get info for this (tactile_key, sensor_name) pair
            if tactile_key not in self.tactile_key_info:
                raise ValueError(f"No config found for tactile_key: {tactile_key}")
            sensor_info_map = self.tactile_key_info[tactile_key]
            if sensor_name not in sensor_info_map:
                # 兼容旧数据或异常 zarr：sensor 字段可能不是标准字符串。
                # 如果 sensor 名无法直接匹配，就用实际 function_areas + tactile shape 反推唯一候选。
                # Fallback: some zarr datasets store the sensor name as an integer (e.g. 0)
                # instead of the proper string. Try to resolve via str() first, then match
                # by actual function_areas + tactile shape from the batch.
                sensor_name_str = canonicalize_tactile_sensor_name(sensor_name)
                if sensor_name_str in sensor_info_map:
                    sensor_name = sensor_name_str
                else:
                    matched_sensors = [
                        s for s, entries in sensor_info_map.items()
                        if any(
                            sorted(entry["function_areas"]) == actual_areas
                            and tuple(entry["tactile_shape"]) == actual_tactile_shape
                            for entry in entries
                        )
                    ]
                    if len(matched_sensors) == 1:
                        logging.warning(
                            f"sensor_name={repr(sensor_name)} not found for tactile_key={tactile_key}. "
                            f"Matched by function_areas {actual_areas} and tactile_shape {actual_tactile_shape} "
                            f"→ using sensor '{matched_sensors[0]}'. "
                            f"Please check the zarr data for this dataset (sensor field may be storing "
                            f"an integer instead of a string)."
                        )
                        sensor_name = matched_sensors[0]
                    else:
                        raise ValueError(
                            f"No config found for tactile_key: {tactile_key}, sensor: {sensor_name}. "
                            f"Available sensors: {list(sensor_info_map.keys())}. "
                            f"Fallback by function_areas {actual_areas} and tactile_shape {actual_tactile_shape} "
                            f"found {len(matched_sensors)} "
                            f"candidates {matched_sensors} (ambiguous). "
                            f"Please fix the zarr sensor name field for this dataset."
                        )
            sensor_entries = sensor_info_map[sensor_name]
            matching_entries = [
                entry for entry in sensor_entries if tuple(entry["tactile_shape"]) == actual_tactile_shape
            ]
            if not matching_entries:
                raise ValueError(
                    f"No config entry found for tactile_key={tactile_key}, sensor={sensor_name}, "
                    f"tactile_shape={actual_tactile_shape}. Available entries: {sensor_entries}"
                )
            exact_area_entries = [
                entry for entry in matching_entries if sorted(entry["function_areas"]) == actual_areas
            ]
            if exact_area_entries:
                matching_entries = exact_area_entries

            tokenizer_keys = {entry["tokenizer_key"] for entry in matching_entries}
            if len(tokenizer_keys) > 1:
                raise ValueError(
                    f"Ambiguous tokenizer resolution for tactile_key={tactile_key}, sensor={sensor_name}, "
                    f"tactile_shape={actual_tactile_shape}, function_areas={actual_areas}. "
                    f"Matching entries: {matching_entries}"
                )
            tokenizer_key = next(iter(tokenizer_keys))
            if tokenizer_key not in self.tokenizers:
                raise ValueError(f"No tokenizer found for key: {tokenizer_key}")

            tokenizer = self.tokenizers[tokenizer_key]
            encoded_tokens = tokenizer(tactile_data) #[1,9,1,197,768]

            if tokenizer.encoder_type == 'image':
                if self.shared_image_chunk_encoder is None:
                    raise ValueError(
                        f"shared_image_chunk_encoder is required for image tactile tokenizer {tokenizer_key}"
                    )
                # encoded_tokens shape: (B, T, N, num_patches+1, embed_dim)
                B_tokens, T_tokens, N_tokens, num_patches_plus_one, embed_dim = encoded_tokens.shape
                if self.shared_image_chunk_encoder.temporal_fusion:
                    if T_tokens != self.tactile_history_frames:
                        raise ValueError(
                            f"Temporal tactile encoder expects {self.tactile_history_frames} frames, got {T_tokens}"
                        )
                    encoded_tokens = self.shared_image_chunk_encoder.forward_temporal(encoded_tokens).unsqueeze(1)
                else:
                    tokens_flat = encoded_tokens.reshape(
                        B_tokens * T_tokens * N_tokens, num_patches_plus_one, embed_dim
                    )
                    tokens_cls = self.shared_image_chunk_encoder(tokens_flat)  # (B*T*N, token_dim)
                    encoded_tokens = tokens_cls.reshape(B_tokens, T_tokens, N_tokens, self.token_dim)
            elif self.temporal_fusion:
                # pi-MEM fusion is defined for image patch tokens. Other tactile
                # tokenizers still need current-time semantics when a mixed-domain
                # batch uses the same one-frame output contract.
                encoded_tokens = encoded_tokens[:, -1:]
            
            # encoded_tokens 当前只覆盖 tactile_key 对应的 N 个 function area。
            # 下面把它们写入统一的 output_tokens[:, :, total_num_tactile_tokens, :] 网格。
            # 没有出现的 function area 保持 0，并在 output_pad_masks 中标记为 False。
            # Fill encoded tokens into output_tokens based on function_area indices
            # All tokenizers now return (B, T, N, token_dim)
            # Since func_areas are the same across batch, we can use the first sample's func_areas as indices
            # Get fill indices: func_areas[0] is (N,), expand to (T, N) for all time steps
            fill_idx = func_areas[0].unsqueeze(0).expand(T, -1)  # (N,) -> (1, N) -> (T, N)
            
            # Assert that all indices are valid
            assert (fill_idx >= 0).all() and (fill_idx < self.total_num_tactile_tokens).all(), \
                f"Invalid function_area indices in {tactile_key}: {fill_idx}. Must be in [0, {self.total_num_tactile_tokens})"

            # Fill tokens for each time step
            for t in range(T):
                # Fill all positions at once using advanced indexing
                # output_tokens[:, t, fill_idx[t], :] shape: (B, N, token_dim)
                # encoded_tokens[:, t, :, :] shape: (B, N, token_dim)
                output_tokens[:, t, fill_idx[t], :] = encoded_tokens[:, t, :, :]
                output_pad_masks[:, t, fill_idx[t]] = True

        # Add function-area index embedding only on valid tactile tokens.
        # 同一种 sensor 的 token 值还需要知道自己来自手上的哪个区域。
        # function-area embedding 相当于 tactile token 的“位置编码”，只加到有效 token 上。
        func_area_emb = self.func_area_idx_embedding.weight.view(1, 1, self.total_num_tactile_tokens, self.token_dim)
        output_tokens = output_tokens + func_area_emb * output_pad_masks.unsqueeze(-1).to(output_tokens.dtype)

        # Reshape: (B, T, total_num_tactile_tokens, token_dim) -> (B, T * total_num_tactile_tokens, token_dim)
        # Arrange as [t=0 tokens], [t=1 tokens], ...
        output_tokens = output_tokens.reshape(batch_size, T * self.total_num_tactile_tokens, self.token_dim)
        output_pad_masks = output_pad_masks.reshape(batch_size, T * self.total_num_tactile_tokens)

        # Apply unified projection
        output_tokens = self.unified_proj(output_tokens)  # (B, T * total_num_tactile_tokens, token_dim)
        output_tokens = output_tokens * output_pad_masks.unsqueeze(-1).to(output_tokens.dtype)

        return output_tokens, output_pad_masks
    
    def save_tokenizers(self, checkpoint_dir):
        """
        Save all tokenizers in self.tokenizers to separate checkpoint files.
        Also saves shared_image_chunk_encoder (which encapsulates both shared_chunk and image_proj) if it exists.
        
        Args:
            checkpoint_dir: Directory path where tokenizer checkpoints will be saved.
                           Each tokenizer will be saved as {tokenizer_key}.safetensors
                           shared_image_chunk_encoder will be saved as shared_image_chunk_encoder.safetensors
        """
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 每个 tokenizer 单独保存，文件名就是 tokenizer_key。
        # 这样加载不同 tactile config 的模型时，可以按 key 精确恢复对应 sensor/type/shape 的 encoder。
        # Save all tokenizers
        for tokenizer_key, tokenizer in self.tokenizers.items():
            tokenizer_path = checkpoint_dir / f"{tokenizer_key}.safetensors"
            safetensors.torch.save_model(tokenizer, tokenizer_path)
        
        # Save shared_image_chunk_encoder if it exists (encapsulates both shared_chunk and image_proj)
        if self.shared_image_chunk_encoder is not None:
            # image tactile 的共享 chunk encoder 不属于某一个 tokenizer_key，
            # 因此单独保存成固定文件名。
            shared_chunk_path = checkpoint_dir / "shared_image_chunk_encoder.safetensors"
            safetensors.torch.save_model(self.shared_image_chunk_encoder, shared_chunk_path)

    ################################################################################
    # History-compatible tokenizer checkpoint fallback for old
    # function-area checkpoint names. New checkpoints are keyed by {sensor}_{type}_{*shape},
    # but old checkpoints may still use {sensor}_{*shape} / {sensor}_{func_area} / {sensor}_{area_group}.
    ################################################################################
    def _tokenizer_checkpoint_matches_current_shapes(self, tokenizer: nn.Module, checkpoint_path: pathlib.Path) -> bool:
        # 旧 checkpoint 的 tokenizer 命名规则和现在不同。为了安全复用旧权重，
        # 不能只靠文件名前缀匹配，还要逐个比较 state_dict key 和 tensor shape。
        # 只有结构完全一致时才允许加载，避免把同 sensor 但不同 shape 的权重误载入。
        expected_state = tokenizer.state_dict()
        try:
            with safetensors.safe_open(str(checkpoint_path), framework="pt") as handle:
                checkpoint_keys = set(handle.keys())
                if checkpoint_keys != set(expected_state.keys()):
                    return False
                for key, tensor in expected_state.items():
                    if tuple(handle.get_slice(key).get_shape()) != tuple(tensor.shape):
                        return False
        except Exception:
            return False
        return True

    def _try_load_history_tokenizer_checkpoint(
        self,
        checkpoint_dir: pathlib.Path,
        tokenizer_key: str,
        tokenizer: nn.Module,
    ) -> pathlib.Path | None:
        # 历史版本可能用 {sensor}_{shape}、{sensor}_{func_area} 等文件名。
        # 这里按 sensor 前缀找候选，再通过 _tokenizer_checkpoint_matches_current_shapes()
        # 做结构校验，找到第一个完全匹配的旧 checkpoint。
        sensor_prefix = f"{canonicalize_tactile_sensor_name(tokenizer.sensor_name)}_"
        candidate_paths = sorted(
            path
            for path in checkpoint_dir.glob(f"{sensor_prefix}*.safetensors")
            if path.name != f"{tokenizer_key}.safetensors"
        )
        for candidate_path in candidate_paths:
            if not self._tokenizer_checkpoint_matches_current_shapes(tokenizer, candidate_path):
                continue
            safetensors.torch.load_model(tokenizer, candidate_path)
            return candidate_path
        return None
    ################################################################################

    def load_tokenizers(self, checkpoint_dir, strict=True):
        """
        Load all tokenizers from separate checkpoint files.
        Also loads shared_image_chunk_encoder (which encapsulates both shared_chunk and image_proj) if needed.
        
        Args:
            checkpoint_dir: Directory path where tokenizer checkpoints are stored.
                           Each tokenizer should be saved as {tokenizer_key}.safetensors
                           shared_image_chunk_encoder should be saved as shared_image_chunk_encoder.safetensors
            strict: If True, raise error if tokenizer key is missing. If False, skip missing tokenizers.
        
        Returns:
            Tuple of (num_loaded, num_missing) where:
            - num_loaded: Number of tokenizers successfully loaded
            - num_missing: Number of tokenizers not found in checkpoint directory
        """
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        if not checkpoint_dir.exists():
            if strict:
                raise FileNotFoundError(f"Tokenizer checkpoint directory not found: {checkpoint_dir}")
            return 0, len(self.tokenizers)
        
        loaded_count = 0
        missing_keys = []
        loaded_tokenizer_keys = []
        
        # 优先加载新格式 {tokenizer_key}.safetensors。
        # strict=False 时允许部分 tokenizer 缺失，适合 partial load 或迁移实验；
        # strict=True 时任何缺失都会直接报错，适合严格 resume。
        # Load all tokenizers
        for tokenizer_key, tokenizer in self.tokenizers.items():
            tokenizer_path = checkpoint_dir / f"{tokenizer_key}.safetensors"
            tokenizer_path_matches = tokenizer_path.exists() and (
                strict or self._tokenizer_checkpoint_matches_current_shapes(tokenizer, tokenizer_path)
            )
            if tokenizer_path_matches:
                safetensors.torch.load_model(tokenizer, tokenizer_path)
                loaded_count += 1
                loaded_tokenizer_keys.append(tokenizer_key)
            else:
                if tokenizer_path.exists():
                    logging.warning(
                        "Skipping incompatible tokenizer checkpoint %s during partial load; "
                        "current tokenizer parameters keep their initialization",
                        tokenizer_path,
                    )
                legacy_tokenizer_path = self._try_load_history_tokenizer_checkpoint(
                    checkpoint_dir,
                    tokenizer_key,
                    tokenizer,
                )
                if legacy_tokenizer_path is not None:
                    loaded_count += 1
                    loaded_tokenizer_keys.append(tokenizer_key)
                    logging.warning(
                        "Loaded legacy tokenizer checkpoint %s for %s via sensor-prefix + module-shape match",
                        legacy_tokenizer_path.name,
                        tokenizer_key,
                    )
                else:
                    missing_keys.append(tokenizer_key)
                    if strict:
                        raise FileNotFoundError(f"Tokenizer checkpoint not found: {tokenizer_path}")

        # Load shared_image_chunk_encoder if needed.
        # This encapsulates both shared_chunk_encoder and image_proj
        if self.has_image_type:
            # 如果当前 tactile config 含 image 类型，shared_image_chunk_encoder 也是模型权重的一部分。
            # 加载后重新应用 frozen_shared_chunk，确保 checkpoint 里的 requires_grad 状态
            # 不会覆盖当前实验配置。
            shared_chunk_path = checkpoint_dir / "shared_image_chunk_encoder.safetensors"
            if shared_chunk_path.exists():
                if self.shared_image_chunk_encoder is not None:
                    shared_chunk_compatible = strict or self._tokenizer_checkpoint_matches_current_shapes(
                        self.shared_image_chunk_encoder, shared_chunk_path
                    )
                    if not shared_chunk_compatible:
                        logging.warning(
                            "Skipping incompatible shared_image_chunk_encoder checkpoint %s during partial load; "
                            "matching tensors may already have been restored from model.safetensors",
                            shared_chunk_path,
                        )
                    else:
                        missing, unexpected = safetensors.torch.load_model(
                            self.shared_image_chunk_encoder,
                            shared_chunk_path,
                            strict=not self.temporal_fusion,
                        )
                        if self.temporal_fusion:
                            missing_temporal = _validate_temporal_shared_checkpoint(
                                self.shared_image_chunk_encoder,
                                missing,
                                unexpected,
                            )
                            if missing_temporal:
                                logging.warning(
                                    "Initialized temporal tactile layers because the checkpoint predates them: %s",
                                    missing_temporal,
                                )
                        logging.info(
                            "Loaded shared_image_chunk_encoder checkpoint (includes shared_chunk and image_proj)"
                        )
                    # Re-apply frozen_shared_chunk setting after loading weights
                    # This ensures that requires_grad is correctly set even if the checkpoint was saved with different settings
                    if self.tokenizer_config.frozen_shared_chunk:
                        for param in self.shared_image_chunk_encoder.shared_chunk_encoder.parameters():
                            param.requires_grad = False
                        logging.info("Re-applied frozen_shared_chunk=True: shared_chunk_encoder parameters are frozen")
                    elif not self.tokenizer_config.frozen_shared_chunk:
                        for param in self.shared_image_chunk_encoder.shared_chunk_encoder.parameters():
                            param.requires_grad = True
                        logging.info("Re-applied frozen_shared_chunk=False: shared_chunk_encoder parameters are not frozen")
                    else:
                        logging.info("Re-applied frozen_shared_chunk=None: shared_chunk_encoder parameters are not frozen")
                else:
                    logging.warning("shared_image_chunk_encoder checkpoint exists but encoder is None")
            else:
                if strict:
                    raise FileNotFoundError(f"shared_image_chunk_encoder checkpoint not found: {shared_chunk_path}")
                else:
                    logging.warning(f"shared_image_chunk_encoder checkpoint not found: {shared_chunk_path}")
        
        if missing_keys:
            logging.warning(f"Missing tokenizer checkpoints: {missing_keys}")
        
        logging.info(f"Loaded tokenizer checkpoints: {loaded_tokenizer_keys}")
        
        return loaded_count, len(missing_keys)


class FakeFTP1HptTactileEncoder(nn.Module):
    """用于调试/占位的假触觉 encoder。

    它不读取真实触觉数据，只返回固定数量的零 token 和全 True mask。
    适合快速检查 FTP1 主干流程是否能跑通；不能用于真实训练或评估触觉能力。
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, tactiles, tactile_function_areas, tactile_sensors):
        # 每个 tactile_key 生成一个占位 token，token_dim 按 gemma_300m 的 action expert 宽度写死。
        # 这只是 fake encoder，不保证和真实 tactile expert 的 token 网格语义一致。
        tactile_keys = list(tactiles.keys())
        n_token = len(tactile_keys)
        batch_size = tactiles[tactile_keys[0]].shape[0]
        token_dim = 1024   # follow gemma_300m config
        device = tactiles[tactile_keys[0]].device
        dtype = tactiles[tactile_keys[0]].dtype
        tokens = torch.zeros(batch_size, n_token, token_dim, device=device, dtype=dtype)
        pad_masks = torch.ones(batch_size, n_token, dtype=torch.bool, device=device)
        return tokens, pad_masks
    
