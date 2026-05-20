"""
==============================================================================
AQI Forecasting Model — Hybrid Temporal Convolutional Transformer (TCT-Net)
==============================================================================
Author  : Deep Learning Research Team

Architecture — TCT-Net (Temporal Convolutional Transformer Network)
-----------------------------------------------------------------------
Inspired by:
  • "Temporal Fusion Transformers for Interpretable Multi-horizon
     Time Series Forecasting" (Lim et al., 2021)
  • "Informer: Beyond Efficient Transformer for Long Sequence
     Time-Series Forecasting" (Zhou et al., 2021)
  • "Enhancing the Locality and Breaking the Memory Bottleneck of
     Transformer on Time Series Forecasting" (Liu et al., 2021)
  • TCN: "An Empirical Evaluation of Generic Convolutional and Recurrent
     Networks for Sequence Modeling" (Bai et al., 2018)

Design rationale:
  1. TCN front-end  → captures local temporal patterns with dilated
     causal convolutions (exponentially growing receptive field).
  2. Multi-Head Self-Attention  → captures long-range dependencies
     and cross-feature interactions.
  3. Gated Residual Networks (GRN)  → variable selection + feature
     importance weighting (from TFT).
  4. Temporal Decoder MLP  → projects attended representation to
     multi-step forecast horizon.

Input  : (B, T, F)   — batch × seq_len × n_features
Output : (B, H)      — batch × forecast_horizon (scaled AQI)
==============================================================================
"""

import math
import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrizations
log = logging.getLogger(__name__)


# ===========================================================================
# Building Blocks
# ===========================================================================

class CausalConv1d(nn.Module):
    """Causal 1-D convolution: output at t depends only on t and earlier."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int = 1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        out = self.conv(x)
        return out[:, :, : -self.padding] if self.padding else out


# (ONLY showing modified part — rest remains EXACTLY same)

from torch.nn.utils import parametrizations


class TCNBlock(nn.Module):
    """
    One TCN residual block with two dilated causal convolutions,
    weight normalization, dropout, and a residual projection.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 dilation: int, dropout: float = 0.2):
        super().__init__()

        # ---- FIX: Apply weight norm to internal Conv1d ----
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.conv1.conv = parametrizations.weight_norm(self.conv1.conv)

        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.conv2.conv = parametrizations.weight_norm(self.conv2.conv)

        self.act     = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        self.residual_proj = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

        self.norm1 = nn.LayerNorm(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        residual = self.residual_proj(x)

        out = self.act(self.conv1(x))
        out = self.dropout(out)

        out = self.act(self.conv2(out))
        out = self.dropout(out)

        # LayerNorm expects (B, T, C)
        out = self.norm1((out + residual).permute(0, 2, 1)).permute(0, 2, 1)

        return out

class TCNEncoder(nn.Module):
    """
    Stack of TCN blocks with exponentially growing dilation.
    Receptive field = 2^n_layers * kernel_size.
    """

    def __init__(self, in_features: int, hidden_dim: int,
                 n_layers: int = 6, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.input_proj = nn.Linear(in_features, hidden_dim)

        layers = []
        for i in range(n_layers):
            dilation = 2 ** i
            in_ch    = hidden_dim
            layers.append(TCNBlock(in_ch, hidden_dim, kernel_size, dilation, dropout))
        self.net = nn.Sequential(*layers)

        receptive_field = (kernel_size - 1) * (2 ** n_layers - 1) + 1
        log.info("TCNEncoder receptive field: %d timesteps", receptive_field)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        x = self.input_proj(x)              # (B, T, H)
        x = x.permute(0, 2, 1)             # (B, H, T)  for Conv1d
        x = self.net(x)                     # (B, H, T)
        x = x.permute(0, 2, 1)             # (B, T, H)
        return x


# ---------------------------------------------------------------------------
# Gated Residual Network (from TFT)
# ---------------------------------------------------------------------------

class GatedLinearUnit(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(x) * torch.sigmoid(self.fc2(x))


class GatedResidualNetwork(nn.Module):
    """
    GRN from Temporal Fusion Transformer.
    Adds non-linear gating, optional context vector, and layer norm.
    """

    def __init__(self, input_dim: int, hidden_dim: int,
                 output_dim: int, dropout: float = 0.1,
                 context_dim: Optional[int] = None):
        super().__init__()
        self.fc1      = nn.Linear(input_dim, hidden_dim)
        self.fc2      = nn.Linear(hidden_dim, hidden_dim)
        self.glu       = GatedLinearUnit(hidden_dim)
        self.norm      = nn.LayerNorm(output_dim)
        self.out_proj  = nn.Linear(hidden_dim, output_dim)
        self.skip_proj = (nn.Linear(input_dim, output_dim)
                          if input_dim != output_dim else nn.Identity())
        self.dropout   = nn.Dropout(dropout)

        if context_dim is not None:
            self.context_proj = nn.Linear(context_dim, hidden_dim, bias=False)
        else:
            self.context_proj = None

    def forward(self, x: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = self.skip_proj(x)
        h = F.elu(self.fc1(x))
        if context is not None and self.context_proj is not None:
            h = h + self.context_proj(context)
        h = self.fc2(h)
        h = self.dropout(self.glu(h))
        h = self.out_proj(h)
        return self.norm(h + residual)


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


# ---------------------------------------------------------------------------
# Transformer Encoder Layer (custom, with pre-LN)
# ---------------------------------------------------------------------------

class TransformerEncoderLayer(nn.Module):
    """
    Pre-LN Transformer layer (more stable training than post-LN).
    Uses efficient scaled dot-product attention.
    """

    def __init__(self, d_model: int, n_heads: int,
                 ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads,
                                            dropout=dropout, batch_first=True)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-LN attention
        x2, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x),
                           attn_mask=mask)
        x  = x + x2
        # Pre-LN FFN
        x  = x + self.ff(self.norm2(x))
        return x


# ===========================================================================
# Main Model: TCT-Net
# ===========================================================================

class TCTNet(nn.Module):
    """
    Temporal Convolutional Transformer Network (TCT-Net) for AQI forecasting.

    Parameters
    ----------
    n_features    : number of input features per timestep
    seq_len       : look-back window length
    horizon       : forecast horizon (number of future steps)
    hidden_dim    : hidden dimension throughout
    n_tcn_layers  : depth of TCN front-end
    n_attn_layers : number of Transformer layers
    n_heads       : attention heads
    ff_dim        : feed-forward dimension inside Transformer
    dropout       : dropout probability
    """

    def __init__(
        self,
        n_features:    int,
        seq_len:       int,
        horizon:       int,
        hidden_dim:    int   = 128,
        n_tcn_layers:  int   = 6,
        n_attn_layers: int   = 4,
        n_heads:       int   = 8,
        ff_dim:        int   = 256,
        dropout:       float = 0.2,
    ):
        super().__init__()
        self.horizon    = horizon
        self.hidden_dim = hidden_dim

        # ---- (1) TCN front-end for local temporal features ----
        self.tcn = TCNEncoder(
            in_features=n_features,
            hidden_dim=hidden_dim,
            n_layers=n_tcn_layers,
            kernel_size=3,
            dropout=dropout,
        )

        # ---- (2) Positional encoding ----
        self.pos_enc = PositionalEncoding(hidden_dim, max_len=seq_len + 1,
                                          dropout=dropout)

        # ---- (3) Transformer layers for long-range dependencies ----
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderLayer(hidden_dim, n_heads, ff_dim, dropout)
            for _ in range(n_attn_layers)
        ])

        # ---- (4) GRN for feature selection ----
        self.grn = GatedResidualNetwork(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            dropout=dropout,
        )

        # ---- (5) Global average pooling over time ----
        # We also add a CLS-like learnable token for sequence-level representation
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        # ---- (6) Forecast head: MLP → horizon outputs ----
        self.forecast_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, horizon),
        )

        self._init_weights()
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info("TCT-Net initialised — trainable parameters: %s",
                 f"{n_params:,}")

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  shape (B, T, F)

        Returns
        -------
        torch.Tensor  shape (B, H)  — forecast for next H timesteps
        """
        B = x.size(0)

        # 1. Local temporal encoding via TCN
        z = self.tcn(x)                                 # (B, T, H)

        # 2. Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, H)
        z   = torch.cat([cls, z], dim=1)                # (B, T+1, H)

        # 3. Positional encoding
        z = self.pos_enc(z)                             # (B, T+1, H)

        # 4. Transformer layers
        for layer in self.transformer_layers:
            z = layer(z)                                # (B, T+1, H)

        # 5. Extract CLS token as sequence summary
        cls_out = z[:, 0, :]                            # (B, H)

        # 6. GRN for non-linear gating
        out = self.grn(cls_out)                         # (B, H)

        # 7. Forecast head
        forecast = self.forecast_head(out)              # (B, horizon)
        return forecast


# ===========================================================================
# Lightweight baseline: Bidirectional LSTM (for ablation comparison)
# ===========================================================================

class BiLSTMBaseline(nn.Module):
    """
    Simple Bidirectional LSTM baseline for ablation / sanity check.
    """

    def __init__(self, n_features: int, hidden_dim: int = 128,
                 n_layers: int = 2, horizon: int = 24, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_dim, n_layers,
            batch_first=True, dropout=dropout, bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)       # (B, T, 2H)
        last    = out[:, -1, :]     # (B, 2H)
        return self.head(last)      # (B, horizon)


# ===========================================================================
# Model factory
# ===========================================================================

def build_model(
    model_type: str,
    n_features: int,
    seq_len: int,
    horizon: int,
    **kwargs,
) -> nn.Module:
    """
    Factory function for model construction.

    Parameters
    ----------
    model_type : "tct" | "bilstm"
    """
    if model_type == "tct":
        return TCTNet(n_features=n_features, seq_len=seq_len,
                      horizon=horizon, **kwargs)
    elif model_type == "bilstm":
        return BiLSTMBaseline(n_features=n_features, horizon=horizon, **kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. Choose 'tct' or 'bilstm'.")


# ===========================================================================
# Smoke test
# ===========================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    B, T, F, H = 8, 72, 45, 24
    x_dummy = torch.randn(B, T, F)

    model = build_model("tct", n_features=F, seq_len=T, horizon=H,
                        hidden_dim=128, n_tcn_layers=6, n_attn_layers=4,
                        n_heads=8, ff_dim=256)
    model.eval()
    with torch.no_grad():
        out = model(x_dummy)
    print(f"\nTCT-Net  | Input: {x_dummy.shape}  →  Output: {out.shape}")

    model_bl = build_model("bilstm", n_features=F, seq_len=T, horizon=H)
    with torch.no_grad():
        out_bl = model_bl(x_dummy)
    print(f"BiLSTM   | Input: {x_dummy.shape}  →  Output: {out_bl.shape}")
