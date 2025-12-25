"""Wavelet lane that models temporal patterns via multi-scale convolutions."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class WaveletLane(nn.Module):
    """Multi-scale dilated convolution stack with widened FFN."""

    def __init__(self, hidden_dim: int, num_scales: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim % num_scales != 0:
            raise ValueError("hidden_dim must be divisible by num_scales")

        self.hidden_dim = hidden_dim
        self.num_scales = num_scales

        out_channels = hidden_dim // num_scales
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=hidden_dim,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=2**i,
                    dilation=2**i,
                )
                for i in range(num_scales)
            ]
        )

        self.combine = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 6),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:  # noqa: ARG002
        """
        Args:
            x: Tensor of shape [batch, seq_len, hidden_dim].
            mask: Unused placeholder to keep the lane signature uniform.
        """
        x_t = x.transpose(1, 2)

        scale_outputs = []
        for conv in self.convs:
            scale_out = torch.relu(conv(x_t))
            scale_outputs.append(scale_out)

        multi_scale = torch.cat(scale_outputs, dim=1).transpose(1, 2)
        out = self.combine(multi_scale)
        out = self.norm1(x + out)

        ffn_out = self.ffn(out)
        return self.norm2(out + ffn_out)
