"""Polynomial lane that captures hierarchical structure via Chebyshev bases."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PolynomialLane(nn.Module):
    """Chebyshev polynomial projection stack with residual FFN."""

    def __init__(self, hidden_dim: int, poly_order: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poly_order = poly_order

        self.poly_projs = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(poly_order + 1)]
        )
        self.combine = nn.Linear(hidden_dim * (poly_order + 1), hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def chebyshev_basis(self, x: torch.Tensor, order: int) -> torch.Tensor:
        """Compute Chebyshev polynomial basis element T_order(x)."""
        if order == 0:
            return torch.ones_like(x)
        if order == 1:
            return x

        t_prev2 = torch.ones_like(x)
        t_prev1 = x
        for _ in range(2, order + 1):
            t_curr = 2 * x * t_prev1 - t_prev2
            t_prev2, t_prev1 = t_prev1, t_curr
        return t_prev1

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:  # noqa: ARG002
        """
        Args:
            x: Tensor of shape [batch, seq_len, hidden_dim].
            mask: Unused placeholder for API parity with other lanes.
        """
        poly_outputs = []
        for order, proj in enumerate(self.poly_projs):
            x_norm = torch.tanh(x)
            poly_features = self.chebyshev_basis(x_norm, order)
            poly_outputs.append(proj(poly_features))

        combined = torch.cat(poly_outputs, dim=-1)
        out = self.combine(combined)
        out = self.norm1(x + out)

        ffn_out = self.ffn(out)
        return self.norm2(out + ffn_out)
