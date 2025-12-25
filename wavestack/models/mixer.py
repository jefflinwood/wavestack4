"""Cross-lane mixing module that blends and redistributes activations."""

from __future__ import annotations

import torch
import torch.nn as nn


class LaneMixer(nn.Module):
    """Learns mixing weights and projections across the three lanes."""

    def __init__(self, trig_dim: int, poly_dim: int, wave_dim: int, output_dim: int) -> None:
        super().__init__()
        total_dim = trig_dim + poly_dim + wave_dim

        self.mix_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.project = nn.Linear(total_dim, output_dim)
        self.to_trig = nn.Linear(output_dim, trig_dim)
        self.to_poly = nn.Linear(output_dim, poly_dim)
        self.to_wave = nn.Linear(output_dim, wave_dim)

    def forward(
        self, trig_out: torch.Tensor, poly_out: torch.Tensor, wave_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.mix_weights, dim=0)

        weighted = torch.cat(
            [
                weights[0] * trig_out,
                weights[1] * poly_out,
                weights[2] * wave_out,
            ],
            dim=-1,
        )

        mixed = self.project(weighted)
        trig_next = self.to_trig(mixed)
        poly_next = self.to_poly(mixed)
        wave_next = self.to_wave(mixed)

        return trig_next, poly_next, wave_next, mixed
