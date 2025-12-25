"""Full WaveStack architecture with three specialized computational lanes."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .lanes.trigonometric import TrigonometricLane
from .lanes.polynomial import PolynomialLane
from .lanes.wavelet import WaveletLane
from .mixer import LaneMixer


class WaveStackLayer(nn.Module):
    """Single layer that processes each lane then optionally mixes them."""

    def __init__(
        self,
        trig_dim: int,
        poly_dim: int,
        wave_dim: int,
        mixing_freq: int = 1,
        layer_idx: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixing_freq = mixing_freq

        self.trig_lane = TrigonometricLane(trig_dim, dropout=dropout)
        self.poly_lane = PolynomialLane(poly_dim, dropout=dropout)
        self.wave_lane = WaveletLane(wave_dim, dropout=dropout)

        self.should_mix = mixing_freq > 0 and (layer_idx % mixing_freq == 0)
        if self.should_mix:
            self.mixer = LaneMixer(trig_dim, poly_dim, wave_dim, trig_dim)
        else:
            self.mixer = None

    def forward(
        self,
        trig_in: torch.Tensor,
        poly_in: torch.Tensor,
        wave_in: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        trig_out = self.trig_lane(trig_in, mask)
        poly_out = self.poly_lane(poly_in, mask)
        wave_out = self.wave_lane(wave_in, mask)

        if self.mixer is None:
            return trig_out, poly_out, wave_out, None

        return self.mixer(trig_out, poly_out, wave_out)


class WaveStack(nn.Module):
    """Main model that embeds tokens, runs lane stacks, and projects to logits."""

    def __init__(
        self,
        vocab_size: int,
        trig_dim: int,
        poly_dim: int,
        wave_dim: int,
        num_layers: int,
        max_seq_len: int = 2048,
        mixing_freq: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        total_dim = trig_dim + poly_dim + wave_dim

        self.vocab_size = vocab_size
        self.trig_dim = trig_dim
        self.poly_dim = poly_dim
        self.wave_dim = wave_dim
        self.num_layers = num_layers

        self.token_embed = nn.Embedding(vocab_size, total_dim)
        self.trig_pos_embed = nn.Embedding(max_seq_len, trig_dim)
        self.poly_pos_embed = nn.Embedding(max_seq_len, poly_dim)

        self.layers = nn.ModuleList(
            [
                WaveStackLayer(
                    trig_dim,
                    poly_dim,
                    wave_dim,
                    mixing_freq=mixing_freq,
                    layer_idx=i,
                    dropout=dropout,
                )
                for i in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(total_dim)
        self.output_proj = nn.Linear(total_dim, vocab_size)

        self._lane_cache: dict[str, torch.Tensor] = {}
        self._init_weights()

    def _init_weights(self) -> None:
        """Custom initialization with lane-specific generators."""
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() == 1 and "bias" in name:
                nn.init.zeros_(param)
                continue

            if param.dim() >= 2:
                nn.init.orthogonal_(param)
            else:
                nn.init.normal_(param, std=0.02)

        for layer in self.layers:
            if layer.mixer is not None:
                nn.init.constant_(layer.mixer.mix_weights, 0.0)

    def forward(
        self, input_ids: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            input_ids: LongTensor [batch, seq_len].
            mask: Optional attention mask broadcastable to the lanes.
        """
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        token_embeds = self.dropout(self.token_embed(input_ids))
        trig_in = token_embeds[:, :, : self.trig_dim] + self.trig_pos_embed(positions)
        poly_slice = token_embeds[:, :, self.trig_dim : self.trig_dim + self.poly_dim]
        poly_in = poly_slice + self.poly_pos_embed(positions)
        wave_in = token_embeds[:, :, self.trig_dim + self.poly_dim :]

        mixed_states = None
        for layer in self.layers:
            trig_in, poly_in, wave_in, mixed_states = layer(trig_in, poly_in, wave_in, mask)

        final_out = torch.cat([trig_in, poly_in, wave_in], dim=-1)
        final_out = self.output_norm(final_out)
        logits = self.output_proj(final_out)

        self._lane_cache = {
            "trig": trig_in.detach(),
            "poly": poly_in.detach(),
            "wave": wave_in.detach(),
        }
        if mixed_states is not None:
            self._lane_cache["mixed"] = mixed_states.detach()

        return logits

    def get_lane_activations(self) -> dict[str, torch.Tensor]:
        """Return cached lane activations for metric hooks."""
        return self._lane_cache
