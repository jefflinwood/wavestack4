"""Metrics helpers for tracking WaveStack training signals."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch


class WaveStackMetrics:
    """Accumulates lane activations and loss statistics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.lane_activations: Dict[str, List[float]] = {"trig": [], "poly": [], "wave": []}
        self.losses: List[float] = []
        self.perplexities: List[float] = []

    def update_lane_activations(
        self, trig_acts: torch.Tensor, poly_acts: torch.Tensor, wave_acts: torch.Tensor
    ) -> None:
        """Track mean absolute activation magnitude per lane."""
        self.lane_activations["trig"].append(trig_acts.detach().abs().mean().item())
        self.lane_activations["poly"].append(poly_acts.detach().abs().mean().item())
        self.lane_activations["wave"].append(wave_acts.detach().abs().mean().item())

    def update_loss(self, loss: torch.Tensor) -> None:
        self.losses.append(loss.item())

    def compute_perplexity(self) -> float:
        if not self.losses:
            return float("inf")
        avg_loss = np.mean(self.losses[-100:])
        return float(np.exp(avg_loss))

    @staticmethod
    def _shannon_entropy(probs: np.ndarray) -> float:
        non_zero = probs[probs > 0]
        if non_zero.size == 0:
            return 0.0
        return float(-np.sum(non_zero * np.log2(non_zero)))

    def compute_lane_utilization_entropy(self) -> float:
        if not all(self.lane_activations.values()):
            return 0.0

        trig_avg = np.mean(self.lane_activations["trig"])
        poly_avg = np.mean(self.lane_activations["poly"])
        wave_avg = np.mean(self.lane_activations["wave"])
        total = trig_avg + poly_avg + wave_avg
        if total == 0:
            return 0.0

        probs = np.array([trig_avg, poly_avg, wave_avg]) / total
        return self._shannon_entropy(probs)

    def compute_cross_lane_orthogonality(
        self, trig_out: torch.Tensor, poly_out: torch.Tensor, wave_out: torch.Tensor
    ) -> Dict[str, float]:
        trig_flat = trig_out.flatten()
        poly_flat = poly_out.flatten()
        wave_flat = wave_out.flatten()

        cos = torch.nn.functional.cosine_similarity
        trig_poly = cos(trig_flat.unsqueeze(0), poly_flat.unsqueeze(0), dim=1).item()
        trig_wave = cos(trig_flat.unsqueeze(0), wave_flat.unsqueeze(0), dim=1).item()
        poly_wave = cos(poly_flat.unsqueeze(0), wave_flat.unsqueeze(0), dim=1).item()

        return {
            "trig_poly": abs(trig_poly),
            "trig_wave": abs(trig_wave),
            "poly_wave": abs(poly_wave),
            "max": max(abs(trig_poly), abs(trig_wave), abs(poly_wave)),
        }

    def get_summary(self) -> Dict[str, Dict[str, float] | float]:
        return {
            "perplexity": self.compute_perplexity(),
            "utilization_entropy": self.compute_lane_utilization_entropy(),
            "avg_loss": float(np.mean(self.losses[-100:])) if self.losses else 0.0,
            "lane_activations": {
                k: float(np.mean(v[-100:])) if v else 0.0 for k, v in self.lane_activations.items()
            },
        }
