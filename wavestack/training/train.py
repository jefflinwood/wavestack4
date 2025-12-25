"""Training entrypoint for WaveStack Phase 1 experiments."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from wavestack.models.wavestack import WaveStack
from wavestack.training.metrics import WaveStackMetrics
from wavestack.training.data import get_dataloader


def _load_config(config_path: str | os.PathLike[str]) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_phase1(config_path: str) -> tuple[WaveStack, WaveStackMetrics]:
    config = _load_config(config_path)
    device = _select_device()
    print(f"Using device: {device}")

    model = WaveStack(
        vocab_size=config["vocab_size"],
        trig_dim=config["trig_dim"],
        poly_dim=config["poly_dim"],
        wave_dim=config["wave_dim"],
        num_layers=config["num_layers"],
        max_seq_len=config["max_seq_len"],
        mixing_freq=config["mixing_freq"],
        dropout=config["dropout"],
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=config["weight_decay"],
    )

    def lr_schedule(step: int) -> float:
        warmup_steps = config["warmup_steps"]
        total_steps = config["total_steps"]
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(progress * math.pi))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: lr_schedule(step))

    train_loader = get_dataloader(
        dataset_name=config["dataset"],
        split="train",
        batch_size=config["batch_size"],
        seq_len=config["max_seq_len"],
        num_workers=4,
    )

    metrics = WaveStackMetrics()
    log_dir = Path("wavestack/experiments/logs") / f"phase1_{config['run_name']}"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    model.train()
    step = 0
    accumulation_steps = config["gradient_accumulation"]
    total_steps = config["total_steps"]
    pbar = tqdm(total=total_steps, desc="training")

    while step < total_steps:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.view(-1, config["vocab_size"]),
                labels.view(-1),
                ignore_index=-100,
            )
            loss = loss / accumulation_steps
            loss.backward()
            metrics.update_loss(loss.detach() * accumulation_steps)

            lane_cache = model.get_lane_activations()
            if lane_cache:
                metrics.update_lane_activations(
                    lane_cache["trig"], lane_cache["poly"], lane_cache["wave"]
                )

            if (step + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                if step % 100 == 0:
                    summary = metrics.get_summary()
                    writer.add_scalar("Loss/train", summary["avg_loss"], step)
                    writer.add_scalar("Perplexity/train", summary["perplexity"], step)
                    writer.add_scalar(
                        "Metrics/utilization_entropy", summary["utilization_entropy"], step
                    )
                    writer.add_scalar("LR", scheduler.get_last_lr()[0], step)
                    for lane, value in summary["lane_activations"].items():
                        writer.add_scalar(f"Activations/{lane}", value, step)
                    pbar.set_postfix(
                        loss=f"{summary['avg_loss']:.4f}",
                        ppl=f"{summary['perplexity']:.2f}",
                        H=f"{summary['utilization_entropy']:.3f}",
                    )

                if step % 5000 == 0 and step > 0:
                    _save_checkpoint(model, optimizer, metrics, config, step)

            step += 1
            pbar.update(1)

            if step >= total_steps:
                break

    pbar.close()
    writer.close()

    _save_checkpoint(model, optimizer, metrics, config, step, final=True)
    return model, metrics


def _save_checkpoint(
    model: WaveStack,
    optimizer: torch.optim.Optimizer,
    metrics: WaveStackMetrics,
    config: Dict[str, Any],
    step: int,
    final: bool = False,
) -> None:
    ckpt_dir = Path("wavestack/experiments/checkpoints") / f"phase1_{config['run_name']}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "metrics": metrics.get_summary(),
    }

    filename = "final.pt" if final else f"step_{step}.pt"
    torch.save(checkpoint, ckpt_dir / filename)
    print(f"Checkpoint saved: {ckpt_dir / filename}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WaveStack Phase 1 model.")
    parser.add_argument(
        "--config",
        type=str,
        default="wavestack/configs/phase1.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    train_phase1(args.config)


if __name__ == "__main__":
    main()
