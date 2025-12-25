"""FineWeb-Edu data loading utilities."""

from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
import tiktoken


class FineWebDataset(Dataset):
    """Loads a subset of FineWeb-Edu and tokenizes with GPT-2 encoding."""

    def __init__(self, split: str = "train", seq_len: int = 2048, num_samples: int = 10_000) -> None:
        self.seq_len = seq_len
        self.tokenizer = tiktoken.get_encoding("gpt2")

        dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split=split,
            streaming=False,
        )

        if num_samples:
            dataset = dataset.select(range(min(num_samples, len(dataset))))

        self.tokens = []
        for example in dataset:
            text = example["text"]
            tokens = self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
            self.tokens.extend(tokens)
            if len(self.tokens) > num_samples * seq_len:
                break

    def __len__(self) -> int:
        return max(1, len(self.tokens) // self.seq_len)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.tokens[start:end]

        if len(chunk) < self.seq_len + 1:
            chunk = chunk + [self.tokenizer.eot_token] * (self.seq_len + 1 - len(chunk))

        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        labels = torch.tensor(chunk[1:], dtype=torch.long)
        return {"input_ids": input_ids, "labels": labels}


def get_dataloader(
    dataset_name: str,
    split: str,
    batch_size: int,
    seq_len: int,
    num_workers: int = 4,
) -> DataLoader:
    """Factory that currently supports FineWeb-Edu but can expand later."""
    if dataset_name != "fineweb-edu":
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    num_samples = 10_000 if split == "train" else 1_000
    dataset = FineWebDataset(split=split, seq_len=seq_len, num_samples=num_samples)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )
