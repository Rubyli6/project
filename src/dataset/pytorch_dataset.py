from __future__ import annotations

from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset


class AtlasGraphDataset(Dataset):
    def __init__(self, samples_path: str | Path):
        self.samples: List = torch.load(samples_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]