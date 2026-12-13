"""Generate a diverse SimpleCNN architecture pool for Exercise 3 statistical analysis."""

from pathlib import Path
import random
from typing import Any
import pandas as pd
import torch

from src.models import SimpleCNN
from src.run_proxy_sweep import score_architecture
from src.utils import get_device, set_seed

WIDTH_CHOICES = (16, 24, 32, 48, 64, 96, 128, 192)
DEPTH_CHOICES = (2, 3, 4, 5)


def build_cnn_pool(
    x: torch.Tensor,
    y: torch.Tensor,
    n_random: int = 60,
    ex2_csv: str | None = "results/ex2_proxy_scores.csv",
    save_csv: str | None = "results/ex3_cnn_pool.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Sample diverse SimpleCNNs, optionally merge deduplicated Ex 2 CNNs, and save CSV."""
    set_seed(seed)
    rng = random.Random(seed)
    device = get_device()
    x = x.to(device)
    y = y.to(device)

    seen_configs: set[tuple[int, ...]] = set()
    rows: list[dict[str, Any]] = []

    attempts = 0
    while len(rows) < n_random and attempts < n_random * 10:
        attempts += 1
        depth = rng.choice(DEPTH_CHOICES)
        channels = tuple(rng.choice(WIDTH_CHOICES) for _ in range(depth))
        if channels in seen_configs:
            continue
        seen_configs.add(channels)

        set_seed(seed + len(rows))
        cnn = SimpleCNN(in_channels=3, channels_list=channels, num_classes=10)
        arch_tag = "x".join(str(c) for c in channels)
        rows.append(
            score_architecture(
                cnn,
                x,
                y,
                arch_id=f"rand_cnn_{arch_tag}",
                family="SimpleCNN",
                sweep_group="ex3_random_pool",
                depth=depth,
                width=int(max(channels)),
                init_method="kaiming",
                device=device,
            )
        )

    pool_df = pd.DataFrame(rows)

    if ex2_csv is not None and Path(ex2_csv).exists():
        ex2_df = pd.read_csv(ex2_csv)
        ex2_cnns = ex2_df[(ex2_df["family"] == "SimpleCNN") & (ex2_df["init_method"] == "kaiming")].copy()
        ex2_cnns = ex2_cnns.drop_duplicates(subset=["num_params", "flops"])
        pool_df = pd.concat([ex2_cnns, pool_df], ignore_index=True)
        pool_df = pool_df.drop_duplicates(subset=["num_params", "flops"]).reset_index(drop=True)

    if save_csv is not None:
        out_path = Path(save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pool_df.to_csv(out_path, index=False)

    return pool_df
