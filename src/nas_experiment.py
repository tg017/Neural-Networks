"""Small NAS experiment runner: search space, Pareto front, linear penalty, and training."""

from pathlib import Path
import random
import time
from typing import Any
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
import torch
import torch.nn as nn

from src.models import SimpleCNN, init_weights
from src.proxies import compute_gradnorm, compute_synflow, estimate_flops
from src.train_baseline import evaluate, get_dataloaders, train_one_epoch
from src.utils import count_parameters, get_device, set_seed

NAS_WIDTH_CHOICES = (16, 24, 32, 48, 64, 96, 128)
NAS_DEPTH_CHOICES = (2, 3, 4, 5)


def sample_nas_candidates(
    n_candidates: int = 15,
    seed: int = 42,
) -> list[tuple[str, tuple[int, ...]]]:
    """Sample unique SimpleCNN channel configurations across varied depths and widths."""
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    candidates: list[tuple[str, tuple[int, ...]]] = []

    attempts = 0
    while len(candidates) < n_candidates and attempts < n_candidates * 20:
        attempts += 1
        depth = rng.choice(NAS_DEPTH_CHOICES)
        channels = tuple(rng.choice(NAS_WIDTH_CHOICES) for _ in range(depth))
        if channels in seen:
            continue
        seen.add(channels)
        arch_id = "nas_cnn_" + "x".join(str(c) for c in channels)
        candidates.append((arch_id, channels))

    return candidates


def compute_pareto_front(
    df: pd.DataFrame,
    x_col: str = "flops",
    y_col: str = "best_val_acc",
) -> np.ndarray:
    """Return a boolean mask of Pareto-optimal architectures (min x_col, max y_col)."""
    costs = df[x_col].to_numpy(dtype=float)
    accs = df[y_col].to_numpy(dtype=float)
    n = len(df)
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            no_worse = costs[j] <= costs[i] and accs[j] >= accs[i]
            strictly_better = costs[j] < costs[i] or accs[j] > accs[i]
            if no_worse and strictly_better:
                is_pareto[i] = False
                break

    return is_pareto


def linear_penalty_score(
    global_rank: ArrayLike,
    flops: ArrayLike,
    beta: float = 0.3,
) -> np.ndarray:
    """Compute crude linear-penalty baseline: global_rank - beta * scaled_log10_flops."""
    rank_arr = np.asarray(global_rank, dtype=float)
    log_flops = np.log10(np.maximum(np.asarray(flops, dtype=float), 1e-12))
    span = log_flops.max() - log_flops.min()
    norm_cost = (log_flops - log_flops.min()) / span if span > 0 else np.zeros_like(log_flops)
    return rank_arr - beta * norm_cost


def run_nas_experiment(
    n_candidates: int = 15,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    data_dir: str = "./data",
    save_csv: str | None = "results/ex4_nas_results.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Score and train candidate CNNs on CIFAR-10, saving progress after every model."""
    set_seed(seed)
    device = get_device()
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=batch_size,
        data_dir=data_dir,
        seed=seed,
    )
    x_proxy, y_proxy = next(iter(train_loader))
    x_proxy, y_proxy = x_proxy.to(device), y_proxy.to(device)

    candidates = sample_nas_candidates(n_candidates=n_candidates, seed=seed)

    rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if save_csv is not None and Path(save_csv).exists():
        existing = pd.read_csv(save_csv)
        rows = existing.to_dict(orient="records")
        done_ids = set(existing["arch_id"].astype(str))
        if done_ids:
            print(f"Resuming: found {len(done_ids)} completed architectures in {save_csv}.")

    criterion = nn.CrossEntropyLoss()

    for idx, (arch_id, channels) in enumerate(candidates, start=1):
        if arch_id in done_ids:
            continue

        set_seed(seed + idx)
        model = SimpleCNN(in_channels=3, channels_list=channels, num_classes=10).to(device)
        init_weights(model, method="kaiming")

        input_shape = (1, 3, 32, 32)
        num_params = count_parameters(model)
        flops = estimate_flops(model, input_shape=input_shape)
        gradnorm = compute_gradnorm(model, x_proxy, y_proxy)
        synflow = compute_synflow(model, input_shape=input_shape)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        t0 = time.perf_counter()
        best_val_acc = 0.0
        final_val_acc = 0.0
        for _epoch in range(1, epochs + 1):
            train_one_epoch(model, train_loader, criterion, optimizer, device)
            _, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step()
            best_val_acc = max(best_val_acc, val_acc)
            final_val_acc = val_acc
        elapsed = time.perf_counter() - t0

        row = {
            "arch_id": arch_id,
            "depth": len(channels),
            "channels": str(channels),
            "num_params": num_params,
            "flops": flops,
            "gradnorm": gradnorm,
            "synflow": synflow,
            "best_val_acc": best_val_acc,
            "final_val_acc": final_val_acc,
            "train_time_sec": elapsed,
        }
        rows.append(row)
        print(
            f"[{idx:02d}/{len(candidates):02d}] {arch_id:<24} | "
            f"FLOPs={flops/1e6:5.2f}M | GN={gradnorm:5.2f} | SF={synflow:.2e} | "
            f"best_val_acc={best_val_acc:.4f} ({elapsed:.1f}s)"
        )

        if save_csv is not None:
            out_path = Path(save_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out_path, index=False)

    return pd.DataFrame(rows)
