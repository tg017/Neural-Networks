"""Baseline CIFAR-10 GPU training, evaluation, and CSV logging pipeline."""

from pathlib import Path
import time
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.utils import get_device, set_seed

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_dataloaders(
    batch_size: int = 128,
    data_dir: str = "./data",
    val_split: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
    use_random_erasing: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders for CIFAR-10."""
    train_ops: list[object] = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
    if use_random_erasing:
        train_ops.append(transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)))

    train_transform = transforms.Compose(train_ops)
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    train_full = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    val_full = datasets.CIFAR10(root=data_dir, train=True, download=False, transform=eval_transform)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)

    total_train = len(train_full)
    val_size = int(total_train * val_split)
    train_size = total_train - val_size

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_train, generator=generator).tolist()
    train_subset = Subset(train_full, indices[:train_size])
    val_subset = Subset(val_full, indices[train_size:])

    use_pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model without gradients and return (average_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def _build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Create an optimizer by name ('adam', 'adamw', or 'sgd')."""
    key = optimizer_name.lower()
    if key == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Choose from 'adam', 'adamw', 'sgd'.")


def train_baseline(
    model: nn.Module,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    data_dir: str = "./data",
    save_csv: str | None = "results/ex1_baseline.csv",
    seed: int = 42,
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    use_scheduler: bool = False,
    use_random_erasing: bool = False,
) -> pd.DataFrame:
    """Train a model on CIFAR-10, log metrics per epoch, and optionally save to CSV."""
    set_seed(seed)
    device = get_device()
    model = model.to(device)

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=batch_size,
        data_dir=data_dir,
        seed=seed,
        use_random_erasing=use_random_erasing,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(model, optimizer_name=optimizer_name, lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if use_scheduler
        else None
    )

    records: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        start_time = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        elapsed = time.perf_counter() - start_time

        records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time_sec": elapsed,
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"time={elapsed:.2f}s"
        )

    history = pd.DataFrame(records)
    if save_csv is not None:
        out_path = Path(save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(out_path, index=False)

    return history
