"""Architecture sweep runner for GradNorm, SynFlow, parameter count, and FLOPs."""

from pathlib import Path
from typing import Any
import pandas as pd
import torch
import torch.nn as nn

from src.models import SimpleCNN, SimpleMLP, init_weights
from src.proxies import compute_gradnorm, compute_synflow, estimate_flops
from src.utils import count_parameters, get_device, set_seed


def score_architecture(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    arch_id: str,
    family: str,
    sweep_group: str,
    depth: int,
    width: int,
    init_method: str,
    device: torch.device,
) -> dict[str, Any]:
    """Initialize a model and compute complexity and zero-cost proxy scores."""
    model = model.to(device)
    init_weights(model, method=init_method)

    input_shape = (1, *x.shape[1:])
    num_params = count_parameters(model)
    flops = estimate_flops(model, input_shape=input_shape)
    gradnorm = compute_gradnorm(model, x, y)
    synflow = compute_synflow(model, input_shape=input_shape)

    return {
        "arch_id": arch_id,
        "family": family,
        "sweep_group": sweep_group,
        "depth": depth,
        "width": width,
        "init_method": init_method,
        "num_params": num_params,
        "flops": flops,
        "gradnorm": gradnorm,
        "synflow": synflow,
    }


def run_proxy_sweep(
    x: torch.Tensor,
    y: torch.Tensor,
    save_csv: str | None = "results/ex2_proxy_scores.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Run depth, width, initialization, and MLP vs CNN sweeps and log to CSV."""
    set_seed(seed)
    device = get_device()
    x = x.to(device)
    y = y.to(device)

    rows: list[dict[str, Any]] = []

    # 1. CNN Depth Sweep (fixed width=64, varying depth 2..6)
    for depth in [2, 3, 4, 5, 6]:
        set_seed(seed)
        cnn = SimpleCNN(in_channels=3, channels_list=(64,) * depth, num_classes=10)
        rows.append(
            score_architecture(
                cnn, x, y,
                arch_id=f"cnn_d{depth}_w64_kaiming",
                family="SimpleCNN",
                sweep_group="depth_sweep",
                depth=depth,
                width=64,
                init_method="kaiming",
                device=device,
            )
        )

    # 2. CNN Width Sweep (fixed depth=3, varying width 16..256)
    for width in [16, 32, 64, 128, 256]:
        set_seed(seed)
        cnn = SimpleCNN(in_channels=3, channels_list=(width, width, width), num_classes=10)
        rows.append(
            score_architecture(
                cnn, x, y,
                arch_id=f"cnn_d3_w{width}_kaiming",
                family="SimpleCNN",
                sweep_group="width_sweep",
                depth=3,
                width=width,
                init_method="kaiming",
                device=device,
            )
        )

    # 3. Initialization Sweep (kaiming, xavier, normal)
    for init_method in ["kaiming", "xavier", "normal"]:
        for label, channels in [("pyramid", (32, 64, 128)), ("uniform4", (64, 64, 64, 64))]:
            set_seed(seed)
            cnn = SimpleCNN(in_channels=3, channels_list=channels, num_classes=10)
            rows.append(
                score_architecture(
                    cnn, x, y,
                    arch_id=f"cnn_{label}_{init_method}",
                    family="SimpleCNN",
                    sweep_group="init_sweep",
                    depth=len(channels),
                    width=channels[-1],
                    init_method=init_method,
                    device=device,
                )
            )

    # 4. Multi-size CNN Grid (for statistical correlation & Exercise 3 binning)
    for depth in [2, 3, 4]:
        for width in [16, 32, 64, 128]:
            set_seed(seed)
            cnn = SimpleCNN(in_channels=3, channels_list=(width,) * depth, num_classes=10)
            rows.append(
                score_architecture(
                    cnn, x, y,
                    arch_id=f"grid_cnn_d{depth}_w{width}",
                    family="SimpleCNN",
                    sweep_group="cnn_grid",
                    depth=depth,
                    width=width,
                    init_method="kaiming",
                    device=device,
                )
            )

    # 5. Small SimpleMLP Comparison
    mlp_configs = [
        (128,),
        (256, 128),
        (512, 256, 128),
    ]
    input_dim = int(x[0].numel())
    for hidden_dims in mlp_configs:
        set_seed(seed)
        mlp = SimpleMLP(input_dim=input_dim, hidden_dims=hidden_dims, num_classes=10)
        rows.append(
            score_architecture(
                mlp, x, y,
                arch_id=f"mlp_d{len(hidden_dims)}_w{hidden_dims[0]}",
                family="SimpleMLP",
                sweep_group="mlp_comparison",
                depth=len(hidden_dims),
                width=hidden_dims[0],
                init_method="kaiming",
                device=device,
            )
        )

    df = pd.DataFrame(rows)
    if save_csv is not None:
        out_path = Path(save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df
