"""Programmatic inspection tools for layer shapes, parameters, weights, and gradients."""

from typing import Any
import torch
import torch.nn as nn


def summarize_layers(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 32, 32),
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run a dummy forward pass with hooks to record each leaf layer's output shape and params."""
    records: list[dict[str, Any]] = []
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_name: str):
        def hook(module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            out_shape = tuple(out.shape) if isinstance(out, torch.Tensor) else str(type(out))
            num_params = sum(p.numel() for p in module.parameters())
            records.append(
                {
                    "name": layer_name,
                    "type": module.__class__.__name__,
                    "output_shape": out_shape,
                    "num_params": num_params,
                }
            )

        return hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(_make_hook(name)))

    was_training = model.training
    device = next(model.parameters()).device
    dummy = torch.randn(*input_shape, device=device)

    try:
        model.eval()
        with torch.no_grad():
            model(dummy)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    if verbose:
        print(f"{'Layer Name':<28} {'Type':<18} {'Output Shape':<22} {'Params':>10}")
        print("-" * 82)
        total_params = 0
        for rec in records:
            total_params += rec["num_params"]
            print(
                f"{rec['name']:<28} {rec['type']:<18} "
                f"{str(rec['output_shape']):<22} {rec['num_params']:>10,}"
            )
        print("-" * 82)
        print(f"{'Total':<70} {total_params:>10,}")

    return records


def inspect_gradients(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module | None = None,
) -> list[dict[str, Any]]:
    """Run one forward + backward pass and return per-parameter gradient statistics."""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    device = next(model.parameters()).device
    x = x.to(device)
    y = y.to(device)

    model.zero_grad(set_to_none=True)
    outputs = model(x)
    loss = criterion(outputs, y)
    loss.backward()

    grad_stats: list[dict[str, Any]] = []
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            g = param.grad.detach()
            grad_stats.append(
                {
                    "name": name,
                    "shape": tuple(param.shape),
                    "grad_norm": g.norm(2).item(),
                    "grad_mean": g.mean().item(),
                    "grad_std": g.std().item() if g.numel() > 1 else 0.0,
                }
            )

    return grad_stats


def get_weight_stats(model: nn.Module) -> list[dict[str, Any]]:
    """Collect mean, std, min, and max statistics for all model parameters."""
    stats: list[dict[str, Any]] = []
    for name, param in model.named_parameters():
        w = param.detach()
        stats.append(
            {
                "name": name,
                "shape": tuple(w.shape),
                "numel": w.numel(),
                "mean": w.mean().item(),
                "std": w.std().item() if w.numel() > 1 else 0.0,
                "min": w.min().item(),
                "max": w.max().item(),
            }
        )
    return stats
