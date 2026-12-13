"""Zero-cost proxy scorers (GradNorm, SynFlow) and FLOPs/MACs estimation."""

import copy
import torch
import torch.nn as nn
from torchinfo import summary


def compute_gradnorm(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module | None = None,
) -> float:
    """Compute the GradNorm zero-cost proxy score on a single mini-batch.

    GradNorm sums the L2 norm of loss gradients across all trainable parameters
    after one forward and backward pass.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    device = next(model.parameters()).device
    x = x.to(device)
    y = y.to(device)

    was_training = model.training
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()

        total_norm = 0.0
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                total_norm += param.grad.detach().norm(2).item()
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    return float(total_norm)


def compute_synflow(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 32, 32),
) -> float:
    """Compute the SynFlow (Synaptic Flow) zero-cost proxy score.

    Deep-copies the model so original weights and BatchNorm stats are never
    mutated, takes absolute values of all weights, feeds an all-ones tensor,
    and sums |w * dR/dw| where R = sum(outputs).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    syn_model = copy.deepcopy(model).to(device)
    syn_model.eval()

    with torch.no_grad():
        for param in syn_model.parameters():
            param.abs_()

    syn_model.zero_grad(set_to_none=True)
    inputs = torch.ones(input_shape, device=device, dtype=dtype)
    outputs = syn_model(inputs)
    torch.sum(outputs).backward()

    score = 0.0
    for param in syn_model.parameters():
        if param.requires_grad and param.grad is not None:
            score += (param.detach() * param.grad.detach()).abs().sum().item()

    return float(score)


def estimate_flops(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 32, 32),
) -> int:
    """Estimate total multiply-accumulate operations (MACs) using torchinfo."""
    info = summary(model, input_size=input_shape, verbose=0)
    return int(info.total_mult_adds)
