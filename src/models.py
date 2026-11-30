"""Configurable MLP and CNN architectures with selectable weight initialization."""

from typing import Sequence
import torch
import torch.nn as nn


def _get_activation(name: str) -> nn.Module:
    """Return an activation module by name."""
    activations = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    key = name.lower()
    if key not in activations:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {list(activations.keys())}.")
    return activations[key]()


class SimpleMLP(nn.Module):
    """Configurable Multi-Layer Perceptron for image or vector classification."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden_dims: Sequence[int] = (256, 128),
        num_classes: int = 10,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.flatten = nn.Flatten()

        layers: list[nn.Module] = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(_get_activation(activation))
            in_dim = h_dim

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.features(x)
        return self.classifier(x)


class SimpleCNN(nn.Module):
    """Configurable Convolutional Neural Network for CIFAR-10-style image inputs."""

    def __init__(
        self,
        in_channels: int = 3,
        channels_list: Sequence[int] = (32, 64, 128),
        num_classes: int = 10,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if not channels_list:
            raise ValueError("channels_list must contain at least one channel width.")

        blocks: list[nn.Module] = []
        curr_c = in_channels
        for idx, out_c in enumerate(channels_list):
            blocks.append(
                nn.Conv2d(
                    curr_c,
                    out_c,
                    kernel_size=3,
                    padding=1,
                    bias=not use_batchnorm,
                )
            )
            if use_batchnorm:
                blocks.append(nn.BatchNorm2d(out_c))
            blocks.append(nn.ReLU(inplace=True))

            # Cap spatial downsampling to 3 pooling stages so 32x32 inputs stay >= 4x4
            if idx < 3:
                blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            curr_c = out_c

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(curr_c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def init_weights(model: nn.Module, method: str = "kaiming") -> None:
    """Initialize Conv2d, Linear, and BatchNorm2d weights in-place.

    Args:
        model: PyTorch module whose weights will be initialized.
        method: One of 'kaiming', 'xavier', or 'normal'.
    """
    key = method.lower()
    if key not in {"kaiming", "xavier", "normal"}:
        raise ValueError(f"Unsupported init method '{method}'. Choose from 'kaiming', 'xavier', 'normal'.")

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if key == "kaiming":
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif key == "xavier":
                nn.init.xavier_uniform_(module.weight)
            elif key == "normal":
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
