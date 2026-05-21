from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HSIVimBlock(nn.Module):
    def __init__(self, spatial_dim: int, num_bands: int, hidden_dim: int, output_dim: int, delta_param_init: float):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.num_bands = num_bands
        self.hidden_dim = hidden_dim

        self.norm = nn.LayerNorm(num_bands)
        self.linear_x = nn.Linear(num_bands, hidden_dim)
        self.linear_z = nn.Linear(num_bands, hidden_dim)

        self.forward_conv1d = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.backward_conv1d = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)

        self.A = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.B = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.delta_param = nn.Parameter(torch.full((hidden_dim,), delta_param_init))

        self.linear_forward = nn.Linear(hidden_dim, output_dim)
        self.linear_backward = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, height, width, bands = x.shape
        if bands != self.num_bands:
            raise ValueError(f"Expected {self.num_bands} bands, got {bands}")

        x_reversed = torch.flip(x, dims=[-1])
        x = x.view(batch, height * width, bands)
        z = x_reversed.view(batch, height * width, bands)

        x = self.norm(x)
        z = self.norm(z)

        x_proj = self.linear_x(x).permute(0, 2, 1)
        z_proj = self.linear_z(z).permute(0, 2, 1)
        z_proj_reversed = torch.flip(z_proj, dims=[-1])

        delta = self.delta_param.unsqueeze(0).unsqueeze(2)
        forward_ssm = torch.tanh(self.forward_conv1d(x_proj) + torch.matmul(self.A, x_proj) + delta)
        backward_ssm = torch.tanh(self.backward_conv1d(z_proj_reversed) + torch.matmul(self.B, z_proj_reversed) + delta)

        y_forward = self.linear_forward(forward_ssm.mean(dim=2))
        y_backward = self.linear_backward(backward_ssm.mean(dim=2))
        return y_forward + y_backward


class SpatialFeatureProcessing(nn.Module):
    def __init__(self, input_channels: int):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 256, kernel_size=3, padding=1, dilation=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.BatchNorm2d(512),
        )
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.global_avg_pool(x)
        return torch.flatten(x, start_dim=1)


class Classifier(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_layers(x)


class HSIClassificationMambaModel(nn.Module):
    def __init__(
        self,
        spatial_dim: int,
        num_bands: int,
        hidden_dim: int,
        output_dim: int,
        delta_param_init: float,
        num_classes: int,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.vim_block = HSIVimBlock(spatial_dim, num_bands, hidden_dim, output_dim, delta_param_init)
        self.spatial_processing = SpatialFeatureProcessing(input_channels=output_dim)
        self.classifier = Classifier(in_features=512, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.vim_block(x)
        x = x.view(-1, self.output_dim, 1, 1)
        x = self.spatial_processing(x)
        return self.classifier(x)


def build_early_fusion_model(
    patch_size: int,
    in_channels: int = 64,
    hidden_dim: int = 512,
    output_dim: int = 256,
    delta_param_init: float = 0.01,
    num_classes: int = 6,
) -> HSIClassificationMambaModel:
    return HSIClassificationMambaModel(
        spatial_dim=patch_size,
        num_bands=in_channels,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        delta_param_init=delta_param_init,
        num_classes=num_classes,
    )
