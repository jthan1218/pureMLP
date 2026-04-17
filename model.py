import math

import torch
from torch import nn


class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int = 3, num_frequencies: int = 6, include_input: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        self.out_dim = in_dim * ((1 if include_input else 0) + 2 * num_frequencies)

        freq_bands = (2.0 ** torch.arange(num_frequencies, dtype=torch.float32)) * math.pi
        self.register_buffer("freq_bands", freq_bands, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_frequencies == 0:
            if self.include_input:
                return x
            return x.new_empty(*x.shape[:-1], 0)

        freq_bands = self.freq_bands.to(device=x.device, dtype=x.dtype)
        x_proj = x.unsqueeze(-2) * freq_bands.view(*([1] * (x.dim() - 1)), -1, 1)
        fourier = torch.stack((torch.sin(x_proj), torch.cos(x_proj)), dim=-2).reshape(*x.shape[:-1], -1)

        if self.include_input:
            return torch.cat([x, fourier], dim=-1)
        return fourier


class ChannelMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 256,
        num_hidden_layers: int = 5,
        output_rows: int = 100,
        output_cols: int = 100,
        activation: str = "gelu",
        use_fourier_features: bool = True,
        fourier_num_frequencies: int = 6,
    ):
        super().__init__()
        self.output_rows = output_rows
        self.output_cols = output_cols
        self.output_dim = output_rows * output_cols

        self.use_fourier_features = use_fourier_features
        if use_fourier_features:
            self.encoder = FourierFeatures(
                in_dim=input_dim,
                num_frequencies=fourier_num_frequencies,
                include_input=True,
            )
            mlp_input_dim = self.encoder.out_dim
        else:
            self.encoder = nn.Identity()
            mlp_input_dim = input_dim

        act_layer = nn.GELU if activation.lower() == "gelu" else nn.ReLU
        layers = [nn.Linear(mlp_input_dim, hidden_dim), act_layer()]

        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_layer()])

        layers.append(nn.Linear(hidden_dim, self.output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, rx_pos: torch.Tensor) -> torch.Tensor:
        features = self.encoder(rx_pos)
        pred = self.mlp(features)
        return pred.view(-1, self.output_rows, self.output_cols)
