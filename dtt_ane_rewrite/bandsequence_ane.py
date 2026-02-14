#!/usr/bin/env python3
from __future__ import annotations

import torch
import torch.nn as nn


class AxisConvBlock(nn.Module):
    """
    ANE-friendly replacement for one recurrent step on [B, K, T, N].
    Internal layout: [B, N, K, T].
    """

    def __init__(self, n_features: int, k_kernel: int, t_kernel: int):
        super().__init__()
        kt = t_kernel // 2
        kk = k_kernel // 2

        self.temporal = nn.Sequential(
            nn.Conv2d(
                n_features,
                n_features,
                kernel_size=(1, t_kernel),
                padding=(0, kt),
                groups=n_features,
                bias=False,
            ),
            nn.Conv2d(n_features, n_features, kernel_size=1, bias=False),
            nn.BatchNorm2d(n_features),
            nn.ReLU(),
        )
        self.subband = nn.Sequential(
            nn.Conv2d(
                n_features,
                n_features,
                kernel_size=(k_kernel, 1),
                padding=(kk, 0),
                groups=n_features,
                bias=False,
            ),
            nn.Conv2d(n_features, n_features, kernel_size=1, bias=False),
            nn.BatchNorm2d(n_features),
            nn.ReLU(),
        )

    def forward(self, x_bktn: torch.Tensor) -> torch.Tensor:
        # [B,K,T,N] -> [B,N,K,T]
        y = x_bktn.permute(0, 3, 1, 2).contiguous()
        y = y + self.temporal(y)
        y = y + self.subband(y)
        # back to [B,K,T,N]
        return y.permute(0, 2, 3, 1).contiguous()


class BandSequenceANEConvModule(nn.Module):
    """
    Drop-in conceptual replacement for BandSequenceModelModule.
    Input/Output:
      x: [b, c, t, f] -> [b, c, t, f]
    """

    def __init__(
        self,
        input_dim_size: int,
        n_heads: int = 2,
        num_layers: int = 4,
        k_kernel: int = 3,
        t_kernel: int = 5,
    ):
        super().__init__()
        if input_dim_size % n_heads != 0:
            raise ValueError("input_dim_size must be divisible by n_heads")
        self.n_heads = n_heads
        self.c_per_head = input_dim_size // n_heads
        self.layers = nn.ModuleList(
            [AxisConvBlock(self.c_per_head, k_kernel=k_kernel, t_kernel=t_kernel) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [b,c,t,f]
        b, c, t, f = x.shape
        x = x.view(b * self.n_heads, c // self.n_heads, t, f)  # [b*h, c/h, t, f]
        x = x.permute(0, 3, 2, 1).contiguous()                 # [b*h, f, t, c/h] => [B,K,T,N]
        for layer in self.layers:
            x = layer(x)
        x = x.permute(0, 3, 2, 1).contiguous()                 # [b*h, c/h, t, f]
        x = x.view(b, c, t, f)
        return x
